"""Memory-conditioned flow matching and explicit observation-readout supervision."""

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

from algorithms.flow_matching import flow_matching_loss
from stages.common import learning_rate
from stages.stage3.memory import GeometryRecall
from wan_utils.camera_trajectory import normalize_viewmats_tensor
from wan_utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder


def take_frames(values, indices):
    index = indices.reshape(*indices.shape, *([1] * (values.ndim - 2)))
    return values.gather(1, index.expand(-1, -1, *values.shape[2:]))


class GeometryWorldGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = WanDiffusionWrapper(**config.model_kwargs, is_causal=True)
        self.backbone.model.num_frame_per_block = 4
        self.memory = GeometryRecall(
            config.depth_samples, config.source_chunk_size, config.memory_checkpointing)
        self.memory_gain = nn.Parameter(torch.zeros(1, 1, 16, 1, 1))
        if config.gradient_checkpointing:
            self.backbone.enable_gradient_checkpointing()

    def forward(self, noisy_image_or_video, conditional_dict, timestep, clean_x, viewmats, Ks,
                history_viewmats, history_Ks, history_ids, history_valid,
                query_viewmats, query_Ks, query_cutoffs, prefix_frames,
                history_latent=None, encoded_history=None, aug_t=None,
                recall_indices=None, return_aux=False, memory_keep=1.0):
        if encoded_history is None:
            if history_latent is None:
                raise ValueError("memory observations or encoded history are required")
            encoded_history = self.memory.encode(history_latent)
        query = noisy_image_or_video[:, prefix_frames:]
        sigma = timestep[:, prefix_frames:].float() / 1000
        recalled, coverage, statistics = self.memory.retrieve(
            encoded_history, query, history_viewmats, history_Ks, query_viewmats, query_Ks,
            history_ids, history_valid, query_cutoffs, sigma)
        conditioned = noisy_image_or_video.clone()
        residual = (self.memory_gain.tanh() * sigma[..., None, None, None]
                    * recalled * memory_keep)
        conditioned[:, prefix_frames:] = query + residual.to(query.dtype)
        flow, _ = self.backbone(
            noisy_image_or_video=conditioned, conditional_dict=conditional_dict, timestep=timestep,
            clean_x=clean_x, aug_t=aug_t, viewmats=viewmats, Ks=Ks)
        # Conditioning changes neural features, not the physical ODE state.
        prediction = (noisy_image_or_video.float()
                      - timestep[..., None, None, None].float() / 1000 * flow.float())
        if not return_aux:
            return flow, prediction
        if recall_indices is None:
            raise ValueError("training requires an explicit observed-view recall task")
        recall_camera = take_frames(history_viewmats, recall_indices)
        recall_K = take_frames(history_Ks, recall_indices)
        as_of = recall_indices + 1
        recalled_observation, _, _ = self.memory.retrieve(
            encoded_history, torch.zeros_like(query[:, :4]), history_viewmats, history_Ks,
            recall_camera, recall_K, history_ids, history_valid, as_of,
            torch.ones_like(as_of, dtype=torch.float32))
        return flow, prediction, {
            **statistics, "recall_prediction": recalled_observation,
            "memory_gain": self.memory_gain.tanh().abs().mean(),
        }


class RecallDiffusionModel(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.generator = GeometryWorldGenerator(config)
        self.text_encoder = WanTextEncoder().requires_grad_(False)
        self.scheduler = self.generator.backbone.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def loss(self, batch, conditional, step):
        source_clean = batch["history_latent"]
        batch_size, sources = source_clean.shape[:2]
        flag = torch.zeros((), device=source_clean.device, dtype=torch.int64)
        if not dist.is_initialized() or dist.get_rank() == 0:
            flag.copy_(torch.rand((), device=source_clean.device) < self.config.bootstrap_probability)
        if dist.is_initialized():
            dist.broadcast(flag, src=0)
        bootstrap = bool(flag.item())
        indices = (torch.arange(16, device=source_clean.device).expand(batch_size, -1)
                   if bootstrap else batch["window_indices"])
        prefix = 0 if bootstrap else 4
        clean = take_frames(source_clean, indices)
        frames = clean.shape[1]
        targets = frames - prefix
        history_sigma = torch.rand(batch_size, sources // 4, device=source_clean.device)
        history_sigma = (history_sigma * self.config.history_sigma_max).repeat_interleave(4, 1)
        clean_rows = torch.rand(batch_size, 1, device=source_clean.device) < .5
        history_sigma = torch.where(clean_rows, 0, history_sigma)
        history_sigma[:, :4] = 0
        expanded = history_sigma[..., None, None, None]
        source = ((1 - expanded) * source_clean.float()
                  + expanded * torch.randn_like(source_clean).float()).to(source_clean.dtype)
        teacher_context = take_frames(source, indices)
        aug_t = take_frames(history_sigma, indices) * 1000
        noise = torch.randn(clean[:, prefix:].shape, dtype=clean.dtype).to(clean.device)
        time_indices = torch.randint(20, 980, (batch_size, targets), device=clean.device)
        time_indices = time_indices.reshape(batch_size, -1, 4)[:, :, :1].expand(
            -1, -1, 4).reshape(batch_size, targets)
        target_times = self.scheduler.timesteps[time_indices].float()
        sigma = self.scheduler.sigmas.to(clean.device)[time_indices].to(clean.dtype)[..., None, None, None]
        noisy_target = (1 - sigma) * clean[:, prefix:] + sigma * noise
        noisy = torch.cat((teacher_context[:, :prefix], noisy_target), 1)
        times = torch.cat((aug_t[:, :prefix], target_times), 1)
        cameras = take_frames(batch["history_viewmats"], indices)
        intrinsics = take_frames(batch["history_Ks"], indices)
        # Match Stage2's bounded scale; a nearly stationary prefix is not a safe denominator.
        backbone_cameras = normalize_viewmats_tensor(cameras)
        query_ids = indices[:, prefix:]
        memory_keep = (torch.rand(batch_size, 1, 1, 1, 1, device=clean.device)
                       >= self.config.memory_dropout).to(clean.dtype)
        flow, _, diagnostics = self.generator(
            noisy_image_or_video=noisy, conditional_dict=conditional, timestep=times,
            clean_x=teacher_context, aug_t=aug_t, viewmats=backbone_cameras.to(clean.dtype),
            Ks=intrinsics.to(clean.dtype), history_latent=source,
            history_viewmats=batch["history_viewmats"], history_Ks=batch["history_Ks"],
            history_ids=batch["history_ids"], history_valid=batch["history_valid"],
            query_viewmats=cameras[:, prefix:], query_Ks=intrinsics[:, prefix:],
            query_cutoffs=query_ids // 4 * 4, prefix_frames=prefix,
            recall_indices=batch["recall_indices"], return_aux=True, memory_keep=memory_keep)
        weight = self.scheduler.training_weight(target_times).reshape(batch_size, targets, 1, 1, 1)
        fm = flow_matching_loss(flow[:, prefix:], noise - clean[:, prefix:], weight=weight)
        recall_target = take_frames(source_clean, batch["recall_indices"]).float()
        recalled = diagnostics["recall_prediction"].float()
        recall = F.smooth_l1_loss(recalled, recall_target)
        edge = (F.l1_loss(recalled[..., 1:, :] - recalled[..., :-1, :],
                          recall_target[..., 1:, :] - recall_target[..., :-1, :])
                + F.l1_loss(recalled[..., 1:] - recalled[..., :-1],
                            recall_target[..., 1:] - recall_target[..., :-1]))
        loss = fm + self.config.recall_weight * (recall + self.config.recall_edge_weight * edge)
        return loss, {
            "fm_loss": fm.detach(), "recall_loss": recall.detach(), "recall_edge": edge.detach(),
            "coverage": diagnostics["coverage"].detach(),
            "depth_entropy": diagnostics["depth_entropy"].detach(),
            "memory_gain": diagnostics["memory_gain"].detach(),
            "supervised_latents": targets, "bootstrap": int(bootstrap),
            "memory_lr": learning_rate(self.config, step) * self.config.memory_lr / self.config.lr,
            "history_frames_before_targets": batch["target_start"].float().mean() * int(not bootstrap),
            "source_horizon": batch["source_horizon"].float().mean(),
            "revisit_available": batch["revisit_available"].float().mean(),
            "revisit_selected": batch["revisit_selected"].float().mean() * int(not bootstrap),
        }
