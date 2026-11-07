"""Block-local text conditioning without changing pretrained parameter names."""

import math

import torch
from torch import nn

from stages.stage2.model import ShortCausalModel
from algorithms.flow_matching import flow_matching_loss
from wan.modules.model import WanT2VCrossAttention

from .conditioning import BLOCKS, stage2d5_pack_prompts, stage2d5_unpack_prompts, stage2d5_schedule


def event_frame_weights(coverage, is_event, boost):
    if (not math.isfinite(boost) or not 0 <= boost <= 2 or coverage.ndim != 2
            or coverage.shape[1] != BLOCKS or is_event.shape != coverage.shape[:1]
            or not torch.isfinite(coverage).all() or torch.any((coverage < 0) | (coverage > 1))):
        raise ValueError("invalid annotation coverage or event weighting")
    weights = 1 + boost * coverage.float() * is_event.float()[:, None]
    weights = weights / weights.mean(dim=1, keepdim=True)
    return weights.repeat_interleave(4, dim=1)[..., None, None, None]


class Stage2d5TextEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, text_prompts):
        timelines = [stage2d5_unpack_prompts(p) for p in text_prompts]
        unique = list(dict.fromkeys(p for timeline in timelines for p in timeline))
        token_ids = self.encoder.tokenizer(
            unique, padding=False, truncation=False, return_tensors=None,
            add_special_tokens=True)
        if any(len(ids) > 512 for ids in token_ids):
            raise ValueError("a block prompt exceeds the frozen UMT5 512-token limit")
        embeddings = self.encoder(text_prompts=unique)["prompt_embeds"]
        lookup = {p: index for index, p in enumerate(unique)}
        indices = torch.tensor([lookup[p] for timeline in timelines for p in timeline],
                               device=embeddings.device)
        selected = embeddings.index_select(0, indices)
        return {"prompt_embeds": selected.reshape(
            len(timelines), BLOCKS * embeddings.shape[1], embeddings.shape[2])}


class Stage2d5CrossAttention(WanT2VCrossAttention):
    def __init__(self, dim, heads, block_tokens, text_tokens, **kwargs):
        super().__init__(dim, heads, **kwargs)
        self.stage2d5_block_tokens = block_tokens
        self.stage2d5_text_tokens = text_tokens

    def forward(self, x, context, context_lens, crossattn_cache=None):
        if crossattn_cache is not None or context_lens is not None:
            raise ValueError("stage2d5 requires uncached, padded block-text teacher forcing")
        batch, sequence, width = x.shape
        block_tokens = self.stage2d5_block_tokens
        if sequence % (2 * block_tokens):
            raise ValueError("expected equally sized clean/noisy four-latent blocks")
        count = sequence // (2 * block_tokens)
        if not 1 <= count <= BLOCKS:
            raise ValueError("stage2d5 supports one to five causal blocks")
        text_tokens = self.stage2d5_text_tokens
        if context.shape != (batch, BLOCKS * text_tokens, width):
            raise ValueError("text packing disagrees with stage2d5 cross-attention")
        queries = x.reshape(batch * 2 * count, block_tokens, width)
        texts = context.reshape(batch, BLOCKS, text_tokens, width)[:, :count]
        texts = texts[:, None].expand(-1, 2, -1, -1, -1).reshape(
            batch * 2 * count, text_tokens, width)
        result = super().forward(queries, texts, None)
        return result.reshape(batch, sequence, width)


def stage2d5_install_router(generator, latent_height, latent_width):
    model = generator.model
    if getattr(model, "packed_memory", False) or model.num_frame_per_block != 4:
        raise ValueError("stage2d5 requires the non-packed short causal backbone")
    if min(latent_height, latent_width) <= 0 or latent_height % 2 or latent_width % 2:
        raise ValueError("latent dimensions must align with spatial patches")
    tokens = 4 * (latent_height // 2) * (latent_width // 2)
    text_tokens = model.text_len
    for block in model.blocks:
        old = block.cross_attn
        if type(old) is not WanT2VCrossAttention:
            raise TypeError("expected the original Wan T2V cross-attention")
        routed = Stage2d5CrossAttention(
            old.dim, old.num_heads, tokens, text_tokens, window_size=old.window_size,
            qk_norm=old.qk_norm, eps=old.eps)
        routed.to(device=old.q.weight.device, dtype=old.q.weight.dtype)
        routed.load_state_dict(old.state_dict(), strict=True)
        block.cross_attn = routed
    model.text_len = BLOCKS * text_tokens


class Stage2d5Model(ShortCausalModel):
    def __init__(self, config, device):
        super().__init__(config, device)
        stage2d5_install_router(self.generator, *config.image_or_video_shape[-2:])
        self.text_encoder = Stage2d5TextEncoder(self.text_encoder)
        mode = config.stage2d5_trainable
        if mode not in ("all", "text"):
            raise ValueError("stage2d5_trainable must be all or text")
        if mode == "text":
            self.generator.requires_grad_(False)
            self.generator.model.text_embedding.requires_grad_(True)
            for block in self.generator.model.blocks:
                block.cross_attn.requires_grad_(True)

    def loss(self, batch, conditional, step):
        clean = batch["clean_latent"]
        size, frames = clean.shape[:2]
        if frames != 20:
            raise ValueError("Stage2d5 requires five four-latent blocks")
        noise = torch.randn(clean.shape, dtype=clean.dtype).to(clean.device)
        indices = torch.randint(20, 980, (size, frames), device=clean.device)
        indices = indices.reshape(size, -1, 4)[:, :, :1].expand(-1, -1, 4).reshape(size, frames)
        times = self.scheduler.timesteps[indices].float()
        sigma = self.scheduler.sigmas.to(clean.device)[indices].to(clean.dtype)[..., None, None, None]
        noisy = (1 - sigma) * clean + sigma * noise
        flow, _ = self.generator(
            noisy_image_or_video=noisy, conditional_dict=conditional, timestep=times,
            clean_x=clean, viewmats=batch["viewmats"].to(clean.dtype), Ks=batch["Ks"].to(clean.dtype))
        weight = self.scheduler.training_weight(times).reshape(size, frames, 1, 1, 1)
        event_weight = event_frame_weights(
            batch["event_coverage"], batch["is_event"], self.config.stage2d5_event_loss_boost)
        target = noise - clean
        loss = flow_matching_loss(flow, target, weight=weight * event_weight)
        with torch.no_grad():
            plain = flow_matching_loss(flow, target, weight=weight)
        return loss, {"fm_loss": plain, "event_weighted_fm": loss.detach(),
                      "supervised_latents": frames, "crop_start": batch["crop_start"].float().mean(),
                      "event_fraction": batch["is_event"].float().mean(),
                      "event_coverage": batch["event_coverage"].float().mean()}
