"""Causal GeoRecall rollout; historical CNN features are encoded once per observation."""

import torch

from stages.stage2.inference import sample_chunk
from wan_utils.camera_trajectory import normalize_viewmats_tensor


class RecallPipeline:
    def __init__(self, generator, config, vae=None):
        self.generator = generator
        self.config = config
        self.vae = vae
        self.last_history_counts = []

    @torch.no_grad()
    def generate(self, noise, conditional, cameras, intrinsics, unconditional=None,
                 return_video=True, memory_enabled=True):
        if (noise.ndim != 5 or noise.shape[0] != 1 or noise.shape[1] % 4
                or not 0 < noise.shape[1] <= self.config.max_history_frames
                or cameras.shape != (1, noise.shape[1], 4, 4)
                or intrinsics.shape != (1, noise.shape[1], 3, 3)):
            raise ValueError("GeoRecall rollout requires one aligned, bounded latent/camera sequence")
        if return_video and self.vae is None:
            raise ValueError("a VAE is required for pixel output")
        chunks, encoded_chunks, pixels = [], [], []
        self.last_history_counts = []
        frames = noise.shape[1]
        device = noise.device
        if self.vae is not None:
            self.vae.model.clear_cache()
        try:
            for start in range(0, frames, 4):
                if start % 16 == 0:
                    macro_start = start
                    base = max(0, start - 4)
                    end = min(frames, start + 16)
                    macro_cameras = normalize_viewmats_tensor(cameras[:, base:end])
                generated = torch.cat(chunks, 1) if chunks else noise[:, :0]
                history = generated[:, base:start].to(noise.dtype)
                encoded = (torch.cat(encoded_chunks, 1) if encoded_chunks else
                           noise.new_empty(1, 0, 128, noise.shape[-2] // 2, noise.shape[-1] // 2))
                count = start + 4 - base
                extra = {
                    "encoded_history": encoded,
                    "history_viewmats": cameras[:, :start], "history_Ks": intrinsics[:, :start],
                    "history_ids": torch.arange(start, device=device)[None],
                    "history_valid": torch.ones(1, start, device=device, dtype=torch.bool),
                    "query_viewmats": cameras[:, start:start + 4],
                    "query_Ks": intrinsics[:, start:start + 4],
                    "query_cutoffs": torch.full((1, 4), start, device=device, dtype=torch.long),
                    "prefix_frames": history.shape[1], "memory_keep": float(memory_enabled),
                }
                chunk = sample_chunk(
                    self.generator, noise[:, start:start + 4], history, conditional,
                    macro_cameras[:, :count], intrinsics[:, base:start + 4],
                    self.config.sampling_steps, self.config.timestep_shift,
                    unconditional, self.config.guidance_scale, extra,
                    sampler=self.config.sampling_solver)
                chunks.append(chunk)
                encoded_chunks.append(self.generator.memory.encode(chunk.to(noise.dtype)))
                self.last_history_counts.append(start)
                if return_video:
                    decoded = self.vae.decode_to_pixel(chunk.to(noise.dtype), use_cache=True)
                    if not torch.isfinite(decoded).all():
                        raise FloatingPointError("non-finite VAE decode")
                    pixels.append(((decoded.float() + 1) / 2).clamp(0, 1).cpu())
        finally:
            if self.vae is not None:
                self.vae.model.clear_cache()
        latent = torch.cat(chunks, 1)
        video = torch.cat(pixels, 1) if return_video else None
        if video is not None and video.shape[1] != 4 * frames - 3:
            raise RuntimeError("causal VAE output length does not match the latent sequence")
        return video, latent
