import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torchvision.io import write_video

from stages.stage3.inference import RecallPipeline
from stages.stage3.model import GeometryWorldGenerator
from wan_utils.camera_trajectory import parse_trajectory
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.wan_wrapper import WanTextEncoder, WanVAEWrapper


def main():
    parser = argparse.ArgumentParser(description="T2V rollout using a trained GeoRecall Stage3 checkpoint")
    parser.add_argument("--config_path", default="Wan21/configs/stage3_georecall.yaml")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--num_latents", type=int, default=124)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use_ema", dest="use_ema", action="store_true")
    weights.add_argument("--use_raw", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=None)
    parser.add_argument("--no_memory", action="store_true", help="memory-disabled quality ablation")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("prompt must not be empty")
    output = Path(args.output)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("refusing to overwrite an existing inference result")
    config = OmegaConf.load(args.config_path)
    if config.sampling_solver not in ("unipc", "euler") or config.sampling_steps < 1:
        parser.error("unsupported sampler or invalid sampling_steps")
    if args.num_latents <= 0 or args.num_latents % 4 or args.num_latents > config.max_history_frames:
        parser.error("num_latents must be a positive multiple of four within the configured memory horizon")
    generator = GeometryWorldGenerator(config)
    use_ema = args.use_ema
    if use_ema is None and not config.prefer_ema:
        use_ema = False
    saved = load_generator_checkpoint(generator, args.checkpoint_path, use_ema=use_ema)
    role = "ema" if use_ema is True or (use_ema is None and "generator_ema" in saved) else "raw"
    settings = saved.get("config", {})
    for key in ("pipeline_stage", "recent_frames", "target_chunks", "max_history_frames",
                "depth_samples", "backbone_camera_normalization"):
        if settings.get(key) != config.get(key):
            raise ValueError(f"checkpoint and GeoRecall inference config disagree: {key}")
    del saved
    cameras = torch.from_numpy(parse_trajectory(args.trajectory)).float()[None]
    if cameras.shape[1] != args.num_latents:
        parser.error("trajectory must contain exactly num_latents cameras (one plus action durations)")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    with torch.no_grad():
        text = WanTextEncoder().to(device=device, dtype=torch.bfloat16)
        conditional = text(text_prompts=[args.prompt])
        unconditional = text(text_prompts=[config.negative_prompt]) if config.guidance_scale != 1 else None
        del text
        torch.cuda.empty_cache()
        generator = generator.eval().to(device=device, dtype=torch.bfloat16)
        vae = WanVAEWrapper().to(device=device, dtype=torch.bfloat16)
        K = torch.tensor([[.5, 0, .5], [0, .8888889, .5], [0, 0, 1]], device=device)
        intrinsics = K[None, None].expand(1, args.num_latents, -1, -1)
        noise = torch.randn(1, args.num_latents, 16, 60, 104, device=device, dtype=torch.bfloat16)
        pipeline = RecallPipeline(generator, config, vae)
        video, _ = pipeline.generate(
            noise, conditional, cameras.to(device), intrinsics, unconditional,
            memory_enabled=not args.no_memory)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(output), (video[0].permute(0, 2, 3, 1) * 255).round().byte(),
                fps=config.video_fps, video_codec="libx264", options={"crf": "18", "threads": "1"})
    output.with_suffix(".json").write_text(json.dumps({
        "checkpoint": args.checkpoint_path, "prompt": args.prompt, "trajectory": args.trajectory,
        "seed": args.seed, "latent_frames": args.num_latents, "video_frames": video.shape[1],
        "fps": config.video_fps, "duration_seconds": video.shape[1] / config.video_fps,
        "history_counts": pipeline.last_history_counts, "memory_enabled": not args.no_memory,
        "weights": role, "sampling_solver": config.sampling_solver,
        "sampling_steps": config.sampling_steps, "guidance_scale": config.guidance_scale,
        "timestep_shift": config.timestep_shift, "negative_prompt": config.negative_prompt,
    }, indent=2))


if __name__ == "__main__":
    main()
