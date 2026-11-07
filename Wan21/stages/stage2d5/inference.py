"""Offline timed-prompt evaluation; no global or cross-attention KV cache."""

import argparse
import json
import gc
import os
from pathlib import Path
import tempfile

import numpy as np
from omegaconf import OmegaConf
import torch
from torchvision.io import write_video

from .model import Stage2d5Model
from .conditioning import stage2d5_pack_prompts, stage2d5_schedule, BLOCK_STARTS
from .io_utils import ROOT, VERSION, atomic_json, digest
from stages.stage2.inference import sample_short_video
from wan_utils.camera_trajectory import parse_trajectory, normalize_viewmats_tensor
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.wan_wrapper import WanVAEWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", default="Wan21/configs/stage2d5.yaml")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--schedule", required=True, help="JSON with scene, character and events")
    cameras = parser.add_mutually_exclusive_group(required=True)
    cameras.add_argument("--trajectory")
    cameras.add_argument("--camera_npz", help="20 w2c viewmats and20 normalized Ks; no pickle")
    parser.add_argument("--intrinsics", help="fx,fy,cx,cy for string trajectories only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--stage2-baseline", action="store_true",
                        help="explicit zero-finetuning baseline: Stage2 weights with block-text routing")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use_ema", dest="use_ema", action="store_true")
    weights.add_argument("--use_raw", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=None)
    parser.add_argument("--ablation", choices=["none", "no-events"], default="none",
                        help="paired diagnostic: same scene/noise/camera, remove only the event instructions")
    args = parser.parse_args()
    if not args.allow_gpu:
        parser.error("GPU inference requires --allow-gpu on allocated resources")
    output = Path(args.output)
    if any(path.exists() for path in (output, output.with_suffix(".json"), output.with_suffix(".latent.npz"))):
        raise FileExistsError("refusing to overwrite an existing inference artifact")
    schedule = json.loads(Path(args.schedule).read_text())
    if set(schedule) != {"scene", "character", "events"}:
        raise ValueError("schedule needs exactly scene, character and events")
    if args.ablation == "no-events":
        schedule = {**schedule, "events": []}
    blocks = stage2d5_schedule(**schedule)
    config = OmegaConf.merge(OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
                             OmegaConf.load(args.config_path))
    if (config.pipeline_stage != "stage2d5" or config.stage2d5_version != VERSION
            or list(config.image_or_video_shape[1:]) != [20, 16, 60, 104]
            or config.sampling_solver != "unipc" or config.sampling_steps < 1):
        raise ValueError("use an explicit stage2d5 inference configuration")
    use_ema = args.use_ema
    if use_ema is None and not config.prefer_ema:
        use_ema = False
    if args.camera_npz:
        if args.intrinsics is not None:
            parser.error("--camera_npz supplies its own Ks; do not also pass --intrinsics")
        with np.load(args.camera_npz, allow_pickle=False) as data:
            views, intrinsics = data["viewmats"].copy(), data["Ks"].copy()
    else:
        views = parse_trajectory(args.trajectory)
        values = [float(value) for value in (args.intrinsics or "0.5,0.8888889,0.5,0.5").split(",")]
        if len(values) != 4:
            raise ValueError("intrinsics must be fx,fy,cx,cy")
        fx, fy, cx, cy = values
        intrinsics = np.repeat(np.array(
            [[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=np.float32), 20, axis=0)
    if (views.shape != (20, 4, 4) or intrinsics.shape != (20, 3, 3)
            or not np.isfinite(views).all() or not np.isfinite(intrinsics).all()
            or (intrinsics[:, 0, 0] <= 0).any() or (intrinsics[:, 1, 1] <= 0).any()):
        raise ValueError("require20 valid camera poses and positive normalized focal lengths")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    with torch.no_grad():
        model = Stage2d5Model(config, torch.device("cpu"))
        saved = load_generator_checkpoint(model.generator, args.checkpoint_path, use_ema=use_ema)
        expected_stage = 2 if args.stage2_baseline else "stage2d5"
        if (saved.get("config", {}).get("pipeline_stage") != expected_stage
                or (not args.stage2_baseline and saved["config"].get("stage2d5_version") != VERSION)):
            raise ValueError("timed-text inference requires a trained Stage2d5 checkpoint")
        role = "ema" if use_ema is True or (
            use_ema is None and "generator_ema" in saved) else "raw"
        del saved
        model.text_encoder.to(device=device, dtype=torch.bfloat16)
        positive = model.text_encoder([stage2d5_pack_prompts(blocks)])
        negative = model.text_encoder([stage2d5_pack_prompts([config.negative_prompt] * 5)])
        del model.text_encoder
        torch.cuda.empty_cache()
        model.generator.eval().to(device=device, dtype=torch.bfloat16)
        noise = torch.randn(1, 20, 16, 60, 104, device=device, dtype=torch.bfloat16)
        latent = sample_short_video(
            model.generator, noise, positive, torch.from_numpy(views)[None].to(device),
            torch.from_numpy(intrinsics)[None].to(device), config.sampling_steps,
            config.timestep_shift, negative, config.guidance_scale, sampler=config.sampling_solver)
        latent_cpu = latent.cpu()
        del model, positive, negative, noise
        gc.collect()
        torch.cuda.empty_cache()
        vae = WanVAEWrapper().eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        video = ((vae.decode_to_pixel(latent.to(torch.bfloat16)).float() + 1) / 2).clamp(0, 1)
        if video.shape[1] != 77 or not torch.isfinite(video).all():
            raise FloatingPointError("invalid77-frame output")
    output.parent.mkdir(parents=True, exist_ok=True)
    import av
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".stage2d5-", suffix=".mp4",
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write_video(str(temporary), (video[0].cpu().permute(0, 2, 3, 1) * 255).round().byte(),
                    fps=16, video_codec="libx264", options={"crf": "18", "threads": "1"})
        with av.open(str(temporary)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            if (sum(1 for _ in container.decode(stream)) != 77
                    or stream.average_rate != 16 or (stream.width, stream.height) != (832, 480)):
                raise ValueError("generated MP4 failed complete decoding verification")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".stage2d5-", suffix=".npz",
                                     delete=False) as stream:
        latent_path = Path(stream.name)
        np.savez(stream, latent=latent_cpu.float().numpy(), viewmats=views, Ks=intrinsics)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(latent_path, output.with_suffix(".latent.npz"))
    atomic_json(output.with_suffix(".json"), {
        "stage2d5_version": VERSION, "checkpoint": args.checkpoint_path, "weights": role,
        "checkpoint_sha256": digest(args.checkpoint_path), "ablation": args.ablation,
        "stage2_routing_only_baseline": args.stage2_baseline,
        "schedule": schedule, "block_prompts": blocks, "seed": args.seed,
        "sampling_solver": config.sampling_solver, "sampling_steps": config.sampling_steps,
        "guidance_scale": config.guidance_scale, "timestep_shift": config.timestep_shift,
        "negative_prompt": config.negative_prompt, "frames": 77, "fps": 16,
        "input_viewmats": views.tolist(), "input_Ks": intrinsics.tolist(),
        "effective_viewmats": normalize_viewmats_tensor(torch.from_numpy(views)[None])[0].tolist(),
        "camera_normalization": "shared Stage1/2 origin alignment and20-pose max displacement",
        "instruction_block_start_frames": list(BLOCK_STARTS),
        "instruction_block_start_seconds": [frame / 16 for frame in BLOCK_STARTS],
        "video_sha256": digest(output), "latent_sha256": digest(output.with_suffix(".latent.npz")),
        "complete": True,
    })
    print(f"[stage2d5 inference] {output}", flush=True)


if __name__ == "__main__":
    main()
