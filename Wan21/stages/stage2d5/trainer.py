"""Isolated Stage2d5 initialization; reuse the existing optimizer/checkpoint training loop."""

import argparse
from datetime import timedelta
import math
from pathlib import Path
import json
import os

from omegaconf import OmegaConf
import torch
import torch.distributed as dist

from stages.common import ROOT, StageTrainer, validate_common
from .dataset import Stage2d5Dataset
from .model import Stage2d5Model
from .io_utils import VERSION
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.distributed import (
    fsdp_wrap, get_fsdp_process_group, get_sp_data_sampler, launch_distributed_job,
)
from wan_utils.misc import set_seed
from wan_utils.stage2_data import ResumableTrainingLoader
from wan_utils.training_resume import TrainingCheckpoints, build_contract, file_digest, restore_rng


def stage2d5_contract(config, dataset, device):
    contract = build_contract(config, dataset, device)
    paths = sorted((ROOT / "Wan21").glob("stage2d5*.py"))
    paths += sorted(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / "Wan21/stages/common.py", ROOT / "Wan21/stages/data.py"]
    paths += sorted((ROOT / "Wan21/stages/stage2").glob("*.py"))
    paths += sorted((ROOT / "shared/algorithms").rglob("*.py"))
    for path in paths:
        contract["code"][str(path.relative_to(ROOT))] = file_digest(path)["sha256"]
    contract["stage2d5_events"] = {
        "manifest_sha256": dataset.manifest_sha256,
        "training_records": dataset.event_count,
        "primary_annotations": dataset.primary_count,
        "mixture": "exactly balanced virtual primary groups; uniform replay; RNG-tracked record/crop selection",
        "replay_per_event": dataset.replay_per_event,
    }
    return contract


def validate_stage2d5(config):
    for name in ("batch_size", "grad_accum_steps", "total_batch_size", "max_steps"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    shape = list(config.image_or_video_shape)
    if (len(shape) != 5 or shape[:3] != [config.batch_size, 20, 16]
            or any(type(value) is not int or value <= 0 or value % 2 for value in shape[-2:])):
        raise ValueError("Stage2d5 requires [batch,20,16,even_height,even_width] latents")
    if (config.pipeline_stage != "stage2d5" or config.sp_size != 1
            or config.condition_dropout != 0 or config.origin_probability != 1
            or config.stage2d5_version != VERSION or config.stage2d5_trainable not in ("all", "text")
            or config.clip_frames != 20 or config.video_fps != 16
            or list(config.horizon_frames) != [20] or list(config.horizon_steps) != [0]
            or not math.isfinite(config.stage2d5_event_loss_boost)
            or not 0 <= config.stage2d5_event_loss_boost <= 2
            or type(config.stage2d5_init_ema) is not bool
            or not math.isfinite(config.ema_weight) or not 0 < config.ema_weight < 1
            or not 1 <= config.ema_start_step <= config.max_steps):
        raise ValueError("invalid Stage2d5 stage/routing/conditioning/EMA contract")
    for name in ("stage2d5_max_event_exposures", "stage2d5_max_primary_exposures"):
        if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError(f"invalid expected-exposure budget: {name}")
    replay_per_event = config.get("stage2d5_replay_per_event", 1)
    if type(replay_per_event) is not int or not 1 <= replay_per_event <= 15:
        raise ValueError("stage2d5_replay_per_event must be an integer in[1,15]")
    for target in (Path(config.logdir).resolve(), Path(config.wandb_save_dir).resolve()):
        if target == ROOT or any(target == ROOT / parent or target.is_relative_to(ROOT / parent)
                                 for parent in ("Wan21", "shared", "data", "docs",
                                                "checkpoints/stage1", "checkpoints/stage2",
                                                "checkpoints/stage3", "checkpoints/pretrained")):
            raise ValueError("Stage2d5 outputs must not overwrite source, data or another training stage")


def check_exposures(config, dataset):
    exposure = dataset.exposure_report(config.max_steps, config.total_batch_size)
    if (exposure["maximum_expected_primary_exposures"] > config.stage2d5_max_primary_exposures
            or exposure["maximum_expected_clip_exposures"] > config.stage2d5_max_event_exposures):
        raise ValueError("requested pilot exceeds the expected primary/clip exposure budget: "
                         + json.dumps(exposure) + "; reduce --max_steps or explicitly review the budget")
    return exposure


class Stage2d5Trainer(StageTrainer):
    def __init__(self, config):
        try:
            self.initialize(config)
        except BaseException:
            for name in ("sampler", "dataset", "checkpoints"):
                value = getattr(self, name, None)
                if value is not None:
                    value.close()
            if dist.is_initialized():
                dist.destroy_process_group()
            raise

    def initialize(self, config):
        validate_common(config)
        validate_stage2d5(config)
        self.config, self.step = config, 0
        self.accumulation = config.grad_accum_steps
        self.dataset = Stage2d5Dataset(config)
        exposure = check_exposures(config, self.dataset)
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job(sp_size=1)
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
        self.checkpoints = TrainingCheckpoints(
            config.logdir, self.device, stage2d5_contract(config, self.dataset, self.device),
            self.control_group)
        resume = self.checkpoints.select(config.resume_from)
        config.logdir = str(self.checkpoints.output)
        set_seed(config.seed)
        self.model = Stage2d5Model(config, self.device)
        loaded = load_generator_checkpoint(
            self.model.generator, resume or config.generator_ckpt,
            use_ema=False if resume is not None else config.stage2d5_init_ema)
        expected_stage = "stage2d5" if resume is not None else 2
        if loaded.get("config", {}).get("pipeline_stage") != expected_stage:
            raise ValueError(f"expected a {expected_stage} checkpoint, not a legacy or base model")
        if resume is not None and loaded["config"].get("stage2d5_version") != VERSION:
            raise ValueError("unsupported Stage2d5 checkpoint")
        del loaded
        trainable = sum(p.numel() for p in self.model.generator.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.generator.parameters())
        group = get_fsdp_process_group()
        for name in ("generator", "text_encoder"):
            setattr(self.model, name, fsdp_wrap(
                getattr(self.model, name), sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision, wrap_strategy="size", process_group=group))
        self.model.generator.train()
        self.model.text_encoder.eval()
        set_seed(config.seed + self.rank)
        self.optimizer = torch.optim.AdamW(
            self.parameter_groups(), lr=config.lr, betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay)
        self.sampler = ResumableTrainingLoader(
            self.dataset, get_sp_data_sampler(self.dataset, shuffle=True, drop_last=False),
            config, self.current_horizon, self.dataset.eligible_indices,
            self.dataset.auxiliary_indices, self.dataset.sequence_lengths)
        self.step, self.ema, rng = self.checkpoints.restore(
            self.model.generator, self.optimizer, self.sampler)
        self.last_saved_step = self.step
        self.log_dir = Path(config.wandb_save_dir)
        if self.rank == 0:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(config, self.log_dir / "resolved_config.yaml")
            print(f"[stage2d5] strict init={resume or config.generator_ckpt}; "
                  f"next_step={self.step + 1}; event_records={self.dataset.event_count}; "
                  f"exposure={json.dumps(exposure)}; trainable={trainable}/{total}; "
                  f"global_batch={config.total_batch_size}", flush=True)
        if rng is not None:
            restore_rng(rng, self.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", default="Wan21/configs/stage2d5.yaml")
    parser.add_argument("--generator_ckpt", required=True)
    parser.add_argument("--event_manifest", required=True)
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--resume_from", default="none")
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--data_path", help="existing unchanged Stage2 replay LMDB")
    parser.add_argument("--trainable", choices=["all", "text"])
    parser.add_argument("--event-loss-boost", type=float)
    parser.add_argument("--validate-only", action="store_true", help="CPU data/budget preflight; never launch workers")
    parser.add_argument("--allow-training", action="store_true")
    args = parser.parse_args()
    if not args.allow_training and not args.validate_only:
        parser.error("training is disabled without --allow-training on explicitly allocated resources")
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"), OmegaConf.load(Path(args.config_path).resolve()))
    config.generator_ckpt = str(Path(args.generator_ckpt).resolve())
    config.stage2d5_event_manifest = str(Path(args.event_manifest).resolve())
    config.logdir, config.wandb_save_dir = str(Path(args.logdir).resolve()), str(Path(args.log_dir).resolve())
    config.resume_from = args.resume_from
    config.config_name = "stage2d5"
    config.sp_size = 1
    config.no_save = False
    config.disable_wandb = True
    config.no_visualize = True
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.data_path is not None:
        config.data_path = str(Path(args.data_path).resolve())
    if args.trainable is not None:
        config.stage2d5_trainable = args.trainable
    if args.event_loss_boost is not None:
        config.stage2d5_event_loss_boost = args.event_loss_boost
    validate_stage2d5(config)
    if args.validate_only:
        if not Path(config.generator_ckpt).is_file():
            raise FileNotFoundError(config.generator_ckpt)
        dataset = Stage2d5Dataset(config)
        try:
            print(json.dumps(check_exposures(config, dataset), indent=2))
            for index in (0, 1):
                dataset[index]
        finally:
            dataset.close()
        return
    Stage2d5Trainer(config).train()


if __name__ == "__main__":
    main()
