import math

from stages.common import StageTrainer
from stages.stage3.dataset import RecallDataset
from stages.stage3.model import RecallDiffusionModel
from wan_utils.checkpoint import load_generator_checkpoint


class RecallTrainer(StageTrainer):
    def build_dataset(self, config):
        if (config.pipeline_stage != 3 or config.model_kwargs.get("packed_memory", False)
                or config.backbone_camera_normalization != "stage2_window"):
            raise ValueError("GeoRecall is a separate Stage3, not the old pooling recipe")
        horizons, steps = list(config.horizon_frames), list(config.horizon_steps)
        if (not horizons or len(horizons) != len(steps) or steps[0] != 0
                or any(type(value) is not int or value < 20 or value % 4 for value in horizons)
                or horizons != sorted(set(horizons))
                or any(type(value) is not int or value < 0 for value in steps)
                or steps != sorted(set(steps))
                or type(config.max_history_frames) is not int
                or type(config.depth_samples) is not int or config.depth_samples < 2
                or type(config.source_chunk_size) is not int or config.source_chunk_size < 1
                or type(config.stage3_init_ema) is not bool
                or not 0 <= config.horizon_tail_probability <= 1):
            raise ValueError("invalid GeoRecall horizon, initialization or memory budget")
        for name in ("history_sigma_max", "bootstrap_probability", "memory_dropout",
                     "recall_weight", "recall_edge_weight", "memory_lr",
                     "revisit_probability", "revisit_position_threshold", "revisit_angle_degrees"):
            if not math.isfinite(getattr(config, name)):
                raise ValueError(f"{name} must be finite")
        if (config.max_history_frames % 4 or config.image_or_video_shape[1] != 20
                or not 0 <= config.history_sigma_max < 1
                or not 0 <= config.bootstrap_probability < 1
                or not 0 <= config.memory_dropout < 1
                or config.recall_weight <= 0 or config.recall_edge_weight < 0
                or config.memory_lr <= 0 or not 0 <= config.revisit_probability <= 1
                or config.revisit_gap < 4 or config.revisit_gap % 4
                or config.revisit_position_threshold <= 0
                or not 0 < config.revisit_angle_degrees <= 180):
            raise ValueError("invalid GeoRecall training parameters")
        return RecallDataset(config)

    def build_model(self, config, device):
        return RecallDiffusionModel(config, device)

    def initialize_weights(self, generator, path, resuming):
        use_ema = self.config.stage3_init_ema and not resuming
        loaded = load_generator_checkpoint(
            generator if resuming else generator.backbone, path, use_ema=use_ema)
        expected = 3 if resuming else 2
        if loaded.get("config", {}).get("pipeline_stage") != expected:
            raise ValueError(f"Stage3 requires a Stage{expected} checkpoint, not a legacy memory experiment")

    def parameter_groups(self):
        backbone, memory = [], []
        for name, parameter in self.model.generator.module.named_parameters():
            if not parameter.requires_grad:
                continue
            (backbone if name.startswith("backbone.") else memory).append(parameter)
        if not backbone or not memory:
            raise ValueError("Stage3 must optimize both the backbone and new memory parameters")
        return [dict(params=backbone, lr_scale=1.0),
                dict(params=memory, lr_scale=self.config.memory_lr / self.config.lr)]
