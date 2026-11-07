"""Verified event artifacts mixed with the unchanged Stage2 origin-window dataset."""

import hashlib
import io
import json
from pathlib import Path
import re
import random
import math
from collections import Counter, defaultdict

import numpy as np
from omegaconf import OmegaConf
import torch

from stages.stage2.dataset import ShortCausalDataset
from .conditioning import stage2d5_pack_prompts, stage2d5_unpack_prompts, expected_clip_metadata
from .io_utils import VERSION, digest, safe_path
from wan_utils.camera_trajectory import normalize_viewmats_tensor


class Stage2d5Dataset(torch.utils.data.Dataset):
    def __init__(self, config):
        manifest_path = Path(config.stage2d5_event_manifest).resolve()
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if manifest.get("stage2d5_version") != VERSION or manifest.get("complete") is not True:
            raise ValueError("event manifest is incomplete or has an unknown schema")
        if manifest["contract"].get("shape") != list(config.image_or_video_shape[1:]):
            raise ValueError("event latent shape differs from training")
        if manifest["contract"].get("fps") != config.video_fps:
            raise ValueError("event video FPS differs from training")
        plan_digest = manifest["contract"].get("plan_sha256")
        if not isinstance(plan_digest, str) or re.fullmatch(r"[0-9a-f]{64}", plan_digest) is None:
            raise ValueError("event manifest requires a valid source-plan SHA256")
        self.event_root = manifest_path.parent
        plan_path = self.event_root / "stage2d5_plan.json"
        if not plan_path.is_file() or digest(plan_path) != plan_digest:
            raise ValueError("the source plan is missing or differs from the encoded-data contract")
        plan = json.loads(plan_path.read_text())
        if plan.get("stage2d5_version") != VERSION:
            raise ValueError("unsupported event source plan")
        clips = {clip["id"]: clip for clip in plan["clips"]}
        if len(clips) != len(plan["clips"]):
            raise ValueError("duplicate clip in source plan")
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        people, ids, paths, digests = {}, set(), {}, {}
        self.events = []
        for item in manifest["entries"]:
            if (not isinstance(item["id"], str)
                    or re.fullmatch(r"[A-Za-z0-9_]+", item["id"]) is None
                    or item["file"] != item["id"] + ".npz"):
                raise ValueError("event artifact filename must match its clip ID")
            if item["id"] in ids:
                raise ValueError("duplicate event clip")
            ids.add(item["id"])
            split, person = item["split"], item["participant"]
            if item["video_id"].split("_")[0] != person:
                raise ValueError("video identity disagrees with participant/kitchen split")
            if split not in ("train", "validation"):
                raise ValueError("unknown event split")
            if person in people and people[person] != split:
                raise ValueError("participant/kitchen leakage between train and validation")
            people[person] = split
            if item.get("contract") != plan_digest:
                raise ValueError("event receipt belongs to a different source plan")
            if item["id"] not in clips:
                raise ValueError("encoded clip is not declared by the source plan")
            expected = expected_clip_metadata(clips[item["id"]], plan_digest)
            if any(item.get(key) != value for key, value in expected.items()):
                raise ValueError("manifest semantics differ from the verified source plan")
            stage2d5_unpack_prompts(item["prompts"])
            path = safe_path(self.event_root, item["file"])
            if self.event_root not in path.parents or path.suffix != ".npz" or not path.is_file():
                raise ValueError("missing or escaping event artifact")
            if (not isinstance(item["sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None):
                raise ValueError("event artifact needs a SHA256 identity")
            for identity, registry in ((str(path), paths), (item["sha256"], digests)):
                if identity in registry and registry[identity] != split:
                    raise ValueError("encoded artifact leakage between train and validation")
                registry[identity] = split
            if path.stat().st_size != item["bytes"]:
                raise ValueError("event artifact size differs from its receipt")
            if split == "train":
                self.events.append(item)
        if not self.events or "validation" not in people.values():
            raise ValueError("event corpus needs nonempty train and held-out participants")
        config.stage2d5_event_manifest_sha256 = self.manifest_sha256
        replay_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        self.replay = ShortCausalDataset(replay_config)
        self.replay_rows = self.replay.eligible_indices[20]
        if not len(self.replay_rows):
            self.replay.close()
            raise ValueError("no eligible20-latent replay records")
        self.event_count = len(self.events)
        groups = defaultdict(list)
        for row, item in enumerate(self.events):
            groups[item["primary_narration_id"]].append(row)
        self.event_groups = [groups[key] for key in sorted(groups)]
        self.primary_count = len(self.event_groups)
        self.replay_per_event = config.get("stage2d5_replay_per_event", 1)
        if type(self.replay_per_event) is not int or not 1 <= self.replay_per_event <= 15:
            self.replay.close()
            raise ValueError("stage2d5_replay_per_event must be an integer in[1,15]")
        self.pool_stride = self.replay_per_event + 1
        self.pairs = self.primary_count * math.ceil(
            max(len(self.replay_rows), self.primary_count) / self.primary_count)
        self.group_slots = Counter(row % self.primary_count for row in range(self.pairs))
        self.sequence_lengths = np.full(self.pool_stride * self.pairs, 20, dtype=np.int64)
        self.eligible_indices = {20: np.arange(len(self), dtype=np.int64)}
        self.auxiliary_indices = {20: np.empty(0, dtype=np.int64)}
        self.temporal_metadata = [
            {"stage2d5_pool": "event" if index % self.pool_stride == 0 else "replay",
             "row": (index // self.pool_stride) % self.primary_count
             if index % self.pool_stride == 0 else "uniform_rng_selected_replay"}
            for index in range(len(self))]
        self._sharded = True
        self.envs = self.replay.envs if self.replay._sharded else [self.replay.env]
        self.config = config

    def __len__(self):
        return self.pool_stride * self.pairs

    def __getitem__(self, key):
        index = key[0] if isinstance(key, tuple) else key
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = index // self.pool_stride
        if index % self.pool_stride:
            sample = self.replay[int(random.choice(self.replay_rows))]
            sample["prompts"] = stage2d5_pack_prompts([sample["prompts"]] * 5)
            sample["is_event"] = torch.tensor(False)
            sample["event_coverage"] = torch.zeros(5)
            return sample
        item = self.events[random.choice(self.event_groups[row % self.primary_count])]
        path = self.event_root / item["file"]
        raw = path.read_bytes()
        if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"event artifact changed: {path}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if set(data.files) != {"latent", "viewmats", "Ks"}:
                raise ValueError("unexpected event artifact fields")
            latent, views, Ks = (data[key].copy() for key in ("latent", "viewmats", "Ks"))
        shape = tuple(self.config.image_or_video_shape[1:])
        if (latent.shape != shape or latent.dtype != np.float16
                or views.shape != (20, 4, 4) or Ks.shape != (20, 3, 3)
                or not all(np.isfinite(value).all() for value in (latent, views, Ks))):
            raise ValueError(f"invalid event tensors: {path}")
        if (Ks[:, 0, 0] <= 0).any() or (Ks[:, 1, 1] <= 0).any():
            raise ValueError("nonpositive event focal length")
        return {
            "prompts": item["prompts"], "clean_latent": torch.from_numpy(latent).float(),
            "viewmats": normalize_viewmats_tensor(torch.from_numpy(views)[None])[0],
            "Ks": torch.from_numpy(Ks).float(), "crop_start": torch.tensor(0),
            "is_event": torch.tensor(True),
            "event_coverage": torch.tensor(item["event_coverage"], dtype=torch.float32),
        }

    def exposure_report(self, max_steps, global_batch):
        fraction = 1 / self.pool_stride
        draws = max_steps * global_batch * fraction
        return {
            "event_clips": self.event_count, "primary_annotations": self.primary_count,
            "replay_records": len(self.replay_rows), "expected_event_draws": draws,
            "expected_event_fraction": fraction, "replay_per_event": self.replay_per_event,
            "mean_primary_exposures": draws / self.primary_count,
            "maximum_expected_primary_exposures": draws * max(self.group_slots.values()) / self.pairs,
            "maximum_expected_clip_exposures": max(
                draws * slots / self.pairs / len(self.event_groups[group])
                for group, slots in self.group_slots.items()),
            "single_instruction_clips": sum(len(item["events"]) == 1 for item in self.events),
            "ongoing_at_start_clips": sum(bool(item["ongoing_at_start"]) for item in self.events),
            "sampling": "exactly balanced virtual primary groups; uniform crop; RNG-tracked uniform replay",
            "exposures_are_expectations_not_per_sample_hard_caps": True,
        }

    def close(self):
        self.replay.close()
