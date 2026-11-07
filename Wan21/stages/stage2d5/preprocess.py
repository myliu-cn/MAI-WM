"""Plan timestamp-aligned EPIC clips, then explicitly opt in to independent VAE encoding."""

import argparse
from collections import Counter
from functools import lru_cache
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tarfile
import tempfile
import shutil

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .conditioning import expected_clip_metadata, stage2d5_pack_prompts, stage2d5_schedule
from .io_utils import ROOT, VERSION, digest as stage2d5_digest, atomic_json as stage2d5_atomic_json, safe_path


FPS = 16
FRAMES = 77
BLOCK_STARTS = np.array([0, 13, 29, 45, 61], dtype=np.int64)
PRIMARY_VERBS = {"open", "close", "take", "put", "pick-up", "put-down", "turn-on", "turn-off"}
SCENE = "An egocentric view of an indoor kitchen."
CHARACTER = "The camera wearer."


class Stage2d5RejectedSample(ValueError):
    pass


def stage2d5_seconds(value):
    parts = str(value).split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid EPIC timestamp: {value!r}")
    hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"invalid EPIC timestamp: {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def stage2d5_read_annotations(raw_root):
    groups, seen = {}, set()
    for split in ("train", "validation"):
        with (raw_root / "metadata" / f"EPIC_100_{split}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["narration_id"] in seen:
                    raise ValueError("duplicate annotation ID across source files")
                seen.add(row["narration_id"])
                row = dict(row, start=stage2d5_seconds(row["start_timestamp"]),
                           end=stage2d5_seconds(row["stop_timestamp"]))
                if (not all(math.isfinite(row[key]) for key in ("start", "end"))
                        or not row["start"] < row["end"] or not row["narration"].strip()):
                    raise ValueError(f"invalid annotation {row['narration_id']}")
                groups.setdefault(row["video_id"], []).append(row)
    return {key: sorted(rows, key=lambda row: (row["start"], row["narration_id"]))
            for key, rows in groups.items()}


def stage2d5_plan_windows(annotations, duration, max_events=3):
    if not 1 <= max_events <= 5 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid event count or video duration")
    accepted, reasons = [], Counter()
    for primary in annotations:
        if primary["verb"] not in PRIMARY_VERBS or not .25 <= primary["end"] - primary["start"] <= 2:
            continue
        for trigger in (1, 2):
            start = primary["start"] - float(BLOCK_STARTS[trigger]) / FPS
            last = start + (FRAMES - 1) / FPS
            if start < 0 or last >= duration or primary["end"] + .25 > last:
                reasons["insufficient-before-after-coverage"] += 1
                continue
            issued = [row for row in annotations if start <= row["start"] <= last]
            if not 1 <= len(issued) <= max_events:
                reasons["too-many-overlapping-instructions"] += 1
                continue
            events, provenance = [], []
            for row in issued:
                relative_frame = (row["start"] - start) * FPS
                block = int(np.searchsorted(BLOCK_STARTS, relative_frame + 1e-7, side="right") - 1)
                block = min(4, max(0, block))
                events.append({"block": block, "text": row["narration"].strip()})
                provenance.append({
                    "narration_id": row["narration_id"], "observed_start": row["start"],
                    "observed_end": row["end"], "derived_issue_time": start + BLOCK_STARTS[block] / FPS,
                    "block": block, "text": row["narration"].strip()})
            accepted.append({
                "id": f"{primary['narration_id']}_b{trigger}",
                "start_seconds": start, "trigger_block": trigger,
                "primary_narration_id": primary["narration_id"],
                "ongoing_at_start": [row["narration_id"] for row in annotations
                                     if row["start"] < start < row["end"]],
                "events": provenance, "blocks": stage2d5_schedule(SCENE, CHARACTER, events)})
    return accepted, dict(reasons)


def stage2d5_make_plan(raw_root, selection_path, output, max_events, limit_per_split=None):
    raw_root = Path(raw_root).resolve()
    selection = json.loads(Path(selection_path).read_text())
    videos = selection["videos"]
    if (selection.get("dataset") != "EPIC-KITCHENS-100-Fields" or not videos
            or selection.get("complete") is not True
            or selection.get("stage2d5_version") != VERSION):
        raise ValueError("expected the verified stage2d5 selected-video manifest")
    for name, expected in selection["metadata_sha256"].items():
        if stage2d5_digest(safe_path(raw_root, name)) != expected:
            raise ValueError(f"metadata changed after download verification: {name}")
    participants = {}
    rows_by_video = stage2d5_read_annotations(raw_root)
    with (raw_root / "metadata/EPIC_100_video_info.csv").open(newline="") as stream:
        info = {row["video_id"]: row for row in csv.DictReader(stream)}
    clips, rejects, sources = [], {}, []
    for video in videos:
        identifier, split = video["video_id"], video["split"]
        participant = identifier.split("_")[0]
        if split not in ("train", "validation"):
            raise ValueError("selection must explicitly assign train or validation")
        if participant in participants and participants[participant] != split:
            raise ValueError("a participant/kitchen appears on both sides of the split")
        participants[participant] = split
        fps = float(info[identifier]["fps"])
        if abs(fps - 50) > 1e-5 or identifier in {"P01_109", "P27_103"}:
            raise ValueError("pilot requires verified 50FPS extension videos without known frame errata")
        source = dict(video_id=identifier, participant=participant, split=split, fps=fps,
                      duration=float(info[identifier]["duration"]))
        for key in ("video", "poses", "reference_frames"):
            path = safe_path(raw_root, video[key])
            if not path.is_file():
                raise ValueError(f"missing or escaping {key} path for {identifier}")
            if stage2d5_digest(path) != video[key + "_sha256"]:
                raise ValueError(f"source checksum mismatch: {path}")
            source[key] = str(path)
            source[key + "_sha256"] = video[key + "_sha256"]
        camera, poses = stage2d5_load_poses(source["poses"])
        try:
            with Stage2d5FrameReference(source["reference_frames"]) as reference:
                source["camera_alignment"] = stage2d5_align_video(
                    source["video"], reference, fps, (camera["width"], camera["height"]))
        except Stage2d5RejectedSample as exc:
            rejects[identifier] = {"alignment_rejected": str(exc)}
            print(f"[stage2d5 reject video] {identifier}: {exc}", flush=True)
            continue
        selected, rejected = stage2d5_plan_windows(
            rows_by_video.get(identifier, []), source["duration"], max_events)
        qualified = []
        for clip in selected:
            targets = clip["start_seconds"] + np.arange(FRAMES) / FPS
            pose_ids = np.floor(targets * fps + .5 - 1e-8).astype(np.int64) + 1 - source["camera_alignment"]["offset"]
            try:
                validate_pose_window(poses, pose_ids)
            except Stage2d5RejectedSample as exc:
                rejected[str(exc)] = rejected.get(str(exc), 0) + 1
                continue
            qualified.append(dict(clip, **source))
        clips.extend(qualified)
        rejects[identifier] = rejected
        sources.append(source)
    if not any(c["split"] == "train" for c in clips) or not any(c["split"] == "validation" for c in clips):
        raise ValueError("event plan must contain participant-disjoint train and validation clips")
    if Path(output).exists():
        raise FileExistsError(output)
    if limit_per_split is not None:
        if limit_per_split < 1:
            raise ValueError("limit-per-split must be positive")
        clips = [clip for split in ("train", "validation")
                 for clip in [c for c in clips if c["split"] == split][:limit_per_split]]
    plan = {
        "stage2d5_version": VERSION, "fps": FPS, "frames": FRAMES,
        "scene_text_origin": "explicit generic dataset-domain template, not annotated detailed caption",
        "condition_origin": "observed narrations with derived block-level issue times, not real user commands",
        "selection_sha256": stage2d5_digest(selection_path),
        "annotation_sha256": {name: stage2d5_digest(raw_root / "metadata" / name) for name in
                              ("EPIC_100_train.csv", "EPIC_100_validation.csv", "EPIC_100_video_info.csv")},
        "sources": sources, "clips": clips, "planning_rejections": rejects,
        "max_events_per_window": max_events, "limit_per_split": limit_per_split,
    }
    stage2d5_atomic_json(output, plan)
    print(json.dumps({"clips": len(clips), "splits": dict(Counter(c["split"] for c in clips)),
                      "participants": participants, "output": str(output),
                      "unique_primary": dict(Counter(
                          split for split, _ in {(c["split"], c["primary_narration_id"]) for c in clips})),
                      "single_instruction": dict(Counter(c["split"] for c in clips if len(c["events"]) == 1))},
                     indent=2))


def stage2d5_load_poses(path):
    data = json.loads(Path(path).read_text())
    camera = data["camera"]
    if (camera["model"] != "OPENCV" or len(camera["params"]) != 8
            or any(type(camera[key]) is not int or camera[key] <= 0 for key in ("width", "height"))):
        raise Stage2d5RejectedSample("unsupported camera model; do not silently drop lens distortion")
    params = np.asarray(camera["params"], dtype=np.float64)
    if not np.isfinite(params).all() or min(params[:2]) <= 0:
        raise Stage2d5RejectedSample("invalid focal length or distortion")
    poses = {}
    for name, vector in data["images"].items():
        match = re.fullmatch(r"frame_(\d+)\.jpg", name)
        if match is None:
            raise Stage2d5RejectedSample("unrecognised camera-frame filename")
        values = np.asarray(vector, dtype=np.float64)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise Stage2d5RejectedSample("invalid camera pose")
        number = int(match.group(1))
        if number < 1 or number in poses or not .95 <= np.linalg.norm(values[:4]) <= 1.05:
            raise Stage2d5RejectedSample("invalid camera index or quaternion")
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = Rotation.from_quat(values[[1, 2, 3, 0]]).as_matrix()
        transform[:3, 3] = values[4:]
        poses[number] = transform
    if not poses:
        raise Stage2d5RejectedSample("empty camera trajectory")
    return camera, poses


class Stage2d5FrameReference:
    def __init__(self, path):
        path = Path(path)
        stat = path.stat()
        self.archive = tarfile.open(path, "r:")
        try:
            self.members = reference_members(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except BaseException:
            self.archive.close()
            raise

    def read(self, index):
        if index not in self.members:
            raise Stage2d5RejectedSample("missing official reference frame")
        with self.archive.extractfile(self.members[index]) as stream:
            image = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise Stage2d5RejectedSample("undecodable official reference JPEG")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.archive.close()


@lru_cache(maxsize=2)
def reference_members(path, size, mtime_ns):
    """Cache only the validated uncompressed-tar index, not decoded video pixels."""
    members = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".jpg"):
                continue
            match = re.fullmatch(r"frame_(\d+)\.jpg", Path(member.name).name)
            if match is None or member.size > 8 << 20:
                raise Stage2d5RejectedSample("invalid official RGB frame entry")
            index = int(match.group(1))
            if index < 1 or index in members:
                raise Stage2d5RejectedSample("duplicate or invalid reference frame index")
            members[index] = member
    actual = Path(path).stat()
    if not members or actual.st_size != size or actual.st_mtime_ns != mtime_ns:
        raise Stage2d5RejectedSample("empty or changed official RGB reference")
    return members


def stage2d5_thumbnail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def stage2d5_align_video(path, reference, fps, reference_size):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if (stream.average_rate is None or abs(float(stream.average_rate) - fps) > 1e-4
                or not stream.frames or stream.start_time != 0):
            raise Stage2d5RejectedSample("unverified video frame rate, count or time origin")
        available = sorted(i for i in reference.members if 10 <= i <= stream.frames - 10)
        if len(available) < 9:
            raise Stage2d5RejectedSample("too few alignment reference frames")
        sample_ids = [available[i] for i in np.linspace(0, len(available) - 1, 9).astype(int)]
        checks, votes = [], []
        for index in sample_ids:
            ref = reference.read(index)
            if (ref.shape[1], ref.shape[0]) != tuple(reference_size):
                raise Stage2d5RejectedSample("reference images do not match camera calibration resolution")
            target = stage2d5_thumbnail(ref)
            first, last = index - 1 - 8, index - 1 + 8
            container.seek(int(first / fps / float(stream.time_base)), stream=stream, backward=True)
            scores = {}
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise Stage2d5RejectedSample("missing video PTS")
                time = float(frame.pts * frame.time_base)
                raw_index = round(time * fps)
                if abs(time - raw_index / fps) > .1 / fps:
                    raise Stage2d5RejectedSample("video does not match the nominal constant-FPS grid")
                if raw_index < first:
                    continue
                if raw_index > last:
                    break
                offset = raw_index - (index - 1)
                if offset in scores:
                    raise Stage2d5RejectedSample("repeated video timestamp")
                thumb = stage2d5_thumbnail(frame.to_ndarray(format="rgb24"))
                scores[offset] = float(np.abs(thumb - target).mean())
            if len(scores) != 17:
                raise Stage2d5RejectedSample("incomplete alignment neighbourhood")
            ranked = sorted(scores, key=scores.get)
            best, second = ranked[:2]
            margin = scores[second] - scores[best]
            informative = scores[best] <= 5 and margin >= .15 and abs(best) < 8
            if informative:
                votes.append(best)
            checks.append({"reference_frame": index, "best_offset": best,
                           "mean_abs_luma_error": scores[best], "margin": margin,
                           "informative": informative})
        if len(votes) < 4:
            raise Stage2d5RejectedSample("insufficient visual evidence to establish camera-frame alignment")
        offset, agreed = Counter(votes).most_common(1)[0]
        agreement = agreed / len(votes)
        if agreement < .9:
            raise Stage2d5RejectedSample("camera-frame alignment is inconsistent across the video")
        return {"offset": offset, "informative": len(votes), "agreement": agreement,
                "definition": "raw_0based = reference_1based - 1 + offset", "checks": checks}


def stage2d5_rectification(camera, width, height, output_width=832, output_height=480):
    fx, fy, cx, cy, *distortion = camera["params"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    K[0] *= width / camera["width"]
    K[1] *= height / camera["height"]
    distortion = np.asarray(distortion, dtype=np.float64)
    rectified, roi = cv2.getOptimalNewCameraMatrix(K, distortion, (width, height), 0)
    x, y, valid_w, valid_h = roi
    if min(valid_w, valid_h) <= 2:
        raise Stage2d5RejectedSample("empty valid rectification ROI")
    # Keep bilinear sampling footprints inside the valid rectified image.
    x, y, valid_w, valid_h = x + 1, y + 1, valid_w - 2, valid_h - 2
    ratio = output_width / output_height
    crop_w, crop_h = float(valid_w), float(valid_h)
    if crop_w / crop_h > ratio:
        crop_w = crop_h * ratio
    else:
        crop_h = crop_w / ratio
    left, top = x + (valid_w - crop_w) / 2, y + (valid_h - crop_h) / 2
    affine = np.array([[output_width / crop_w, 0, -left * output_width / crop_w],
                       [0, output_height / crop_h, -top * output_height / crop_h],
                       [0, 0, 1]])
    target_K = affine @ rectified
    maps = cv2.initUndistortRectifyMap(
        K, distortion, np.eye(3), target_K, (output_width, output_height), cv2.CV_32FC1)
    coverage = ((maps[0] >= 0) & (maps[0] <= width - 1)
                & (maps[1] >= 0) & (maps[1] <= height - 1))
    if coverage.mean() < .999:
        raise Stage2d5RejectedSample("rectification exposes invalid image borders")
    normalized_K = target_K.copy()
    normalized_K[0] /= output_width
    normalized_K[1] /= output_height
    return maps, normalized_K.astype(np.float32)


def validate_pose_window(poses, pose_ids):
    if len(pose_ids) != FRAMES or any(int(index) not in poses for index in pose_ids):
        raise Stage2d5RejectedSample("missing camera-frame coverage")
    views = np.stack([poses[int(index)] for index in pose_ids[::4]]).astype(np.float32)
    if not np.isfinite(views).all():
        raise Stage2d5RejectedSample("camera poses are not representable in FP32")
    rotations = views[:, :3, :3].astype(np.float64)
    changes = Rotation.from_matrix(rotations[:-1] @ rotations[1:].transpose(0, 2, 1)).magnitude()
    if np.degrees(changes).max() > 40:
        raise Stage2d5RejectedSample("camera turns more than40 degrees within one latent interval")
    centers = -np.einsum("tji,tj->ti", rotations, views[:, :3, 3])
    increments = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
    positive = increments[increments > 1e-9]
    if len(positive) and positive.max() > 100 * np.median(positive):
        raise Stage2d5RejectedSample("isolated extreme translation jump")
    return views


def stage2d5_decode_clip(clip, camera, poses, width=832, height=480):
    fps = clip["fps"]
    targets = clip["start_seconds"] + np.arange(FRAMES, dtype=np.float64) / FPS
    images, source_ids, pose_ids, actual_times, reference_errors = [], [], [], [], []
    alignment = clip["camera_alignment"]
    offset = alignment["offset"]
    if type(offset) is not int or abs(offset) >= 8 or alignment["agreement"] < .9 or alignment["informative"] < 4:
        raise Stage2d5RejectedSample("missing or insufficient measured camera-frame alignment")
    with av.open(clip["video"]) as container, Stage2d5FrameReference(clip["reference_frames"]) as reference:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if stream.average_rate is None or abs(float(stream.average_rate) - fps) > 1e-4:
            raise Stage2d5RejectedSample("video and annotation FPS disagree")
        if not stream.frames or stream.start_time != 0 or stream.time_base is None:
            raise Stage2d5RejectedSample("missing or unsupported video time origin")
        origin = float(stream.start_time * stream.time_base)
        maps, K = stage2d5_rectification(camera, stream.width, stream.height, width, height)
        container.seek(int((targets[0] + origin) / float(stream.time_base)),
                       stream=stream, backward=True)
        previous = None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise Stage2d5RejectedSample("missing frame PTS")
            timestamp = float(frame.pts * frame.time_base) - origin
            index = round(timestamp * fps)
            if abs(timestamp - index / fps) > .1 / fps:
                raise Stage2d5RejectedSample("nonuniform/offset frame grid cannot be safely matched to poses")
            current = (timestamp, index + 1, frame)
            while len(images) < FRAMES and targets[len(images)] <= timestamp + 1e-8:
                goal = targets[len(images)]
                chosen = current
                if previous is not None and abs(previous[0] - goal) <= abs(timestamp - goal):
                    chosen = previous
                pose_index = chosen[1] - offset
                if abs(chosen[0] - goal) > .51 / fps or pose_index not in poses:
                    raise Stage2d5RejectedSample("missing timestamp-aligned camera or video frame")
                if source_ids and chosen[1] <= source_ids[-1]:
                    raise Stage2d5RejectedSample("resampling repeated or reversed a source frame")
                rgb = chosen[2].to_ndarray(format="rgb24")
                expected = reference.read(pose_index)
                if expected.shape[:2] != (camera["height"], camera["width"]):
                    raise Stage2d5RejectedSample("reference resolution differs from camera calibration")
                error = float(np.abs(stage2d5_thumbnail(rgb) - stage2d5_thumbnail(expected)).mean())
                if error > 5:
                    raise Stage2d5RejectedSample("selected high-resolution frame does not match its camera-frame reference")
                image = cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT)
                images.append(image)
                source_ids.append(chosen[1])
                pose_ids.append(pose_index)
                actual_times.append(chosen[0])
                reference_errors.append(error)
            previous = current
            if len(images) == FRAMES:
                break
    if len(images) != FRAMES:
        raise Stage2d5RejectedSample("video ended before the complete 77-frame window")
    views = validate_pose_window(poses, pose_ids)
    return np.stack(images), views, np.repeat(K[None], 20, axis=0), {
        "source_frame_ids_1based": source_ids, "source_times_seconds": actual_times,
        "pose_reference_ids_1based": pose_ids, "camera_frame_offset": offset,
        "max_reference_luma_error": max(reference_errors),
        "max_resampling_error_seconds": float(np.max(np.abs(np.asarray(actual_times) - targets))),
    }


def assign_video_shards(plan, num_shards):
    if type(num_shards) is not int or not 1 <= num_shards <= 8:
        raise ValueError("num-shards must be in[1,8]")
    counts = Counter(clip["video_id"] for clip in plan["clips"])
    loads = [0] * num_shards
    assignment = {}
    for video, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        index = min(range(num_shards), key=lambda i: (loads[i], i))
        assignment[video] = index
        loads[index] += count
    return assignment


def check_preprocess_parent():
    value = os.environ.get("STAGE2D5_PREPROCESS_PARENT")
    if value is None:
        return
    pid, start = value.split(":")
    try:
        fields = (Path("/proc") / pid / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError) as error:
        raise RuntimeError("preprocessing coordinator exited; release this worker") from error
    if fields[0] == "Z" or fields[19] != start:
        raise RuntimeError("preprocessing coordinator identity changed")


def stage2d5_encode(plan_path, output, resume, device, allow_gpu, width=832, height=480,
                   shard_index=0, num_shards=1):
    import torch
    from wan_utils.wan_wrapper import WanVAEWrapper, PRETRAINED_ROOT
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not allow_gpu:
        raise ValueError("use CPU or explicitly --allow-gpu on allocated resources")
    if min(width, height) < 16 or width % 16 or height % 16:
        raise ValueError("output width and height must be positive multiples of16")

    plan_path, output = Path(plan_path), Path(output).resolve()
    plan = json.loads(plan_path.read_text())
    if (plan.get("stage2d5_version"), plan.get("fps"), plan.get("frames")) != (VERSION, FPS, FRAMES):
        raise ValueError("unsupported event plan")
    assignment = assign_video_shards(plan, num_shards)
    if type(shard_index) is not int or not 0 <= shard_index < num_shards:
        raise ValueError("shard-index must identify one of num-shards")
    selected_clips = [clip for clip in plan["clips"] if assignment[clip["video_id"]] == shard_index]
    selected_sources = {clip["video_id"] for clip in selected_clips}
    sources_by_id = {source["video_id"]: source for source in plan["sources"]}
    if len(sources_by_id) != len(plan["sources"]):
        raise ValueError("duplicate video source in event plan")
    seen_clips = set()
    for clip in plan["clips"]:
        if clip["id"] in seen_clips:
            raise ValueError("duplicate clip in event plan")
        seen_clips.add(clip["id"])
        source = sources_by_id.get(clip["video_id"])
        if source is None or any(clip.get(key) != value for key, value in source.items()):
            raise ValueError("clip source differs from its verified plan source")
        stage2d5_pack_prompts(clip["blocks"])
    if output.exists() and not resume:
        raise FileExistsError("use a new output directory or explicit --resume")
    if resume and not (output / "stage2d5_encoding_contract.json").is_file():
        raise ValueError("resume requires a previously created stage2d5 encoding directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".stage2d5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = {
            "plan_sha256": stage2d5_digest(plan_path),
            "vae_sha256": stage2d5_digest(PRETRAINED_ROOT / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"),
            "code_sha256": stage2d5_digest(__file__),
            "conditioning_sha256": stage2d5_digest(Path(__file__).with_name("conditioning.py")),
            "io_helpers_sha256": stage2d5_digest(Path(__file__).with_name("io_utils.py")),
            "vae_helpers_sha256": {
                name: stage2d5_digest(ROOT / name)
                for name in ("Wan21/wan_utils/wan_wrapper.py", "Wan21/wan/modules/vae.py")},
            "shape": [20, 16, height // 8, width // 8], "fps": FPS, "torch": torch.__version__,
            "cuda": torch.version.cuda, "compute": "float32", "storage": "float16",
            "numpy": np.__version__, "opencv": cv2.__version__, "pyav": av.__version__,
            "device_type": device.type, "schema_version": VERSION,
            "num_shards": num_shards, "shard_assignment": "greedy-whole-video-v1",
        }
        contract_path = output / "stage2d5_encoding_contract.json"
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError("preprocessing resume contract changed")
        else:
            if resume:
                raise ValueError("resume requested without an encoding contract")
            stage2d5_atomic_json(contract_path, contract)
        saved_plan = output / "stage2d5_plan.json"
        if saved_plan.exists():
            if stage2d5_digest(saved_plan) != contract["plan_sha256"]:
                raise ValueError("the immutable encoded-data source plan changed")
        else:
            temporary_plan = output / ".stage2d5_plan.copying"
            shutil.copyfile(plan_path, temporary_plan)
            if stage2d5_digest(temporary_plan) != contract["plan_sha256"]:
                raise ValueError("plan changed while copying")
            os.replace(temporary_plan, saved_plan)
        for source in plan["sources"]:
            if source["video_id"] not in selected_sources:
                continue
            for field in ("video", "poses", "reference_frames"):
                if stage2d5_digest(source[field]) != source[field + "_sha256"]:
                    raise ValueError(f"source changed after planning: {source[field]}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        vae = None
        entries, rejected = [], []
        cached_id, camera, poses = None, None, None
        for clip in selected_clips:
            check_preprocess_parent()
            identifier = clip["id"]
            if not re.fullmatch(r"[A-Za-z0-9_]+", identifier):
                raise ValueError("invalid clip filename")
            file = output / f"{identifier}.npz"
            receipt = output / f"{identifier}.json"
            metadata = expected_clip_metadata(clip, contract["plan_sha256"])
            if receipt.exists():
                entry = json.loads(receipt.read_text())
                if (not isinstance(entry, dict)
                        or any(entry.get(key) != value for key, value in metadata.items())
                        or not file.is_file() or file.stat().st_size != entry.get("bytes")
                        or stage2d5_digest(file) != entry["sha256"]):
                    raise ValueError(f"completed clip metadata/content differs from plan: {identifier}")
                entries.append(entry)
                continue
            try:
                if cached_id != clip["video_id"]:
                    camera, poses = stage2d5_load_poses(clip["poses"])
                    cached_id = clip["video_id"]
                frames, views, Ks, alignment = stage2d5_decode_clip(clip, camera, poses, width, height)
            except Stage2d5RejectedSample as exc:
                reason = {"id": identifier, "reason": str(exc)}
                rejected.append(reason)
                print("[stage2d5 reject] " + json.dumps(reason), flush=True)
                continue
            pixels = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float()
            pixels = (pixels / 127.5 - 1).to(device)
            if vae is None:
                vae = WanVAEWrapper().eval().requires_grad_(False).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                latent = vae.encode_to_latent(pixels).cpu().numpy()[0]
            if latent.shape != tuple(contract["shape"]) or not np.isfinite(latent).all():
                raise FloatingPointError(f"invalid independently encoded latent: {identifier}")
            try:
                with np.errstate(over="raise", invalid="raise"):
                    stored_latent = latent.astype(np.float16)
            except FloatingPointError as exc:
                raise FloatingPointError(f"latent is not representable in FP16: {identifier}") from exc
            with tempfile.NamedTemporaryFile(dir=output, prefix=".stage2d5-", suffix=".npz",
                                             delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, latent=stored_latent, viewmats=views, Ks=Ks)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, file)
            entry = {
                **metadata, "sha256": stage2d5_digest(file),
                "bytes": file.stat().st_size, "alignment": alignment,
            }
            stage2d5_atomic_json(receipt, entry)
            entries.append(entry)
            print(f"[stage2d5 encoded] {len(entries)} {identifier}", flush=True)
        if num_shards == 1 and (not any(e["split"] == "train" for e in entries) or not any(
                e["split"] == "validation" for e in entries)):
            raise ValueError("no publishable participant-disjoint train/validation event data")
        stage2d5_atomic_json(output / "stage2d5_manifest.json", {
            "stage2d5_version": VERSION, "complete": True, "contract": contract,
            "entries": entries, "rejected": rejected, "shard_index": shard_index,
            "num_shards": num_shards})


def audit(plan_path, output, all_clips=False):
    plan = json.loads(Path(plan_path).read_text())
    if plan["stage2d5_version"] != VERSION:
        raise ValueError("unsupported plan")
    if Path(output).exists():
        raise FileExistsError(output)
    chosen = plan["clips"] if all_clips else list(
        {clip["video_id"]: clip for clip in reversed(plan["clips"])}.values())
    results = []
    for clip in chosen:
        camera, poses = stage2d5_load_poses(clip["poses"])
        try:
            frames, views, K, alignment = stage2d5_decode_clip(clip, camera, poses)
        except Stage2d5RejectedSample as exc:
            results.append({"id": clip["id"], "passed": False, "reason": str(exc)})
            print(f"[stage2d5 rejected audit] {clip['id']}: {exc}", flush=True)
        else:
            results.append({"id": clip["id"], "passed": True, "shape": list(frames.shape),
                            "alignment": alignment, "event_count": len(clip["events"])})
    stage2d5_atomic_json(output, {"plan_sha256": stage2d5_digest(plan_path),
                                "all_clips": all_clips, "checked": results})
    if not results or any(not item["passed"] for item in results):
        raise ValueError(f"some audit clips failed; inspect {output}")
    print(f"[stage2d5 audit] {len(results)} complete77-frame clips passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--raw-root", type=Path, required=True)
    plan.add_argument("--selection", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--max-events-per-window", type=int, default=3)
    plan.add_argument("--limit-per-split", type=int, help="explicit reduced plan for CPU diagnostics")
    encode = commands.add_parser("encode")
    encode.add_argument("--plan", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--resume", action="store_true")
    encode.add_argument("--device", default="cuda:0")
    encode.add_argument("--allow-gpu", action="store_true")
    encode.add_argument("--width", type=int, default=832)
    encode.add_argument("--height", type=int, default=480)
    encode.add_argument("--cpu-threads", type=int, default=4)
    encode.add_argument("--num-shards", type=int, default=1,
                        help="launch one independent encoding worker per selected GPU; merge only complete shards")
    encode.add_argument("--shard-index", type=int, help=argparse.SUPPRESS)
    check = commands.add_parser("audit", help="CPU-only video/pose/timestamp audit; no VAE or training")
    check.add_argument("--plan", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--all-clips", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(args.cpu_threads if args.command == "encode" else 1)
    if args.command == "plan":
        if not 1 <= args.max_events_per_window <= 5:
            parser.error("max-events-per-window must be in [1,5]")
        stage2d5_make_plan(args.raw_root, args.selection, args.output, args.max_events_per_window,
                          args.limit_per_split)
    elif args.command == "audit":
        audit(args.plan, args.output, args.all_clips)
    else:
        if not 1 <= args.cpu_threads <= 16:
            parser.error("CPU threads must be in[1,16]")
        import torch
        torch.set_num_threads(args.cpu_threads)
        if args.num_shards > 1 and args.shard_index is None:
            from .parallel import parallel_encode
            parallel_encode(args)
        else:
            stage2d5_encode(args.plan, args.output, args.resume, args.device, args.allow_gpu,
                           args.width, args.height, args.shard_index or 0, args.num_shards)


if __name__ == "__main__":
    main()
