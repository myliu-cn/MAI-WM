"""Five causal text blocks and annotation-derived event coverage, with no future text."""

import json
import math

from .io_utils import VERSION


BLOCKS = 5
BLOCK_STARTS = (0, 13, 29, 45, 61)
FRAME_COUNT = 77
FPS = 16


def stage2d5_pack_prompts(prompts):
    if (not isinstance(prompts, list) or len(prompts) != BLOCKS
            or any(not isinstance(p, str) or not p.strip() for p in prompts)):
        raise ValueError("stage2d5 requires exactly five nonempty block prompts")
    return json.dumps({"stage2d5_version": VERSION, "blocks": prompts}, ensure_ascii=False)


def stage2d5_unpack_prompts(value):
    parsed = json.loads(value)
    if (not isinstance(parsed, dict) or set(parsed) != {"stage2d5_version", "blocks"}
            or parsed["stage2d5_version"] != VERSION):
        raise ValueError("invalid or unsupported stage2d5 prompt envelope")
    stage2d5_pack_prompts(parsed["blocks"])
    return parsed["blocks"]


def stage2d5_schedule(scene, character, events):
    if not isinstance(scene, str) or not scene.strip() or not isinstance(character, str):
        raise ValueError("scene and character must be explicit strings")
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    current = {}
    for event in events:
        if (not isinstance(event, dict) or set(event) != {"block", "text"}
                or type(event["block"]) is not int or not 0 <= event["block"] < BLOCKS
                or not isinstance(event["text"], str) or not event["text"].strip()):
            raise ValueError("each event needs a block in [0,4] and nonempty text")
        current.setdefault(event["block"], []).append(event["text"].strip())
    prompts, issued = [], []
    for block in range(BLOCKS):
        incoming = current.get(block, [])
        previous = "; ".join(issued) if issued else "None."
        instruction = "; ".join(incoming) if incoming else "No new instruction."
        prompts.append(
            f"Scene: {scene.strip()}\nCharacter: {character.strip() or 'Not specified.'}\n"
            f"Previously issued instructions: {previous}\nCurrent instruction: {instruction}")
        issued.extend(incoming)
    return prompts


def event_coverage(events, clip_start):
    """Annotation occupancy of each decoded block; used only to weight supervised FM."""
    if not math.isfinite(clip_start):
        raise ValueError("clip start must be finite")
    coverage = []
    for start, end in zip(BLOCK_STARTS, (*BLOCK_STARTS[1:], FRAME_COUNT)):
        count = 0
        for frame in range(start, end):
            time = clip_start + frame / FPS
            count += any(event["observed_start"] <= time < event["observed_end"] for event in events)
        coverage.append(count / (end - start))
    return coverage


def expected_clip_metadata(clip, plan_sha):
    prompts = stage2d5_pack_prompts(clip["blocks"])
    if (not isinstance(clip["events"], list) or not clip["events"]
            or not isinstance(clip["primary_narration_id"], str)):
        raise ValueError("an event clip needs its primary annotation and event provenance")
    for event in clip["events"]:
        if (not isinstance(event["text"], str) or not event["text"].strip()
                or type(event["block"]) is not int or not 0 <= event["block"] < BLOCKS
                or not all(math.isfinite(event[k]) for k in
                           ("observed_start", "observed_end", "derived_issue_time"))
                or event["observed_end"] <= event["observed_start"]):
            raise ValueError("invalid event timing provenance")
        expected = clip["start_seconds"] + BLOCK_STARTS[event["block"]] / FPS
        if abs(event["derived_issue_time"] - expected) > 1e-6:
            raise ValueError("event issue time does not match its causal block")
    return {
        "id": clip["id"], "file": clip["id"] + ".npz", "video_id": clip["video_id"],
        "participant": clip["participant"], "split": clip["split"],
        "start_seconds": clip["start_seconds"], "trigger_block": clip["trigger_block"],
        "primary_narration_id": clip["primary_narration_id"], "prompts": prompts,
        "events": clip["events"], "event_coverage": event_coverage(clip["events"], clip["start_seconds"]),
        "ongoing_at_start": clip.get("ongoing_at_start", []),
        "contract": plan_sha,
    }
