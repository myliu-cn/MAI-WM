"""Coordinated independent VAE encoding and strict merge of a single immutable event plan."""

import csv
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .conditioning import expected_clip_metadata
from .io_utils import ROOT, VERSION, atomic_json, atomic_existing_json, digest, safe_path, verify_file
from .preprocess import assign_video_shards


def process_start(pid):
    try:
        values = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if values[0] == "Z" else values[19]


def merge_shards(plan_path, output, count):
    output = Path(output).resolve()
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    plan_sha = digest(plan_path)
    assignment = assign_video_shards(plan, count)
    clips = {item["id"]: item for item in plan["clips"]}
    if len(clips) != len(plan["clips"]):
        raise ValueError("duplicate IDs in source plan")
    entries, rejected, seen = [], [], set()
    contract = None
    for index in range(count):
        directory = output / "shards" / f"{index:05d}"
        manifest = json.loads((directory / "stage2d5_manifest.json").read_text())
        if (manifest.get("complete") is not True or manifest.get("stage2d5_version") != VERSION
                or manifest.get("shard_index") != index or manifest.get("num_shards") != count
                or manifest["contract"]["plan_sha256"] != plan_sha):
            raise ValueError("missing, stale or mismatched completed encoding shard")
        if contract is None:
            contract = manifest["contract"]
        elif contract != manifest["contract"]:
            raise ValueError("encoding shards have different numerical/source contracts")
        if digest(directory / "stage2d5_plan.json") != plan_sha:
            raise ValueError("encoded shard's plan changed")
        for item in manifest["entries"] + manifest["rejected"]:
            identifier = item["id"]
            if (identifier not in clips or identifier in seen
                    or assignment[clips[identifier]["video_id"]] != index):
                raise ValueError("duplicate or incorrectly assigned shard sample")
            seen.add(identifier)
        for item in manifest["entries"]:
            expected = expected_clip_metadata(clips[item["id"]], plan_sha)
            if any(item.get(key) != value for key, value in expected.items()):
                raise ValueError("encoded shard metadata differs from the original plan")
            source = safe_path(directory, item["file"])
            verify_file(source, item)
            receipt = json.loads((directory / (item["id"] + ".json")).read_text())
            if receipt != item:
                raise ValueError("per-clip receipt differs from completed shard manifest")
            for name in (item["file"], item["id"] + ".json"):
                target = safe_path(output, name)
                original = safe_path(directory, name)
                if target.exists():
                    if digest(target) != digest(original):
                        raise ValueError("existing merged file differs from its verified shard")
                else:
                    os.link(original, target)
            entries.append(item)
        rejected.extend(manifest["rejected"])
    if seen != set(clips):
        raise ValueError("encoding shards did not account for every planned sample")
    if not all(any(item["split"] == split for item in entries) for split in ("train", "validation")):
        raise ValueError("merged corpus needs encoded training and held-out participants")
    for name in ("stage2d5_plan.json", "stage2d5_encoding_contract.json"):
        source = output / "shards/00000" / name
        target = output / name
        if target.exists():
            if digest(target) != digest(source):
                raise ValueError("merged preprocessing contract changed")
        else:
            os.link(source, target)
    entries.sort(key=lambda item: item["id"])
    rejected.sort(key=lambda item: item["id"])
    result = {"stage2d5_version": VERSION, "complete": True, "contract": contract,
              "entries": entries, "rejected": rejected, "num_shards": count}
    atomic_json(output / "stage2d5_manifest.json", result)
    print(json.dumps({"event": "stage2d5_parallel_complete", "encoded": len(entries),
                      "rejected": len(rejected), "manifest": str(output / "stage2d5_manifest.json")}),
          flush=True)
    return result


def parallel_encode(args):
    if not 2 <= args.num_shards <= 8:
        raise ValueError("parallel preprocessing supports2-8shards")
    if not args.device.startswith("cuda") or not args.allow_gpu:
        raise ValueError("parallel production preprocessing requires explicit CUDA allocation")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        raise ValueError("set CUDA_VISIBLE_DEVICES to exactly the allocated encoding GPUs")
    devices = [value.strip() for value in visible.split(",")]
    if len(devices) != args.num_shards or len(set(devices)) != len(devices):
        raise ValueError("visible GPUs must match the independent shard count")
    output = Path(args.output).resolve()
    if output.exists() and not args.resume:
        raise FileExistsError("parallel encoding needs a new output directory or explicit --resume")
    output.mkdir(parents=True, exist_ok=True)
    runtime = {"plan_sha256": digest(args.plan), "num_shards": args.num_shards,
               "width": args.width, "height": args.height, "device_type": "cuda",
               "coordinator_sha256": digest(__file__)}
    with (output / ".parallel.lock").open("a") as singleton:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_existing_json(output / "stage2d5_parallel_contract.json", runtime)
        cards = list(csv.reader(io.StringIO(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=20))))
        selected = [row for row in cards if row[0].strip() in devices or row[1].strip() in devices]
        if len(selected) != len(devices):
            raise ValueError("requested GPU identity is unavailable")
        uuids = {row[1].strip() for row in selected}
        if any(int(row[2]) >= 1024 or int(row[3]) > 5 for row in selected):
            raise RuntimeError("allocated preprocessing GPUs are not idle")

        def verify_owners(allowed):
            apps = csv.reader(io.StringIO(subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                 "--format=csv,noheader,nounits"], text=True, timeout=20)))
            if any(row and row[0].strip() in uuids and int(row[1]) not in allowed for row in apps):
                raise RuntimeError("a foreign GPU process is present; encoding releases its own workers")

        def interrupted(signum, frame):
            raise InterruptedError(f"preprocessing coordinator received signal{signum}")

        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(signum, interrupted)
        verify_owners(set())
        children = []
        try:
            for index, gpu in enumerate(devices):
                directory = output / "shards" / f"{index:05d}"
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                           STAGE2D5_PREPROCESS_PARENT=f"{os.getpid()}:{process_start(os.getpid())}",
                           OMP_NUM_THREADS=str(args.cpu_threads), OPENBLAS_NUM_THREADS="1")
                command = [sys.executable, "-u", "-B", str(ROOT / "Wan21/stage2d5_prepare.py"),
                           "encode", "--plan", str(Path(args.plan).resolve()), "--output", str(directory),
                           "--device", "cuda:0", "--allow-gpu", "--width", str(args.width),
                           "--height", str(args.height), "--cpu-threads", str(args.cpu_threads),
                           "--num-shards", str(args.num_shards), "--shard-index", str(index)]
                if directory.exists():
                    if not args.resume:
                        raise FileExistsError(directory)
                    command.append("--resume")
                with (output / f"encoding_shard_{index:05d}.log").open("a") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT)
                children.append(process)
            atomic_json(output / "encoding_workers.json", {
                "coordinator_pid": os.getpid(), "coordinator_starttime": process_start(os.getpid()),
                "workers": [{"pid": p.pid, "starttime": process_start(p.pid), "gpu": devices[i]}
                            for i, p in enumerate(children)]})
            while any(p.poll() is None for p in children):
                verify_owners({p.pid for p in children})
                for index, process in enumerate(children):
                    if process.returncode not in (None, 0):
                        raise RuntimeError(f"encoding shard{index} exited{process.returncode}; inspect its log")
                time.sleep(5)
            if any(p.returncode != 0 for p in children):
                raise RuntimeError("one or more encoding shards failed")
            merge_shards(args.plan, output, args.num_shards)
        finally:
            for process in children:
                if process.poll() is None:
                    process.terminate()
            for process in children:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
