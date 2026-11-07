"""Expand the same EPIC corpus using official MD5 identities and measured SHA256 receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import zipfile

import requests

from .download import fetch_asset
from .io_utils import ROOT, VERSION, atomic_json, atomic_existing_json, digest, safe_path, verify_file


ORIGIN = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/"


def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(8 << 20):
            sha.update(block)
            md5.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"asset changed while hashing: {path.name}")
    return {"bytes": after.st_size, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def fetch_official(root, path, remote, expected_md5):
    target = safe_path(root, path)
    expected_md5 = expected_md5.zfill(32).lower()
    if re.fullmatch(r"[a-f0-9]{32}", expected_md5) is None:
        raise ValueError("invalid pinned official MD5")
    receipt = safe_path(root, "expanded_receipts/" + path.replace("/", "_") + ".json")
    if target.exists():
        actual = hashes(target)
        if actual["md5"] != expected_md5:
            raise ValueError(f"existing official asset has a mismatched MD5: {path}")
        record = {"path": path, "url": ORIGIN + remote, **actual, "official_md5_verified": True}
        atomic_existing_json(receipt, record)
        return record
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    partial_contract = part.with_name(part.name + ".json")
    atomic_existing_json(partial_contract, {"url": ORIGIN + remote, "official_md5": expected_md5})
    with requests.Session() as session:
        head = session.head(ORIGIN + remote, timeout=(20, 45), allow_redirects=True)
        head.raise_for_status()
        length = int(head.headers.get("Content-Length", "0"))
        if not 0 < length < 32 * 2**30:
            raise ValueError(f"unexpected official asset length: {remote}")
        for attempt in range(3):
            offset = part.stat().st_size if part.exists() else 0
            if offset > length:
                raise ValueError("partial download exceeds the official response length")
            if offset == length:
                break
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                with session.get(ORIGIN + remote, headers=headers, stream=True,
                                 timeout=(20, 120)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        matched = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                               response.headers.get("Content-Range", ""))
                        if matched is None or tuple(map(int, matched.groups())) != (offset, length - 1, length):
                            raise ValueError("invalid range response for official asset")
                    elif response.status_code == 200:
                        offset = 0
                    else:
                        raise ValueError("unexpected official download response")
                    with part.open("ab" if offset else "wb") as stream:
                        for block in response.iter_content(1 << 20):
                            if block:
                                if stream.tell() + len(block) > length:
                                    raise ValueError("official response exceeds declared length")
                                stream.write(block)
                        stream.flush()
                        os.fsync(stream.fileno())
                if part.stat().st_size != length:
                    raise requests.ConnectionError("incomplete official asset download")
                break
            except requests.RequestException as error:
                print(f"[stage2d5 expansion retry {attempt+1}/3] {path}: {error}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    actual = hashes(part)
    if actual["bytes"] != length or actual["md5"] != expected_md5:
        raise ValueError(f"official asset checksum failed; partial retained for inspection: {path}")
    os.replace(part, target)
    partial_contract.unlink()
    record = {"path": path, "url": ORIGIN + remote, **actual, "official_md5_verified": True}
    atomic_existing_json(receipt, record)
    return record


def expand(root, selection_path, output_selection, workers=4, accept_license=False):
    if not accept_license:
        raise ValueError("expansion requires --accept-license for CC-BY-NC-4.0")
    if not 1 <= workers <= 16:
        raise ValueError("download workers must be in[1,16]")
    root = Path(root).resolve()
    selection_bytes = Path(selection_path).read_bytes()
    selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
    selection = json.loads(selection_bytes)
    locked = json.loads((ROOT / "Wan21/configs/stage2d5_epic_pilot.json").read_text())
    if selection.get("dataset") != locked["dataset"] or selection.get("license") != locked["license"]:
        raise ValueError("expansion must remain in the approved EPIC corpus and license")
    sources, people, seen = [], {}, set()
    for item in selection["videos"]:
        identifier, split = item["video_id"], item["split"]
        if (re.fullmatch(r"P\d{2}_\d+", identifier) is None or identifier in seen
                or split not in ("train", "validation")):
            raise ValueError("invalid expanded video selection")
        person = identifier.split("_")[0]
        if person in people and people[person] != split:
            raise ValueError("participant leakage in expanded selection")
        people[person] = split
        seen.add(identifier)
        sources.append({"video_id": identifier, "participant": person, "split": split})
    with (root / ".stage2d5_expansion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = [asset for asset in locked["assets"] if asset["path"].startswith("metadata/")]
        for asset in metadata:
            verify_file(safe_path(root, asset["path"]), asset)
        with (root / "metadata/md5.csv").open(newline="") as stream:
            md5 = {row["file_remote_path"]: row["md5"] for row in
                   csv.DictReader(stream) if row["version"] == "100"}
        with (root / "metadata/EPIC_100_video_info.csv").open(newline="") as stream:
            info = {row["video_id"]: row for row in csv.DictReader(stream)}
        tasks = []
        for source in sources:
            identifier, person = source["video_id"], source["participant"]
            if (identifier not in info or abs(float(info[identifier]["fps"]) - 50) > 1e-5
                    or identifier in ("P01_109", "P27_103")):
                raise ValueError("expanded video violates the verified50FPS contract")
            for kind, remote_kind, suffix in (("videos", "videos", "MP4"),
                                               ("rgb_reference", "rgb_frames", "tar")):
                remote = f"{person}/{remote_kind}/{identifier}.{suffix}"
                if remote not in md5:
                    raise ValueError(f"no pinned official checksum for {remote}")
                tasks.append((f"{kind}/{identifier}.{suffix}", remote, md5[remote]))
        receipts = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_official, root, *task): task[0] for task in tasks}
            for future in as_completed(futures):
                record = future.result()
                receipts[record["path"]] = record
                print(json.dumps({"event": "expanded_asset_verified", "file": record["path"],
                                  "bytes": record["bytes"], "done": len(receipts),
                                  "total": len(tasks)}), flush=True)
        with requests.Session() as session:
            archive_path = fetch_asset(root, locked["camera_archive"], session)
        pose_members = []
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            for source in sources:
                identifier = source["video_id"]
                member = identifier + ".json"
                if names.count(member) != 1:
                    raise ValueError("ambiguous or missing pose archive entry")
                content = archive.read(member)
                record = {"path": f"poses/{identifier}.json", "bytes": len(content),
                          "sha256": hashlib.sha256(content).hexdigest(), "member": member}
                path = safe_path(root, record["path"])
                if path.exists():
                    verify_file(path, record)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(path.name + ".expanding")
                    with temporary.open("xb") as stream:
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                pose_members.append(record)
                for field, asset_path in (("video", f"videos/{identifier}.MP4"),
                                           ("reference_frames", f"rgb_reference/{identifier}.tar")):
                    source[field] = asset_path
                    source[field + "_sha256"] = receipts[asset_path]["sha256"]
                source["poses"], source["poses_sha256"] = record["path"], record["sha256"]
        output = {"stage2d5_version": VERSION, "dataset": locked["dataset"],
                  "license": locked["license"], "scope": f"verified same-corpus expansion of{len(sources)}videos",
                  "annotation_commit": locked["annotation_commit"], "fields_code_commit": locked["fields_code_commit"],
                  "videos": sources, "complete": True,
                  "metadata_sha256": {item["path"]: item["sha256"] for item in metadata}}
        if digest(selection_path) != selection_sha256:
            raise RuntimeError("expanded selection changed during download; publication refused")
        atomic_existing_json(output_selection, output)
        atomic_existing_json(Path(output_selection).with_suffix(".download_lock.json"), {
            **output, "assets": [*metadata, *[receipts[key] for key in sorted(receipts)]],
            "pose_members": pose_members, "camera_archive": locked["camera_archive"],
            "selection_sha256": selection_sha256})
        print(json.dumps({"event": "expansion_complete", "selection": str(output_selection),
                          "videos": len(sources), "media_bytes": sum(item["bytes"] for item in receipts.values())}),
              flush=True)
