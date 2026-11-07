"""Download or verify the pinned EPIC-KITCHENS/Fields pilot without extracting arbitrary paths."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlparse
import zipfile

import requests

from .io_utils import ROOT, VERSION, atomic_existing_json, safe_path, valid_sha, verify_file


def fetch_asset(root, asset, session, verify_only=False):
    target = safe_path(root, asset["path"])
    if (not valid_sha(asset.get("sha256")) or type(asset.get("bytes")) is not int
            or asset["bytes"] <= 0 or urlparse(asset["url"]).scheme != "https"):
        raise ValueError("download requires a pinned HTTPS URL, positive size and SHA256")
    if target.exists():
        verify_file(target, asset)
        return target
    if verify_only:
        raise FileNotFoundError(f"missing local asset in verify-only mode: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    identity = part.with_name(part.name + ".json")
    atomic_existing_json(identity, asset)
    for attempt in range(3):
        offset = part.stat().st_size if part.exists() else 0
        if offset > asset["bytes"]:
            raise ValueError(f"partial download is larger than its pinned identity: {part}")
        if offset == asset["bytes"]:
            break
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(asset["url"], headers=headers, timeout=(20, 90), stream=True) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if (match is None or int(match[1]) != offset or int(match[3]) != asset["bytes"]
                            or int(match[2]) != asset["bytes"] - 1):
                        raise ValueError("server returned an inconsistent byte range")
                elif response.status_code == 200:
                    offset = 0
                else:
                    raise ValueError(f"unsupported download response {response.status_code}")
                if (response.headers.get("Content-Length") is not None
                        and int(response.headers["Content-Length"]) != asset["bytes"] - offset):
                    raise ValueError("server content length differs from the pinned asset")
                with part.open("ab" if offset else "wb") as stream:
                    for block in response.iter_content(1 << 20):
                        if block:
                            if stream.tell() + len(block) > asset["bytes"]:
                                raise ValueError("download exceeds the pinned asset size")
                            stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            if part.stat().st_size != asset["bytes"]:
                raise requests.ConnectionError("download ended before the pinned asset size")
            break
        except requests.RequestException as error:
            print(f"[stage2d5 download retry {attempt + 1}/3] {asset['path']}: {error}", flush=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    verify_file(part, asset)
    if "md5" in asset:
        md5 = hashlib.md5(usedforsecurity=False)
        with part.open("rb") as stream:
            while block := stream.read(8 << 20):
                md5.update(block)
        if md5.hexdigest() != asset["md5"].zfill(32):
            raise ValueError(f"official MD5 mismatch: {asset['path']}")
    os.replace(part, target)
    identity.unlink()
    return target


def download(root, manifest_path, accept_license=False, verify_only=False, output_selection=None):
    root = Path(root).resolve()
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest.get("stage2d5_version") != VERSION
            or manifest.get("dataset") != "EPIC-KITCHENS-100-Fields"
            or manifest.get("license") != "CC-BY-NC-4.0"):
        raise ValueError("unsupported dataset manifest or license")
    if not verify_only and not accept_license:
        raise ValueError("pass --accept-license after reviewing EPIC's CC-BY-NC-4.0 terms")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".stage2d5_download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = [a["path"] for a in manifest["assets"]] + [p["path"] for p in manifest["pose_members"]]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate download artifact paths")
        with requests.Session() as session:
            for asset in manifest["assets"]:
                fetch_asset(root, asset, session, verify_only)
                print(f"[stage2d5 verified] {asset['path']}", flush=True)
            missing = []
            for item in manifest["pose_members"]:
                path = safe_path(root, item["path"])
                if path.exists():
                    verify_file(path, item)
                else:
                    if verify_only:
                        raise FileNotFoundError(f"missing local poses in verify-only mode: {path}")
                    missing.append(item)
            if missing:
                archive_path = fetch_asset(root, manifest["camera_archive"], session, verify_only)
                with zipfile.ZipFile(archive_path) as archive:
                    for item in missing:
                        if archive.namelist().count(item["member"]) != 1:
                            raise ValueError("ambiguous or missing camera archive member")
                        member = archive.getinfo(item["member"])
                        if member.file_size != item["bytes"] or member.is_dir():
                            raise ValueError("camera archive member size differs from manifest")
                        path = safe_path(root, item["path"])
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_name(path.name + ".extracting")
                        if temporary.exists():
                            raise FileExistsError(f"inspect interrupted camera extraction: {temporary}")
                        with archive.open(member) as source, temporary.open("xb") as output:
                            while block := source.read(1 << 20):
                                output.write(block)
                            output.flush()
                            os.fsync(output.fileno())
                        verify_file(temporary, item)
                        os.replace(temporary, path)
        selection = {key: manifest[key] for key in
                     ("dataset", "license", "scope", "annotation_commit", "fields_code_commit", "videos")}
        selection.update(stage2d5_version=VERSION, complete=True)
        selection["metadata_sha256"] = {
            a["path"]: a["sha256"] for a in manifest["assets"] if a["path"].startswith("metadata/")}
        destination = Path(output_selection).resolve() if output_selection else root / "stage2d5_sources.json"
        atomic_existing_json(destination, selection)
        print(json.dumps({"selection": str(destination),
                          "videos": len(selection["videos"]), "complete": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "Wan21/configs/stage2d5_epic_pilot.json")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="no network; missing assets fail explicitly")
    parser.add_argument("--expand-selection", type=Path,
                        help="same-corpus video_id/split selection; requires official MD5 identities")
    parser.add_argument("--output-selection", type=Path, help="new sources JSON; never overwrite a different selection")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.expand_selection is not None:
        if args.verify_only or args.output_selection is None:
            parser.error("--expand-selection requires --output-selection and is not --verify-only")
        from .expansion import expand
        expand(args.root, args.expand_selection, args.output_selection, args.workers, args.accept_license)
    else:
        download(args.root, args.manifest, args.accept_license, args.verify_only, args.output_selection)
