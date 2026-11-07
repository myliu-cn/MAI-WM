"""Checked paths and atomic artifacts shared by the Stage2d5 command-line tools."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile


ROOT = Path(__file__).resolve().parents[3]
VERSION = 2


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(8 << 20):
            result.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"file changed while hashing: {path}")
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                         delete=False, prefix=".stage2d5-") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def safe_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("artifact paths must be relative POSIX paths")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(p in ("..", ".") for p in parts.parts):
        raise ValueError(f"unsafe artifact path: {relative!r}")
    root = Path(root).resolve()
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root) or any(
            parent.is_symlink() for parent in (path, *path.parents) if parent != root):
        raise ValueError(f"escaping or symlinked artifact path: {relative}")
    return path


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_file(path, metadata):
    path = Path(path)
    if (not valid_sha(metadata.get("sha256")) or type(metadata.get("bytes")) is not int
            or metadata["bytes"] < 1 or path.is_symlink() or not path.is_file()
            or path.stat().st_size != metadata["bytes"] or digest(path) != metadata["sha256"]):
        raise ValueError(f"missing or changed artifact: {path}")


def atomic_existing_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"refusing to replace a different contract: {path}")
    else:
        atomic_json(path, value)
