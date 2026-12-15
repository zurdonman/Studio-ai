"""Bounded disk scans for model files and large files produced by agent shell jobs."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Iterable

MODEL_EXTENSIONS = {
    ".gguf", ".ggml", ".safetensors", ".ckpt", ".pt", ".pth", ".bin",
    ".onnx", ".model", ".weights", ".engine",
}
MIN_MODEL_BYTES = 8 * 1024 * 1024
DOWNLOAD_DELTA_BYTES = 32 * 1024 * 1024
MAX_SCAN_FILES = 100_000
MAX_SCAN_SECONDS = 4.0
SNAPSHOT_MAX_SCAN_SECONDS = 1.25
MAX_REPORTED_MODELS = 250
_PRUNE_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", "site-packages",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist",
}


def _unique_paths(paths: Iterable[str | os.PathLike[str] | None]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        try:
            path = Path(raw).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def model_scan_roots() -> list[Path]:
    """Common model stores outside Studio's own catalog/data directory."""
    home = Path.home()
    hf_home = os.environ.get("HF_HOME")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    candidates = _unique_paths([
        "/content/ComfyUI/models",
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
        Path(hf_home) / "hub" if hf_home else None,
        Path(xdg_cache) / "huggingface" / "hub" if xdg_cache else None,
        home / ".cache" / "huggingface" / "hub",
        home / ".cache" / "huggingface",
    ])
    selected: list[Path] = []
    for path in candidates:
        if any(parent == path or parent in path.parents for parent in selected):
            continue
        selected.append(path)
    return selected


def scan_model_files(
    roots: Iterable[str | os.PathLike[str]] | None = None,
    *,
    max_files: int = MAX_SCAN_FILES,
    max_seconds: float = MAX_SCAN_SECONDS,
) -> dict[str, Any]:
    """Find common model-weight artifacts without opening or hashing their contents."""
    scan_roots = _unique_paths(roots if roots is not None else model_scan_roots())
    started = time.monotonic()
    seen_inodes: set[tuple[int, int]] = set()
    models: list[dict[str, Any]] = []
    paths_scanned: list[dict[str, Any]] = []
    files_seen = 0
    truncated = False

    for root in scan_roots:
        root_record: dict[str, Any] = {"path": str(root), "exists": root.is_dir(), "files_scanned": 0}
        paths_scanned.append(root_record)
        if not root_record["exists"]:
            continue
        for current, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _PRUNE_DIRS)
            for filename in files:
                files_seen += 1
                root_record["files_scanned"] += 1
                if files_seen > max_files or time.monotonic() - started > max_seconds:
                    truncated = True
                    break
                path = Path(current) / filename
                if path.suffix.lower() not in MODEL_EXTENSIONS:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if stat.st_size < MIN_MODEL_BYTES:
                    continue
                inode = (int(stat.st_dev), int(stat.st_ino))
                if inode in seen_inodes:
                    continue
                seen_inodes.add(inode)
                relative = str(path.relative_to(root))
                repo_id = ""
                for component in path.parts:
                    if component.startswith("models--"):
                        repo_id = component[len("models--"):].replace("--", "/")
                        break
                models.append({
                    "path": str(path),
                    "root": str(root),
                    "relative_path": relative,
                    "filename": path.name,
                    "extension": path.suffix.lower(),
                    "size_bytes": int(stat.st_size),
                    "size_gib": round(stat.st_size / (1024 ** 3), 3),
                    "repo_id": repo_id or None,
                })
            if truncated:
                root_record["truncated"] = True
                break
        if truncated:
            break

    models.sort(key=lambda item: item["size_bytes"], reverse=True)
    total_bytes = sum(item["size_bytes"] for item in models)
    return {
        "paths_scanned": paths_scanned,
        "files_scanned": files_seen,
        "truncated": truncated,
        "model_file_count": len(models),
        "total_model_bytes": total_bytes,
        "models": models[:MAX_REPORTED_MODELS],
        "models_omitted": max(0, len(models) - MAX_REPORTED_MODELS),
    }


def download_scan_roots(cwd: str | os.PathLike[str] | None = None) -> list[Path]:
    """Roots for before/after snapshots around a shell command; avoid walking the whole OS."""
    home = Path.home()
    roots: list[str | os.PathLike[str] | None] = ["/content", cwd]
    for value in (os.environ.get("HF_HOME"), os.environ.get("HF_HUB_CACHE"), os.environ.get("HUGGINGFACE_HUB_CACHE")):
        roots.append(value)
    roots.extend([home / ".cache" / "huggingface", home / ".cache" / "pip"])
    # Never recursively scan / itself or a generic home directory. Drop nested
    # roots already covered by /content or another selected parent to avoid duplicates.
    selected: list[Path] = []
    for path in _unique_paths(roots):
        if not path.is_dir() or str(path) in {"/", "/root", "/home"}:
            continue
        if any(parent == path or parent in path.parents for parent in selected):
            continue
        selected.append(path)
    return selected


def snapshot_large_files(
    roots: Iterable[str | os.PathLike[str]],
    *,
    max_files: int = MAX_SCAN_FILES,
    max_seconds: float = SNAPSHOT_MAX_SCAN_SECONDS,
) -> dict[str, Any]:
    """Capture path, size and mtime for large files; bounded and metadata-only."""
    started = time.monotonic()
    files: dict[str, dict[str, Any]] = {}
    count = 0
    truncated = False
    for root in _unique_paths(roots):
        if not root.is_dir():
            continue
        for current, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _PRUNE_DIRS)
            for name in names:
                count += 1
                if count > max_files or time.monotonic() - started > max_seconds:
                    truncated = True
                    break
                path = Path(current) / name
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if stat.st_size < DOWNLOAD_DELTA_BYTES:
                    continue
                files[str(path)] = {
                    "size_bytes": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "device": int(stat.st_dev),
                    "inode": int(stat.st_ino),
                }
            if truncated:
                break
        if truncated:
            break
    return {"files": files, "files_scanned": count, "truncated": truncated, "elapsed_seconds": round(time.monotonic() - started, 3)}


def compare_file_snapshots(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    min_bytes: int = DOWNLOAD_DELTA_BYTES,
) -> list[dict[str, Any]]:
    """Return newly created or substantially grown files from two metadata scans."""
    old = before.get("files") or {}
    new = after.get("files") or {}
    changes: list[dict[str, Any]] = []
    for path, current in new.items():
        previous = old.get(path)
        if previous is None:
            delta = int(current.get("size_bytes") or 0)
            kind = "new"
        else:
            delta = int(current.get("size_bytes") or 0) - int(previous.get("size_bytes") or 0)
            kind = "grown"
        if delta >= min_bytes:
            changes.append({
                "path": path,
                "filename": Path(path).name,
                "size_bytes": int(current.get("size_bytes") or 0),
                "delta_bytes": delta,
                "kind": kind,
            })
    changes.sort(key=lambda item: item["delta_bytes"], reverse=True)
    return changes
