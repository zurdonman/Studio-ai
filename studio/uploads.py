"""Safe, bounded upload helpers for arbitrary files and validated media."""
from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from studio.config import TEMP_DIR, UPLOADS_DIR, ensure_directories

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
MAX_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_SESSION_TTL_SECONDS = 24 * 60 * 60
UPLOAD_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg"}
_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff"}


def safe_upload_name(filename: str) -> tuple[str, str]:
    """Return a path-free output filename and normalized extension."""
    raw = str(filename or "archivo").replace("\\", "/").split("/")[-1].strip()
    if raw in {"", ".", ".."}:
        raw = "archivo"
    source = Path(raw)
    ext = source.suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9][a-z0-9._+-]{0,30}", ext, flags=re.I):
        ext = ".bin" if ext else ".bin"
    stem_source = source.stem if source.suffix else raw
    stem = "".join(char if char.isalnum() or char in "-_" else "_" for char in stem_source)[:60].strip("._-")
    stem = stem or "archivo"
    unique = uuid.uuid4().hex[:10]
    out_name = f"{stem}_{datetime.now().strftime('%H%M%S')}_{unique}{ext}"
    return out_name, ext


def media_kind(filename: str, content_type: str | None = None) -> str | None:
    ext = Path(str(filename or "")).suffix.lower()
    if ext in _IMAGE_EXTENSIONS:
        return "image"
    if ext in _VIDEO_EXTENSIONS:
        return "video"
    if ext in _AUDIO_EXTENSIONS:
        return "audio"
    mime = str(content_type or "").split(";", 1)[0].strip().lower()
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("audio/"):
        return "audio"
    return None


def verify_media_file(path: Path, filename: str, content_type: str | None = None) -> dict[str, Any]:
    """Validate only declared/known multimedia; arbitrary documents pass unchanged."""
    kind = media_kind(filename, content_type)
    if kind is None:
        return {"type": "file"}
    if kind == "image":
        from studio.engines.ffmpeg_utils import verify_image_file

        width, height = verify_image_file(path)
        return {"type": "image", "width": int(width), "height": int(height)}
    from studio.engines.ffmpeg_utils import probe_media_info

    info = probe_media_info(path)
    detected_kind = "video" if info.get("has_video") else "audio"
    if kind == "video" and not info.get("has_video"):
        raise ValueError("El archivo declarado como vídeo no contiene una pista de vídeo.")
    if kind == "audio" and not info.get("has_audio"):
        raise ValueError("El archivo declarado como audio no contiene una pista de audio.")
    return {
        "type": detected_kind,
        "duration_seconds": info.get("duration_seconds"),
        "width": info.get("width"),
        "height": info.get("height"),
    }


def upload_result(
    *, filename: str, rel_path: str, size_bytes: int, sha256: str, md5: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    return {
        "filename": filename,
        "rel_path": rel_path,
        "media_url": f"/media/{rel_path}",
        "size_bytes": int(size_bytes),
        "size_kb": round(int(size_bytes) / 1024, 1),
        "sha256": sha256,
        "md5": md5,
        **extra,
    }


def commit_staged_upload(
    staged_path: Path,
    *,
    original_filename: str,
    content_type: str | None,
    size_bytes: int,
    sha256: str,
    md5: str,
) -> dict[str, Any]:
    """Verify staged media then atomically place it in uploads/."""
    if size_bytes <= 0:
        raise ValueError("El archivo subido está vacío.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(f"El archivo excede el límite de {MAX_UPLOAD_BYTES} bytes.")
    extra = verify_media_file(staged_path, original_filename, content_type)
    out_name, _ = safe_upload_name(original_filename)
    ensure_directories()
    destination = UPLOADS_DIR / out_name
    os.replace(staged_path, destination)
    return upload_result(
        filename=out_name,
        rel_path=f"uploads/{out_name}",
        size_bytes=size_bytes,
        sha256=sha256,
        md5=md5,
        extra=extra,
    )


def persist_upload_bytes(
    data: bytes,
    *,
    original_filename: str,
    content_type: str | None = None,
) -> dict[str, Any]:
    """Persist an already-decoded payload using the same media/hash rules."""
    size = len(data)
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(f"UPLOAD_TOO_LARGE: recibido {size} bytes; límite {MAX_UPLOAD_BYTES} bytes.")
    ensure_directories()
    staged = TEMP_DIR / f"upload-{uuid.uuid4().hex}.part"
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    try:
        with staged.open("wb") as stream:
            view = memoryview(data)
            for start in range(0, size, 1024 * 1024):
                chunk = view[start:start + 1024 * 1024]
                stream.write(chunk)
                sha.update(chunk)
                md5.update(chunk)
        return commit_staged_upload(
            staged,
            original_filename=original_filename,
            content_type=content_type or mimetypes.guess_type(original_filename)[0] or "application/octet-stream",
            size_bytes=size,
            sha256=sha.hexdigest(),
            md5=md5.hexdigest(),
        )
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def validate_expected_sha256(value: str | None) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not _SHA256_RE.fullmatch(text):
        raise ValueError("expected_sha256 debe contener exactamente 64 caracteres hexadecimales.")
    return text.lower()


def session_root() -> Path:
    root = TEMP_DIR / "upload_sessions"
    root.mkdir(parents=True, exist_ok=True)
    return root


def session_paths(upload_id: str) -> tuple[Path, Path]:
    if not UPLOAD_SESSION_ID_RE.fullmatch(str(upload_id or "")):
        raise ValueError("UPLOAD_SESSION_NOT_FOUND")
    root = session_root() / upload_id
    return root, root / "metadata.json"


def read_session_metadata(upload_id: str) -> tuple[Path, dict[str, Any]]:
    root, metadata_path = session_paths(upload_id)
    try:
        import json

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("UPLOAD_SESSION_NOT_FOUND") from exc
    if not isinstance(metadata, dict) or metadata.get("upload_id") != upload_id:
        raise ValueError("UPLOAD_SESSION_NOT_FOUND")
    return root, metadata


def clean_expired_sessions(now: float | None = None) -> int:
    """Remove only stale UUID-named upload session directories."""
    import json
    import time

    root = session_root()
    timestamp = float(now if now is not None else time.time())
    removed = 0
    for folder in root.iterdir():
        if not folder.is_dir() or not UPLOAD_SESSION_ID_RE.fullmatch(folder.name):
            continue
        try:
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            created = float(metadata.get("created_ts") or folder.stat().st_mtime)
        except (OSError, ValueError, TypeError):
            created = folder.stat().st_mtime
        if timestamp - created > UPLOAD_SESSION_TTL_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed
