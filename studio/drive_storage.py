"""Colab-native Google Drive mount and verified output copying.

OAuth stays inside the Colab kernel (``google.colab.drive``). Studio stores only
mount status, a MyDrive-relative destination, and copy receipts; it never reads
or persists OAuth credentials. Local outputs are immutable source files.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from studio.config import DATA_ROOT

MOUNTPOINT = Path("/content/drive")
MYDRIVE = MOUNTPOINT / "MyDrive"
STABLE_SECONDS = 5.0
WORKER_INTERVAL_SECONDS = 3.0
MAX_RECENT = 30
MAX_RECEIPTS = 1000

_LOCK = threading.RLock()
_WORKER: threading.Thread | None = None
_STOP = threading.Event()
_OBSERVED: dict[str, tuple[int, int, float]] = {}


def _drive_state_dir(root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / "state" / "drive"


def _read_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else (default or {})
    except (OSError, ValueError):
        return default or {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _is_mounted(mount_state: dict[str, Any] | None = None) -> bool:
    state = mount_state or _read_json(_drive_state_dir() / "mount.json")
    return state.get("status") == "mounted" and MYDRIVE.is_dir()


def _safe_relative_folder(value: str) -> str:
    raw = str(value or "").strip().replace("\\", "/")
    if raw in ("", "."):
        return ""
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("La carpeta debe ser una ruta dentro de Mi unidad, sin '..' ni rutas absolutas.")
    if any("\x00" in part for part in path.parts):
        raise ValueError("Nombre de carpeta inválido.")
    return "/".join(path.parts)


def _drive_shortcut_root() -> Path:
    """Colab exposes shortcuts to Shared with me below this virtual mount path."""
    return MYDRIVE.parent.resolve(strict=True) / ".shortcut-targets-by-id"


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _is_allowed_drive_path(path: Path, mydrive_root: Path) -> bool:
    shortcut_root = _drive_shortcut_root()
    return _is_within(path, mydrive_root) or _is_within(path, shortcut_root)


def _is_visible_folder(child: Path, mydrive_root: Path) -> bool:
    if child.name.startswith("."):
        return False
    try:
        return child.is_dir() and _is_allowed_drive_path(child.resolve(strict=True), mydrive_root)
    except (OSError, RuntimeError):
        return False


def _resolve_mydrive_folder(relative: str, create: bool = False) -> Path:
    clean = _safe_relative_folder(relative)
    root = MYDRIVE.resolve(strict=True)
    target = root
    for part in PurePosixPath(clean).parts if clean else ():
        target = target / part
        if not target.exists():
            if not create:
                raise FileNotFoundError("La carpeta seleccionada ya no existe en Drive.")
            target.mkdir()
        resolved = target.resolve(strict=True)
        # Permit only Colab-managed Drive shortcuts, never arbitrary symlinks out
        # of the mounted Drive. Drive shortcuts resolve under this virtual folder.
        if not _is_allowed_drive_path(resolved, root):
            raise ValueError("La carpeta debe permanecer en Mi unidad o ser un acceso directo de Drive.")
        if not resolved.is_dir():
            raise ValueError("La ruta seleccionada no es una carpeta.")
        target = resolved
    return target.resolve(strict=True)


def request_mount() -> dict[str, Any]:
    """Ask the notebook-kernel launcher to invoke Colab's interactive OAuth mount."""
    if not (os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None or Path("/var/colab").exists()):
        raise RuntimeError("La conexión nativa de Drive solo está disponible en Google Colab.")
    if _is_mounted():
        return {"ok": True, "status": "mounted", "already_mounted": True}
    state_dir = _drive_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    request_id = uuid.uuid4().hex
    _write_json(state_dir / "mount.json", {"status": "requested", "request_id": request_id, "updated_at": time.time()})
    # Publish the request last so the kernel cannot complete it before the pending state exists.
    _write_json(state_dir / "mount_request.json", {"request_id": request_id, "created_at": time.time()})
    return {"ok": True, "status": "requested", "request_id": request_id}


def process_mount_request() -> bool:
    """Called by ``launch_colab.main`` in the notebook kernel, not the web child."""
    request_file = _drive_state_dir() / "mount_request.json"
    if not request_file.is_file():
        return False
    processing = request_file.with_name("mount_request.processing")
    try:
        os.replace(request_file, processing)
    except OSError:
        return False
    request = _read_json(processing)
    request_id = str(request.get("request_id") or "")
    processing.unlink(missing_ok=True)
    state_file = _drive_state_dir() / "mount.json"
    try:
        if not MYDRIVE.is_dir():
            from google.colab import drive  # type: ignore

            print("🔐 Studio solicita autorización nativa de Google Drive. Completa el diálogo de Colab.", flush=True)
            drive.mount(str(MOUNTPOINT), force_remount=False)
        if not MYDRIVE.is_dir():
            raise RuntimeError("Colab no creó la carpeta Mi unidad tras montar Drive.")
        _write_json(state_file, {"status": "mounted", "request_id": request_id, "updated_at": time.time()})
        print("✅ Google Drive conectado en modo nativo de Colab.", flush=True)
    except Exception as exc:
        # Do not persist exception text: it can contain environment-specific paths or auth details.
        _write_json(state_file, {
            "status": "error", "request_id": request_id,
            "error": f"No se completó la autorización/montaje ({type(exc).__name__}).",
            "updated_at": time.time(),
        })
        print(f"⚠️ No se pudo montar Google Drive ({type(exc).__name__}). Puedes volver a intentarlo desde Studio.", flush=True)
    return True


def list_folders(relative: str = "") -> dict[str, Any]:
    if not _is_mounted():
        raise RuntimeError("Conecta Google Drive primero.")
    folder = _resolve_mydrive_folder(relative, create=False)
    mydrive_root = MYDRIVE.resolve(strict=True)
    names = sorted(child.name for child in folder.iterdir() if _is_visible_folder(child, mydrive_root))
    return {"ok": True, "path": _safe_relative_folder(relative), "folders": names}


def create_folder(parent: str, name: str) -> dict[str, Any]:
    if not _is_mounted():
        raise RuntimeError("Conecta Google Drive primero.")
    clean_name = str(name or "").strip()
    if not clean_name or clean_name in (".", "..") or "/" in clean_name or "\\" in clean_name or "\x00" in clean_name:
        raise ValueError("Escribe un único nombre de carpeta válido.")
    if len(clean_name) > 100:
        raise ValueError("El nombre de carpeta no puede superar 100 caracteres.")
    base = _resolve_mydrive_folder(parent, create=False)
    dest = base / clean_name
    if dest.exists():
        if not dest.is_dir() or dest.is_symlink():
            raise ValueError("Ya existe un archivo con ese nombre.")
    else:
        dest.mkdir()
    rel = "/".join(filter(None, (_safe_relative_folder(parent), clean_name)))
    return {"ok": True, "path": rel}


def configure(folder: str, auto_sync: bool) -> dict[str, Any]:
    if not _is_mounted():
        raise RuntimeError("Conecta Google Drive primero.")
    clean = _safe_relative_folder(folder)
    _resolve_mydrive_folder(clean, create=False)
    path = _drive_state_dir() / "settings.json"
    _write_json(path, {"configured": True, "destination": clean, "auto_sync": bool(auto_sync), "updated_at": time.time()})
    return {"ok": True, "destination": clean, "auto_sync": bool(auto_sync)}


def request_sync() -> dict[str, Any]:
    settings = _read_json(_drive_state_dir() / "settings.json")
    if not _is_mounted():
        raise RuntimeError("Conecta Google Drive primero.")
    if not settings.get("configured"):
        raise RuntimeError("Elige y guarda una carpeta de destino antes de copiar resultados.")
    sync_path = _drive_state_dir() / "sync.json"
    with _LOCK:
        state = _read_json(sync_path, {"receipts": {}, "recent": [], "failures": {}})
        state["force_sync"] = True
        state["requested_at"] = time.time()
        _write_json(sync_path, state)
    return {"ok": True, "status": "queued"}


def get_status() -> dict[str, Any]:
    mount = _read_json(_drive_state_dir() / "mount.json", {"status": "disconnected"})
    settings = _read_json(_drive_state_dir() / "settings.json", {})
    sync = _read_json(_drive_state_dir() / "sync.json", {})
    mounted = _is_mounted(mount)
    recent = sync.get("recent", []) if isinstance(sync.get("recent", []), list) else []
    destination = str(settings.get("destination", ""))
    receipts = sync.get("receipts", {}) if isinstance(sync.get("receipts", {}), dict) else {}
    copied_current = sum(
        1 for key, receipt in receipts.items()
        if isinstance(receipt, dict) and "/" in key
        and _receipt_is_current(receipt, str(receipt.get("signature", "")), destination, key.split("/", 1)[0])
    )
    return {
        "ok": True,
        "available": bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None or Path("/var/colab").exists()),
        "mounted": mounted,
        "mount_status": mount.get("status", "disconnected") if mounted or mount.get("status") in ("requested", "error") else "disconnected",
        "mount_error": mount.get("error", ""),
        "destination": settings.get("destination", ""),
        "configured": bool(settings.get("configured", False)),
        "auto_sync": bool(settings.get("auto_sync", False)),
        "last_sync_at": sync.get("last_sync_at"),
        "copied_count": copied_current,
        "pending_count": int(sync.get("pending_count", 0) or 0),
        "failed_count": len(sync.get("failures", {})),
        "recent": recent[-10:],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_output_target(dest_root: Path, relative: Path) -> Path:
    mydrive_root = MYDRIVE.resolve(strict=True)
    base = dest_root.resolve(strict=True)
    if not _is_allowed_drive_path(base, mydrive_root):
        raise RuntimeError("La carpeta de destino no está dentro de Drive ni de un acceso directo válido.")
    target = base
    for part in relative.parts[:-1]:
        target = target / part
        if target.is_symlink():
            raise RuntimeError("La carpeta de destino contiene un enlace simbólico.")
        target.mkdir(exist_ok=True)
        if not target.is_dir():
            raise RuntimeError("La ruta de destino no es una carpeta.")
    target = target / relative.name
    if target.is_symlink():
        raise RuntimeError("El archivo de destino es un enlace simbólico.")
    resolved_parent = target.parent.resolve(strict=True)
    if not _is_within(resolved_parent, base):
        raise RuntimeError("La ruta de destino salió de la carpeta seleccionada.")
    return target


def _verified_copy(source: Path, target: Path) -> tuple[str, Path]:
    source_hash = _sha256(source)
    if target.is_file() and target.stat().st_size == source.stat().st_size and _sha256(target) == source_hash:
        return source_hash, target
    if target.exists():
        # Preserve any different Drive file; make the new copy collision-proof.
        target = target.with_name(f"{target.stem}_{source_hash[:10]}{target.suffix}")
        if target.is_symlink():
            raise RuntimeError("El archivo alternativo de destino es un enlace simbólico.")
        if target.is_file() and target.stat().st_size == source.stat().st_size and _sha256(target) == source_hash:
            return source_hash, target
        if target.exists():
            raise RuntimeError("Existe un archivo distinto con el nombre de destino reservado.")
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
    try:
        shutil.copyfile(source, temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        if temp.stat().st_size != source.stat().st_size or _sha256(temp) != source_hash:
            raise IOError("La verificación de tamaño/hash no coincide.")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return source_hash, target


def _output_files(output_dirs: dict[str, Path]):
    for category, folder in output_dirs.items():
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for source in entries:
            try:
                if source.is_symlink() or not source.is_file() or source.name.startswith(".") or source.suffix.lower() == ".json":
                    continue
                if source.suffix.lower() in (".tmp", ".part", ".partial", ".download"):
                    continue
                stat = source.stat()
            except OSError:
                continue
            yield category, source, stat.st_size, stat.st_mtime_ns


def _receipt_is_current(receipt: dict[str, Any], signature: str, destination: str, category: str) -> bool:
    if receipt.get("signature") != signature:
        return False
    actual_parent = PurePosixPath(str(receipt.get("destination", ""))).parent
    expected_parent = (PurePosixPath(destination) / category) if destination else PurePosixPath(category)
    return actual_parent == expected_parent


def _record(sync_path: Path, key: str, value: dict[str, Any], *, success: bool) -> None:
    with _LOCK:
        sync = _read_json(sync_path, {"receipts": {}, "recent": [], "failures": {}})
        receipts = sync.setdefault("receipts", {})
        failures = sync.setdefault("failures", {})
        recent = sync.setdefault("recent", [])
        if success:
            receipts[key] = value
            failures.pop(key, None)
            recent.append({"filename": value.get("filename"), "destination": value.get("destination"), "status": "copied", "at": time.time()})
            if len(receipts) > MAX_RECEIPTS:
                for old in sorted(receipts, key=lambda k: receipts[k].get("at", 0))[:len(receipts) - MAX_RECEIPTS]:
                    receipts.pop(old, None)
        else:
            failures[key] = value
            recent.append({"filename": value.get("filename"), "status": "failed", "error": value.get("error", "Error de copia"), "at": time.time()})
        sync["recent"] = recent[-MAX_RECENT:]
        sync["last_sync_at"] = time.time()
        _write_json(sync_path, sync)


def verified_output_keys(output_dirs: dict[str, Path]) -> set[str]:
    """Return current local outputs with a verified receipt for the selected destination."""
    settings = _read_json(_drive_state_dir() / "settings.json", {})
    if not settings.get("configured"):
        return set()
    destination = str(settings.get("destination", ""))
    sync = _read_json(_drive_state_dir() / "sync.json", {})
    receipts = sync.get("receipts", {}) if isinstance(sync.get("receipts", {}), dict) else {}
    verified: set[str] = set()
    for category, source, size, mtime_ns in _output_files(output_dirs):
        key = f"{category}/{source.name}"
        if _receipt_is_current(receipts.get(key, {}), f"{size}:{mtime_ns}", destination, category):
            verified.add(key)
    return verified


def sync_outputs(output_dirs: dict[str, Path], *, force: bool = False) -> int:
    """Copy stable generated media, keeping sources local and verifying every copy."""
    if not _is_mounted():
        return 0
    settings_path = _drive_state_dir() / "settings.json"
    settings = _read_json(settings_path, {})
    if not settings.get("auto_sync") and not force:
        return 0
    try:
        dest_root = _resolve_mydrive_folder(str(settings.get("destination", "")), create=False)
    except (OSError, ValueError):
        return 0
    sync_path = _drive_state_dir() / "sync.json"
    with _LOCK:
        sync = _read_json(sync_path, {"receipts": {}, "recent": [], "failures": {}})
    receipts = sync.get("receipts", {})
    failures = sync.get("failures", {})
    baseline = sync.get("auto_baseline", {})
    now = time.time()
    completed = 0
    destination = str(settings.get("destination", ""))
    candidates = list(_output_files(output_dirs))
    def needs_copy(category: str, source: Path, size: int, mtime_ns: int) -> bool:
        key = f"{category}/{source.name}"
        signature = f"{size}:{mtime_ns}"
        if _receipt_is_current(receipts.get(key, {}), signature, destination, category):
            return False
        return bool(force or baseline.get(key) != signature)

    sync["pending_count"] = sum(1 for category, source, size, mtime_ns in candidates if needs_copy(category, source, size, mtime_ns))
    with _LOCK:
        latest = _read_json(sync_path, {})
        latest["pending_count"] = sync["pending_count"]
        _write_json(sync_path, latest)
    for category, source, size, mtime_ns in candidates:
        key = f"{category}/{source.name}"
        signature = f"{size}:{mtime_ns}"
        existing = receipts.get(key, {})
        if _receipt_is_current(existing, signature, destination, category):
            continue
        if not force and baseline.get(key) == signature:
            continue
        old_failure = failures.get(key, {})
        if not force and old_failure.get("signature") == signature and now < float(old_failure.get("retry_at", 0)):
            continue
        seen = _OBSERVED.get(key)
        if not force:
            if seen is None or seen[:2] != (size, mtime_ns):
                _OBSERVED[key] = (size, mtime_ns, now)
                continue
            if now - seen[2] < STABLE_SECONDS:
                continue
        relative = Path(category) / source.name
        try:
            target = _safe_output_target(dest_root, relative)
            digest, target = _verified_copy(source, target)
            actual_rel = target.relative_to(MYDRIVE.resolve()).as_posix()
            _record(sync_path, key, {
                "signature": signature, "sha256": digest, "filename": source.name,
                "destination": actual_rel, "size": size, "at": time.time(),
            }, success=True)
            _OBSERVED.pop(key, None)
            completed += 1
        except Exception as exc:
            previous_tries = int(old_failure.get("tries", 0) or 0) + 1
            retry_after = min(300, 5 * (2 ** min(previous_tries, 6)))
            _record(sync_path, key, {
                "signature": signature, "filename": source.name,
                "error": f"Copia no verificada ({type(exc).__name__}); el original local se conserva.",
                "tries": previous_tries, "retry_at": time.time() + retry_after,
            }, success=False)
    with _LOCK:
        final_state = _read_json(sync_path, {})
        final_receipts = final_state.get("receipts", {})
        final_baseline = final_state.get("auto_baseline", {})
        final_state["pending_count"] = sum(
            1 for category, source, size, mtime_ns in candidates
            if not _receipt_is_current(final_receipts.get(f"{category}/{source.name}", {}), f"{size}:{mtime_ns}", destination, category)
            and (force or final_baseline.get(f"{category}/{source.name}") != f"{size}:{mtime_ns}")
        )
        _write_json(sync_path, final_state)
    return completed


def _worker_loop(output_dirs: dict[str, Path], is_busy) -> None:
    while not _STOP.wait(WORKER_INTERVAL_SECONDS):
        try:
            sync_path = _drive_state_dir() / "sync.json"
            state = _read_json(sync_path, {})
            forced = bool(state.get("force_sync"))
            settings = _read_json(_drive_state_dir() / "settings.json", {})
            if not (forced or settings.get("auto_sync")):
                continue
            if not _is_mounted():
                continue
            # Wait for the complete app job queue to go idle; size stability alone is
            # not enough because a model can pause while writing a large output file.
            if is_busy and is_busy():
                continue
            if settings.get("auto_sync") and not forced and not state.get("auto_baseline_initialized"):
                baseline = {
                    f"{category}/{source.name}": f"{size}:{mtime_ns}"
                    for category, source, size, mtime_ns in _output_files(output_dirs)
                }
                with _LOCK:
                    state = _read_json(sync_path, {})
                    state["auto_baseline"] = baseline
                    state["auto_baseline_initialized"] = True
                    _write_json(sync_path, state)
                continue
            if forced:
                with _LOCK:
                    state = _read_json(sync_path, {})
                    state["force_sync"] = False
                    _write_json(sync_path, state)
            sync_outputs(output_dirs, force=forced)
        except Exception:
            # A Drive outage must not affect generation or take down Studio.
            continue


def start_worker(output_dirs: dict[str, Path], is_busy=None) -> None:
    global _WORKER
    if _WORKER and _WORKER.is_alive():
        return
    _STOP.clear()
    _WORKER = threading.Thread(target=_worker_loop, args=(output_dirs, is_busy), name="drive-output-sync", daemon=True)
    _WORKER.start()


def stop_worker() -> None:
    _STOP.set()
    if _WORKER and _WORKER.is_alive():
        _WORKER.join(timeout=1.0)
