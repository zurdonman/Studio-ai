"""Registro detallado y persistente de todo lo que ocurre dentro de Studio.

Escribe eventos estructurados (JSONL, una línea por evento) en
``studio_data/logs/studio_app.log``. El objetivo es que, ante cualquier fallo
(resoluciones extrañas, recortes de cara, cuelgues, OOM), se pueda copiar ese
archivo y reconstruir exactamente qué pasó: cada petición HTTP, cada tarea con
sus parámetros, cada decisión de resolución y cada error con su traza.

El registro nunca debe romper la aplicación: cualquier fallo de disco se
ignora en silencio.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.config import DATA_ROOT

MAX_LOG_BYTES = 8 * 1024 * 1024  # rota a .1 al superar 8 MiB
MAX_ROTATIONS = 3  # conserva studio_app.log.1 … studio_app.log.3

_lock = threading.Lock()
_path = DATA_ROOT / "logs" / "studio_app.log"


def log_path() -> Path:
    """Ruta del archivo de registro principal."""
    return _path


def _rotate_if_needed() -> None:
    try:
        if not _path.exists() or _path.stat().st_size < MAX_LOG_BYTES:
            return
        oldest = _path.with_suffix(".log.%d" % MAX_ROTATIONS)
        if oldest.exists():
            oldest.unlink()
        for i in range(MAX_ROTATIONS - 1, 0, -1):
            src = _path.with_suffix(".log.%d" % i)
            if src.exists():
                src.rename(_path.with_suffix(".log.%d" % (i + 1)))
        _path.rename(_path.with_suffix(".log.1"))
    except OSError:
        pass


def _jsonable(value: Any) -> Any:
    """Convierte a JSON de forma tolerante (repr como último recurso)."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def log_event(
    scope: str,
    event: str,
    level: str = "info",
    message: Optional[str] = None,
    **fields: Any,
) -> None:
    """Registra un evento estructurado en el archivo de log.

    - ``scope``: módulo o área (app, job, ltx_gguf, api, memory, …).
    - ``event``: nombre corto del suceso (startup, request, job_start, …).
    - ``level``: info | warning | error | success.
    - ``message``: texto legible opcional.
    - ``**fields``: contexto adicional (parámetros, dimensiones, tiempos…).
    """
    record: Dict[str, Any] = {
        "ts": round(time.time(), 3),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "level": level,
        "scope": scope,
        "event": event,
    }
    if message is not None:
        record["message"] = str(message)
    for key, value in fields.items():
        if value is not None:
            record[key] = _jsonable(value)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock:
        try:
            _path.parent.mkdir(parents=True, exist_ok=True)
            _rotate_if_needed()
            with _path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass  # el registro nunca debe romper la aplicación


def log_exception(scope: str, event: str, exc: BaseException, **fields: Any) -> None:
    """Registra una excepción con su traza completa (recortada a 6000 caracteres)."""
    tb = traceback.format_exc()
    log_event(scope, event, level="error", error_type=type(exc).__name__,
              error=str(exc), traceback=tb[-6000:], **fields)


def tail(lines: int = 400) -> List[str]:
    """Devuelve las últimas ``lines`` líneas del registro (para copiar y pegar)."""
    lines = max(1, min(int(lines), 4000))
    with _lock:
        try:
            if not _path.exists():
                return []
            with _path.open("r", encoding="utf-8", errors="replace") as fh:
                content = fh.readlines()
        except Exception:
            return []
    return [ln.rstrip("\n") for ln in content[-lines:]]


def snapshot_summary() -> Dict[str, Any]:
    """Contexto del entorno para registrar en el arranque."""
    summary: Dict[str, Any] = {"data_root": str(DATA_ROOT), "log_file": str(_path)}
    try:
        import sys

        summary["python"] = sys.version.split()[0]
    except Exception:
        pass
    try:
        import platform

        summary["platform"] = platform.platform()
    except Exception:
        pass
    try:
        from studio.hardware import query_gpu_info

        gpu = query_gpu_info()
        summary["gpu"] = {
            "name": gpu.get("name"),
            "vram_total_gb": gpu.get("vram_total_gb"),
            "bf16": gpu.get("bf16_supported"),
        }
    except Exception:
        pass
    return summary
