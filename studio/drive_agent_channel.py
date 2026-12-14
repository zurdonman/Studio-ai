"""Private Google Drive command queue for Arena -> Studio-in-Colab control.

The queue lives under the user-selected, already-mounted My Drive folder:
  inbox/<order-id>.json, processing/<order-id>.json, results/<order-id>.json

Only the MCP tool allowlist is executable. Orders are bounded, expiry-checked,
correlated by immutable IDs, and recorded before dispatch so a restart never
silently repeats a potentially costly action.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

from studio import drive_storage
from studio.config import DATA_ROOT

POLL_SECONDS = 3.0
MAX_ORDER_BYTES = 64 * 1024
MAX_ORDERS_PER_POLL = 4
MAX_ORDER_AGE_SECONDS = 24 * 60 * 60
ORDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

_LOCK = threading.RLock()
_STOP = threading.Event()
_THREAD: threading.Thread | None = None
_LAST_POLL = 0.0
_LAST_ERROR = ""
_LAST_ORDER_ID = ""
_SESSION: dict[str, str] = {}


def _queue_state_path() -> Path:
    return DATA_ROOT / "state" / "drive" / "agent_channel.json"


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temp, path)


def _trim_ledger(ledger: dict[str, Any], keep: int = 1000) -> None:
    orders = ledger.setdefault("orders", {})
    if len(orders) <= keep:
        return
    removable = sorted(
        ((order_id, item) for order_id, item in orders.items() if item.get("status") != "running"),
        key=lambda pair: pair[1].get("finished_at", pair[1].get("started_at", 0)),
    )
    for order_id, _ in removable[:max(0, len(orders) - keep)]:
        orders.pop(order_id, None)


def _queue_dirs() -> dict[str, Path] | None:
    if not drive_storage.get_status().get("mounted"):
        return None
    settings = _read_json(drive_storage._drive_state_dir() / "settings.json", {}) or {}
    if not settings.get("configured"):
        return None
    try:
        root = drive_storage._resolve_mydrive_folder(str(settings.get("destination", "")), create=False)
        dirs = {name: root / name for name in ("inbox", "processing", "results")}
        if any(path.is_symlink() or not path.is_dir() for path in dirs.values()):
            return None
        return dirs
    except (OSError, ValueError):
        return None


def _secret_key_found(value: Any) -> bool:
    forbidden = {
        "token", "authorization", "hf_token", "password", "api_key", "access_token", "refresh_token",
        "gh_token", "github_token", "secret", "client_secret", "private_key",
    }
    if isinstance(value, dict):
        return any(str(key).lower() in forbidden or _secret_key_found(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_secret_key_found(item) for item in value)
    return False


def _result_file(dirs: dict[str, Path], order_id: str) -> Path:
    return dirs["results"] / f"{order_id}.json"


def _publish(dirs: dict[str, Path], order_id: str, status: str,
             result: dict[str, Any] | None = None, error: str = "") -> None:
    payload = {
        "schema": 1,
        "id": order_id,
        "status": status,
        "updated_at": time.time(),
        "result": result or {},
        "error": error[:1000],
    }
    _atomic_json(_result_file(dirs, order_id), payload)


def _claim_file(source: Path, destination: Path) -> None:
    """Claim an order before dispatch. Rename on the mounted filesystem, copy fallback."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(source, destination)
        return
    except OSError:
        pass
    temp = destination.with_name(f".{destination.name}.{os.getpid()}.claiming")
    shutil.copyfile(source, temp)
    if temp.stat().st_size != source.stat().st_size:
        temp.unlink(missing_ok=True)
        raise IOError("La orden no se pudo reclamar íntegramente.")
    os.replace(temp, destination)
    source.unlink(missing_ok=True)


def _validate_order(path: Path) -> tuple[str, str, dict[str, Any]]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_ORDER_BYTES:
        raise ValueError("ORDER_FILE_INVALID")
    order = _read_json(path)
    if not isinstance(order, dict):
        raise ValueError("ORDER_JSON_INVALID")
    order_id = str(order.get("id") or "")
    if not ORDER_ID_RE.fullmatch(order_id) or path.stem != order_id:
        raise ValueError("ORDER_ID_INVALID")
    verb = str(order.get("verb") or "")
    # Import the very same static allowlist used by the existing MCP/GitHub bridge.
    from tools.mcp_github_channel import ALLOWED_VERBS
    if verb not in ALLOWED_VERBS:
        raise ValueError("TOOL_NOT_ALLOWED")
    args = order.get("args", {})
    if not isinstance(args, dict) or _secret_key_found(order):
        raise ValueError("ORDER_ARGUMENTS_INVALID_OR_SECRET")
    created = order.get("created_at")
    expires = order.get("expires_at")
    try:
        created_ts = float(created)
        expires_ts = float(expires)
    except (TypeError, ValueError):
        raise ValueError("ORDER_EXPIRY_REQUIRED") from None
    now = time.time()
    if not math.isfinite(created_ts) or not math.isfinite(expires_ts):
        raise ValueError("ORDER_EXPIRY_REQUIRED")
    if created_ts > now + 300 or expires_ts < now or expires_ts <= created_ts:
        raise ValueError("ORDER_EXPIRED_OR_INVALID_TIME")
    if expires_ts - created_ts > MAX_ORDER_AGE_SECONDS:
        raise ValueError("ORDER_TTL_TOO_LONG")
    return order_id, verb, args


def process_once(dispatch: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None) -> int:
    """Process a bounded number of inbox orders. Exposed for deterministic tests."""
    global _LAST_POLL, _LAST_ERROR, _LAST_ORDER_ID
    dirs = _queue_dirs()
    _LAST_POLL = time.time()
    if not dirs:
        return 0
    state_file = _queue_state_path()
    ledger = _read_json(state_file, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
    if not ledger.get("enabled"):
        return 0
    orders_state = ledger.setdefault("orders", {})
    files = sorted(
        (p for p in dirs["inbox"].iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".json"),
        key=lambda p: p.name,
    )[:MAX_ORDERS_PER_POLL]
    processed = 0
    for incoming in files:
        order_id = incoming.stem
        try:
            valid_id, verb, args = _validate_order(incoming)
        except ValueError as exc:
            _LAST_ERROR = str(exc)
            if ORDER_ID_RE.fullmatch(order_id):
                with _LOCK:
                    ledger = _read_json(state_file, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
                    if order_id in ledger.setdefault("orders", {}):
                        continue
                    try:
                        _claim_file(incoming, dirs["processing"] / incoming.name)
                    except Exception as claim_exc:
                        _LAST_ERROR = f"CLAIM_FAILED:{type(claim_exc).__name__}"
                        continue
                    ledger["orders"][order_id] = {"status": "failed", "finished_at": time.time(), "error": str(exc)}
                    _trim_ledger(ledger)
                    _atomic_json(state_file, ledger)
                _publish(dirs, order_id, "rejected", error=str(exc))
                processed += 1
            else:
                try:
                    _claim_file(incoming, dirs["processing"] / f"rejected_{incoming.name}")
                except Exception:
                    pass
            continue
        order_id = valid_id
        with _LOCK:
            ledger = _read_json(state_file, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
            orders_state = ledger.setdefault("orders", {})
            if order_id in orders_state:
                if not _result_file(dirs, order_id).exists():
                    _publish(dirs, order_id, "unknown", error="DUPLICATE_ORDER_ID: ya se registró; no se repetirá.")
                continue
            # Drive's processing/results artifacts outlive the bounded local ledger.
            # They are a second idempotency guard if an old ledger entry was trimmed.
            prior_result = _result_file(dirs, order_id)
            prior_claim = dirs["processing"] / incoming.name
            if prior_result.exists() or prior_claim.exists():
                duplicate_name = f"duplicate-{order_id}-{time.time_ns()}.json"
                try:
                    _claim_file(incoming, dirs["processing"] / duplicate_name)
                except Exception as exc:
                    _LAST_ERROR = f"DUPLICATE_CLAIM_FAILED:{type(exc).__name__}"
                    continue
                if not prior_result.exists():
                    _publish(dirs, order_id, "unknown", error="EXECUTION_OUTCOME_UNKNOWN: la orden ya estaba en processing; no se reintentó.")
                orders_state[order_id] = {"status": "unknown", "verb": verb, "finished_at": time.time()}
                _trim_ledger(ledger)
                _atomic_json(state_file, ledger)
                continue
            try:
                _claim_file(incoming, dirs["processing"] / incoming.name)
            except Exception as exc:
                _LAST_ERROR = f"CLAIM_FAILED:{type(exc).__name__}"
                continue
            # Persist before dispatch. If the process dies after this point, recovery
            # reports uncertainty rather than risking a duplicate GPU job.
            orders_state[order_id] = {"status": "running", "verb": verb, "started_at": time.time()}
            _trim_ledger(ledger)
            _atomic_json(state_file, ledger)
        _LAST_ORDER_ID = order_id
        try:
            if dispatch is None:
                from tools.mcp_github_channel import _compact, _dispatch
                base = f"http://127.0.0.1:{os.environ.get('PORT', '7860')}"
                token = os.environ.get("STUDIO_MCP_TOKEN", "").strip()
                if not token:
                    raise RuntimeError("MCP_TOKEN_MISSING")
                raw = _dispatch(verb, args, base, token, _SESSION)
                result = _compact(raw, verb)
            else:
                result = dispatch(verb, args)
            _publish(dirs, order_id, "completed", result=result if isinstance(result, dict) else {"value": str(result)[:1000]})
            with _LOCK:
                ledger = _read_json(state_file, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
                entry = ledger.setdefault("orders", {}).setdefault(order_id, {})
                entry.update({"status": "completed", "finished_at": time.time()})
                _trim_ledger(ledger)
                _atomic_json(state_file, ledger)
            _LAST_ERROR = ""
        except Exception as exc:
            message = f"ORDER_EXECUTION_FAILED:{type(exc).__name__}"
            _publish(dirs, order_id, "failed", error=message)
            with _LOCK:
                ledger = _read_json(state_file, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
                ledger.setdefault("orders", {}).setdefault(order_id, {}).update({"status": "failed", "finished_at": time.time()})
                _trim_ledger(ledger)
                _atomic_json(state_file, ledger)
            _LAST_ERROR = message
        processed += 1
    return processed


def start_worker() -> None:
    global _THREAD
    if _THREAD and _THREAD.is_alive():
        return
    _STOP.clear()

    def loop() -> None:
        global _LAST_ERROR
        # On restart, never re-dispatch orders left in 'running'; publish ambiguity.
        while not _STOP.wait(POLL_SECONDS):
            try:
                dirs = _queue_dirs()
                if dirs:
                    state = _read_json(_queue_state_path(), {}) or {}
                    if state.get("enabled"):
                        for order_id, entry in (state.get("orders", {}) or {}).items():
                            if entry.get("status") == "running" and not _result_file(dirs, order_id).exists():
                                _publish(dirs, order_id, "unknown", error="EXECUTION_OUTCOME_UNKNOWN: verifica el monitor de Studio; no se reintentó para evitar duplicar el trabajo.")
                                with _LOCK:
                                    latest = _read_json(_queue_state_path(), {}) or {}
                                    latest.setdefault("orders", {}).setdefault(order_id, {}).update({"status": "unknown"})
                                    _atomic_json(_queue_state_path(), latest)
                process_once()
            except Exception as exc:
                _LAST_ERROR = f"DRIVE_QUEUE_ERROR:{type(exc).__name__}"

    _THREAD = threading.Thread(target=loop, name="drive-agent-channel", daemon=True)
    _THREAD.start()


def stop_worker() -> None:
    _STOP.set()
    if _THREAD and _THREAD.is_alive():
        _THREAD.join(timeout=2.0)


def get_status() -> dict[str, Any]:
    from tools.mcp_github_channel import ALLOWED_VERBS

    state = _read_json(_queue_state_path(), {"enabled": False, "orders": {}}) or {}
    dirs = _queue_dirs()
    orders = state.get("orders", {}) or {}
    return {
        "available": bool(dirs),
        "enabled": bool(state.get("enabled")),
        "folder_ready": bool(dirs),
        "inbox_count": sum(1 for p in dirs["inbox"].iterdir() if p.is_file() and p.suffix.lower() == ".json") if dirs else 0,
        "recent_order_ids": list(orders)[-10:],
        "last_order_id": _LAST_ORDER_ID,
        "last_poll": _LAST_POLL,
        "last_error": _LAST_ERROR,
        "allowed_verbs_count": len(ALLOWED_VERBS),
    }


def set_enabled(enabled: bool) -> dict[str, Any]:
    dirs = _queue_dirs()
    if enabled and not dirs:
        raise RuntimeError("Monta Drive, elige/guarda la carpeta compartida y crea inbox, processing, results.")
    if enabled and not os.environ.get("STUDIO_MCP_TOKEN", "").strip():
        raise RuntimeError("Falta el token MCP local de esta sesión; reinicia Studio desde el lanzador oficial.")
    path = _queue_state_path()
    with _LOCK:
        state = _read_json(path, {"enabled": False, "orders": {}}) or {"enabled": False, "orders": {}}
        state["enabled"] = bool(enabled)
        state["updated_at"] = time.time()
        _atomic_json(path, state)
    return get_status()
