"""Coalesce repeated studio_wait_for_job polling into first/final log events."""
from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Any

_LOCK = threading.Lock()
_GROUPS: dict[str, dict[str, Any]] = {}
_TERMINAL = {"completed", "failed", "cancelled", "error", "job_not_found", "not_found"}
_MAX_GROUPS = 2000


def _is_terminal(status: str) -> bool:
    return status in _TERMINAL or status.startswith("error_")


def begin_wait(job_id: str) -> tuple[bool, dict[str, Any]]:
    key = str(job_id or "unknown")
    now = time.time()
    with _LOCK:
        group = _GROUPS.get(key)
        if group is None:
            if len(_GROUPS) >= _MAX_GROUPS:
                evict = next((
                    old_key for old_key, old in _GROUPS.items()
                    if old.get("final_logged") or _is_terminal(str(old.get("terminal_status") or ""))
                ), next(iter(_GROUPS), None))
                if evict is not None:
                    _GROUPS.pop(evict, None)
            group = {
                "job_id": key,
                "count": 0,
                "started_ts": now,
                "last_ts": now,
                "terminal_status": None,
                "suppressed_after_terminal": 0,
                "final_logged": False,
            }
            _GROUPS[key] = group
        group["count"] += 1
        group["last_ts"] = now
        first = group["count"] == 1
        already_terminal = _is_terminal(str(group.get("terminal_status") or ""))
        if already_terminal:
            group["suppressed_after_terminal"] += 1
        return first and not already_terminal, dict(group)


def finish_wait(job_id: str, status: str, summary: str) -> tuple[bool, str]:
    key = str(job_id or "unknown")
    clean_status = str(status or "unknown").lower()
    now = time.time()
    with _LOCK:
        group = _GROUPS.setdefault(key, {
            "job_id": key, "count": 1, "started_ts": now,
            "last_ts": now, "terminal_status": None,
            "suppressed_after_terminal": 0, "final_logged": False,
        })
        group["last_ts"] = now
        if not _is_terminal(clean_status):
            return False, ""
        group["terminal_status"] = clean_status
        if group["final_logged"]:
            return False, ""
        group["final_logged"] = True
        count = int(group["count"])
        elapsed = max(0.0, now - float(group["started_ts"]))
        message = (
            f"studio_wait_for_job · job_id={key} · estado_final={clean_status} · "
            f"{count} consulta(s) agrupada(s) en {elapsed:.1f}s · {summary}"
        )
        return True, message


def wait_aggregation_snapshot() -> list[dict[str, Any]]:
    with _LOCK:
        result = [dict(group) for group in _GROUPS.values()]
    for group in result:
        for key in ("started_ts", "last_ts"):
            value = float(group.get(key) or 0)
            group[key + "_iso"] = datetime.fromtimestamp(value).isoformat(timespec="seconds") if value else None
    return sorted(result, key=lambda item: float(item.get("started_ts") or 0))
