"""Small live ring buffer for MCP-agent actions shown in the Studio UI."""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List

from studio.diagnostics import redact_secrets

MAX_ACTIVITY_EVENTS = 2000
_LOCK = threading.Lock()
_EVENTS: Deque[Dict[str, Any]] = deque(maxlen=MAX_ACTIVITY_EVENTS)
_NEXT_ID = 0


def record_agent_activity(source: str, event: str, message: str, *, level: str = "info", job_id: str = "") -> int:
    """Append one redacted event and return its monotonic cursor ID."""
    global _NEXT_ID
    safe_message = redact_secrets(str(message or ""))[:4000]
    now = datetime.now()
    with _LOCK:
        _NEXT_ID += 1
        event_id = _NEXT_ID
        record = {
            "id": event_id,
            "time": now.strftime("%H:%M:%S"),
            "timestamp": now.isoformat(timespec="seconds"),
            "source": str(source or "agent")[:32],
            "event": str(event or "activity")[:48],
            "level": str(level or "info")[:16],
            "job_id": str(job_id or "")[:64],
            "message": safe_message,
        }
        _EVENTS.append(record)
    # The UI ring buffer is intentionally bounded, but the structured app log is
    # durable across restarts. Persist the same redacted event without blocking UI reads.
    try:
        from studio import app_log

        app_log.log_event(
            "agent_activity", record["event"], level=record["level"],
            message=record["message"], source=record["source"],
            job_id=record["job_id"] or None, activity_id=event_id,
        )
    except Exception:
        pass
    return event_id


def get_agent_activity(after_id: int = 0, limit: int = 300) -> Dict[str, Any]:
    """Return a cursor-based slice. Initial readers get the newest bounded page."""
    try:
        after = max(0, int(after_id))
    except (TypeError, ValueError, OverflowError):
        after = 0
    try:
        size = max(1, min(int(limit), 500))
    except (TypeError, ValueError, OverflowError):
        size = 300
    with _LOCK:
        snapshot = list(_EVENTS)
        latest = _NEXT_ID
    oldest = snapshot[0]["id"] if snapshot else latest + 1
    dropped = bool(after and after < oldest - 1)
    if after == 0:
        selected = snapshot[-size:]
    else:
        selected = [event for event in snapshot if event["id"] > after][:size]
    cursor = selected[-1]["id"] if selected else max(after, latest if after == 0 else after)
    return {"ok": True, "events": selected, "cursor": cursor, "dropped": dropped, "latest_id": latest}
