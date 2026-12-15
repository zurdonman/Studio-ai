from __future__ import annotations

from collections import deque


def test_activity_is_persisted_redacted_and_cursor_paged(monkeypatch):
    from studio import app_log
    from studio import agent_activity

    persisted = []
    monkeypatch.setattr(app_log, "log_event", lambda *args, **kwargs: persisted.append((args, kwargs)))
    monkeypatch.setattr(agent_activity, "_EVENTS", deque(maxlen=2))
    monkeypatch.setattr(agent_activity, "_NEXT_ID", 0)

    agent_activity.record_agent_activity("mcp", "tool_start", "studio_get_state")
    agent_activity.record_agent_activity("shell", "output", "token=hf_abcdefghijklmnop")
    agent_activity.record_agent_activity("mcp", "tool_result", "completed")
    agent_activity.record_agent_activity("mcp", "connected", "client connected")

    latest = agent_activity.get_agent_activity(after_id=0, limit=2)
    assert [event["event"] for event in latest["events"]] == ["tool_result", "connected"]
    assert "hf_abcdefghijklmnop" not in repr(persisted)
    assert any(args and args[0] == "agent_activity" for args, _ in persisted)

    stale = agent_activity.get_agent_activity(after_id=1, limit=2)
    assert stale["dropped"] is True
    assert [event["id"] for event in stale["events"]] == [3, 4]
