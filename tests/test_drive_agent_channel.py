from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from studio import drive_agent_channel, drive_storage


def _prepare(monkeypatch, tmp_path: Path):
    data_root = tmp_path / "studio-data"
    drive_root = tmp_path / "drive" / "MyDrive"
    bridge = drive_root / "Studio Agent Bridge"
    for name in ("inbox", "processing", "results"):
        (bridge / name).mkdir(parents=True)
    drive_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(drive_storage, "DATA_ROOT", data_root)
    monkeypatch.setattr(drive_storage, "MYDRIVE", drive_root)
    monkeypatch.setattr(drive_agent_channel, "DATA_ROOT", data_root)
    drive_storage._write_json(drive_storage._drive_state_dir() / "mount.json", {"status": "mounted"})
    drive_storage.configure("Studio Agent Bridge", auto_sync=False)
    drive_agent_channel._LAST_ERROR = ""
    drive_agent_channel._LAST_ORDER_ID = ""
    return bridge


def _order(order_id="test-order-0001", verb="get_state", args=None):
    now = time.time()
    return {
        "schema": 1,
        "id": order_id,
        "verb": verb,
        "args": args or {},
        "created_at": now,
        "expires_at": now + 300,
    }


def test_get_state_order_is_claimed_executed_once_and_correlated(monkeypatch, tmp_path):
    bridge = _prepare(monkeypatch, tmp_path)
    drive_agent_channel._atomic_json(drive_agent_channel._queue_state_path(), {"enabled": True, "orders": {}})
    drive_agent_channel._atomic_json(bridge / "inbox" / "test-order-0001.json", _order())
    calls = []

    count = drive_agent_channel.process_once(lambda verb, args: calls.append((verb, args)) or {"ok": True, "state": "ready"})

    result_path = bridge / "results" / "test-order-0001.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert count == 1
    assert calls == [("get_state", {})]
    assert result["id"] == "test-order-0001"
    assert result["status"] == "completed"
    assert result["result"] == {"ok": True, "state": "ready"}
    assert not (bridge / "inbox" / "test-order-0001.json").exists()
    assert (bridge / "processing" / "test-order-0001.json").exists()

    assert drive_agent_channel.process_once(lambda *_: pytest.fail("order must not execute twice")) == 0
    assert len(calls) == 1


def test_orders_with_secrets_or_unapproved_verbs_are_rejected(monkeypatch, tmp_path):
    bridge = _prepare(monkeypatch, tmp_path)
    drive_agent_channel._atomic_json(drive_agent_channel._queue_state_path(), {"enabled": True, "orders": {}})
    drive_agent_channel._atomic_json(
        bridge / "inbox" / "test-order-0002.json",
        _order("test-order-0002", "get_state", {"api_key": "do-not-store"}),
    )
    drive_agent_channel._atomic_json(
        bridge / "inbox" / "test-order-0003.json",
        _order("test-order-0003", "run_shell", {}),
    )

    assert drive_agent_channel.process_once(lambda *_: pytest.fail("invalid order dispatched")) == 2
    results = [json.loads((bridge / "results" / f"test-order-000{i}.json").read_text()) for i in (2, 3)]
    assert {item["status"] for item in results} == {"rejected"}
    assert {item["error"] for item in results} == {"ORDER_ARGUMENTS_INVALID_OR_SECRET", "TOOL_NOT_ALLOWED"}


def test_drive_artifacts_prevent_replay_after_ledger_entry_is_gone(monkeypatch, tmp_path):
    bridge = _prepare(monkeypatch, tmp_path)
    drive_agent_channel._atomic_json(drive_agent_channel._queue_state_path(), {"enabled": True, "orders": {}})
    # A completed result remains a durable replay guard after its ledger item ages out.
    drive_agent_channel._atomic_json(bridge / "results" / "test-order-0004.json", {
        "schema": 1, "id": "test-order-0004", "status": "completed", "result": {"ok": True},
    })
    drive_agent_channel._atomic_json(bridge / "inbox" / "test-order-0004.json", _order("test-order-0004"))

    assert drive_agent_channel.process_once(lambda *_: pytest.fail("durable ID was replayed")) == 0
    saved = json.loads((bridge / "results" / "test-order-0004.json").read_text())
    assert saved["status"] == "completed"
    assert not (bridge / "inbox" / "test-order-0004.json").exists()


def test_enable_requires_drive_queue_and_local_mcp_token(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    monkeypatch.delenv("STUDIO_MCP_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="token MCP local"):
        drive_agent_channel.set_enabled(True)

    monkeypatch.setenv("STUDIO_MCP_TOKEN", "local-test-token")
    status = drive_agent_channel.set_enabled(True)
    assert status["enabled"] is True
    assert status["folder_ready"] is True
    assert status["allowed_verbs_count"] > 0
