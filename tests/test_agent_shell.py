from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from studio.agent_shell import MAX_OUTPUT_BYTES, run_shell_command, validate_shell_request


class DummyJob:
    cancel_requested = False
    id = "test-shell-job"

    def __init__(self):
        self.logs = []

    def heartbeat(self, **kwargs):
        pass

    def log(self, message, **kwargs):
        self.logs.append(message)


def test_validate_shell_request_requires_existing_cwd_and_bounded_timeout(tmp_path):
    command, cwd, timeout = validate_shell_request("printf ok", tmp_path, 17)
    assert command == "printf ok"
    assert cwd == tmp_path.resolve()
    assert timeout == 17

    with pytest.raises(ValueError):
        validate_shell_request("", tmp_path)
    with pytest.raises(ValueError):
        validate_shell_request("echo ok", tmp_path / "missing")
    with pytest.raises(ValueError):
        validate_shell_request("echo ok", tmp_path, 601)


def test_shell_command_returns_exit_code_and_redacts_known_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("STUDIO_TEST_API_KEY", "shh-this-is-private-123")
    command, cwd, timeout = validate_shell_request("printf '%s' \"$STUDIO_TEST_API_KEY\"", tmp_path, 5)

    job = DummyJob()
    result = run_shell_command(job, command, cwd, timeout)

    assert any("[stdout] [REDACTED]" in line for line in job.logs)
    assert result["ok"] is True
    assert result["exit_code"] == 0
    assert result["stdout"] == "[REDACTED]"
    assert "shh-this-is-private-123" not in repr(result)
    assert result["command_sha256"]


def test_shell_output_redacts_secret_assignments_even_without_known_env_value():
    from studio.agent_shell import _redact

    line = "STUDIO_TEST_TOKEN=custom_secret_9988"
    assert _redact(line) == "STUDIO_TEST_TOKEN=[REDACTED]"
    assert _redact("studio --api-key 'private key 123'") == "studio --api-key [REDACTED]"


def test_shell_command_caps_output_and_kills_process_on_timeout(tmp_path):
    command, cwd, timeout = validate_shell_request("head -c 1100000 /dev/zero | tr '\\0' x", tmp_path, 10)
    result = run_shell_command(DummyJob(), command, cwd, timeout)
    assert len(result["stdout"].encode()) == MAX_OUTPUT_BYTES
    assert result["stdout_truncated"] is True

    command, cwd, timeout = validate_shell_request("sleep 5", tmp_path, 1)
    timed = run_shell_command(DummyJob(), command, cwd, timeout)
    assert timed["timed_out"] is True
    assert timed["ok"] is False


def test_mcp_shell_tool_is_registered_queued_and_does_not_log_command(monkeypatch, tmp_path):
    from studio import mcp_server

    captured = {}
    console = []

    def fake_submit(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(id="shell-job", status="queued")

    monkeypatch.setattr(mcp_server.job_manager, "submit", fake_submit)
    monkeypatch.setattr(mcp_server, "colab_console_log", lambda message, **_: console.append(message))
    command = "printf secret-command-text"

    response = mcp_server._execute_mcp_tool("studio_run_shell", {
        "command": command, "cwd": str(tmp_path), "timeout_seconds": 10,
    })
    payload = json.loads(response["content"][0]["text"])
    assert payload["job_id"] == "shell-job"
    assert command not in "\n".join(console)
    assert command not in captured["title"]

    job = DummyJob()
    result = captured["fn"](job)
    assert result["stdout"] == "secret-command-text"
    assert any("[stdout] secret-command-text" in line for line in job.logs)

    from studio.agent_activity import get_agent_activity
    events = get_agent_activity(0, 500)["events"]
    assert any(event["event"] == "tool_start" and "studio_run_shell" in event["message"] for event in events)


def test_mcp_job_logs_are_added_to_live_agent_activity():
    from studio.agent_activity import get_agent_activity
    from studio.jobs import JobRecord

    before = get_agent_activity(0, 500)["latest_id"]
    job = JobRecord(kind="shell", title="[MCP] shell output test")
    job.log("[stdout] dependency check complete", emit_console=False)
    events = get_agent_activity(before, 500)["events"]
    assert any(event["source"] == "job" and job.id in event["message"] for event in events)
    assert any("dependency check complete" in event["message"] for event in events)
