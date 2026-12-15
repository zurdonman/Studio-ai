from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from studio.agent_shell import MAX_OUTPUT_BYTES, run_shell_command, validate_shell_request


class DummyJob:
    cancel_requested = False

    def heartbeat(self, **kwargs):
        pass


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

    result = run_shell_command(DummyJob(), command, cwd, timeout)

    assert result["ok"] is True
    assert result["exit_code"] == 0
    assert result["stdout"] == "[REDACTED]"
    assert "shh-this-is-private-123" not in repr(result)
    assert result["command_sha256"]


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

    result = captured["fn"](DummyJob())
    assert result["stdout"] == "secret-command-text"
