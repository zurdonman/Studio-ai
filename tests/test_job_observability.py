import json
import os
import subprocess
import sys
import time
from pathlib import Path

from studio.agent_shell import run_shell_command, validate_shell_request
from studio.background_processes import monitor_process, prepare_nohup_shim
from studio.disk_inventory import compare_file_snapshots, scan_model_files
from studio.mcp_wait_aggregation import begin_wait, finish_wait, wait_aggregation_snapshot


class RecordingJob:
    id = "test-background"
    cancel_requested = False

    def __init__(self):
        self.logs = []

    def log(self, message, **kwargs):
        self.logs.append(message)

    def heartbeat(self, **kwargs):
        pass


def test_large_file_delta_reports_new_and_grown_files():
    before = {"files": {"/models/old.safetensors": {"size_bytes": 50}}}
    after = {"files": {
        "/models/old.safetensors": {"size_bytes": 90},
        "/models/new.gguf": {"size_bytes": 120},
    }}
    changes = compare_file_snapshots(before, after, min_bytes=32)
    assert [(item["filename"], item["kind"], item["delta_bytes"]) for item in changes] == [
        ("new.gguf", "new", 120), ("old.safetensors", "grown", 40),
    ]


def test_download_source_hints_strip_signed_query_and_url_credentials():
    from studio.agent_shell import _download_source_hints

    hints = _download_source_hints(
        "curl 'https://user:password@example.test/models/x?token=secret-value&signature=abc'"
    )
    assert hints == ["https://example.test/models/x"]
    assert "secret-value" not in repr(hints)
    assert "password" not in repr(hints)


def test_shell_job_detects_new_large_file(tmp_path):
    output_path = tmp_path / "downloaded-model.gguf"
    command = f"dd if=/dev/zero of={output_path} bs=1M count=34 status=none"
    validated, cwd, timeout = validate_shell_request(command, tmp_path, 10)
    result = run_shell_command(RecordingJob(), validated, cwd, timeout)
    assert result["ok"] is True
    assert result["downloaded_files"]
    assert result["downloaded_files"][0]["filename"] == output_path.name
    assert result["downloaded_files"][0]["size_bytes"] >= 32 * 1024 * 1024


def test_model_inventory_reports_scanned_roots_even_when_empty(tmp_path):
    root = tmp_path / "ComfyUI" / "models"
    root.mkdir(parents=True)
    inventory = scan_model_files([root])
    assert inventory["paths_scanned"] == [{"path": str(root.resolve()), "exists": True, "files_scanned": 0}]
    assert inventory["model_file_count"] == 0


def test_wait_polling_logs_first_and_final_only():
    from studio import mcp_wait_aggregation as aggregation

    with aggregation._LOCK:
        aggregation._GROUPS.clear()
    assert begin_wait("job-a")[0] is True
    assert begin_wait("job-a")[0] is False
    logged, message = finish_wait("job-a", "running", '{"status":"running"}')
    assert logged is False
    logged, message = finish_wait("job-a", "completed", '{"status":"completed"}')
    assert logged is True
    assert "2 consulta(s) agrupada(s)" in message
    assert begin_wait("job-a")[0] is False
    groups = wait_aggregation_snapshot()
    assert groups[0]["count"] == 3
    assert groups[0]["suppressed_after_terminal"] == 1


def test_nohup_job_captures_pid_duration_exit_and_final_log_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    root = tmp_path / "background"
    log_path = tmp_path / "detached.log"
    env = prepare_nohup_shim(root, {**os.environ, "STUDIO_PYTHON": sys.executable})
    assert env is not None
    env["TEST_NOHUP_LOG"] = str(log_path)

    secret_token = "super-secret-token-12345"
    command = f'nohup bash -c \'echo FIRST; sleep 0.15; echo FINAL_LINE\' --token={secret_token} > "$TEST_NOHUP_LOG" 2>&1 &'
    subprocess.run(["/bin/bash", "-c", command], env=env, check=True, timeout=5)

    metadata_path = None
    deadline = time.time() + 5
    while time.time() < deadline:
        matches = list(root.glob("process-*.json"))
        if matches:
            metadata_path = matches[0]
            record = json.loads(metadata_path.read_text())
            if record.get("exit_code") is not None:
                break
        time.sleep(0.05)
    assert metadata_path is not None
    record = json.loads(metadata_path.read_text())
    assert record["status"] == "completed"
    assert record["exit_code"] == 0
    assert record["pid"] > 0
    assert record["log_path"] == str(log_path)
    assert secret_token not in json.dumps(record)

    job = RecordingJob()
    result = monitor_process(job, str(metadata_path), before_files={"files": {}}, scan_roots=[])
    assert result["exit_code"] == 0
    assert result["elapsed_seconds"] >= 0.1
    assert any("FINAL_LINE" in line for line in job.logs)
    assert secret_token not in "\n".join(job.logs)


def test_background_process_nonzero_exit_is_a_failed_job(monkeypatch):
    from studio.jobs import JobManager
    import studio.memory_manager as memory_manager

    monkeypatch.setattr(memory_manager, "flush_ram_and_vram", lambda: None)
    manager = JobManager(max_workers=1)
    job = manager.submit(
        kind="background_process", title="test detached failure",
        fn=lambda current: {"ok": False, "status": "failed", "exit_code": 137},
    )
    deadline = time.time() + 10
    while job.status in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.02)
    assert job.status == "failed"
    assert job.result["exit_code"] == 137
    assert "exit_code=137" in job.error
    manager._executor.shutdown(wait=True)
    manager._background_executor.shutdown(wait=True)


def test_session_export_contains_inventory_downloads_telemetry_and_oom_evidence():
    from studio.hardware import build_full_session_log_document

    job = {
        "id": "bg-job-1",
        "kind": "background_process",
        "title": "[MCP] proceso desacoplado PID 123",
        "status": "failed",
        "created_ts": 1,
        "elapsed_seconds": 42.5,
        "estimated_compute_credits": 0.0123,
        "result": {
            "downloaded_files": [{
                "filename": "model.safetensors", "size_gib": 5.6,
                "source": "https://huggingface.co/org/model", "path": "/content/models/model.safetensors",
                "elapsed_seconds": 42.5, "kind": "new",
            }],
        },
        "resource_telemetry": {
            "peak_ram_used_gib": 11.2, "peak_vram_used_gib": 21.4,
            "peak_process": {"name": "python", "pid": 123, "rss_gib": 9.1},
            "oom_kill_detected": True, "oom_kill_delta": 1,
            "kernel_oom_evidence": ["Memory cgroup out of memory: Killed process 123"],
            "samples": [{"ts": time.time(), "ram_used_gib": 11.2, "gpu": {"used_gib": 21.4},
                         "top_process": {"name": "python", "pid": 123, "rss_gib": 9.1}}],
        },
        "logs": [],
    }
    inventory = {
        "model_file_count": 1,
        "paths_scanned": [{"path": "/content/ComfyUI/models", "exists": True, "files_scanned": 1}],
        "models": [{"filename": "checkpoint.gguf", "path": "/content/ComfyUI/models/checkpoint.gguf",
                    "repo_id": "org/model", "size_gib": 5.6}],
    }
    _, report = build_full_session_log_document(
        jobs_list=[job], loaded_summary=[], downloaded_models=[],
        external_model_inventory=inventory,
    )
    for expected in (
        "proceso desacoplado PID 123", "checkpoint.gguf", "model.safetensors", "42.5 s",
        "11.2 GiB", "21.4 GiB", "OOM del kernel", "Killed process 123", "0.012300 u",
    ):
        assert expected in report
