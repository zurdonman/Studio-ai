"""Track shell-launched `nohup` commands as first-class Studio jobs.

A per-command PATH shim wraps only unqualified `nohup` invocations. The process
still runs in the user's VM and is never sandboxed; the wrapper exists solely to
record its PID, output destination, completion code and duration.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from studio.diagnostics import redact_secrets

_NOHUP_RE = re.compile(r"(?<![A-Za-z0-9_./-])nohup(?=\s)")


def command_uses_nohup(command: str) -> bool:
    text = command or ""
    # Only wrap an apparent background invocation; leave normal nohup CLI semantics alone.
    return bool(_NOHUP_RE.search(text) and "&" in text)


def prepare_nohup_shim(root: Path, env: dict[str, str]) -> dict[str, str] | None:
    real_nohup = subprocess.run(["/bin/sh", "-c", "command -v nohup"], capture_output=True, text=True).stdout.strip()
    if not real_nohup or not Path(real_nohup).is_file():
        return None
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    wrapper = root / "supervise-nohup.sh"
    wrapper.write_text(_WRAPPER_SCRIPT, encoding="utf-8")
    wrapper.chmod(0o700)
    shim = bin_dir / "nohup"
    shim.write_text(_SHIM_SCRIPT, encoding="utf-8")
    shim.chmod(0o700)
    updated = dict(env)
    updated["PATH"] = str(bin_dir) + os.pathsep + updated.get("PATH", os.defpath)
    updated["STUDIO_BG_ROOT"] = str(root)
    updated["STUDIO_BG_WRAPPER"] = str(wrapper)
    updated["STUDIO_REAL_NOHUP"] = real_nohup
    return updated


_SHIM_SCRIPT = r'''#!/bin/bash
set -e
root="$STUDIO_BG_ROOT"
pid="$BASHPID"
stdout_target="$(readlink "/proc/$$/fd/1" 2>/dev/null || true)"
stderr_target="$(readlink "/proc/$$/fd/2" 2>/dev/null || true)"
log_path="$stdout_target"
if [[ "$stdout_target" == pipe:* || "$stdout_target" == socket:* || -z "$stdout_target" ]]; then
  log_path="$root/nohup-${pid}.log"
  exec >>"$log_path" 2>&1
elif [[ "$stderr_target" == pipe:* || "$stderr_target" == socket:* || -z "$stderr_target" ]]; then
  exec 2>>"$log_path"
fi
meta="$root/process-${pid}.json"
"${STUDIO_PYTHON:-python3}" - "$meta" "$pid" "$log_path" "$@" <<'PY_META'
import json, os, re, shlex, sys, time
from pathlib import Path
try:
    from studio.diagnostics import redact_secrets
except Exception:
    redact_secrets = lambda text: text
args = sys.argv[4:]
command = shlex.join(args)
command = re.sub(r'(?i)(--?(?:token|secret|password|api[-_]?key|authorization|credential)(?:=|\s+))(?:"[^"]*"|\'[^\']*\'|[^\s;|&]+)', r'\1[REDACTED]', command)
command = redact_secrets(command)[:3000]
record = {"pid": int(sys.argv[2]), "log_path": redact_secrets(sys.argv[3]),
          "command": command, "started_ts": time.time(), "status": "running"}
path = Path(sys.argv[1]); temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8"); temp.replace(path)
PY_META
export STUDIO_BG_META="$meta"
exec "$STUDIO_REAL_NOHUP" /bin/bash "$STUDIO_BG_WRAPPER" "$@"
'''

_WRAPPER_SCRIPT = r'''#!/bin/bash
set +e
child=""
write_result() {
  "${STUDIO_PYTHON:-python3}" - "$STUDIO_BG_META" "$1" <<'PY_DONE'
import json, sys, time
from pathlib import Path
path = Path(sys.argv[1])
try:
    record = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    record = {"status": "metadata_error"}
code = int(sys.argv[2])
record.update(status="completed" if code == 0 else "failed", exit_code=code, finished_ts=time.time())
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8"); temp.replace(path)
PY_DONE
}
on_signal() {
  trap - TERM INT HUP
  if [[ -n "$child" ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  write_result 143
  exit 143
}
trap on_signal TERM INT HUP
"$@" &
child=$!
wait "$child"
rc=$?
write_result "$rc"
exit "$rc"
'''


def read_process_metadata(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not int(data.get("pid") or 0):
            return None
        data["command"] = redact_secrets(str(data.get("command") or ""))[:3000]
        data["log_path"] = redact_secrets(str(data.get("log_path") or ""))[:1000]
        return data
    except (OSError, ValueError, TypeError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split()
        return len(stat) < 3 or stat[2] != "Z"
    except (OSError, IndexError):
        return True


def _tail_new_log(path: str, offset: int, limit: int = 64 * 1024) -> tuple[list[str], int, bool]:
    if not path:
        return [], offset, False
    try:
        log_path = Path(path)
        size = log_path.stat().st_size
        if size < offset:
            offset = max(0, size - limit)
        with log_path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(limit)
            new_offset = stream.tell()
        text = data.decode("utf-8", "replace")
        lines = text.splitlines()
        from studio.agent_shell import _redact
        lines = [_redact(line)[:3000] for line in lines]
        return lines[-120:], new_offset, size > new_offset
    except OSError:
        return [], offset, False


def _tail_log(path: str, *, max_bytes: int = 32 * 1024) -> list[str]:
    """Read only the final bytes of a process log for the completion summary."""
    if not path:
        return []
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - max_bytes))
            data = stream.read(max_bytes).decode("utf-8", "replace")
        from studio.agent_shell import _redact
        return [_redact(line)[:3000] for line in data.splitlines()[-40:] if line.strip()]
    except OSError:
        return []


def monitor_process(
    job: Any,
    metadata_path: str,
    *,
    poll_seconds: float = 2.0,
    before_files: dict[str, Any] | None = None,
    scan_roots: list[str] | None = None,
) -> dict[str, Any]:
    """Keep the registered monitor task alive until the nohup wrapper exits."""
    path = Path(metadata_path)
    metadata = read_process_metadata(path) or {}
    pid = int(metadata.get("pid") or 0)
    command = str(metadata.get("command") or "nohup process")
    logfile = str(metadata.get("log_path") or "")
    started = float(metadata.get("started_ts") or time.time())
    offset = 0
    line_count = 0
    emitted_cap = 240
    job.log(f"Supervisando proceso desacoplado · PID {pid} · comando: {command}", step="Proceso en segundo plano")
    job.log(f"Log del proceso: {logfile or 'no detectado'}", emit_console=False)

    while True:
        if job.cancel_requested:
            # The shell-launched process may share Studio's process group; signal
            # only its wrapper PID. The wrapper forwards TERM to its direct child.
            try:
                if pid > 0:
                    os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            from studio.jobs import JobCancelledError
            raise JobCancelledError(f"Proceso en segundo plano PID {pid} cancelado desde Studio.")

        metadata = read_process_metadata(path) or metadata
        new_lines, offset, truncated = _tail_new_log(logfile, offset)
        for line in new_lines:
            if line_count >= emitted_cap:
                break
            if line:
                job.log(f"[PID {pid}] {line}", emit_console=False)
                line_count += 1
        if truncated and line_count < emitted_cap:
            job.log(f"[PID {pid}] Se limita el seguimiento del log a 64 KiB por lectura.", level="warning", emit_console=False)
            line_count += 1

        status = str(metadata.get("status") or "running")
        exit_code = metadata.get("exit_code")
        if exit_code is not None or status in {"completed", "failed"}:
            break
        if not _pid_alive(pid):
            status = "exited_unconfirmed"
            break

        elapsed = max(0.0, time.time() - started)
        job.heartbeat(step=f"PID {pid} activo · {int(elapsed)} s", speed_text=Path(logfile).name if logfile else "sin log detectado")
        time.sleep(max(0.5, poll_seconds))

    finished = float(metadata.get("finished_ts") or time.time())
    duration = round(max(0.0, finished - started), 2)
    final_log_tail = _tail_log(logfile)
    if final_log_tail:
        job.log(f"Cola final del log del proceso PID {pid} (últimas {len(final_log_tail)} líneas):", step="Cola final del log", emit_console=False)
        for line in final_log_tail:
            job.log(f"[PID {pid} · final] {line}", emit_console=False)
    exit_code = metadata.get("exit_code")
    if exit_code is None:
        final_status = "exited_unconfirmed"
        result_code = None
        level = "warning"
        job.log(f"El proceso PID {pid} terminó, pero no dejó código de salida (estado: {status}).", level=level)
    else:
        result_code = int(exit_code)
        final_status = str(metadata.get("status") or ("completed" if result_code == 0 else "failed"))
        level = "success" if result_code == 0 else "error"
        job.log(f"Proceso PID {pid} finalizado · estado={final_status} · exit_code={result_code} · duración={duration}s", level=level)

    downloads: list[dict[str, Any]] = []
    scan_after: dict[str, Any] = {}
    if before_files is not None and scan_roots:
        try:
            from studio.disk_inventory import compare_file_snapshots, snapshot_large_files
            scan_after = snapshot_large_files(scan_roots)
            downloads = compare_file_snapshots(before_files, scan_after)
            for item in downloads[:80]:
                item["size_gib"] = round(item["size_bytes"] / 1024**3, 3)
                item["elapsed_seconds"] = duration
                item["source"] = "origen no inferido; detectado por delta de disco"
                job.log(
                    f"Archivo grande de tarea: {item['filename']} · {item['size_gib']} GiB · "
                    f"{item['kind']} · {item['path']}",
                    step="Archivo descargado/detectado",
                    emit_console=False,
                )
        except Exception as exc:
            job.log(f"No se pudo comparar el disco tras el proceso: {type(exc).__name__}", level="warning", emit_console=False)

    return {
        "ok": result_code == 0,
        "pid": pid,
        "status": final_status,
        "exit_code": result_code,
        "started_ts": started,
        "finished_ts": finished,
        "elapsed_seconds": duration,
        "command": command,
        "log_path": logfile,
        "log_lines_captured": line_count,
        "downloaded_files": downloads,
        "download_scan_truncated": bool(scan_after.get("truncated")),
    }


def register_process_monitors(
    root: Path,
    shell_job_id: str,
    *,
    submit_job: Any,
    before_files: dict[str, Any] | None = None,
    scan_roots: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Create one Studio job per captured `nohup` process and return concise links."""
    registered: list[dict[str, Any]] = []
    if not root.is_dir():
        return registered
    for metadata_path in sorted(root.glob("process-*.json")):
        meta = read_process_metadata(metadata_path)
        if not meta:
            continue
        pid = int(meta["pid"])
        title = f"[MCP] Proceso en segundo plano PID {pid}: {str(meta.get('command') or 'nohup')[:100]}"
        monitor = submit_job(
            kind="background_process",
            title=title,
            dedup_key=f"background-process:{pid}",
            fn=lambda current_job, path=str(metadata_path), baseline=before_files, roots=scan_roots:
                monitor_process(current_job, path, before_files=baseline, scan_roots=roots),
        )
        registered.append({
            "job_id": monitor.id,
            "pid": pid,
            "command": meta.get("command"),
            "status": monitor.status,
            "log_path": meta.get("log_path"),
            "metadata_path": str(metadata_path),
        })
    return registered
