"""Authenticated MCP shell execution for the owner's Colab VM.

This is full command execution, not a sandbox. Callers must be authenticated by the
MCP server; outputs are bounded/redacted and processes are killed on timeout/cancel.
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from studio.jobs import JobCancelledError

MAX_COMMAND_CHARS = 20_000
MAX_TIMEOUT_SECONDS = 600
MAX_OUTPUT_BYTES = 1_000_000
_SECRET_NAME = re.compile(r"(?:TOKEN|SECRET|PASSWORD|API[_-]?KEY|CREDENTIAL|AUTH)", re.I)
_SECRET_ASSIGNMENT = re.compile(r"(?i)([A-Za-z_][A-Za-z0-9_]{0,127}(?:TOKEN|SECRET|PASSWORD|API[_-]?KEY|CREDENTIAL|AUTH)\s*=\s*)(?:['\"]?)[^\s;|&]+")
_SECRET_FLAG = re.compile(r"(?i)(--?(?:token|secret|password|api[-_]?key|authorization|credential)(?:=|\s+))(?:\"[^\"]*\"|'[^']*'|[^\s;|&]+)")
_SECRET_PATTERNS = (
    re.compile(r"\bst_mcp_[A-Za-z0-9_-]{6,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?i)([?&]token=)[^\s&]+"),
)


def validate_shell_request(command: Any, cwd: Any = None, timeout_seconds: Any = 120) -> Tuple[str, Path, int]:
    text = str(command or "")
    if not text.strip() or len(text) > MAX_COMMAND_CHARS:
        raise ValueError(f"command debe tener entre 1 y {MAX_COMMAND_CHARS} caracteres.")
    try:
        timeout = int(timeout_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timeout_seconds debe ser un entero.") from exc
    if timeout < 1 or timeout > MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds debe estar entre 1 y {MAX_TIMEOUT_SECONDS}.")
    workdir = Path(str(cwd or Path.cwd())).expanduser().resolve()
    if not workdir.exists() or not workdir.is_dir():
        raise ValueError("cwd debe ser una carpeta existente de la VM.")
    return text, workdir, timeout


def _secret_environment_values() -> Tuple[str, ...]:
    return tuple(
        secret for name, secret in os.environ.items()
        if secret and len(secret) >= 6 and _SECRET_NAME.search(name)
    )


def _redact(text: str, environment_secrets: Tuple[str, ...] | None = None) -> str:
    value = _SECRET_ASSIGNMENT.sub(lambda match: match.group(1) + "[REDACTED]", text)
    value = _SECRET_FLAG.sub(lambda match: match.group(1) + "[REDACTED]", value)
    for secret in _secret_environment_values() if environment_secrets is None else environment_secrets:
        value = value.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub(lambda match: (match.group(1) + "[REDACTED]") if match.lastindex else "[REDACTED]", value)
    return value


def _bounded_reader(pipe: Any, chunks: List[bytes], state: Dict[str, Any], job: Any, stream_name: str) -> None:
    captured = 0
    pending = bytearray()

    environment_secrets = _secret_environment_values()

    def emit(raw: bytes, partial: bool = False) -> None:
        if not raw:
            return
        if state["logged_lines"] >= 240:
            if not state.get("log_cap_noted"):
                state["log_cap_noted"] = True
                job.log(f"[{stream_name}] Se omitieron más líneas del log en vivo (límite de 240 por flujo).", level="warning")
            return
        line = _redact(raw.decode("utf-8", "replace").rstrip("\r"), environment_secrets)
        if partial:
            line += " … [línea extensa; continúa en el resultado]"
        if len(line) > 3000:
            line = line[:3000] + " … [truncada]"
        if line:
            message = f"[{stream_name}] {line}"
            job.log(message, level="warning" if stream_name == "stderr" else "info")
            state["logged_lines"] += 1

    try:
        while True:
            block = pipe.read(8192)
            if not block:
                break
            remaining = max(0, MAX_OUTPUT_BYTES - captured)
            if remaining:
                piece = block[:remaining]
                chunks.append(piece)
                captured += len(piece)
                pending.extend(piece)
                while b"\n" in pending:
                    line, _, rest = pending.partition(b"\n")
                    emit(bytes(line))
                    pending = bytearray(rest)
            if len(block) > remaining:
                state["truncated"] = True
        if pending:
            emit(bytes(pending))
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _terminate_group(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    except ProcessLookupError:
        pass


def run_shell_command(job: Any, command: str, cwd: Path, timeout_seconds: int) -> Dict[str, Any]:
    """Run a full Bash command in the Colab VM as an MCP-managed job."""
    command_hash = hashlib.sha256(command.encode("utf-8", "replace")).hexdigest()
    safe_command = _redact(command)
    if len(safe_command) > 3000:
        safe_command = safe_command[:3000] + " … [comando truncado en el log]"
    job.log(f"Shell iniciada · sha256={command_hash[:12]} · cwd={cwd} · timeout={timeout_seconds}s", step="Ejecutando Bash en VM")
    job.log(f"Comando: {safe_command}", step="Comando MCP")
    started = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=os.environ.copy(),
        shell=True,
        executable="/bin/bash",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        bufsize=0,
    )
    stdout_chunks: List[bytes] = []
    stderr_chunks: List[bytes] = []
    stdout_state: Dict[str, Any] = {"truncated": False, "logged_lines": 0}
    stderr_state: Dict[str, Any] = {"truncated": False, "logged_lines": 0}
    readers = [
        threading.Thread(target=_bounded_reader, args=(proc.stdout, stdout_chunks, stdout_state, job, "stdout"), daemon=True),
        threading.Thread(target=_bounded_reader, args=(proc.stderr, stderr_chunks, stderr_state, job, "stderr"), daemon=True),
    ]
    for reader in readers:
        reader.start()

    timed_out = False
    last_heartbeat = started
    try:
        while proc.poll() is None:
            if getattr(job, "cancel_requested", False):
                _terminate_group(proc)
                cancelled = "Comando Bash cancelado; proceso y grupo terminados."
                job.log(cancelled, level="warning", step="Cancelado")
                raise JobCancelledError(cancelled)
            elapsed = time.monotonic() - started
            if elapsed >= timeout_seconds:
                timed_out = True
                _terminate_group(proc)
                break
            if elapsed - last_heartbeat >= 5:
                job.heartbeat(step=f"Shell activa ({int(elapsed)} s)", speed_text="Comando de VM")
                last_heartbeat = elapsed
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            _terminate_group(proc)
        for reader in readers:
            reader.join(timeout=5)

    stdout = _redact(b"".join(stdout_chunks).decode("utf-8", "replace"))
    stderr = _redact(b"".join(stderr_chunks).decode("utf-8", "replace"))
    code = proc.returncode
    elapsed = round(time.monotonic() - started, 2)
    level = "success" if code == 0 and not timed_out else "warning"
    summary = f"Shell finalizada · exit_code={code} · timeout={timed_out} · {elapsed}s · stdout={len(stdout)} chars · stderr={len(stderr)} chars"
    job.log(summary, level=level, step="Shell completada" if level == "success" else "Shell finalizada con aviso")
    return {
        "ok": code == 0 and not timed_out,
        "exit_code": code,
        "timed_out": timed_out,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "command_sha256": command_hash,
        "cwd": str(cwd),
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": bool(stdout_state["truncated"]),
        "stderr_truncated": bool(stderr_state["truncated"]),
        "output_limit_bytes_per_stream": MAX_OUTPUT_BYTES,
    }
