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
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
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


def _download_source_hints(command: str) -> List[str]:
    hints: List[str] = []
    safe = _redact(command)
    for token in safe.replace("\"", " ").replace("'", " ").split():
        if token.startswith(("https://", "http://")):
            raw_url = token.rstrip(",;)]}")
            try:
                parsed = urlsplit(raw_url)
                host = parsed.hostname or ""
                if parsed.port:
                    host = f"{host}:{parsed.port}"
                # Query, fragment and userinfo can carry signed URLs or tokens.
                value = urlunsplit((parsed.scheme, host, parsed.path, "", ""))
            except ValueError:
                value = ""
            if value and value not in hints:
                hints.append(value[:500])
    for marker in ("hf_hub_download", "model_info"):
        cursor = 0
        while len(hints) < 12:
            idx = safe.find(marker, cursor)
            if idx < 0:
                break
            cursor = idx + len(marker)
            tail = safe[cursor:cursor + 1200]
            quotes = [pos for pos in (tail.find("\""), tail.find("'")) if pos >= 0]
            if not quotes:
                continue
            quote_pos = min(quotes)
            quote = tail[quote_pos]
            end = tail.find(quote, quote_pos + 1)
            if end < 0:
                continue
            value = tail[quote_pos + 1:end].strip()
            if "/" in value and value not in hints:
                hints.append(value[:300])
    return hints[:12]


def run_shell_command(job: Any, command: str, cwd: Path, timeout_seconds: int) -> Dict[str, Any]:
    """Run a full Bash command in the Colab VM as an MCP-managed job."""
    command_hash = hashlib.sha256(command.encode("utf-8", "replace")).hexdigest()
    safe_command = _redact(command)
    if len(safe_command) > 3000:
        safe_command = safe_command[:3000] + " … [comando truncado en el log]"
    job.log(f"Shell iniciada · sha256={command_hash[:12]} · cwd={cwd} · timeout={timeout_seconds}s", step="Ejecutando Bash en VM")
    job.log(f"Comando: {safe_command}", step="Comando MCP")
    started = time.monotonic()
    from studio.disk_inventory import compare_file_snapshots, download_scan_roots, snapshot_large_files
    scan_roots = download_scan_roots(cwd)
    before_files = snapshot_large_files(scan_roots)
    background_root = None
    child_env = os.environ.copy()
    try:
        from studio.background_processes import command_uses_nohup, prepare_nohup_shim
        if command_uses_nohup(command):
            from studio.config import DATA_ROOT
            background_root = DATA_ROOT / "state" / "background_jobs" / f"shell-{job.id}"
            package_root = str(Path(__file__).resolve().parent.parent)
            child_env["STUDIO_PYTHON"] = sys.executable
            child_env["PYTHONPATH"] = package_root + os.pathsep + child_env.get("PYTHONPATH", "")
            child_env = prepare_nohup_shim(background_root, child_env) or child_env
    except Exception as exc:
        job.log(f"No se pudo preparar el seguimiento nohup: {type(exc).__name__}", level="warning")
        background_root = None
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=child_env,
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
    downloads: List[Dict[str, Any]] = []
    download_scan_truncated = bool(before_files.get("truncated"))
    try:
        after_files = snapshot_large_files(scan_roots)
        download_scan_truncated = download_scan_truncated or bool(after_files.get("truncated"))
        downloads = compare_file_snapshots(before_files, after_files)
        source_hints = _download_source_hints(command)
        for item in downloads[:80]:
            item["size_gib"] = round(item["size_bytes"] / 1024**3, 3)
            item["elapsed_seconds"] = elapsed
            item["source"] = ", ".join(source_hints) if source_hints else "origen no inferido; detectado por delta de disco"
            job.log(
                f"Archivo grande detectado: {item['filename']} · {item['size_gib']} GiB · "
                f"{item['kind']} · origen {item['source']} · {item['path']}",
                step="Descarga/archivo detectado",
                emit_console=False,
            )
        if download_scan_truncated:
            job.log("El escaneo de cambios de disco alcanzó su límite; la lista de archivos puede ser parcial.", level="warning", emit_console=False)
    except Exception as exc:
        download_scan_truncated = True
        job.log(f"No se pudo comparar el disco antes/después: {type(exc).__name__}", level="warning", emit_console=False)

    background_processes: List[Dict[str, Any]] = []
    if background_root is not None:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and not list(background_root.glob("process-*.json")):
            time.sleep(0.025)
        try:
            from studio.background_processes import register_process_monitors
            from studio.jobs import job_manager
            background_processes = register_process_monitors(
                background_root,
                job.id,
                submit_job=job_manager.submit,
                before_files=before_files,
                scan_roots=[str(path) for path in scan_roots],
            )
            for tracked in background_processes:
                job.log(
                    f"Proceso desacoplado registrado como tarea {tracked['job_id']} · PID {tracked['pid']} · "
                    f"{tracked.get('status')} · log={tracked.get('log_path') or 'no detectado'}",
                    step="Proceso en segundo plano",
                    emit_console=False,
                )
        except Exception as exc:
            job.log(f"No se pudieron registrar procesos nohup: {type(exc).__name__}", level="warning", emit_console=False)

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
        "downloaded_files": downloads[:80],
        "download_scan_truncated": download_scan_truncated,
        "background_processes": background_processes,
    }
