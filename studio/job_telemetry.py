"""Low-overhead per-job RAM/VRAM samples and best-effort kernel OOM evidence."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from studio.diagnostics import cgroup_memory_snapshot, redact_secrets

SAMPLE_INTERVAL_SECONDS = 5.0
MAX_SAMPLES_PER_JOB = 720
_OOM_RE = re.compile(r"out of memory|oom-kill|killed process", re.I)


def _top_processes(limit: int = 3) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    try:
        pids = (entry for entry in proc_root.iterdir() if entry.name.isdigit())
    except OSError:
        return entries
    for entry in pids:
        try:
            status: dict[str, str] = {}
            for line in (entry / "status").read_text(errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key in {"Name", "VmRSS"}:
                    status[key] = value.strip()
            rss_kib = int((status.get("VmRSS") or "0 kB").split()[0])
            if rss_kib <= 0:
                continue
            entries.append({
                "pid": int(entry.name),
                "name": status.get("Name", "unknown")[:80],
                "rss_gib": round(rss_kib / 1024 / 1024, 3),
            })
        except (OSError, ValueError, IndexError):
            continue
    entries.sort(key=lambda item: item["rss_gib"], reverse=True)
    return entries[:max(1, min(10, limit))]


def _gpu_memory() -> dict[str, Any] | None:
    if not __import__("shutil").which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        name, used, total = [part.strip() for part in result.stdout.splitlines()[0].split(",", 2)]
        used_mib, total_mib = int(used), int(total)
        return {
            "name": name[:120],
            "used_gib": round(used_mib / 1024, 3),
            "total_gib": round(total_mib / 1024, 3),
        }
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None


def resource_sample() -> dict[str, Any]:
    now = time.time()
    sample: dict[str, Any] = {"ts": round(now, 3)}
    cgroup = cgroup_memory_snapshot()
    if isinstance(cgroup.get("memory.current"), int):
        sample["ram_used_gib"] = round(cgroup["memory.current"] / 1024**3, 3)
        if isinstance(cgroup.get("memory.max"), int):
            sample["ram_limit_gib"] = round(cgroup["memory.max"] / 1024**3, 3)
    else:
        try:
            memory = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    memory[key] = int(value.split()[0])
            if memory.get("MemTotal") is not None and memory.get("MemAvailable") is not None:
                sample["ram_used_gib"] = round((memory["MemTotal"] - memory["MemAvailable"]) / 1024**2, 3)
                sample["ram_limit_gib"] = round(memory["MemTotal"] / 1024**2, 3)
        except (OSError, ValueError, IndexError):
            pass
    try:
        host_memory: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                host_memory[key] = int(value.split()[0])
        if "MemTotal" in host_memory and "MemAvailable" in host_memory:
            sample["system_ram_used_gib"] = round((host_memory["MemTotal"] - host_memory["MemAvailable"]) / 1024**2, 3)
            sample["system_ram_total_gib"] = round(host_memory["MemTotal"] / 1024**2, 3)
    except (OSError, ValueError, IndexError):
        pass
    gpu = _gpu_memory()
    if gpu:
        sample["gpu"] = gpu
    processes = _top_processes()
    sample["top_processes"] = processes
    if processes:
        sample["top_process"] = processes[0]
    events = cgroup.get("events") or {}
    sample["oom_kill_count"] = int(events.get("oom_kill", 0) or 0)
    return sample


def _kernel_oom_evidence() -> list[str]:
    for command in (["dmesg", "--ctime"], ["dmesg", "-T"]):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=1.5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode:
            continue
        lines = [redact_secrets(line.strip())[:500] for line in result.stdout.splitlines() if _OOM_RE.search(line)]
        return lines[-12:]
    return []


class JobResourceSampler:
    """Sample resources while a JobRecord runs; never imports a ML/CUDA framework."""

    def __init__(self, job: Any, interval: float = SAMPLE_INTERVAL_SECONDS) -> None:
        self.job = job
        self.interval = max(1.0, float(interval))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"resource-{job.id}", daemon=True)
        self._oom_baseline = 0
        self._oom_reported = False

    def start(self) -> None:
        initial = resource_sample()
        self._oom_baseline = int(initial.get("oom_kill_count", 0))
        self.job.record_resource_sample(initial)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=max(2.0, self.interval + 1.0))
        final = resource_sample()
        self.job.record_resource_sample(final)
        self._check_oom(final)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            sample = resource_sample()
            self.job.record_resource_sample(sample)
            self._check_oom(sample)

    def _check_oom(self, sample: dict[str, Any]) -> None:
        current = int(sample.get("oom_kill_count", 0))
        delta = max(0, current - self._oom_baseline)
        if delta <= 0 or self._oom_reported:
            return
        self._oom_reported = True
        evidence = _kernel_oom_evidence()
        self.job.record_oom_kill(delta, evidence)
