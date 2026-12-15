import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from studio.hardware import colab_console_log, hardware_tracker

HANG_THRESHOLD_SECONDS = 30.0


def model_prepare_job_key(model_id: str, extra_lora_ids: Optional[List[str]] = None) -> str:
    """Only coalesce preparations with the same model AND adapter requirements."""
    adapters = sorted({str(lid).strip() for lid in (extra_lora_ids or []) if str(lid).strip()})
    suffix = f":loras={','.join(adapters)}" if adapters else ""
    return f"prepare:{model_id}{suffix}"


class JobCancelledError(Exception):
    """Excepción lanzada cuando el usuario cancela un trabajo."""


class JobRecord:
    def __init__(self, kind: str, title: str, dedup_key: Optional[str] = None) -> None:
        now = time.time()
        self.id: str = uuid.uuid4().hex[:10]
        self.kind: str = kind
        self.title: str = title
        self.dedup_key: Optional[str] = dedup_key
        self.status: str = "queued"  # queued | running | completed | failed | cancelled
        self.progress: float = 0.0
        self.current_step: str = "En cola..."
        self.speed_text: str = ""
        self.created_ts: float = now
        self.started_ts: Optional[float] = None
        self.finished_ts: Optional[float] = None
        self.last_heartbeat_ts: float = now
        self._last_console_hb_ts: float = 0.0
        self._last_console_hb_pct: float = -10.0
        self.logs: List[Dict[str, Any]] = []
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.cancel_requested: bool = False
        self.memory_protection: Dict[str, Any] = {}
        self.resource_telemetry: Dict[str, Any] = {
            "interval_seconds": 5,
            "samples": [],
            "peak_ram_used_gib": 0.0,
            "peak_system_ram_used_gib": 0.0,
            "peak_vram_used_gib": 0.0,
            "peak_process": None,
            "oom_kill_detected": False,
            "oom_kill_delta": 0,
            "kernel_oom_evidence": [],
        }
        self.gpu_hourly_rate: Optional[float] = None
        self.estimated_compute_credits: Optional[float] = None
        self._lock = threading.Lock()
        self.log(f"En cola: {title}", emit_console=False)

    def log(
        self,
        message: str,
        level: str = "info",
        progress: Optional[float] = None,
        step: Optional[str] = None,
        speed_text: Optional[str] = None,
        emit_console: bool = True,
    ) -> None:
        now = time.time()
        t_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")
        with self._lock:
            self.last_heartbeat_ts = now
            if progress is not None:
                clamped = max(0.0, min(100.0, float(progress)))
                self.progress = max(self.progress, clamped) if self.status == "running" else clamped
            if step is not None:
                self.current_step = step
            if speed_text is not None:
                self.speed_text = speed_text
            cur_pct = self.progress
            self._last_console_hb_ts = now
            self._last_console_hb_pct = cur_pct
            self.logs.append(
                {
                    "ts": round(now, 2),
                    "time": t_str,
                    "level": level,
                    "message": message,
                }
            )
            if len(self.logs) > 600:
                self.logs = self.logs[-600:]

        hardware_tracker.mark_activity()
        # Registro persistente: cada línea de la tarea queda en el archivo de log
        # para poder reconstruir después qué pasó dentro de la aplicación.
        try:
            from studio import app_log

            app_log.log_event(
                "job", "job_log", level=level, job_id=self.id, kind=self.kind,
                title=self.title, step=step, message=message,
            )
        except Exception:
            pass
        # Keep the live agent feed in sync with MCP-created work and VM shell output.
        # UI-originated jobs remain in their normal per-job log unless explicitly marked.
        if self.kind in {"shell", "background_process"} or self.title.startswith("[MCP]") or self.kind == "comfy_workspace":
            try:
                from studio.agent_activity import record_agent_activity

                record_agent_activity(
                    "job", "job_log", f"{self.id} · {message}", level=level, job_id=self.id
                )
            except Exception:
                pass

        if emit_console:
            icon_map = {
                "info": "🔹",
                "success": "✅",
                "warning": "⚠️",
                "error": "❌",
            }
            icon = icon_map.get(level, "🔹")
            colab_console_log(f"[{cur_pct:5.1f}%] {message}", icon=icon)

    def record_resource_sample(self, sample: Dict[str, Any]) -> None:
        with self._lock:
            samples = self.resource_telemetry["samples"]
            samples.append(dict(sample))
            if len(samples) > 720:
                del samples[: len(samples) - 720]
            ram = float(sample.get("ram_used_gib") or 0.0)
            self.resource_telemetry["peak_ram_used_gib"] = max(self.resource_telemetry["peak_ram_used_gib"], ram)
            system_ram = float(sample.get("system_ram_used_gib") or 0.0)
            self.resource_telemetry["peak_system_ram_used_gib"] = max(
                self.resource_telemetry["peak_system_ram_used_gib"], system_ram
            )
            gpu = sample.get("gpu") or {}
            vram = float(gpu.get("used_gib") or 0.0)
            self.resource_telemetry["peak_vram_used_gib"] = max(self.resource_telemetry["peak_vram_used_gib"], vram)
            top = sample.get("top_process")
            if top and float(top.get("rss_gib") or 0.0) >= float((self.resource_telemetry.get("peak_process") or {}).get("rss_gib") or 0.0):
                self.resource_telemetry["peak_process"] = dict(top)

    def record_oom_kill(self, delta: int, evidence: List[str]) -> None:
        with self._lock:
            self.resource_telemetry["oom_kill_detected"] = True
            self.resource_telemetry["oom_kill_delta"] = max(
                int(self.resource_telemetry.get("oom_kill_delta") or 0), int(delta)
            )
            self.resource_telemetry["kernel_oom_evidence"] = list(evidence or [])[-12:]
        detail = evidence[-1] if evidence else "dmesg no accesible; se detectó incremento en memory.events:oom_kill"
        self.log(
            f"El kernel registró {delta} evento(s) OOM-kill durante esta tarea. {detail}",
            level="error",
            step="Posible OOM del kernel",
        )
        try:
            from studio import app_log
            app_log.log_event(
                "job", "job_oom_kill", level="error", job_id=self.id,
                kind=self.kind, title=self.title, oom_kill_delta=delta,
                kernel_evidence=evidence[-12:],
            )
        except Exception:
            pass

    def heartbeat(
        self,
        progress: Optional[float] = None,
        step: Optional[str] = None,
        speed_text: Optional[str] = None,
    ) -> None:
        """Actualiza porcentaje y velocidad en vivo y refleja avances periódicos en la celda de Colab."""
        now = time.time()
        should_print = False
        with self._lock:
            self.last_heartbeat_ts = now
            if progress is not None:
                clamped = max(0.0, min(100.0, float(progress)))
                self.progress = max(self.progress, clamped) if self.status == "running" else clamped
            if step is not None:
                self.current_step = step
            if speed_text is not None:
                self.speed_text = speed_text

            cur_pct = self.progress
            cur_step = self.current_step
            cur_spd = self.speed_text

            if (now - self._last_console_hb_ts >= 2.5) or (abs(cur_pct - self._last_console_hb_pct) >= 5.0):
                self._last_console_hb_ts = now
                self._last_console_hb_pct = cur_pct
                should_print = True

        hardware_tracker.mark_activity()
        if should_print:
            extra = f" · {cur_spd}" if cur_spd else ""
            colab_console_log(f"[{cur_pct:5.1f}%] {cur_step}{extra}", icon="⏳")

    def check_cancelled(self) -> None:
        if self.cancel_requested:
            raise JobCancelledError("Cancelado manualmente por el usuario.")
        from studio.memory_manager import checkpoint_current_operation
        checkpoint_current_operation(job=self)

    def to_dict(
        self,
        include_logs: bool = True,
        hang_threshold: float = HANG_THRESHOLD_SECONDS,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if self.started_ts is not None:
                end_ref = self.finished_ts if self.finished_ts is not None else now
                elapsed = max(0.0, end_ref - self.started_ts)
            else:
                elapsed = 0.0

            sec_since_update = max(0.0, now - self.last_heartbeat_ts)
            possibly_hung = bool(
                self.status == "running" and sec_since_update >= hang_threshold
            )

            data: Dict[str, Any] = {
                "id": self.id,
                "kind": self.kind,
                "title": self.title,
                "dedup_key": self.dedup_key,
                "status": self.status,
                "progress": round(self.progress, 1),
                "current_step": self.current_step,
                "speed_text": self.speed_text,
                "created_ts": round(self.created_ts, 2),
                "started_ts": round(self.started_ts, 2) if self.started_ts else None,
                "finished_ts": round(self.finished_ts, 2) if self.finished_ts else None,
                "elapsed_seconds": round(elapsed, 1),
                "seconds_since_update": round(sec_since_update, 1),
                "possibly_hung": possibly_hung,
                "hang_warning": (
                    f"Posible cuelgue: este proceso lleva {int(sec_since_update)} s sin emitir actividad."
                    if possibly_hung
                    else None
                ),
                "cancel_requested": self.cancel_requested,
                "memory_protection": dict(self.memory_protection),
                "resource_telemetry": {
                    **{key: value for key, value in self.resource_telemetry.items() if key != "samples"},
                    "samples": [dict(sample) for sample in self.resource_telemetry.get("samples", [])[-120:]],
                },
                "gpu_hourly_rate": self.gpu_hourly_rate,
                "estimated_compute_credits": self.estimated_compute_credits,
                "result": self.result,
                "error": self.error,
                "log_count": len(self.logs),
            }
            if include_logs:
                data["logs"] = list(self.logs)
            return data


class JobManager:
    def __init__(self, max_workers: int = 3) -> None:
        self._jobs: Dict[str, JobRecord] = {}
        self._order: List[str] = []
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="studio-job"
        )
        # Detached process monitors can outlive a generation job for hours. Keep
        # them off the scarce worker pool so they cannot starve user-facing work.
        self._background_executor = ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="studio-background-monitor"
        )

    def submit(
        self,
        kind: str,
        title: str,
        fn: Callable[[JobRecord], Dict[str, Any]],
        dedup_key: Optional[str] = None,
    ) -> JobRecord:
        with self._lock:
            if dedup_key:
                for jid in self._order:
                    existing = self._jobs.get(jid)
                    if (
                        existing is not None
                        and existing.dedup_key == dedup_key
                        and existing.status in ("queued", "running")
                        and not existing.cancel_requested
                    ):
                        return existing
            job = JobRecord(kind=kind, title=title, dedup_key=dedup_key)
            self._jobs[job.id] = job
            self._order.insert(0, job.id)
            if len(self._order) > 500:
                old_id = self._order.pop()
                self._jobs.pop(old_id, None)

        def _runner() -> None:
            job.status = "running"
            job.started_ts = time.time()
            resource_sampler = None
            colab_console_log(f"═══ INICIO DE TAREA ({job.id}): {title} ═══", icon="🚀")
            job.log(f"Iniciando: {title}", progress=1.0, step="Iniciando...", emit_console=False)
            try:
                from studio import app_log

                app_log.log_event("job", "job_start", job_id=job.id, kind=job.kind, title=title)
            except Exception:
                pass
            try:
                job.check_cancelled()
                try:
                    from studio.job_telemetry import JobResourceSampler
                    resource_sampler = JobResourceSampler(job)
                    resource_sampler.start()
                except Exception:
                    resource_sampler = None
                res = fn(job)
                job.check_cancelled()
                job.result = res or {}
                background_failed = bool(
                    job.kind == "background_process"
                    and isinstance(job.result, dict)
                    and job.result.get("ok") is False
                )
                job.status = "failed" if background_failed else "completed"
                if background_failed:
                    job.error = (
                        f"Proceso en segundo plano terminó con exit_code={job.result.get('exit_code')} "
                        f"(estado={job.result.get('status')})."
                    )
                job.finished_ts = time.time()
                dt = round(job.finished_ts - (job.started_ts or job.finished_ts), 1)
                job.speed_text = f"Completado en {dt}s" if not background_failed else "Proceso fallido"
                job.log(
                    (f"Proceso de fondo finalizado con error en {dt}s: {job.error}" if background_failed
                     else f"Completado y verificado en {dt}s: {title}"),
                    level="error" if background_failed else "success",
                    progress=100.0,
                    step="Proceso en segundo plano fallido" if background_failed else "Completado (100%)",
                )
                try:
                    from studio import app_log

                    app_log.log_event("job", "job_error" if background_failed else "job_done",
                                      level="error" if background_failed else "success",
                                      job_id=job.id, kind=job.kind, title=title,
                                      duration_seconds=dt, result=job.result,
                                      error=job.error if background_failed else None)
                except Exception:
                    pass
            except JobCancelledError as ce:
                job.status = "cancelled"
                job.finished_ts = time.time()
                job.error = str(ce)
                job.speed_text = ""
                job.log(str(ce), level="warning", step="Cancelado")
                try:
                    from studio import app_log

                    app_log.log_event("job", "job_cancelled", level="warning",
                                      job_id=job.id, kind=job.kind, title=title)
                except Exception:
                    pass
            except Exception as exc:
                job.status = "failed"
                job.finished_ts = time.time()
                job.error = str(exc)
                job.speed_text = ""
                tb_last = traceback.format_exc().strip().splitlines()[-4:]
                step = "Protección de memoria" if job.memory_protection.get("action") == "safety_stop" else "Error"
                job.log(f"Error en «{title}»: {exc}", level="error", step=step)
                for ln in tb_last:
                    job.log(ln, level="error")
                try:
                    from studio import app_log

                    app_log.log_exception("job", "job_error", exc, job_id=job.id,
                                          kind=job.kind, title=title)
                except Exception:
                    pass
            finally:
                if resource_sampler is not None:
                    try:
                        resource_sampler.stop()
                    except Exception:
                        pass
                try:
                    elapsed = max(0.0, (job.finished_ts or time.time()) - (job.started_ts or time.time()))
                    snap = hardware_tracker.get_snapshot(active_jobs_count=self.active_count())
                    job.gpu_hourly_rate = float((snap.get("credits") or {}).get("hourly_rate") or 0.0)
                    job.estimated_compute_credits = round(elapsed * job.gpu_hourly_rate / 3600.0, 6)
                    from studio import app_log
                    app_log.log_event(
                        "job", "job_cost_estimate", job_id=job.id, kind=job.kind, title=job.title,
                        duration_seconds=round(elapsed, 3), gpu_hourly_rate=job.gpu_hourly_rate,
                        estimated_compute_credits=job.estimated_compute_credits,
                        is_estimate=True,
                    )
                except Exception:
                    pass
                if job.status in ("failed", "cancelled"):
                    from studio.memory_manager import flush_ram_and_vram
                    flush_ram_and_vram()

        executor = self._background_executor if kind == "background_process" else self._executor
        executor.submit(_runner)
        return job

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Optional[JobRecord]:
        job = self.get(job_id)
        if not job:
            return None
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
            job.finished_ts = time.time()
            job.log("Cancelado antes de iniciar.", level="warning", step="Cancelado")
        else:
            job.log("Solicitud de cancelación enviada por el usuario...", level="warning")
        return job

    def list_jobs(self, limit: int = 30, include_logs: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(self._order[:limit])
            records = [self._jobs[jid] for jid in ids if jid in self._jobs]
        return [r.to_dict(include_logs=include_logs) for r in records]

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if j.status in ("queued", "running")
            )


job_manager = JobManager()
