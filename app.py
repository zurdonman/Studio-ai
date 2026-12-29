import base64
import hashlib
import io
import json
import mimetypes
import os
import re
import shutil

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import threading
import time
import uuid
import zipfile
from datetime import datetime
from contextlib import asynccontextmanager

import requests
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from studio.engines.models_3d import MODELS_OUT_DIR
from studio.engines.scene_jobs import WORLDS_OUT_DIR
from studio.catalog import (
    COLAB_GPU_PROFILES,
    catalog_manager,
    resolve_gpu_profile,
    search_huggingface_live,
)
from studio.compat_patches import apply_runtime_compatibility_patches
from studio.uploads import (
    DEFAULT_CHUNK_BYTES,
    MAX_CHUNK_BYTES,
    MAX_UPLOAD_BYTES,
    UPLOAD_SESSION_TTL_SECONDS,
    clean_expired_sessions,
    commit_staged_upload,
    read_session_metadata,
    session_paths,
    session_root,
    validate_expected_sha256,
)
from studio.config import (
    AUDIO_OUT_DIR,
    DATA_ROOT,
    IMAGES_OUT_DIR,
    MONTAGES_OUT_DIR,
    TEMP_DIR,
    UPLOADS_DIR,
    VIDEOS_OUT_DIR,
    ensure_directories,
)
from studio.engines.audio_studio_engine import (
    AMBIENCE_PRESETS,
    audio_studio_engine,
    mix_and_master_media,
)
from studio.engines.coherence_engine import (
    load_coherence_vlm_into_memory,
    run_coherence_analysis,
)
from studio.engines.ffmpeg_utils import (
    probe_media_info,
    render_montage_mp4,
    verify_image_file,
)
from studio.engines.higgsfield_engine import (
    HIGGSFIELD_MOTIONS,
    build_character_appearance_from_traits,
    character_vault,
    compile_cinema_prompt,
    get_higgsfield_catalog_payload,
    render_higgsfield_cpu_motion_clip,
    run_higgsfield_scene_director,
    smart_clip_and_reframe_video,
)
from studio.engines.image_engine import (
    generate_or_edit_image,
    load_image_model_into_memory,
    process_image_cpu_ffmpeg_only,
)
from studio.engines.lipsync_engine import lipsync_engine
from studio.engines.tts_engine import (
    EDGE_TTS_VOICES,
    load_tts_model_into_memory,
    synthesize_voice,
)
from studio.engines.video_engine import (
    generate_video_clip,
    load_video_model_into_memory,
)
from studio.hardware import (
    enforce_idle_shutdown,
    build_full_session_log_document,
    colab_console_log,
    hardware_tracker,
    query_gpu_info,
    request_colab_shutdown,
)
from studio import runtime_flags
from studio import drive_storage, drive_agent_channel, comfy_workspace
from studio.mcp_preferences import get_preferences, pending_questions, set_preferences
from studio.jobs import job_manager, model_prepare_job_key
from studio.mcp_server import mcp_router
from studio.memory_manager import memory_manager
from studio.model_discovery import model_discovery
from studio.model_compatibility import assessment_context, assess_definition
from studio.model_recipes import image_defaults
from studio.model_oracle import recommend_pipeline

apply_runtime_compatibility_patches()
ensure_directories()

STATIC_DIR = Path(__file__).resolve().parent / "studio" / "static"

@asynccontextmanager
async def studio_lifespan(_app: FastAPI):
    try:
        clean_expired_sessions()
    except Exception:
        pass
    model_discovery.start()
    memory_manager.start()
    drive_agent_channel.start_worker()
    drive_storage.start_worker({
        "images": IMAGES_OUT_DIR,
        "videos": VIDEOS_OUT_DIR,
        "audio": AUDIO_OUT_DIR,
        "montages": MONTAGES_OUT_DIR,
        "3d": MODELS_OUT_DIR,
        "worlds": WORLDS_OUT_DIR,
    }, is_busy=lambda: job_manager.active_count() > 0)
    # Canal de control por GitHub: puede tardar (Colab Secrets puede pedir permisos),
    # así que se hace en un hilo y NUNCA bloquea el arranque ni la interfaz.
    def _start_channel() -> None:
        try:
            from studio import github_channel_service as _channel

            _channel.load_saved_token()  # una sola lectura, cacheada
            _channel.autostart_if_possible(mcp_token=os.environ.get("STUDIO_MCP_TOKEN", ""))
        except Exception:
            pass

    threading.Thread(target=_start_channel, name="channel-boot", daemon=True).start()
    try:
        yield
    finally:
        comfy_workspace.stop()
        drive_agent_channel.stop_worker()
        drive_storage.stop_worker()
        model_discovery.stop()
        memory_manager.stop()
        memory_manager.unload_by_model_id("ltx-2.3-distilled-gguf-q4-experimental")
        from studio.engines.ltx25_gguf import MODELS as LTX25_MODELS
        for model_id in LTX25_MODELS:
            memory_manager.unload_by_model_id(model_id)


app = FastAPI(
    lifespan=studio_lifespan,
    title="Studio IA",
    description="Estudio generativo personal de Imagen, Vídeo, Voz y Montaje para Google Colab",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(mcp_router)


@app.middleware("http")
async def _log_every_request(request: Request, call_next):
    """Registra cada petición HTTP en el log detallado (método, ruta, estado, duración)."""
    started = time.time()
    try:
        response = await call_next(request)
    except Exception as exc:
        from studio import app_log

        app_log.log_event("api", "request_error", level="error", method=request.method,
                          path=str(request.url.path), error_type=type(exc).__name__,
                          error=str(exc))
        raise
    duration_ms = round((time.time() - started) * 1000, 1)
    request_path = str(request.url.path)
    # MCP JSON-RPC calls have structured tool/protocol events; don't double-log
    # every POST /mcp poll here (notably repeated studio_wait_for_job calls).
    if request_path.startswith(("/api", "/mcp")) and not (request_path == "/mcp" and request.method == "POST"):
        from studio import app_log

        app_log.log_event("api", "request", method=request.method, path=str(request.url.path),
                          status=response.status_code, duration_ms=duration_ms,
                          is_slow=duration_ms > 5000)
    return response


# ==================== AUTENTICACIÓN DE ACCESO A LA INTERFAZ ====================
# La URL del túnel no es un secreto: quien la conoce no debe ver la interfaz
# ni poder copiar la configuración MCP. Si el lanzador fijó
# STUDIO_ACCESS_TOKEN (se imprime solo en la terminal que lanza Studio),
# todo exige sesión válida o ese token, excepto la pantalla de acceso y las
# rutas MCP, que ya exigen su propio token (STUDIO_MCP_TOKEN).

_LOGIN_HTML = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Studio IA — Acceso</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;display:flex;
min-height:100vh;align-items:center;justify-content:center;margin:0}
main{max-width:22rem;width:90%}input,button{width:100%;padding:.7rem;margin:.4rem 0;
border-radius:.5rem;border:1px solid #444;background:#1c1c1c;color:#eee;box-sizing:border-box}
button{background:#2b6cb0;border:0;cursor:pointer}#err{color:#f88;min-height:1.2em}</style>
</head><body><main>
<h1>Studio IA</h1>
<p>Pega el token de acceso que se imprimió en la terminal que lanzó Studio.</p>
<form id="f"><input id="t" type="password" autocomplete="current-password"
placeholder="Token de acceso" autofocus>
<button type="submit">Entrar</button><p id="err"></p></form>
<script>
document.getElementById('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const err = document.getElementById('err');
  err.textContent = '';
  try {
    const r = await fetch('/api/login', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({token: document.getElementById('t').value.trim()})});
    if (r.ok) { location.href = '/'; return; }
    err.textContent = r.status === 429
      ? 'Demasiados intentos fallidos. Espera unos minutos.'
      : 'Token incorrecto.';
  } catch (_) { err.textContent = 'No se pudo conectar.'; }
});
</script></main></body></html>"""


def _is_mcp_self_authenticated_path(path: str) -> bool:
    # /mcp y subrutas exigen STUDIO_MCP_TOKEN en su propio handler
    # (bridge.py sin token no incrusta credenciales; arena/emparejar son
    # públicas por diseño y no entregan credenciales de esta instancia).
    return path == "/mcp" or path.startswith("/mcp/")


@app.middleware("http")
async def _require_access_auth(request: Request, call_next):
    from studio import access_auth

    if not access_auth.access_auth_enabled():
        return await call_next(request)
    path = str(request.url.path)
    if path in ("/login", "/api/login") or _is_mcp_self_authenticated_path(path):
        return await call_next(request)
    if access_auth.request_is_authenticated(request):
        return await call_next(request)
    accept = (request.headers.get("accept") or "").lower()
    if request.method == "GET" and (path == "/" or "text/html" in accept):
        return HTMLResponse(_LOGIN_HTML, status_code=401)
    return JSONResponse(
        {"ok": False, "detail": "Acceso no autorizado. Pega el token de acceso impreso en la terminal que lanzó Studio."},
        status_code=401,
    )


@app.get("/login")
def serve_login(request: Request):
    from studio import access_auth

    if not access_auth.access_auth_enabled() or access_auth.request_is_authenticated(request):
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(_LOGIN_HTML)


@app.post("/api/login")
async def api_login(request: Request):
    from studio import access_auth

    if not access_auth.access_auth_enabled():
        return {"ok": True, "access_auth_enabled": False}
    ip = access_auth.client_ip(request)
    remaining = access_auth.blocked_seconds_remaining(ip)
    if remaining > 0:
        return JSONResponse(
            {"ok": False, "detail": "Demasiados intentos fallidos. Espera unos minutos."},
            status_code=429,
            headers={"Retry-After": str(remaining)},
        )
    provided = ""
    try:
        body = await request.json()
        if isinstance(body, dict):
            provided = str(body.get("token") or "")
    except Exception:
        try:
            form = await request.form()
            provided = str(form.get("token") or "")
        except Exception:
            provided = ""
    if not access_auth.verify_access_token(provided):
        access_auth.record_login_attempt(ip, success=False)
        return JSONResponse({"ok": False, "detail": "Token incorrecto."}, status_code=401)
    access_auth.record_login_attempt(ip, success=True)
    response = JSONResponse({"ok": True})
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
    response.set_cookie(
        access_auth.COOKIE_NAME,
        access_auth.make_session_cookie_value(),
        max_age=access_auth.SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=proto == "https",
        path="/",
    )
    return response


@app.get("/api/access/status")
def api_access_status() -> Dict[str, Any]:
    """Quién se ha conectado o ha intentado entrar (solo con sesión válida)."""
    from studio import access_auth

    return access_auth.status_snapshot()


# Registro persistente: arranque de la aplicación con el contexto del entorno.
try:
    from studio import app_log as _app_log

    _app_log.log_event("app", "startup", message="Aplicación Studio IA iniciada", **_app_log.snapshot_summary())
except Exception:
    pass


@app.get("/api/logs/tail")
def api_logs_tail(lines: int = 400) -> Dict[str, Any]:
    """Últimas líneas del registro detallado persistente, para copiar y pegar."""
    from studio import app_log

    lines = max(10, min(int(lines), 4000))
    return {"ok": True, "path": str(app_log.log_path()), "lines": app_log.tail(lines)}


@app.get("/api/agent/activity")
def api_agent_activity(request: Request, after: int = 0, limit: int = 300) -> Dict[str, Any]:
    """Cursor-based live feed of MCP actions, shell output and their results for the UI."""
    from fastapi import HTTPException
    from studio.agent_activity import get_agent_activity
    from studio.mcp_server import _caller_is_trusted

    if not _caller_is_trusted(request):
        raise HTTPException(status_code=403, detail="La actividad del agente solo está disponible para la UI local autenticada.")
    return get_agent_activity(after_id=after, limit=limit)


@app.get("/api/logs/download")
def api_logs_download():
    """Descarga el archivo de registro completo para adjuntarlo en un reporte."""
    from studio import app_log
    from fastapi.responses import FileResponse

    if not app_log.log_path().exists():
        return {"ok": False, "detail": "El registro todavía está vacío."}
    return FileResponse(str(app_log.log_path()), media_type="text/plain",
                        filename="studio_app.log")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/media", StaticFiles(directory=str(DATA_ROOT)), name="media")

_export_tracker = {"last_export_ts": 0.0}


# ==================== ESQUEMAS DE PETICIÓN ====================


class CreditsConfigReq(BaseModel):
    initial_credits: Optional[float] = None
    hourly_rate: Optional[float] = None
    use_auto_gpu_rate: bool = False
    reset_session_spent: bool = False
    idle_alert_minutes: Optional[int] = None
    idle_autoshutdown_minutes: Optional[int] = None


class HfTokenReq(BaseModel):
    token: str = ""


class CustomModelReq(BaseModel):
    name: str
    repo_id: str
    category: str = "lora"
    filename: Optional[str] = None
    estimated_gb: float = 1.0
    min_vram_gb: Optional[float] = None
    adapter_name: Optional[str] = None


class DiscoverySettingsReq(BaseModel):
    auto_refresh: bool
    interval_minutes: int = Field(default=360, ge=15, le=1440)


class DiscoveryRefreshReq(BaseModel):
    query: str = Field(default="", max_length=160)
    category: str = "all"
    sort: str = "downloads"


class MemoryLoadReq(BaseModel):
    model_id: str
    auto_download: bool = False
    extra_lora_ids: List[str] = Field(default_factory=list)


class MemoryUnloadReq(BaseModel):
    target: str = "all"  # "all" o un model_id concreto


class MaskUploadReq(BaseModel):
    data_url: str


class UploadInitReq(BaseModel):
    filename: str
    total_size: int
    chunk_size: Optional[int] = None
    expected_sha256: Optional[str] = None
    content_type: Optional[str] = None


class ImageGenReq(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    model_id: Optional[str] = None
    base_image_rel: Optional[str] = None
    reference_rels: List[str] = Field(default_factory=list)
    mask_image_rel: Optional[str] = None
    width: int = 1024
    height: int = 1024
    steps: int = 4
    guidance_scale: float = 4.0
    seed: int = 0
    use_lightning_lora: bool = True
    use_nsfw_lora: bool = False
    nsfw_lora_weight: float = 1.0
    custom_lora_ids: List[str] = Field(default_factory=list)
    lora_scales: Dict[str, float] = Field(default_factory=dict)
    use_ffmpeg_bt709: bool = True
    mask_feather_px: int = 8
    cpu_bt709_only: bool = False
    use_official_defaults: bool = False


class VideoGenReq(BaseModel):
    mode: str = "ai"  # "ai" | "ffmpeg_motion"
    video_submode: str = "auto"  # "auto" | "t2v" | "i2v" | "flf2v"
    model_id: Optional[str] = None
    video_lora_id: Optional[str] = None
    video_lora_scale: float = 1.0
    extra_video_lora_ids: List[str] = Field(default_factory=list)
    extra_video_lora_scales: Dict[str, float] = Field(default_factory=dict)
    prompt: str = ""
    negative_prompt: str = ""
    image_rel: Optional[str] = None
    end_image_rel: Optional[str] = None
    audio_rel: Optional[str] = None
    reference_voice_rel: Optional[str] = None  # Reserved for ID-LoRA; not the muxed soundtrack.
    width: int = 1280
    height: int = 704
    duration_sec: float = 5.0
    fps: int = 24
    steps: int = 45
    guidance_scale: Optional[float] = None
    seed: int = 0
    motion_style: str = "zoom_in"


class TTSGenReq(BaseModel):
    text: str
    engine_id: str = "edge-tts-cloud"
    voice_id: str = "es-ES-AlvaroNeural"
    rate_pct: int = 0
    pitch_hz: int = 0


class MontageShotItem(BaseModel):
    media_rel: str
    duration: float = 3.5
    motion: str = "none"
    audio_rel: Optional[str] = None
    fit_to_audio: bool = True


class MontageRenderReq(BaseModel):
    title: str = "montaje_final"
    items: List[MontageShotItem]
    width: int = 1280
    height: int = 720
    fps: int = 24
    global_audio_rel: Optional[str] = None
    global_audio_volume: float = 0.30
    fade_seconds: float = 0.20


# ==================== UTILIDADES INTERNAS ====================


def _resolve_media_rel(rel: Optional[str]) -> Optional[Path]:
    if not rel:
        return None
    cleaned = rel.strip()
    if cleaned.startswith("/media/"):
        cleaned = cleaned[len("/media/") :]
    cleaned = cleaned.lstrip("/")
    candidate = (DATA_ROOT / cleaned).resolve()
    root_resolved = DATA_ROOT.resolve()
    if root_resolved not in candidate.parents and candidate != root_resolved:
        raise HTTPException(status_code=400, detail="Ruta de archivo fuera del directorio de trabajo.")
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Archivo no encontrado: {cleaned}")
    return candidate


def _count_unexported_outputs() -> int:
    last_ts = _export_tracker["last_export_ts"]
    folders = {
        "images": IMAGES_OUT_DIR,
        "videos": VIDEOS_OUT_DIR,
        "audio": AUDIO_OUT_DIR,
        "montages": MONTAGES_OUT_DIR,
        "3d": MODELS_OUT_DIR,
        "worlds": WORLDS_OUT_DIR,
    }
    drive_verified = drive_storage.verified_output_keys(folders)
    count = 0
    for category, folder in folders.items():
        if not folder.exists():
            continue
        for fp in folder.iterdir():
            if fp.is_file() and fp.suffix.lower() != ".json" and fp.stat().st_mtime > last_ts:
                if f"{category}/{fp.name}" not in drive_verified:
                    count += 1
    return count


def _collect_assets() -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {
        "uploads": [],
        "images": [],
        "videos": [],
        "audio": [],
        "montages": [],
        "models3d": [],
        "worlds": [],
    }

    if UPLOADS_DIR.exists():
        files = sorted(
            [f for f in UPLOADS_DIR.iterdir() if f.is_file() and not f.name.startswith("mask_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for fp in files:
            ext = fp.suffix.lower()
            atype = (
                "image" if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
                else "video" if ext in (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg")
                else "audio" if ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff")
                else "file"
            )
            result["uploads"].append(
                {
                    "id": fp.stem,
                    "filename": fp.name,
                    "rel_path": f"uploads/{fp.name}",
                    "media_url": f"/media/uploads/{fp.name}",
                    "type": atype,
                    "size_kb": round(fp.stat().st_size / 1024, 1),
                    "created_at": datetime.fromtimestamp(fp.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )

    mapping = [
        ("images", IMAGES_OUT_DIR, "outputs/images", "image"),
        ("videos", VIDEOS_OUT_DIR, "outputs/videos", "video"),
        ("audio", AUDIO_OUT_DIR, "outputs/audio", "audio"),
        ("montages", MONTAGES_OUT_DIR, "outputs/montages", "video"),
        ("models3d", MODELS_OUT_DIR, "outputs/3d", "3d"),
        ("worlds", WORLDS_OUT_DIR, "outputs/worlds", "world"),
    ]
    for key, folder, rel_prefix, default_type in mapping:
        if not folder.exists():
            continue
        media_files = sorted(
            [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() != ".json"],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for fp in media_files:
            meta_file = folder / f"{fp.stem}.json"
            meta: Dict[str, Any] = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            result[key].append(
                {
                    **meta,
                    "id": fp.stem,
                    "filename": fp.name,
                    "rel_path": f"{rel_prefix}/{fp.name}",
                    "media_url": f"/media/{rel_prefix}/{fp.name}",
                    "type": meta.get("type", default_type),
                    "size_kb": round(fp.stat().st_size / 1024, 1),
                }
            )
    return result


# ==================== RUTAS PRINCIPALES ====================


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    active_cnt = job_manager.active_count()
    hw = hardware_tracker.get_snapshot(active_jobs_count=active_cnt)
    jobs = job_manager.list_jobs(limit=25, include_logs=True)
    payload = {
        "hardware": hw,
        "memory": {
            "loaded_slots": memory_manager.status_summary(),
            "loaded_ids": memory_manager.loaded_model_ids(),
            "guardian": memory_manager.guardian_status(),
        },
        "jobs": jobs,
        "active_jobs_count": active_cnt,
        "unexported_outputs_count": _count_unexported_outputs(),
        "hf_auth": catalog_manager.hf_auth_status(),
        "runtime": runtime_flags.snapshot(),
    }
    # Red de seguridad: si nadie usa la GPU mucho tiempo, se apaga sola (configurable).
    try:
        enforce_idle_shutdown(hardware_tracker, active_cnt)
    except Exception:
        pass
    return payload


@app.get("/api/runtime/status")
def api_runtime_status() -> Dict[str, Any]:
    """Whether this process reloaded GPU frameworks for the compatibility patches."""
    runtime_flags.set_server_pid(os.getpid())
    return {"ok": True, **runtime_flags.snapshot()}


@app.get("/api/preferences")
def api_get_preferences() -> Dict[str, Any]:
    return {"ok": True, "preferences": get_preferences(), "pending_questions": pending_questions()}


@app.post("/api/preferences")
def api_set_preferences(req: Dict[str, Any]) -> Dict[str, Any]:
    saved = set_preferences(req if isinstance(req, dict) else {})
    return {"ok": True, "preferences": saved, "pending_questions": pending_questions()}


@app.get("/api/drive/status")
def api_drive_status() -> Dict[str, Any]:
    return drive_storage.get_status()


@app.get("/api/drive/agent/status")
def api_drive_agent_status() -> Dict[str, Any]:
    return drive_agent_channel.get_status()


@app.post("/api/drive/agent/enabled")
def api_drive_agent_enabled(req: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return drive_agent_channel.set_enabled(bool(req.get("enabled", False)))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/drive/mount")
def api_drive_mount() -> Dict[str, Any]:
    try:
        return drive_storage.request_mount()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/drive/folders")
def api_drive_folders(path: str = "") -> Dict[str, Any]:
    try:
        return drive_storage.list_folders(path)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/drive/folders")
def api_drive_create_folder(req: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return drive_storage.create_folder(str(req.get("parent", "")), str(req.get("name", "")))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/drive/settings")
def api_drive_settings(req: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return drive_storage.configure(str(req.get("folder", "")), bool(req.get("auto_sync", False)))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/drive/sync")
def api_drive_sync() -> Dict[str, Any]:
    try:
        return drive_storage.request_sync()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/comfy/status")
def api_comfy_status() -> Dict[str, Any]:
    return comfy_workspace.get_status(include_ui_url=True)


@app.post("/api/comfy/start")
def api_comfy_start() -> Dict[str, Any]:
    return comfy_workspace.start_job()


@app.post("/api/comfy/stop")
def api_comfy_stop() -> Dict[str, Any]:
    return comfy_workspace.stop()


@app.get("/api/comfy/nodes")
def api_comfy_nodes(query: str = "", limit: int = 40, offset: int = 0) -> Dict[str, Any]:
    try:
        return comfy_workspace.search_nodes(query, limit, offset)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"ComfyUI no responde: {exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/comfy/graph")
def api_comfy_graph(req: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return comfy_workspace.run_graph(req.get("graph"), str(req.get("client_id") or "studio-ui"))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"ComfyUI no responde: {exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/comfy/history/{prompt_id}")
def api_comfy_history(prompt_id: str) -> Dict[str, Any]:
    try:
        return comfy_workspace.get_history(prompt_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"ComfyUI no responde: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/memory/status")
def api_memory_status() -> Dict[str, Any]:
    return {"guardian": memory_manager.guardian_status(), "loaded_slots": memory_manager.status_summary()}


@app.get("/api/hf/auth")
def api_get_hf_auth() -> Dict[str, Any]:
    return catalog_manager.hf_auth_status()


@app.post("/api/hf/token")
def api_set_hf_token(req: HfTokenReq) -> Dict[str, Any]:
    try:
        auth = catalog_manager.set_hf_token(req.token)
        if auth["has_token"]:
            who_txt = f" (@{auth['username']})" if auth.get("username") else ""
            colab_console_log(f"Token de Hugging Face activado en la sesión{who_txt}.", icon="🔑")
        else:
            colab_console_log("Token de Hugging Face eliminado de la sesión.", icon="🔑")
        return {"ok": True, "hf_auth": auth}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve


@app.delete("/api/hf/token")
def api_clear_hf_token() -> Dict[str, Any]:
    auth = catalog_manager.clear_hf_token()
    colab_console_log("Token de Hugging Face eliminado de la sesión.", icon="🔑")
    return {"ok": True, "hf_auth": auth}


@app.post("/api/credits/config")
def api_update_credits(req: CreditsConfigReq) -> Dict[str, Any]:
    snap = hardware_tracker.update_credits_config(
        initial_credits=req.initial_credits,
        hourly_rate=req.hourly_rate,
        use_auto_gpu_rate=req.use_auto_gpu_rate,
        reset_session_spent=req.reset_session_spent,
        idle_alert_minutes=req.idle_alert_minutes,
        idle_autoshutdown_minutes=req.idle_autoshutdown_minutes,
    )
    return {"ok": True, "hardware": snap}


# ==================== CATÁLOGO Y MEMORIA ====================


@app.get("/api/catalog")
def api_get_catalog(gpu_profile: str = "auto", only_compatible: bool = False) -> Dict[str, Any]:
    loaded_ids = memory_manager.loaded_model_ids()
    hw = hardware_tracker.get_snapshot(active_jobs_count=job_manager.active_count())
    hw_gpu = hw["gpu"]
    resolved_prof = resolve_gpu_profile(gpu_profile, detected_gpu=hw_gpu)
    try:
        context = assessment_context(snapshot=hw, gpu_profile=gpu_profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    models = catalog_manager.list_catalog(loaded_ids=loaded_ids, gpu_profile=gpu_profile,
        only_compatible=only_compatible, detected_gpu=hw_gpu, assessment_context_value=context)
    if not only_compatible:
        from studio.engines.ltx_gguf_backend import gguf_files_present
        unknown = {"compatible": False, "tier": "candidate", "label": "Encaje actual no evaluado", "sticker": "🧪", "reasons": ["La prueba L4 no evalúa la RAM y el disco de esta sesión; desmarca el filtro para investigar."]}
        models.append({"id": "ltx-2.3-distilled-gguf-q4-experimental", "name": "LTX 2.3 GGUF Q4 · vídeo + audio (experimental)",
                       "category": "video", "engine": "ltx_gguf", "video_modes": ["i2v", "t2v", "av"],
                       "estimated_gb": 24.1, "min_ram_gb": 32.0, "min_vram_gb": 14.0, "downloaded": gguf_files_present(), "loaded_in_memory": "ltx-2.3-distilled-gguf-q4-experimental" in loaded_ids,
                       "compatibility": unknown, "ltx_distilled": True,
                       "execution_validation": {"status": "observed", "label": "✅ Generación I2V probada en L4",
                           "scope": "512×320, 24 fps, 10 s y 20 s con caché residente; audio y vídeo presentes. No valida idioma, movimiento ni esta sesión."},
                       "official_spec": {"landscape": [512, 320], "portrait": [320, 512], "square": [512, 512],
                                         "default_steps": 8, "default_cfg": 1, "default_fps": 24, "default_duration_sec": 49 / 24,
                                         "official_note": "I2V de 10 y 20 s probado en L4 a 512×320; 8 pasos y CFG 1 fijos. Otras configuraciones y el encaje actual no garantizados."}})
        from studio.engines.ltx25_gguf import MODELS as LTX25_MODELS, Q5_ID, Q5_IDS, UDQ4_Q5_ID, FP8_Q5_ID, NVFP4_Q5_ID, base_memory_budget, files_for as ltx25_files, files_present as ltx25_present
        for mid, (quant, _, _, _) in LTX25_MODELS.items():
            ram_gb, vram_gb = base_memory_budget(mid)
            models.append({"id": mid, "name": f"LTX 2.5 {'' if mid in {FP8_Q5_ID, NVFP4_Q5_ID} else 'GGUF '}{quant} · vídeo + audio (experimental)",
                           "category": "video", "engine": "ltx_gguf", "video_modes": ["i2v", "t2v", "av"],
                           "estimated_gb": round(sum(x[4] for x in ltx25_files(mid)) / 1024**3, 1),
                           "min_ram_gb": ram_gb, "min_vram_gb": vram_gb,
                           "downloaded": ltx25_present(mid), "loaded_in_memory": mid in loaded_ids,
                           "compatibility": {"compatible": False, "tier": "candidate", "label": "Encaje actual desconocido", "sticker": "🧪",
                                             "reasons": [("Cuatro clips I2V en L4 según registro; calidad y otros modos sin verificar. " if mid == NVFP4_Q5_ID else "Generó vídeo en L4 según el usuario; condiciones y calidad no verificadas. " if mid in {Q5_ID, UDQ4_Q5_ID} else "No probado en L4. ") + ("Gemma 4 GGUF Q5 requiere aceptar condiciones de elix3r; la admisión puede rechazar la tarea." if mid in Q5_IDS else "Gemma 4 BF16 ocupa ~24,5 GiB; la admisión puede rechazar la tarea.")]},
                           "ltx_distilled": True,
                           "official_spec": {"landscape": [512, 320], "portrait": [320, 512], "square": [512, 512],
                                             "default_steps": 8, "default_cfg": 1, "default_fps": 24, "default_duration_sec": 49 / 24,
                                             "official_note": ("LTX 2.5 experimental, una pasada y VAE conv; sin upscale. Audio completo y referencia MSR son experimentales sin prueba GPU. " + ("NVFP4 completó cuatro clips I2V de ~10 s en L4 a 512×320 y 768×512; no valida calidad, MSR ni otras condiciones." if mid == NVFP4_Q5_ID else "UD-Q2 + Gemma Q5 generó vídeo en L4 según el usuario; parámetros no verificados." if mid == Q5_ID else "UD-Q4 + Gemma Q5 generó tres vídeos en L4, con dos fallos posteriores al reutilizar caché." if mid == UDQ4_Q5_ID else "Esta variante no tiene prueba L4."))}})
        for model in models:
            if model["id"] == NVFP4_Q5_ID:
                model["execution_validation"] = {"status": "observed", "label": "✅ I2V observado en L4",
                    "scope": "Cuatro clips de ~10 s a 24 fps: dos a 512×320 y dos a 768×512; audio/vídeo verificados según registro. No valida calidad ni otros modos."}
            elif model["id"] == UDQ4_Q5_ID:
                model["execution_validation"] = {"status": "observed", "label": "✅ Generación I2V observada en L4",
                    "scope": "Tres clips de ~10 s a 320×512 y 24 fps según registro; dos intentos con caché fallaron. No valida calidad ni otros ajustes."}
    from studio.memory_policy import model_budget, number
    for model in models:
        budget = model_budget(model, has_gpu=True)
        # LoRA memory is incremental, not the cost of its base pipeline.
        # Use the same conservative disk-size heuristic as model_budget when
        # composing adapter admission, never invent numbers for candidates.
        if model.get("category") == "lora" and model.get("validation_state") != "candidate":
            weight = number(model.get("estimated_gb"))
            if budget["ram_gb"] is None and weight is not None and weight > 0:
                budget["ram_gb"] = round(weight * 2 + .25, 2)
        model["memory_estimate"] = {
            "ram_gb": budget["ram_gb"], "vram_gb": budget["vram_gb"],
            "scope": "adapter_increment" if model.get("category") == "lora" else "base_recipe",
            "confidence": "planning_estimate_not_measured_peak",
        }
        # No per-policy benchmarks exist. Do not invent a percentage reduction;
        # base estimates may already include an engine's existing CPU offload.
        model["offload_estimates"] = {
            "supported": model.get("engine") == "ltx_gguf",
            "model_offload": {"ram_gb": None, "vram_gb": None},
            "layer_offload": {"ram_gb": None, "vram_gb": None},
            "confidence": "unknown_not_measured",
        }
        model["hardware_assessment"] = model["compatibility"]
        if model["category"] == "image":
            model["image_defaults"] = image_defaults(model)
    if only_compatible:
        models = [m for m in models if m["hardware_assessment"]["compatible"]]
    return {"models": models, "gpu_profiles": COLAB_GPU_PROFILES, "active_gpu_profile": resolved_prof,
            "loaded_slots": memory_manager.status_summary(), "discovery_status": model_discovery.status()}


@app.get("/api/catalog/hf-search")
def api_hf_live_search(
    query: str = Query(default="", max_length=160), category: str = "video", gpu_profile: str = "auto",
    only_compatible: bool = False, limit: int = Query(default=12, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=5000), refresh: bool = False, sort: str = "downloads",
) -> Dict[str, Any]:
    try:
        return model_discovery.search(query=query, category=category, gpu_profile=gpu_profile,
            only_compatible=only_compatible, limit=limit, offset=offset, refresh=refresh, sort=sort)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/discovery/status")
def api_model_discovery_status() -> Dict[str, Any]:
    return model_discovery.status()


@app.post("/api/models/discovery/settings")
def api_model_discovery_settings(req: DiscoverySettingsReq) -> Dict[str, Any]:
    return model_discovery.configure(auto_refresh=req.auto_refresh, interval_minutes=req.interval_minutes)


@app.post("/api/models/discovery/refresh")
def api_refresh_model_discovery(req: DiscoveryRefreshReq) -> Dict[str, Any]:
    try:
        return model_discovery.queue_refresh(query=req.query, category=req.category, sort=req.sort)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/discovery/inspect")
def api_inspect_discovered_model(repo_id: str, gpu_profile: str = "auto", refresh: bool = False) -> Dict[str, Any]:
    try:
        return model_discovery.inspect(repo_id, gpu_profile=gpu_profile, refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/manual")
def api_model_manual(guide: str = "operations") -> PlainTextResponse:
    documents = {"operations": "MCP_MODEL_ORACLE.md", "research": "MODEL_RESEARCH.md"}
    if guide not in documents:
        raise HTTPException(status_code=400, detail="Guía permitida: operations o research.")
    text = (Path(__file__).resolve().parent / "docs" / documents[guide]).read_text(encoding="utf-8")
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")


@app.get("/api/models/recommend")
def api_recommend_model_recipe(task: str = "image_create", priority: str = "balanced_fast") -> Dict[str, Any]:
    try:
        return {"ok": True, **recommend_pipeline(task, priority, catalog=catalog_manager,
            snapshot=hardware_tracker.get_snapshot(active_jobs_count=job_manager.active_count()))}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/{model_id}/assessment")
def api_assess_catalog_model(model_id: str, gpu_profile: str = "auto") -> Dict[str, Any]:
    definition = catalog_manager.get_definition(model_id)
    if not definition:
        raise HTTPException(status_code=404, detail="ID de catálogo no encontrado. Un repo HF no es un model_id.")
    try:
        assessment = assess_definition(definition, assessment_context(gpu_profile=gpu_profile), catalog=catalog_manager)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "model_id": model_id, "assessment": assessment}


@app.post("/api/catalog/custom")
def api_add_custom_model(req: CustomModelReq) -> Dict[str, Any]:
    try:
        entry = catalog_manager.add_custom_hf_model(
            name=req.name,
            repo_id=req.repo_id,
            category=req.category,
            filename=req.filename,
            estimated_gb=req.estimated_gb,
            min_vram_gb=req.min_vram_gb,
            adapter_name=req.adapter_name,
        )
        colab_console_log(f"Añadido al catálogo desde HF: {entry['name']} ({req.repo_id})", icon="➕")
        candidate = entry.get("validation_state") == "candidate"
        return {"ok": True, "model": entry, "candidate_only": candidate, "download_allowed": not candidate,
                "message": "Candidato guardado; falta receta revisada, no se descargarán pesos." if candidate else "Receta existente reutilizada."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve


@app.post("/api/catalog/{model_id}/check-space")
def api_check_model_space(model_id: str) -> Dict[str, Any]:
    try:
        return catalog_manager.check_disk_space(model_id)
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve)) from ve


@app.post("/api/catalog/{model_id}/download")
def api_download_model(model_id: str) -> Dict[str, Any]:
    defn = catalog_manager.get_definition(model_id)
    if not defn:
        raise HTTPException(status_code=404, detail=f"Modelo desconocido: {model_id}")
    if defn.get("validation_state") == "candidate":
        raise HTTPException(status_code=400, detail="MODEL_RECIPE_UNVALIDATED: candidato guardado sin receta de ejecución revisada. Inspecciona metadatos, no descargues pesos.")


    if not catalog_manager.is_downloaded(model_id):
        space = catalog_manager.check_disk_space(model_id)
        if not space["ok"]:
            raise HTTPException(status_code=400, detail=space)

    job = job_manager.submit(
        kind="download",
        title=f"Descargar: {defn['name']}",
        fn=lambda j: catalog_manager.download_model(model_id, j),
        dedup_key=f"download:{model_id}",
    )
    return {"ok": True, "job": job.to_dict()}


@app.delete("/api/catalog/{model_id}")
def api_delete_model(model_id: str) -> Dict[str, Any]:
    try:
        res = catalog_manager.delete_model(
            model_id,
            unload_callback=lambda mid: memory_manager.unload_by_model_id(mid),
        )
        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve


@app.post("/api/memory/load")
def api_load_model(req: MemoryLoadReq) -> Dict[str, Any]:
    defn = catalog_manager.get_definition(req.model_id)
    if not defn:
        raise HTTPException(status_code=404, detail=f"Modelo desconocido: {req.model_id}")
    if defn.get("validation_state") == "candidate":
        raise HTTPException(status_code=400, detail="MODEL_RECIPE_UNVALIDATED: candidato guardado sin receta de ejecución revisada. Inspecciona metadatos, no descargues pesos.")


    if req.auto_download and not catalog_manager.is_downloaded(req.model_id):
        space = catalog_manager.check_disk_space(req.model_id)
        if not space["ok"]:
            raise HTTPException(status_code=400, detail=space)

    cat = defn["category"]
    if cat in ("image", "lora"):
        target_id = defn.get("parent_model") or req.model_id
        extra = list(req.extra_lora_ids)
        if cat == "lora" and req.model_id not in extra:
            extra.append(req.model_id)

        def _load_img(j: Any) -> Dict[str, Any]:
            return load_image_model_into_memory(
                model_id=target_id,
                extra_lora_ids=extra,
                auto_download=req.auto_download,
                job=j,
            )

        job = job_manager.submit(
            kind="load_model",
            title=f"Cargar en RAM/VRAM: {defn['name']}",
            fn=_load_img,
            dedup_key=model_prepare_job_key(target_id, extra),
        )
    elif cat == "video":
        job = job_manager.submit(
            kind="load_model",
            title=f"Cargar en RAM/VRAM: {defn['name']}",
            fn=lambda j: load_video_model_into_memory(
                model_id=req.model_id,
                auto_download=req.auto_download,
                job=j,
                extra_lora_ids=list(req.extra_lora_ids),
            ),
            dedup_key=model_prepare_job_key(req.model_id, req.extra_lora_ids),
        )
    elif cat == "tts":
        job = job_manager.submit(
            kind="load_model",
            title=f"Activar motor TTS: {defn['name']}",
            fn=lambda j: load_tts_model_into_memory(
                model_id=req.model_id,
                auto_download=req.auto_download,
                job=j,
            ),
            dedup_key=f"prepare:{req.model_id}",
        )
    elif cat == "vision":
        if defn.get("builtin_no_download"):
            return {"ok": True, "builtin": True, "message": "OpenCV integrado en CPU (0 GB, sin carga previa)."}
        job = job_manager.submit(
            kind="load_model",
            title=f"Cargar inspector multimodal: {defn['name']}",
            fn=lambda j: load_coherence_vlm_into_memory(
                model_id=req.model_id,
                auto_download=req.auto_download,
                job=j,
            ),
            dedup_key=f"prepare:{req.model_id}",
        )
    elif cat == "lipsync":
        def _load_ls(j: Any) -> Dict[str, Any]:
            if req.auto_download and not catalog_manager.is_downloaded(req.model_id):
                catalog_manager.download_model(req.model_id, job=j)
            lipsync_engine._ensure_loaded(req.model_id, job=j)
            return {"model_id": req.model_id, "loaded": True}

        job = job_manager.submit(
            kind="load_model",
            title=f"Cargar motor LipSync HD: {defn['name']}",
            fn=_load_ls,
            dedup_key=f"prepare:{req.model_id}",
        )
    elif cat == "audio":
        if defn.get("builtin_no_download"):
            return {"ok": True, "builtin": True, "message": "Sintetizador DSP integrado en CPU (0 GB, sin carga previa)."}

        def _load_aud(j: Any) -> Dict[str, Any]:
            if req.auto_download and not catalog_manager.is_downloaded(req.model_id):
                catalog_manager.download_model(req.model_id, job=j)
            return {"model_id": req.model_id, "ready": True}

        job = job_manager.submit(
            kind="load_model",
            title=f"Preparar motor musical/sonoro: {defn['name']}",
            fn=_load_aud,
            dedup_key=f"prepare:{req.model_id}",
        )
    else:
        raise HTTPException(status_code=400, detail=f"Categoría no soportada: {cat}")

    return {"ok": True, "job": job.to_dict()}


@app.post("/api/memory/unload")
def api_unload_memory(req: MemoryUnloadReq) -> Dict[str, Any]:
    if req.target == "all":
        info = memory_manager.unload_all()
    elif req.target in ("image", "video", "tts", "vision", "lipsync", "audio_bgm"):
        info = memory_manager.unload_slot(req.target)
    else:
        info = memory_manager.unload_by_model_id(req.target)
    return {
        "ok": True,
        **info,
        "message": (
            f"Pesos liberados de RAM y VRAM ({info['vram_freed_gb']} GB VRAM liberados). "
            "Los modelos descargados siguen guardados en disco."
        ),
    }


# ==================== TRABAJOS (COLA Y LOGS) ====================


@app.get("/api/jobs")
def api_list_jobs() -> Dict[str, Any]:
    return {"jobs": job_manager.list_jobs(limit=30, include_logs=True)}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    return job.to_dict(include_logs=True)


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    return {"ok": True, "job": job.to_dict(include_logs=True)}


# ==================== ARCHIVOS Y LIENZO ====================


@app.get("/api/assets")
def api_get_assets() -> Dict[str, Any]:
    return _collect_assets()


_UPLOAD_SESSION_LOCK_GUARD = threading.Lock()
_UPLOAD_SESSION_LOCKS: Dict[str, threading.Lock] = {}


def _upload_session_lock(upload_id: str) -> threading.Lock:
    with _UPLOAD_SESSION_LOCK_GUARD:
        return _UPLOAD_SESSION_LOCKS.setdefault(upload_id, threading.Lock())


def _write_upload_session_metadata(root: Path, metadata: Dict[str, Any]) -> None:
    temp = root / "metadata.tmp"
    temp.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, root / "metadata.json")


def _chunk_path(root: Path, index: int) -> Path:
    return root / f"chunk-{index:05d}.bin"


def _upload_session_status(upload_id: str) -> Dict[str, Any]:
    root, metadata = read_session_metadata(upload_id)
    if metadata.get("complete"):
        return {"ok": True, "upload_id": upload_id, "complete": True, "asset": metadata["complete"]}
    total_chunks = int(metadata["total_chunks"])
    received = []
    received_bytes = 0
    for index in range(total_chunks):
        chunk_path = _chunk_path(root, index)
        if not chunk_path.is_file():
            continue
        size = chunk_path.stat().st_size
        digest = hashlib.sha256()
        with chunk_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        received.append({"index": index, "size_bytes": size, "sha256": digest.hexdigest()})
        received_bytes += size
    received_indices = {int(chunk["index"]) for chunk in received}
    return {
        "ok": True,
        "upload_id": upload_id,
        "complete": False,
        "filename": metadata["filename"],
        "total_size": metadata["total_size"],
        "chunk_size": metadata["chunk_size"],
        "total_chunks": total_chunks,
        "received_bytes": received_bytes,
        "received_chunks": received,
        "missing_chunks": [index for index in range(total_chunks) if index not in received_indices],
        "expires_in_seconds": max(0, int(UPLOAD_SESSION_TTL_SECONDS - (time.time() - float(metadata["created_ts"])))),
    }


@app.post("/api/uploads/init")
def api_upload_init(req: UploadInitReq) -> Dict[str, Any]:
    if not str(req.filename or "").strip():
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_FILENAME_REQUIRED", "message": "Indica el nombre del archivo."})
    try:
        total_size = int(req.total_size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_SIZE_INVALID", "message": "total_size debe ser un entero positivo."}) from exc
    if total_size <= 0:
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_SIZE_INVALID", "message": "El archivo debe contener al menos un byte."})
    if total_size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "UPLOAD_TOO_LARGE", "limit_bytes": MAX_UPLOAD_BYTES, "received_bytes": total_size, "message": f"Tamaño recibido {total_size} bytes; límite {MAX_UPLOAD_BYTES} bytes (500 MiB)."})
    chunk_size = int(DEFAULT_CHUNK_BYTES if req.chunk_size is None else req.chunk_size)
    if chunk_size < 1 or chunk_size > MAX_CHUNK_BYTES:
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_CHUNK_SIZE_INVALID", "message": f"chunk_size debe estar entre 1 y {MAX_CHUNK_BYTES} bytes."})
    try:
        expected_sha = validate_expected_sha256(req.expected_sha256)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_HASH_INVALID", "message": str(exc)}) from exc

    ensure_directories()
    clean_expired_sessions()
    now = time.time()
    original_name = Path(str(req.filename).replace("\\", "/")).name[:255] or "archivo.bin"
    content_type = str(req.content_type or mimetypes.guess_type(original_name)[0] or "application/octet-stream")[:255]
    if expected_sha:
        for existing_folder in session_root().iterdir():
            if not existing_folder.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", existing_folder.name):
                continue
            try:
                existing = json.loads((existing_folder / "metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (existing.get("filename") == original_name and int(existing.get("total_size") or 0) == total_size
                    and existing.get("expected_sha256") == expected_sha):
                if existing.get("complete"):
                    return {"ok": True, "upload_id": existing_folder.name, "complete": True,
                            "asset": existing["complete"], "chunk_size": existing.get("chunk_size"),
                            "total_chunks": existing.get("total_chunks"), "limit_bytes": MAX_UPLOAD_BYTES,
                            "status_url": f"/api/uploads/{existing_folder.name}"}
                return {"ok": True, "upload_id": existing_folder.name, "resumed": True,
                        "chunk_size": existing.get("chunk_size"), "total_chunks": existing.get("total_chunks"),
                        "limit_bytes": MAX_UPLOAD_BYTES, "status_url": f"/api/uploads/{existing_folder.name}"}
    upload_id = uuid.uuid4().hex
    root, _ = session_paths(upload_id)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    metadata = {
        "upload_id": upload_id,
        "filename": original_name,
        "content_type": content_type,
        "total_size": total_size,
        "chunk_size": chunk_size,
        "total_chunks": (total_size + chunk_size - 1) // chunk_size,
        "expected_sha256": expected_sha,
        "created_ts": now,
    }
    _write_upload_session_metadata(root, metadata)
    return {"ok": True, "upload_id": upload_id, "chunk_size": chunk_size,
            "total_chunks": metadata["total_chunks"], "limit_bytes": MAX_UPLOAD_BYTES,
            "status_url": f"/api/uploads/{upload_id}"}


@app.get("/api/uploads/{upload_id}")
def api_upload_status(upload_id: str) -> Dict[str, Any]:
    try:
        return _upload_session_status(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc


@app.put("/api/uploads/{upload_id}/chunks/{chunk_index}")
async def api_upload_chunk(upload_id: str, chunk_index: int, request: Request) -> Dict[str, Any]:
    try:
        root, metadata = read_session_metadata(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    if metadata.get("complete"):
        raise HTTPException(status_code=409, detail={"code": "UPLOAD_ALREADY_FINALIZED"})
    total_chunks = int(metadata["total_chunks"])
    if chunk_index < 0 or chunk_index >= total_chunks:
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_CHUNK_INDEX_INVALID", "total_chunks": total_chunks})
    expected_size = min(int(metadata["chunk_size"]), int(metadata["total_size"]) - chunk_index * int(metadata["chunk_size"]))
    part = root / f".chunk-{chunk_index:05d}-{uuid.uuid4().hex}.part"
    received = 0
    try:
        with part.open("wb") as stream:
            async for block in request.stream():
                if not block:
                    continue
                received += len(block)
                if received > expected_size:
                    raise HTTPException(status_code=413, detail={"code": "UPLOAD_CHUNK_TOO_LARGE", "expected_bytes": expected_size, "received_bytes": received})
                stream.write(block)
    except HTTPException:
        part.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_CHUNK_INCOMPLETE", "received_bytes": received, "expected_bytes": expected_size, "message": "El bloque llegó incompleto; consulta el estado y vuelve a enviar el bloque que falta."}) from exc
    if received != expected_size:
        part.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_CHUNK_INCOMPLETE", "received_bytes": received, "expected_bytes": expected_size, "message": "El bloque llegó incompleto; consulta el estado y vuelve a enviar el bloque que falta."})
    destination = _chunk_path(root, chunk_index)
    lock = _upload_session_lock(upload_id)
    with lock:
        if metadata.get("complete") or not root.is_dir():
            part.unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail={"code": "UPLOAD_SESSION_CLOSED"})
        os.replace(part, destination)
    return {"ok": True, "upload_id": upload_id, "chunk_index": chunk_index,
            "received_bytes": received, "expected_bytes": expected_size, "complete": False}


@app.post("/api/uploads/{upload_id}/finalize")
def api_upload_finalize(upload_id: str) -> Dict[str, Any]:
    try:
        root, metadata = read_session_metadata(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    lock = _upload_session_lock(upload_id)
    with lock:
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("complete"):
            return {"ok": True, "asset": metadata["complete"]}
        total_chunks = int(metadata["total_chunks"])
        missing = [index for index in range(total_chunks) if not _chunk_path(root, index).is_file()]
        if missing:
            raise HTTPException(status_code=409, detail={"code": "UPLOAD_CHUNKS_MISSING", "missing_chunks": missing,
                                                           "received_bytes": sum(_chunk_path(root, i).stat().st_size for i in range(total_chunks) if _chunk_path(root, i).is_file())})
        staged = TEMP_DIR / f"upload-assemble-{upload_id}.part"
        sha = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        size = 0
        try:
            with staged.open("wb") as output:
                for index in range(total_chunks):
                    chunk_path = _chunk_path(root, index)
                    with chunk_path.open("rb") as chunk_stream:
                        for block in iter(lambda: chunk_stream.read(1024 * 1024), b""):
                            output.write(block)
                            sha.update(block)
                            md5.update(block)
                            size += len(block)
            expected_size = int(metadata["total_size"])
            if size != expected_size:
                raise HTTPException(status_code=422, detail={"code": "UPLOAD_SIZE_MISMATCH", "expected_bytes": expected_size, "received_bytes": size})
            actual_sha = sha.hexdigest()
            expected_sha = metadata.get("expected_sha256")
            if expected_sha and actual_sha != expected_sha:
                raise HTTPException(status_code=422, detail={"code": "UPLOAD_HASH_MISMATCH", "expected_sha256": expected_sha, "received_sha256": actual_sha, "received_bytes": size})
            try:
                asset = commit_staged_upload(
                    staged, original_filename=metadata["filename"], content_type=metadata.get("content_type"),
                    size_bytes=size, sha256=actual_sha, md5=md5.hexdigest(),
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail={"code": "UPLOAD_MEDIA_INVALID", "message": str(exc), "received_bytes": size}) from exc
            metadata["complete"] = asset
            _write_upload_session_metadata(root, metadata)
            for index in range(total_chunks):
                _chunk_path(root, index).unlink(missing_ok=True)
            hardware_tracker.mark_activity()
            colab_console_log(f"Archivo subido por bloques: {asset['filename']} ({size} bytes, tipo={asset.get('type')})", icon="📥")
            return {"ok": True, "asset": asset}
        except HTTPException:
            staged.unlink(missing_ok=True)
            raise
        except Exception as exc:
            staged.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail={"code": "UPLOAD_FINALIZE_FAILED", "message": f"No se pudo finalizar la subida ({type(exc).__name__}); consulta el estado para reanudar."}) from exc


@app.delete("/api/uploads/{upload_id}")
def api_upload_abort(upload_id: str) -> Dict[str, Any]:
    try:
        root, _ = read_session_metadata(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": str(exc)}) from exc
    shutil.rmtree(root, ignore_errors=True)
    return {"ok": True, "upload_id": upload_id, "aborted": True}


@app.post("/api/assets/upload")
async def api_upload_asset(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    ensure_directories()
    original_name = Path(str(file.filename or "archivo.bin").replace("\\", "/")).name[:255] or "archivo.bin"
    content_type = str(file.content_type or mimetypes.guess_type(original_name)[0] or "application/octet-stream")
    staged = TEMP_DIR / f"upload-{uuid.uuid4().hex}.part"
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    received = 0
    try:
        with staged.open("wb") as output:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                received += len(block)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail={"code": "UPLOAD_TOO_LARGE", "limit_bytes": MAX_UPLOAD_BYTES, "received_bytes": received, "message": f"Tamaño recibido superior a {MAX_UPLOAD_BYTES} bytes (límite 500 MiB)."})
                output.write(block)
                sha.update(block)
                md5.update(block)
        if received == 0:
            raise HTTPException(status_code=400, detail={"code": "EMPTY_UPLOAD", "received_bytes": 0, "message": "El archivo subido está vacío."})
        try:
            asset = commit_staged_upload(
                staged, original_filename=original_name, content_type=content_type,
                size_bytes=received, sha256=sha.hexdigest(), md5=md5.hexdigest(),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail={"code": "UPLOAD_MEDIA_INVALID", "message": str(exc), "received_bytes": received}) from exc
    except HTTPException:
        staged.unlink(missing_ok=True)
        raise
    except Exception as exc:
        staged.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail={"code": "UPLOAD_INCOMPLETE", "received_bytes": received, "message": f"La subida llegó incompleta ({received} bytes recibidos); reintenta o usa subida por bloques."}) from exc
    finally:
        await file.close()

    hardware_tracker.mark_activity()
    from_mcp = bool(request.headers.get("x-mcp-client"))
    origin_tag = "[MCP → Colab] Archivo subido desde tu terminal" if from_mcp else "Archivo subido desde la app"
    colab_console_log(
        f"{origin_tag}: {asset['filename']} ({asset['size_bytes']} bytes, tipo={asset.get('type')})",
        icon="🤖" if from_mcp else "📥",
    )
    return {"ok": True, "asset": asset}


@app.post("/api/assets/upload-mask")
def api_upload_mask(req: MaskUploadReq) -> Dict[str, Any]:
    ensure_directories()
    raw = req.data_url
    if "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        binary = base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Máscara base64 inválida: {exc}") from exc

    mask_name = f"mask_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    dest = UPLOADS_DIR / mask_name
    dest.write_bytes(binary)
    verify_image_file(dest)
    return {
        "ok": True,
        "rel_path": f"uploads/{mask_name}",
        "media_url": f"/media/uploads/{mask_name}",
    }


@app.delete("/api/assets/{bucket}/{filename}")
def api_delete_asset(bucket: str, filename: str) -> Dict[str, Any]:
    buckets = {
        "uploads": UPLOADS_DIR,
        "images": IMAGES_OUT_DIR,
        "videos": VIDEOS_OUT_DIR,
        "audio": AUDIO_OUT_DIR,
        "montages": MONTAGES_OUT_DIR,
    }
    folder = buckets.get(bucket)
    if not folder:
        raise HTTPException(status_code=400, detail="Categoría inválida.")
    safe_name = Path(filename).name
    target = folder / safe_name
    if target.exists():
        target.unlink()
    meta_json = folder / f"{Path(safe_name).stem}.json"
    if meta_json.exists():
        meta_json.unlink()
    return {"ok": True}


# ==================== GENERACIÓN: IMAGEN, VÍDEO, VOZ, MONTAJE ====================


@app.post("/api/image/generate")
def api_generate_image(req: ImageGenReq) -> Dict[str, Any]:
    base_p = _resolve_media_rel(req.base_image_rel)
    refs_p = [p for p in (_resolve_media_rel(r) for r in req.reference_rels) if p is not None]
    mask_p = _resolve_media_rel(req.mask_image_rel)

    if req.cpu_bt709_only:
        if not base_p:
            raise HTTPException(status_code=400, detail="Sube o elige una imagen primero para procesarla con FFmpeg.")
        job = job_manager.submit(
            kind="image",
            title=f"Normalizar BT.709 (FFmpeg): {base_p.name}",
            fn=lambda j: process_image_cpu_ffmpeg_only(
                base_image_path=base_p,
                width=req.width if req.width else None,
                height=req.height if req.height else None,
                job=j,
            ),
        )
        return {"ok": True, "job": job.to_dict()}

    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Escribe un prompt para indicar qué quieres hacer en la imagen.")

    definition = catalog_manager.get_definition(req.model_id or "qwen-image-edit-2511-pack") or {}
    if not definition or definition.get("category") != "image" or definition.get("validation_state") == "candidate":
        raise HTTPException(status_code=400, detail="MODEL_RECIPE_UNVALIDATED: se requiere un ID de receta revisada de imagen.")
    if (base_p or refs_p) and "i2i" not in definition.get("capabilities", []):
        raise HTTPException(status_code=400, detail="IMAGE_MODEL_NO_REFERENCE_CONDITIONING: la receta solo admite texto, no edición/referencias.")
    defaults = image_defaults(definition, req.use_lightning_lora) if req.use_official_defaults else {}
    job = job_manager.submit(
        kind="image",
        title=f"Imagen: {req.prompt.strip()[:42]}",
        fn=lambda j: generate_or_edit_image(
            prompt=req.prompt,
            model_id=req.model_id,
            base_image_path=base_p,
            reference_paths=refs_p,
            mask_image_path=mask_p,
            negative_prompt=req.negative_prompt,
            width=req.width,
            height=req.height,
            steps=defaults.get("steps", req.steps),
            guidance_scale=defaults.get("guidance_scale", req.guidance_scale),
            seed=req.seed,
            use_lightning_lora=req.use_lightning_lora,
            use_nsfw_lora=req.use_nsfw_lora,
            nsfw_lora_weight=req.nsfw_lora_weight,
            custom_lora_ids=req.custom_lora_ids,
            lora_scales=req.lora_scales,
            use_ffmpeg_bt709=req.use_ffmpeg_bt709,
            mask_feather_px=req.mask_feather_px,
            job=j,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


class VoiceConsistencyReq(BaseModel):
    image_rel: str = Field(min_length=1)
    reference_voice_rel: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=2000)
    seed: int = Field(default=42, ge=0, le=4294967295)


@app.post("/api/video/id-lora")
def api_id_lora_video(req: VoiceConsistencyReq) -> Dict[str, Any]:
    from studio.engines.id_lora_backend import generate_id_lora_clip, validate_inputs
    image = _resolve_media_rel(req.image_rel)
    voice = _resolve_media_rel(req.reference_voice_rel)
    if image is None or voice is None:
        raise HTTPException(status_code=400, detail="Se necesita un primer fotograma y una referencia de voz.")
    try:
        validate_inputs(image, voice, req.prompt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = job_manager.submit(kind="video", title="ID-LoRA · voz y vídeo nativos (experimental)",
        fn=lambda j: generate_id_lora_clip(image, voice, req.prompt, req.seed, j))
    return {"ok": True, "job": job.to_dict()}


class H3PrepareReq(BaseModel):
    model_id: Literal["h3-fl2va-udq2", "h3-fl2va-q4"]
    license_authorized: bool = False


class H3GenerateReq(H3PrepareReq):
    download_authorized: bool = False
    prompt: str = Field(min_length=1, max_length=3000)
    image_rel: Optional[str] = None
    end_image_rel: Optional[str] = None
    width: int = Field(default=640, ge=256, le=768)
    height: int = Field(default=384, ge=256, le=768)
    frames: int = Field(default=22, ge=22, le=362)
    steps: int = Field(default=4, ge=4, le=50)
    seed: int = Field(default=0, ge=0, le=4294967295)
    offload: bool = True


def _h3_license_check(req: H3PrepareReq) -> None:
    if not req.license_authorized:
        raise HTTPException(status_code=400, detail="H3_LICENSE_CONFIRMATION_REQUIRED: confirma que tienes derecho a usar H3 en tu territorio; la licencia comunitaria excluye la UE.")


@app.post("/api/video/h3/prepare")
def api_prepare_h3(req: H3PrepareReq) -> Dict[str, Any]:
    _h3_license_check(req)
    from studio.engines.minimax_h3 import prepare
    job = job_manager.submit(kind="download", title=f"Preparar H3 GGUF experimental · {req.model_id}",
                             fn=lambda j: prepare(req.model_id, job=j), dedup_key=f"h3-prepare:{req.model_id}")
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/video/h3/generate")
def api_generate_h3(req: H3GenerateReq) -> Dict[str, Any]:
    _h3_license_check(req)
    if not req.download_authorized:
        raise HTTPException(status_code=400, detail="H3_DOWNLOAD_CONFIRMATION_REQUIRED: autoriza la instalación y descarga de los componentes que falten.")
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Describe la escena.")
    if req.width % 32 or req.height % 32 or req.width * req.height > 768 * 512:
        raise HTTPException(status_code=400, detail="H3: dimensiones múltiplos de 32 y área máxima 768×512.")
    if (req.frames - 5) % 17:
        raise HTTPException(status_code=400, detail="H3: el número de fotogramas debe seguir la serie 17n+5.")
    if req.end_image_rel and not req.image_rel:
        raise HTTPException(status_code=400, detail="El fotograma final requiere uno inicial.")
    image = _resolve_media_rel(req.image_rel) if req.image_rel else None
    end = _resolve_media_rel(req.end_image_rel) if req.end_image_rel else None
    try:
        for path in (image, end):
            if path:
                verify_image_file(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Imagen no válida: {exc}") from exc
    from studio.engines.minimax_h3 import generate
    kwargs = dict(model_id=req.model_id, prompt=req.prompt, image=image, end=end, width=req.width,
                  height=req.height, frames=req.frames, steps=req.steps, seed=req.seed, offload=req.offload)
    job = job_manager.submit(kind="video", title=f"H3 GGUF experimental · {req.model_id}",
                             fn=lambda j: generate(job=j, **kwargs))
    return {"ok": True, "job": job.to_dict()}


class VoiceSegmentReqItem(BaseModel):
    audio_rel: str
    start_sec: float = Field(default=0.0, ge=0.0, le=20.0)
    volume: float = Field(default=1.0, ge=0.1, le=2.0)


class LTXGGUFReq(BaseModel):
    model_id: Literal["ltx-2.3-distilled-gguf-q4-experimental", "ltx-2.5-distilled-gguf-ud-q2-experimental", "ltx-2.5-distilled-gguf-ud-q4-experimental", "ltx-2.5-distilled-gguf-ud-q2-gemma-q5-experimental", "ltx-2.5-distilled-gguf-q4km-gemma-q5-experimental", "ltx-2.5-distilled-gguf-ud-q4-gemma-q5-experimental", "ltx-2.5-distilled-comfy-fp8-gemma-q5-experimental", "ltx-2.5-distilled-comfy-nvfp4-gemma-q5-experimental"] = "ltx-2.3-distilled-gguf-q4-experimental"
    prompt: str = Field(min_length=1, max_length=3000)
    negative_prompt: str = Field(default="", max_length=3000)
    image_rel: Optional[str] = None
    audio_rel: Optional[str] = None
    reference_voice_rel: Optional[str] = None
    voice_mode: Literal['none', 'audio', 'voice_reference'] = 'none'
    seed: int = Field(default=0, ge=0, le=4294967295)
    width: int = Field(default=512, ge=256, le=768)
    height: int = Field(default=320, ge=256, le=768)
    duration_sec: float = Field(default=2.0, ge=1, le=20, allow_inf_nan=False)
    fps: int = Field(default=24, ge=8, le=30)
    speech_language: Literal["auto", "es"] = "auto"
    image_strength: float = Field(default=1.0, ge=0.5, le=1.0, allow_inf_nan=False)
    comfy_vram_mode: Literal["auto", "lowvram", "novram", "highvram"] = "auto"
    comfy_evict_models: bool = False
    comfy_keep_loaded: bool = True
    fit_to_image: bool = True
    dialogue_segments: List[VoiceSegmentReqItem] = Field(default_factory=list)


def _comfy_job_function(fn, config, keep_loaded=False):
    def run(job):
        job.comfy_options = config
        job.comfy_keep_loaded = keep_loaded
        return fn(job)
    return run


@app.post("/api/video/ltx-gguf/prepare")
def api_prepare_ltx_gguf(model_id: str = "ltx-2.3-distilled-gguf-q4-experimental",
                         comfy_vram_mode: Literal["auto", "lowvram", "novram", "highvram"] = "auto",
                         comfy_evict_models: bool = False) -> Dict[str, Any]:
    from studio.comfy_options import options
    try:
        config = options(comfy_vram_mode, comfy_evict_models)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from studio.engines.ltx_gguf_backend import prepare_gguf
    from studio.engines.ltx25_gguf import MODELS, FP8_Q5_ID, NVFP4_Q5_ID, prepare as prepare25
    if model_id == "ltx-2.3-distilled-gguf-q4-experimental":
        title = "Preparar LTX 2.3 GGUF Q4 (experimental)"
        fn = lambda j: prepare_gguf(job=j)
    elif model_id in MODELS:
        title = f"Preparar LTX 2.5 {'' if model_id in {FP8_Q5_ID, NVFP4_Q5_ID} else 'GGUF '}{MODELS[model_id][0]} (experimental)"
        fn = lambda j: prepare25(model_id, job=j)
    else:
        raise HTTPException(status_code=400, detail="Modelo GGUF desconocido")
    job = job_manager.submit(kind="download", title=title, fn=_comfy_job_function(fn, config), dedup_key=f"ltx-gguf-prepare:{model_id}:{config}")
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/video/ltx-gguf")
def api_ltx_gguf(req: LTXGGUFReq) -> Dict[str, Any]:
    from studio.comfy_options import options
    try:
        config = options(req.comfy_vram_mode, req.comfy_evict_models)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from studio.engines.ltx_gguf_backend import generate_gguf
    from studio.engines.ltx25_gguf import MODELS, FP8_Q5_ID, NVFP4_Q5_ID, generate as generate25
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Describe la escena.")
    if ((req.voice_mode == 'none' and (req.audio_rel or req.reference_voice_rel or req.dialogue_segments))
        or (req.voice_mode == 'audio' and (req.reference_voice_rel or (req.audio_rel and req.dialogue_segments)))
        or (req.voice_mode == 'voice_reference' and (not req.reference_voice_rel or req.audio_rel or req.dialogue_segments))):
        raise HTTPException(status_code=400, detail='Selecciona exactamente el archivo o timeline correspondiente al modo de voz, sin entradas ignoradas.')
    if req.voice_mode == 'audio' and not req.audio_rel and not req.dialogue_segments:
        raise HTTPException(status_code=400, detail='El modo «Audio completo guía el vídeo» necesita un archivo de audio o una timeline de voces.')
    voice_rel = req.audio_rel if req.voice_mode == 'audio' and req.audio_rel else req.reference_voice_rel if req.voice_mode == 'voice_reference' else None
    voice = _resolve_media_rel(voice_rel) if voice_rel else None
    voice_segments_resolved: List[Dict[str, Any]] = []
    for idx_seg, seg in enumerate(req.dialogue_segments or [], start=1):
        seg_path = _resolve_media_rel(seg.audio_rel)
        if not seg_path:
            raise HTTPException(status_code=400, detail=f"No se encontró el audio del turno #{idx_seg}: {seg.audio_rel}")
        voice_segments_resolved.append({"path": seg_path, "start_sec": seg.start_sec, "volume": seg.volume})
    if voice_rel:
        if voice is None:
            raise HTTPException(status_code=400, detail='El archivo de audio no está disponible.')
        try:
            from studio.engines.ffmpeg_utils import probe_media_info
            voice_info = probe_media_info(voice)
            seconds = float(voice_info.get('duration_seconds') or 0)
            if not voice_info.get('has_audio') or voice_info.get('has_video') or not 1 <= seconds <= (20 if req.voice_mode == 'audio' else 15):
                raise ValueError('Audio completo: 1–20 s; referencia ID-LoRA: 1–15 s; sin pista de vídeo.')
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.width % 32 or req.height % 32 or req.width * req.height > 768 * 512:
        raise HTTPException(status_code=400, detail="GGUF: ancho y alto deben ser múltiplos de 32 y su área no puede superar 768×512.")
    image = _resolve_media_rel(req.image_rel) if req.image_rel else None
    if req.image_rel and image is None:
        raise HTTPException(status_code=400, detail="La imagen no está disponible.")
    if req.model_id in MODELS and req.voice_mode == 'voice_reference' and image is None:
        raise HTTPException(status_code=400, detail='MSR_IMAGE_REQUIRED: LTX 2.5 necesita imagen y voz de referencia.')
    kwargs = dict(image_path=image, prompt=req.prompt, negative_prompt=req.negative_prompt, seed=req.seed,
                  width=req.width, height=req.height, duration_sec=req.duration_sec, fps=req.fps,
                  speech_language=req.speech_language, image_strength=req.image_strength,
                  fit_to_image=req.fit_to_image)
    if req.voice_mode == 'audio' and voice_segments_resolved:
        kwargs.update(voice_segments=voice_segments_resolved)
    if req.model_id in MODELS:
        title = f"LTX 2.5 {'' if req.model_id in {FP8_Q5_ID, NVFP4_Q5_ID} else 'GGUF '}{MODELS[req.model_id][0]} · audio y vídeo (experimental)"
        if req.voice_mode != 'none':
            kwargs.update(voice_mode=req.voice_mode, voice_path=voice)
        if voice_segments_resolved:
            title = f"LTX 2.5 · timeline de {len(voice_segments_resolved)} voces (experimental)"
        fn = lambda j: generate25(model_id=req.model_id, job=j, **kwargs)
    else:
        title = "LTX 2.3 GGUF Q4 · audio y vídeo (experimental)"
        if req.voice_mode != 'none':
            kwargs.update(voice_mode=req.voice_mode, voice_path=voice)
        if voice_segments_resolved:
            title = f"LTX 2.3 GGUF · timeline de {len(voice_segments_resolved)} voces (experimental)"
        fn = lambda j: generate_gguf(job=j, **kwargs)
    job = job_manager.submit(kind="video", title=title, fn=_comfy_job_function(fn, config, req.comfy_keep_loaded))
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/video/generate")
def api_generate_video(req: VideoGenReq) -> Dict[str, Any]:
    if req.reference_voice_rel:
        raise HTTPException(status_code=400, detail="VOICE_REFERENCE_BACKEND_UNAVAILABLE: esta ruta de vídeo no admite referencia de voz. Usa la ruta experimental ID-LoRA dedicada; audio_rel solo sustituye la pista de salida.")
    img_p = _resolve_media_rel(req.image_rel)
    end_img_p = _resolve_media_rel(req.end_image_rel)
    aud_p = _resolve_media_rel(req.audio_rel)

    sub = (req.video_submode or "auto").strip().lower()
    if sub == "i2v" and img_p is None:
        raise HTTPException(
            status_code=400,
            detail="Modo «Imagen a Vídeo»: sube o elige una imagen inicial (o cambia arriba a «Texto a Vídeo»).",
        )
    if sub == "flf2v" and (img_p is None or end_img_p is None):
        raise HTTPException(
            status_code=400,
            detail="Modo «Frame a Frame (Inicio → Fin)»: sube o elige tanto el Fotograma Inicial como el Fotograma Final.",
        )
    if req.mode == "ffmpeg_motion" and img_p is None:
        raise HTTPException(
            status_code=400,
            detail="La animación FFmpeg (0 GB) necesita al menos una imagen inicial.",
        )

    if req.mode == "ai" and req.model_id:
        m_defn = catalog_manager.get_definition(req.model_id)
        if not m_defn or m_defn.get("category") != "video" or m_defn.get("validation_state") == "candidate":
            raise HTTPException(status_code=400, detail="MODEL_RECIPE_UNVALIDATED: se requiere un ID de receta revisada de vídeo.")
        if m_defn and sub in ("t2v", "i2v", "flf2v"):
            allowed_modes = m_defn.get("video_modes") or ["i2v", "t2v"]
            if sub not in allowed_modes:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"El modelo «{m_defn['name']}» no soporta este modo ({sub}). "
                        "Para Frame a Frame elige «Wan 2.1 VACE 14B Quantized FP8», «Wan 2.1 FLF2V 14B 720P Quantized FP8», "
                        "«LTX-Video 0.9.8 13B Distilled» o «Wan 2.1 VACE 1.3B»."
                    ),
                )

    sub_labels = {
        "t2v": "Texto→Vídeo",
        "i2v": "Imagen→Vídeo",
        "flf2v": "Frame a Frame",
    }
    sub_tag = sub_labels.get(sub, "Vídeo IA")
    label = (
        f"Clip FFmpeg ({'Frame→Frame' if end_img_p else req.motion_style})"
        if req.mode == "ffmpeg_motion"
        else f"{sub_tag}: {(req.prompt or 'Animación IA')[:36]}"
    )
    job = job_manager.submit(
        kind="video",
        title=label,
        fn=lambda j: generate_video_clip(
            mode=req.mode,
            video_submode=sub,
            model_id=req.model_id,
            video_lora_id=req.video_lora_id,
            video_lora_scale=req.video_lora_scale,
            extra_video_lora_ids=req.extra_video_lora_ids,
            extra_video_lora_scales=req.extra_video_lora_scales,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            image_path=img_p,
            end_image_path=end_img_p,
            audio_path=aud_p,
            width=req.width,
            height=req.height,
            duration_sec=req.duration_sec,
            fps=req.fps,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
            motion_style=req.motion_style,
            job=j,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


@app.get("/api/tts/voices")
def api_tts_voices() -> Dict[str, Any]:
    return {"voices": EDGE_TTS_VOICES}


class VoiceCloneReq(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    reference_rel: str = Field(min_length=1)
    reference_text: str = Field(default="", max_length=2000)
    authorized: bool = False
    engine_id: Literal["qwen3-tts-0.6b-base", "f5-tts-base-experimental"] = "qwen3-tts-0.6b-base"


@app.post("/api/tts/clone")
def api_clone_voice(req: VoiceCloneReq) -> Dict[str, Any]:
    from studio.engines.voice_clone_reference import validate_clone_request, MIN_REFERENCE_SECONDS, MAX_REFERENCE_SECONDS, MAX_REFERENCE_BYTES
    from studio.engines.ffmpeg_utils import probe_media_info
    if req.engine_id == "f5-tts-base-experimental":
        from studio.engines.f5_tts import synthesize, ENGINE
        title = "Voz clonada F5-TTS Base (experimental)"
    else:
        from studio.engines.qwen_clone import ENGINE, synthesize
        title = "Voz de referencia Qwen3-TTS (experimental)"
    if not req.authorized:
        raise HTTPException(status_code=400, detail="Confirma que tienes permiso para usar esta voz.")
    try:
        validate_clone_request(ENGINE, req.text, req.reference_text)
        reference = _resolve_media_rel(req.reference_rel)
        if not reference or not reference.is_file() or reference.stat().st_size > MAX_REFERENCE_BYTES:
            raise ValueError("Selecciona un audio de referencia válido de hasta 50 MiB.")
        info = probe_media_info(reference)
        seconds = info.get("duration_seconds") or 0
        if not info.get("has_audio") or info.get("has_video") or not MIN_REFERENCE_SECONDS <= seconds <= MAX_REFERENCE_SECONDS:
            raise ValueError("La muestra debe ser audio sin vídeo de 3 a 15 segundos.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = job_manager.submit(kind="tts", title=title,
        fn=lambda j: synthesize(text=req.text, reference_path=reference, reference_text=req.reference_text, job=j))
    return {"ok": True, "job": job.to_dict()}


class FishS2Req(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    reference_rel: str = Field(default="", max_length=1024)
    reference_text: str = Field(default="", max_length=2000)
    authorized: bool = False
    license_accepted: bool = False
    install_accepted: bool = False


class TranscribeReq(BaseModel):
    audio_rel: str = Field(min_length=1, max_length=1024)
    language: Literal["es", "auto"] = "es"


@app.post("/api/tts/transcribe")
def api_transcribe_sample(req: TranscribeReq) -> Dict[str, Any]:
    """Transcribe localmente (Whisper small en CPU) la muestra del clonador de voz."""
    from studio.engines.whisper_asr import transcribe_sample

    audio = _resolve_media_rel(req.audio_rel)
    if not audio:
        raise HTTPException(status_code=400, detail="Selecciona primero la muestra de voz a transcribir.")
    job = job_manager.submit(kind="tts", title=f"Transcripción Whisper ({audio.name})",
        fn=lambda j: transcribe_sample(audio_path=audio, job=j, language=req.language))
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/tts/fish")
def api_fish_s2(req: FishS2Req) -> Dict[str, Any]:
    from studio.engines.fish_s2 import synthesize
    from studio.engines.voice_clone_reference import MIN_REFERENCE_SECONDS, MAX_REFERENCE_SECONDS, MAX_REFERENCE_BYTES
    from studio.engines.ffmpeg_utils import probe_media_info
    if not req.license_accepted or not req.install_accepted:
        raise HTTPException(status_code=400, detail="Acepta las licencias y autoriza la descarga y preparación de Fish Audio.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Escribe el texto para generar voz.")
    reference = None
    if req.reference_rel:
        if not req.authorized:
            raise HTTPException(status_code=400, detail="Confirma que tienes permiso para usar esta voz.")
        if not req.reference_text.strip():
            raise HTTPException(status_code=400, detail="Fish necesita la transcripción exacta de la muestra.")
        reference = _resolve_media_rel(req.reference_rel)
        if not reference or not reference.is_file() or reference.stat().st_size > MAX_REFERENCE_BYTES:
            raise HTTPException(status_code=400, detail="Selecciona un audio de referencia válido de hasta 50 MiB.")
        try:
            info = probe_media_info(reference)
            seconds = info.get("duration_seconds") or 0
            if not info.get("has_audio") or info.get("has_video") or not MIN_REFERENCE_SECONDS <= seconds <= MAX_REFERENCE_SECONDS:
                raise ValueError("La muestra debe ser audio sin vídeo de 3 a 15 segundos.")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif req.reference_text.strip():
        raise HTTPException(status_code=400, detail="La transcripción requiere una muestra de voz.")
    job = job_manager.submit(kind="tts", title="Fish S2-Pro · voz local experimental",
        fn=lambda j: synthesize(text=req.text, reference_path=reference, reference_text=req.reference_text, job=j))
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/tts/generate")
def api_generate_tts(req: TTSGenReq) -> Dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Escribe el texto para generar la voz.")
    job = job_manager.submit(
        kind="tts",
        title=f"Voz ({req.voice_id}): {req.text.strip()[:36]}",
        fn=lambda j: synthesize_voice(
            text=req.text,
            engine_id=req.engine_id,
            voice_id=req.voice_id,
            rate_pct=req.rate_pct,
            pitch_hz=req.pitch_hz,
            job=j,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/montage/render")
def api_render_montage(req: MontageRenderReq) -> Dict[str, Any]:
    if not req.items:
        raise HTTPException(status_code=400, detail="Añade al menos un plano (imagen o vídeo) al montaje.")

    resolved_items: List[Dict[str, Any]] = []
    for idx, it in enumerate(req.items, start=1):
        p = _resolve_media_rel(it.media_rel)
        if not p:
            raise HTTPException(status_code=400, detail=f"Falta el archivo del plano {idx}.")
        aud_p = _resolve_media_rel(it.audio_rel) if it.audio_rel else None
        resolved_items.append(
            {
                "path": str(p),
                "duration": it.duration,
                "motion": it.motion,
                "audio_path": str(aud_p) if aud_p else None,
                "fit_to_audio": it.fit_to_audio,
            }
        )

    global_aud = _resolve_media_rel(req.global_audio_rel) if req.global_audio_rel else None

    def _do_montage(j: Any) -> Dict[str, Any]:
        t0 = time.time()
        MONTAGES_OUT_DIR.mkdir(parents=True, exist_ok=True)
        safe_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in req.title)[:32] or "montaje"
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"{safe_title}_{ts_slug}.mp4"
        out_path = MONTAGES_OUT_DIR / out_name

        info = render_montage_mp4(
            items=resolved_items,
            output_mp4=out_path,
            width=req.width,
            height=req.height,
            fps=req.fps,
            global_audio_path=global_aud,
            global_audio_volume=req.global_audio_volume,
            fade_seconds=req.fade_seconds,
            job=j,
        )
        meta = {
            "id": out_path.stem,
            "filename": out_name,
            "rel_path": f"outputs/montages/{out_name}",
            "media_url": f"/media/outputs/montages/{out_name}",
            "type": "video",
            "shots_count": len(resolved_items),
            "duration_seconds": info["duration_seconds"],
            "width": info["width"] or req.width,
            "height": info["height"] or req.height,
            "fps": req.fps,
            "size_mb": round(info["size_bytes"] / (1024**2), 2),
            "elapsed_seconds": round(time.time() - t0, 2),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        (MONTAGES_OUT_DIR / f"{out_path.stem}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return meta

    job = job_manager.submit(
        kind="montage",
        title=f"Montaje MP4 ({len(resolved_items)} planos · {req.width}x{req.height})",
        fn=_do_montage,
    )
    return {"ok": True, "job": job.to_dict()}


class AudioBgmReq(BaseModel):
    prompt: str = "warm smooth acoustic jazz piano in a cozy Italian restaurant"
    model_id: str = "auto"
    preset: str = "auto"
    duration_seconds: float = 10.0
    seed: int = 42


class VoiceTrackMixItem(BaseModel):
    audio_rel: str
    start_sec: float = 0.0
    volume: float = 1.0


class AudioMixMasterReq(BaseModel):
    video_rel: Optional[str] = None
    voice_tracks: List[VoiceTrackMixItem] = Field(default_factory=list)
    music_rel: Optional[str] = None
    music_volume: float = 0.24
    ambient_rel: Optional[str] = None
    ambient_volume: float = 0.18
    keep_original_audio: bool = False
    original_audio_volume: float = 0.35
    auto_duck_bg: bool = True
    extend_video_to_audio: bool = True
    fade_out_seconds: float = 0.80


class DialogueTurnReqItem(BaseModel):
    voice_audio_rel: str
    target_face: str = "largest"
    start_sec: float = 0.0
    volume: float = 1.0


class LipSyncReq(BaseModel):
    media_rel: str
    voice_audio_rel: Optional[str] = None
    target_face: str = "largest"
    dialogue_turns: List[DialogueTurnReqItem] = Field(default_factory=list)
    model_id: str = "edtalk-256-lipsync-hd"
    lip_weight: float = 0.85
    enhance_face: bool = True
    restore_strength: float = 0.50
    music_rel: Optional[str] = None
    music_volume: float = 0.22
    ambient_rel: Optional[str] = None
    ambient_volume: float = 0.18
    extend_video_to_audio: bool = True


@app.get("/api/audio/presets")
def api_audio_presets() -> Dict[str, Any]:
    return {"ok": True, "presets": AMBIENCE_PRESETS}


@app.post("/api/audio/generate-bgm")
def api_generate_bgm(req: AudioBgmReq) -> Dict[str, Any]:
    job = job_manager.submit(
        kind="audio_bgm",
        title=f"Música / Ambiente ({req.model_id}): {(req.prompt or req.preset)[:38]}",
        fn=lambda j: audio_studio_engine.generate_music_or_ambience(
            job=j,
            prompt=req.prompt,
            model_id=req.model_id,
            preset=req.preset,
            duration_seconds=req.duration_seconds,
            seed=req.seed,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


class MusicTrackItem(BaseModel):
    audio_rel: str = Field(min_length=1)
    start_sec: float = Field(default=0, ge=0, le=3600, allow_inf_nan=False)
    volume: float = Field(default=1, ge=0, le=2, allow_inf_nan=False)
    trim_start: float = Field(default=0, ge=0, le=3600, allow_inf_nan=False)
    trim_end: Optional[float] = Field(default=None, gt=0, le=3600, allow_inf_nan=False)


class MusicMixReq(BaseModel):
    tracks: List[MusicTrackItem] = Field(min_length=1, max_length=16)


@app.post("/api/audio/music-mix")
def api_music_mix(req: MusicMixReq) -> Dict[str, Any]:
    from studio.engines.music_mix import mix_music_tracks
    tracks = [{"path": _resolve_media_rel(t.audio_rel), "start_sec": t.start_sec, "volume": t.volume, "trim_start": t.trim_start, "trim_end": t.trim_end} for t in req.tracks]
    job = job_manager.submit(kind="music_mix", title="Mezcla musical multipista", fn=lambda j: mix_music_tracks(tracks, j))
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/audio/midi-render")
async def api_midi_render(file: UploadFile = File(...), instrument: str = Form("piano")) -> Dict[str, Any]:
    from studio.engines.midi_synth import INSTRUMENTS, MAX_MIDI_BYTES, synthesize_midi
    if instrument not in INSTRUMENTS:
        raise HTTPException(status_code=400, detail="Instrumento sintético desconocido.")
    if Path(file.filename or "").suffix.lower() not in (".mid", ".midi"):
        raise HTTPException(status_code=400, detail="Selecciona un archivo .mid o .midi.")
    data = await file.read(MAX_MIDI_BYTES + 1)
    if not data or len(data) > MAX_MIDI_BYTES:
        raise HTTPException(status_code=400, detail="El MIDI debe ocupar entre 1 byte y 2 MiB.")
    job = job_manager.submit(kind="midi_render", title="Convertir MIDI a instrumento sintético", fn=lambda j: synthesize_midi(data, instrument, j))
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/audio/mix-master")
def api_mix_master(req: AudioMixMasterReq) -> Dict[str, Any]:
    vid_p = _resolve_media_rel(req.video_rel) if req.video_rel else None
    if req.video_rel and not vid_p:
        raise HTTPException(status_code=400, detail=f"No se encontró el vídeo: {req.video_rel}")

    mus_p = _resolve_media_rel(req.music_rel) if req.music_rel else None
    if req.music_rel and not mus_p:
        raise HTTPException(status_code=400, detail=f"No se encontró la música: {req.music_rel}")

    amb_p = _resolve_media_rel(req.ambient_rel) if req.ambient_rel else None
    if req.ambient_rel and not amb_p:
        raise HTTPException(status_code=400, detail=f"No se encontró el ambiente: {req.ambient_rel}")

    resolved_voices: List[Dict[str, Any]] = []
    for idx_v, vt in enumerate(req.voice_tracks, start=1):
        vp = _resolve_media_rel(vt.audio_rel)
        if not vp:
            raise HTTPException(status_code=400, detail=f"No se encontró la voz #{idx_v}: {vt.audio_rel}")
        resolved_voices.append({"path": vp, "start_sec": vt.start_sec, "volume": vt.volume})

    if vid_p is None and not resolved_voices and mus_p is None and amb_p is None:
        raise HTTPException(status_code=400, detail="Indica al menos un vídeo o una pista de audio para mezclar.")

    def _do_mix(j: Any) -> Dict[str, Any]:
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        if vid_p is not None:
            VIDEOS_OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_name = f"master_{ts_slug}_{j.id[:6]}.mp4"
            out_path = VIDEOS_OUT_DIR / out_name
            rel_path = f"outputs/videos/{out_name}"
            m_type = "video"
            sidecar_dir = VIDEOS_OUT_DIR
        else:
            AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_name = f"mix_{ts_slug}_{j.id[:6]}.wav"
            out_path = AUDIO_OUT_DIR / out_name
            rel_path = f"outputs/audio/{out_name}"
            m_type = "audio"
            sidecar_dir = AUDIO_OUT_DIR

        res = mix_and_master_media(
            output_path=out_path,
            video_path=vid_p,
            voice_tracks=resolved_voices,
            music_path=mus_p,
            music_volume=req.music_volume,
            ambient_path=amb_p,
            ambient_volume=req.ambient_volume,
            keep_original_audio=req.keep_original_audio,
            original_audio_volume=req.original_audio_volume,
            auto_duck_bg=req.auto_duck_bg,
            extend_video_to_audio=req.extend_video_to_audio,
            fade_out_seconds=req.fade_out_seconds,
            job=j,
        )
        meta = {
            "id": out_path.stem,
            "filename": out_name,
            "rel_path": rel_path,
            "media_url": f"/media/{rel_path}",
            "type": m_type,
            **res,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        (sidecar_dir / f"{out_path.stem}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        j.log(f"Mezcla multipista lista: {out_name} ({res['duration_seconds']:.2f}s).", level="success", progress=100.0)
        return meta

    job = job_manager.submit(
        kind="audio_mix",
        title=f"Mezcla Multipista + Auto-Ducking ({len(resolved_voices)} voces)",
        fn=_do_mix,
    )
    return {"ok": True, "job": job.to_dict()}


class Model3DReq(BaseModel):
    engine: Literal["sf3d", "triposr", "hunyuan2", "hunyuanmini", "hunyuan21", "trellis2", "idol"]
    image_rel: str = Field(min_length=1, max_length=1024)
    texture_resolution: Literal[512, 1024, 2048] = 1024
    variant: Literal["base", "fast", "turbo", "q4", "q8", "onnx"] = "base"
    texture: bool = True
    steps: int = Field(default=30, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=4294967295)
    idol_mode: Literal["synthetic", "real"] = "synthetic"
    license_accepted: bool = False


class World3DReq(BaseModel):
    engine: Literal["sharp", "worldgen", "mirror", "mirror2", "world1", "world2", "worldsplat"]
    images_rel: List[str] = Field(default_factory=list, max_length=17)
    prompt: str = Field(default="", max_length=2000)
    seed: int = Field(default=42, ge=0, le=4294967295)
    low_vram: bool = True
    mesh: bool = False
    fp8: bool = False
    variant: Literal["base", "fast"] = "base"
    license_accepted: bool = False


class SceneSetupReq(BaseModel):
    engine: Literal["sf3d", "triposr", "hunyuan2", "hunyuanmini", "hunyuan21", "trellis2", "idol", "sharp", "worldgen", "mirror", "mirror2", "world1", "world2", "worldsplat"]
    variant: Literal["base", "fast", "turbo", "q4", "q8", "onnx"] = "base"
    texture: bool = False
    license_accepted: bool = False


@app.post("/api/3d/prepare")
def api_scene_prepare(req: SceneSetupReq) -> Dict[str, Any]:
    from studio.engines.scene_setup import AUTOMATED, runtime_key, prepare
    if not req.license_accepted:
        raise HTTPException(status_code=400, detail="Revisa y acepta las licencias de todos los componentes antes de instalar.")
    key = runtime_key(req.engine, req.variant)
    if key not in AUTOMATED:
        raise HTTPException(status_code=400, detail="La preparación automática de este motor o variante todavía no está disponible; consulta la configuración manual en la documentación.")
    variants = ("fast",) if key == "diffsplat" else ("onnx",) if req.variant == "onnx" and req.engine in ("sf3d", "hunyuanmini") else ("base", "fast", "turbo") if req.engine in ("hunyuan2", "hunyuanmini") else ("q4", "q8") if key == "trellisgguf" else ("base",)
    if req.variant not in variants:
        raise HTTPException(status_code=400, detail="Variante incompatible con este motor.")
    job = job_manager.submit(kind="scene_setup", title=f"Preparar 3D · {req.engine}",
        fn=lambda j: prepare(req.engine, req.variant, req.texture, job=j))
    return {"job": job.to_dict(include_logs=True)}


def _scene_images(rels: List[str]) -> List[Path]:
    paths = []
    for rel in rels:
        if len(rel) > 1024: raise HTTPException(status_code=400, detail="Ruta demasiado larga.")
        path = _resolve_media_rel(rel)
        if not path or not path.is_file() or path.parent not in (UPLOADS_DIR.resolve(), IMAGES_OUT_DIR.resolve()) or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            raise HTTPException(status_code=400, detail="Selecciona imágenes subidas o de la biblioteca.")
        paths.append(path)
    return paths


@app.get("/api/3d/catalog")
def api_3d_catalog() -> Dict[str, Any]:
    from studio.catalog_3d import catalog
    from studio.engines.scene_jobs import runtime_status
    models = catalog()
    for model in models:
        if model['id'] in ('sf3d', 'trellis2', 'hunyuan2', 'hunyuanmini'):
            variants = ('onnx',) if model['id'] == 'sf3d' else ('base', 'q4', 'q8') if model['id'] == 'trellis2' else ('base', 'fast', 'turbo', 'onnx') if model['id'] == 'hunyuanmini' else ('base', 'fast', 'turbo')
            model['variant_status'] = {v: runtime_status(model['id'], v) for v in variants}
    return {"models": models}


@app.post("/api/3d/generate")
def api_3d_generate(req: Model3DReq) -> Dict[str, Any]:
    from studio.engines.models_3d import generate, runtime_status
    from studio.engines.scene_jobs import generate as generate_scene, runtime_status as scene_status
    if not req.license_accepted:
        raise HTTPException(status_code=400, detail="Revisa y acepta las licencias aplicables al modelo y dependencias.")
    path = _scene_images([req.image_rel])[0]
    if req.engine in ("sf3d", "triposr") and req.variant != "onnx":
        if req.variant != "base": raise HTTPException(status_code=400, detail="Variante no disponible para este adaptador.")
        status = runtime_status(req.engine)
        fn = lambda j: generate(req.engine, path, req.texture_resolution, job=j)
    else:
        allowed = {"sf3d": ("onnx",), "triposr": (), "hunyuan2": ("base", "fast", "turbo"), "hunyuanmini": ("base", "fast", "turbo", "onnx"),
                   "hunyuan21": ("base",), "trellis2": ("base", "q4", "q8"), "idol": ("base",)}
        if req.variant not in allowed[req.engine]: raise HTTPException(status_code=400, detail="Variante incompatible con este motor.")
        status = scene_status(req.engine, req.variant)
        fn = lambda j: generate_scene(req.engine, [path], "", req.variant, req.texture, req.texture_resolution, req.seed,
                                      req.steps, True, False, req.idol_mode, False, job=j)
    if not status['configured']:
        if not status.get('auto_setup') or status.get('manual_override'):
            raise HTTPException(status_code=400, detail="Runtime 3D sin configurar: " + ", ".join(status['missing']) + ". Consulta docs/MODELOS_3D.md.")
        from studio.engines.scene_setup import prepare
        run = fn
        def fn(j):
            prepare(req.engine, req.variant, req.texture, job=j)
            return run(j)
    job = job_manager.submit(kind="model3d", title=f"3D · {req.engine} ({path.name})", fn=fn)
    return {"job": job.to_dict(include_logs=True)}


@app.get("/api/worlds/catalog")
def api_worlds_catalog() -> Dict[str, Any]:
    from studio.catalog_worlds import catalog
    from studio.engines.scene_jobs import runtime_status
    models = catalog()
    for model in models:
        if model['id'] == 'worldsplat': model['variant_status'] = {v:runtime_status('worldsplat',v) for v in ('base','fast')}
    return {'models': models}


@app.post("/api/worlds/generate")
def api_worlds_generate(req: World3DReq) -> Dict[str, Any]:
    from studio.engines.scene_jobs import generate, runtime_status
    if not req.license_accepted: raise HTTPException(status_code=400, detail="Revisa y acepta las licencias del motor y sus dependencias.")
    images = _scene_images(req.images_rel)
    if req.engine in ("sharp", "mirror", "mirror2", "world2") and not images: raise HTTPException(status_code=400, detail="Este motor necesita al menos una imagen.")
    if req.engine in ("sharp", "worldgen", "world1", "world2") and len(images) > 1: raise HTTPException(status_code=400, detail="Este motor acepta como máximo una imagen.")
    if req.engine in ("worldgen", "world1", "worldsplat") and not images and not req.prompt.strip(): raise HTTPException(status_code=400, detail="Escribe una descripción o selecciona una imagen compatible.")
    if req.engine == "worldsplat" and (images or not req.prompt.strip()): raise HTTPException(status_code=400, detail="WorldSplat usa solo texto en esta receta.")
    if req.engine != 'worldsplat' and req.variant != 'base': raise HTTPException(status_code=400, detail='Variante incompatible con el motor.')
    status = runtime_status(req.engine, req.variant)
    if req.engine == 'world2' and any(x.startswith('STUDIO_WORLD2_VLM') or x.startswith('STUDIO_WORLD2_GPUS') for x in status['missing']):
        raise HTTPException(status_code=400, detail='HY-World completo necesita un servicio vLLM y número de GPU configurados. Consulta docs/MUNDOS_3D.md.')
    if not status['configured'] and (not status.get('auto_setup') or status.get('manual_override')):
        raise HTTPException(status_code=400, detail="Runtime sin configurar: " + ", ".join(status['missing']) + ". Consulta docs/MUNDOS_3D.md.")
    def run_world(j):
        if not status['configured']:
            from studio.engines.scene_setup import prepare
            prepare(req.engine, req.variant, False, job=j)
        return generate(req.engine, images, req.prompt, req.variant, False, 1024, req.seed, 30,
                        req.low_vram, req.mesh, 'synthetic', req.fp8, job=j)
    job = job_manager.submit(kind="world3d", title=f"Mundo 3D · {req.engine}", fn=run_world)
    return {"job": job.to_dict(include_logs=True)}


class Wan22I2VReq(BaseModel):
    quant: Literal['q2', 'q3s', 'q3', 'q4_0', 'q4_1', 'q4s', 'q4', 'q5s', 'q5_0', 'q5', 'q5_1', 'q6', 'q8', 'fp8', 'nvfp4'] = 'q4'
    recipe: Literal['i2v', 'fun'] = 'i2v'
    speed: Literal['none', 'lightx2v'] = 'none'
    mode: Literal['t2v', 'i2v', 'flf2v'] = 'i2v'
    image_rel: Optional[str] = Field(default=None, max_length=1024)
    end_image_rel: Optional[str] = Field(default=None, max_length=1024)
    prompt: str = Field(min_length=1, max_length=2000)
    negative: str = Field(default='', max_length=2000)
    width: int = Field(default=512, ge=256, le=1280)
    height: int = Field(default=320, ge=256, le=1280)
    frames: int = Field(default=49, ge=5, le=81)
    steps: int = Field(default=40, ge=4, le=60)
    cfg: float = Field(default=3.5, ge=1, le=10, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=4294967295)
    install_accepted: bool = False
    comfy_vram_mode: Literal['auto', 'lowvram', 'novram', 'highvram'] = 'auto'
    comfy_evict_models: bool = False


@app.post('/api/video/wan22-i2v')
def api_wan22_i2v(req: Wan22I2VReq) -> Dict[str, Any]:
    from studio.comfy_options import options
    from studio.engines.wan22_i2v import generate, make_graph
    if not req.install_accepted:
        raise HTTPException(status_code=400, detail='Autoriza la descarga y preparación de Wan y sus componentes.')
    def resolve_image(rel):
        if not rel: return None
        path = _resolve_media_rel(rel)
        if not path or not path.is_file() or path.parent not in (UPLOADS_DIR.resolve(), IMAGES_OUT_DIR.resolve()) or path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp'):
            raise HTTPException(status_code=400, detail='Selecciona imágenes subidas o de la biblioteca.')
        return path
    image = resolve_image(req.image_rel)
    end_image = resolve_image(req.end_image_rel)
    try:
        make_graph(quant=req.quant, recipe=req.recipe, mode=req.mode, speed=req.speed, names={k:'placeholder' for k in ('high','low','umt5','vae','lora_high','lora_low')},
                   image_name='reference.png' if image else None, end_image_name='end.png' if end_image else None,
                   prompt=req.prompt,negative=req.negative,width=req.width,height=req.height,frames=req.frames,seed=req.seed,steps=req.steps,cfg=req.cfg)
        config = options(req.comfy_vram_mode,req.comfy_evict_models)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    fn = lambda j: generate(quant=req.quant,recipe=req.recipe,mode=req.mode,speed=req.speed,image_path=image,end_image_path=end_image,
                            prompt=req.prompt,negative=req.negative,width=req.width,height=req.height,
                            frames=req.frames,steps=req.steps,cfg=req.cfg,seed=req.seed,job=j)
    label = 'Fun InP' if req.recipe == 'fun' else 'I2V'
    job = job_manager.submit(kind='video',title=f'Wan 2.2 {label} A14B · {req.quant.upper()} · {req.mode}',fn=_comfy_job_function(fn,config))
    return {'ok':True,'job':job.to_dict(include_logs=True)}


class MotionTransferReq(BaseModel):
    engine: Literal["wan", "scail", "ltx"]
    quant: str = Field(default="q4", max_length=12)
    image_rel: str = Field(min_length=1, max_length=1024)
    video_rel: str = Field(min_length=1, max_length=1024)
    prompt: str = Field(min_length=1, max_length=2000)
    negative: str = Field(default="", max_length=2000)
    width: int = Field(default=512, ge=256, le=768)
    height: int = Field(default=320, ge=256, le=768)
    frames: Literal[25, 49, 81] = 49
    duration_sec: Optional[float] = Field(default=None, ge=1/24, le=86400, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=4294967295)
    steps: int = Field(default=10, ge=1, le=50)
    cfg: float = Field(default=1.0, ge=0, le=10, allow_inf_nan=False)
    strength: float = Field(default=1.0, ge=0, le=2, allow_inf_nan=False)
    person: str = Field(default="human", min_length=1, max_length=120)
    sam_license_accepted: bool = False
    comfy_vram_mode: Literal["auto", "lowvram", "novram", "highvram"] = "auto"
    comfy_evict_models: bool = False


@app.post("/api/community/motion")
def api_community_motion(req: MotionTransferReq) -> Dict[str, Any]:
    from studio.comfy_options import options
    from studio.engines.motion_manifest import files_for
    from studio.engines.motion_transfer import generate as generate_motion
    from studio.engines.ltx_motion import generate as generate_ltx_motion
    if not req.prompt.strip() or not req.person.strip():
        raise HTTPException(status_code=400, detail="Describe la escena y el sujeto de la máscara.")
    if req.engine == "ltx":
        if req.quant != "q4": raise HTTPException(status_code=400, detail="Union Control solo usa LTX 2.3 GGUF Q4 en esta receta.")
    else:
        try: files_for(req.engine, req.quant)
        except ValueError as exc: raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.engine == "scail" and not req.sam_license_accepted:
        raise HTTPException(status_code=400, detail="Confirma que aceptas la licencia de SAM 3.1 para el seguimiento de personas.")
    if req.engine != "wan" and req.duration_sec is not None:
        raise HTTPException(status_code=400, detail="La duración en segundos solo está disponible para Wan; SCAIL y LTX siguen limitados a un segmento.")
    align = 64 if req.engine == "ltx" else 32
    if req.width % align or req.height % align or req.width * req.height > 768 * 512:
        raise HTTPException(status_code=400, detail=f"Usa dimensiones múltiplos de {align}, área máxima 768×512.")
    image, video = _resolve_media_rel(req.image_rel), _resolve_media_rel(req.video_rel)
    if not image or not image.is_file() or image.parent not in (UPLOADS_DIR.resolve(), IMAGES_OUT_DIR.resolve()) or image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        raise HTTPException(status_code=400, detail="Selecciona una imagen de la biblioteca o subida.")
    if not video or not video.is_file() or video.parent not in (UPLOADS_DIR.resolve(), VIDEOS_OUT_DIR.resolve(), MONTAGES_OUT_DIR.resolve()) or video.suffix.lower() not in (".mp4", ".mov", ".webm", ".mkv"):
        raise HTTPException(status_code=400, detail="Selecciona un vídeo de la biblioteca o subido.")
    common = dict(image_path=image, video_path=video, prompt=req.prompt, negative=req.negative,
                  width=req.width, height=req.height, frames=req.frames, seed=req.seed, strength=req.strength)
    if req.engine == "ltx":
        fn = lambda j: generate_ltx_motion(job=j, **common)
    else:
        fn = lambda j: generate_motion(engine=req.engine, quant=req.quant, steps=req.steps, cfg=req.cfg, person=req.person, duration_sec=req.duration_sec, job=j, **common)
    config = options(req.comfy_vram_mode, req.comfy_evict_models)
    job = job_manager.submit(kind="video", title=f"Movimiento experimental · {req.engine.upper()} {req.quant}", fn=_comfy_job_function(fn, config))
    return {"ok": True, "job": job.to_dict(include_logs=True)}


class MMAudioReq(BaseModel):
    engine: Literal['mmaudio', 'controlfoley', 'thinksound', 'prismaudio'] = 'mmaudio'
    video_rel: str = Field(min_length=1, max_length=1024)
    prompt: str = Field(default="", max_length=1000)
    negative: str = Field(default="", max_length=1000)
    seed: int = Field(default=42, ge=0, le=4294967295)
    steps: int = Field(default=25, ge=10, le=50)
    replace_audio: bool = False
    research_license_accepted: bool = False
    model_license_accepted: bool = False
    prism_license_accepted: bool = False
    install_accepted: bool = False


@app.post("/api/community/video-audio")
def api_community_video_audio(req: MMAudioReq) -> Dict[str, Any]:
    from studio.engines.mmaudio import generate, validate_input
    if req.engine == 'thinksound' and not req.model_license_accepted:
        raise HTTPException(status_code=400, detail="Acepta las licencias de ThinkSound, MetaCLIP, Stability y sus componentes.")
    if req.engine == 'prismaudio' and not req.prism_license_accepted:
        raise HTTPException(status_code=400, detail="Confirma que cumples los términos de investigación/educación de PrismAudio y aceptas las licencias de sus componentes.")
    if req.engine in ('mmaudio', 'controlfoley') and not req.research_license_accepted:
        raise HTTPException(status_code=400, detail="Este motor usa CLIP de Apple limitado a investigación científica no comercial; confirma que cumples y aceptas las licencias.")
    if not req.install_accepted:
        raise HTTPException(status_code=400, detail="Autoriza la preparación automática y descarga de los componentes locales.")
    path = _resolve_media_rel(req.video_rel)
    allowed = (UPLOADS_DIR.resolve(), VIDEOS_OUT_DIR.resolve(), MONTAGES_OUT_DIR.resolve())
    if not path or not path.is_file() or path.parent not in allowed or path.suffix.lower() not in (".mp4", ".mov", ".webm", ".mkv"):
        raise HTTPException(status_code=400, detail="Selecciona un vídeo de la biblioteca o subido.")
    try:
        validate_input(path, req.replace_audio)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = job_manager.submit(kind="video", title=f"{req.engine} · Foley local experimental",
                             fn=lambda j: generate(path, prompt=req.prompt, negative=req.negative,
                                                   seed=req.seed, steps=req.steps, replace_audio=req.replace_audio, engine=req.engine, job=j))
    return {"job": job.to_dict(include_logs=True)}


class FilmInterpolationReq(BaseModel):
    video_rel: str = Field(min_length=1, max_length=1024)


@app.post("/api/community/film")
def api_community_film(req: FilmInterpolationReq) -> Dict[str, Any]:
    from studio.engines.freefield_film import interpolate
    path = _resolve_media_rel(req.video_rel)
    allowed = (UPLOADS_DIR.resolve(), VIDEOS_OUT_DIR.resolve(), MONTAGES_OUT_DIR.resolve())
    if not path or not path.is_file() or path.parent not in allowed:
        raise HTTPException(status_code=400, detail="Selecciona un vídeo de la biblioteca o subido.")
    if path.suffix.lower() not in (".mp4", ".mov", ".webm", ".mkv"):
        raise HTTPException(status_code=400, detail="Selecciona un vídeo compatible.")
    job = job_manager.submit(kind="video", title=f"FILM · interpolación 2x experimental ({path.name})",
                             fn=lambda j: interpolate(path, job=j))
    return {"job": job.to_dict(include_logs=True)}


@app.post("/api/video/lipsync")
def api_lipsync_video(req: LipSyncReq) -> Dict[str, Any]:
    med_p = _resolve_media_rel(req.media_rel)
    if not med_p:
        raise HTTPException(status_code=400, detail=f"No se encontró la imagen o vídeo: {req.media_rel}")

    v_single: Optional[Path] = None
    if req.voice_audio_rel:
        v_single = _resolve_media_rel(req.voice_audio_rel)
        if not v_single:
            raise HTTPException(status_code=400, detail=f"No se encontró el audio de voz: {req.voice_audio_rel}")

    turns_resolved: List[Dict[str, Any]] = []
    for idx_t, tr in enumerate(req.dialogue_turns, start=1):
        vp = _resolve_media_rel(tr.voice_audio_rel)
        if not vp:
            raise HTTPException(status_code=400, detail=f"No se encontró el audio del turno #{idx_t}: {tr.voice_audio_rel}")
        turns_resolved.append(
            {
                "voice_path": vp,
                "target_face": tr.target_face,
                "start_sec": tr.start_sec,
                "volume": tr.volume,
            }
        )

    if v_single is None and not turns_resolved:
        raise HTTPException(status_code=400, detail="Indica `voice_audio_rel` o al menos un turno en `dialogue_turns`.")

    mus_p = _resolve_media_rel(req.music_rel) if req.music_rel else None
    amb_p = _resolve_media_rel(req.ambient_rel) if req.ambient_rel else None

    job = job_manager.submit(
        kind="lipsync",
        title=f"LipSync HD ({req.target_face if not turns_resolved else f'{len(turns_resolved)} turnos'} · {med_p.name})",
        fn=lambda j: lipsync_engine.render_lipsync(
            job=j,
            media_path=med_p,
            voice_audio_path=v_single,
            target_face=req.target_face,
            dialogue_turns=turns_resolved if turns_resolved else None,
            model_id=req.model_id,
            lip_weight=req.lip_weight,
            enhance_face=req.enhance_face,
            restore_strength=req.restore_strength,
            music_path=mus_p,
            music_volume=req.music_volume,
            ambient_path=amb_p,
            ambient_volume=req.ambient_volume,
            extend_video_to_audio=req.extend_video_to_audio,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


# ==================== MODO HIGGSFIELD (100% LOCAL / COLAB · 0€ APIs) ====================


class CharacterSaveReq(BaseModel):
    char_id: Optional[str] = None
    name: str
    appearance_prompt: str = ""
    traits: Dict[str, str] = Field(default_factory=dict)
    anchor_image_rel: str = ""
    voice_id: str = "es-ES-AlvaroNeural"
    default_face_side: str = "largest"


class CinemaShotReq(BaseModel):
    prompt: str
    camera_id: str = "arri_full_frame_8k"
    lens_id: str = "classic_anamorphic"
    focal_mm: str = "35"
    aperture: str = "f/2.8"
    lighting_id: str = "natural_cinema"
    aspect_ratio: str = "16:9"
    character_ids: List[str] = Field(default_factory=list)
    image_lora_ids: List[str] = Field(default_factory=list)
    base_image_rel: Optional[str] = None
    seed: int = 0


class HiggsfieldMotionReq(BaseModel):
    image_rel: str
    end_image_rel: Optional[str] = None
    prompt: str = ""
    motion_id: str = "dolly_in_dramatic"
    engine_mode: str = "auto"  # "auto" | "ai_14b" | "ai_fast" | "ffmpeg_instant"
    video_lora_ids: List[str] = Field(default_factory=list)
    aspect_ratio: str = "16:9"
    duration_seconds: float = 4.5
    audio_rel: Optional[str] = None
    seed: int = 0


class SmartClipReq(BaseModel):
    video_rel: str
    start_sec: float = 0.0
    end_sec: float = 0.0
    target_aspect: str = "9:16"
    fade_seconds: float = 0.25


class SceneDialogueLineReq(BaseModel):
    character_id: Optional[str] = None
    voice_id: Optional[str] = None
    target_face: Optional[str] = None
    start_sec: Optional[float] = None
    text: str


class HiggsfieldSceneDirectorReq(BaseModel):
    scene_prompt: str
    camera_id: str = "arri_full_frame_8k"
    lens_id: str = "classic_anamorphic"
    focal_mm: str = "35"
    aperture: str = "f/2.8"
    lighting_id: str = "natural_cinema"
    motion_id: str = "dolly_in_dramatic"
    video_engine_mode: str = "auto"
    aspect_ratio: str = "16:9"
    duration_seconds: float = 4.5
    base_image_rel: Optional[str] = None
    character_ids: List[str] = Field(default_factory=list)
    dialogue_lines: List[SceneDialogueLineReq] = Field(default_factory=list)
    ambience_preset: str = "none"
    apply_lipsync: bool = True
    image_lora_ids: List[str] = Field(default_factory=list)
    video_lora_ids: List[str] = Field(default_factory=list)
    seed: int = 42


@app.get("/api/loras")
def api_list_loras(model_id: Optional[str] = None) -> Dict[str, Any]:
    loaded_ids = memory_manager.loaded_model_ids()
    all_defs = catalog_manager.list_catalog(loaded_ids=loaded_ids)
    loras = [d for d in all_defs if d.get("category") == "lora"]
    if model_id:
        filtered = []
        for d in loras:
            compat = d.get("compatible_models") or []
            if model_id in compat or (d.get("lora_target", "image") == "image" and not compat):
                filtered.append(d)
        loras = filtered
    return {
        "ok": True,
        "image_loras": [d for d in loras if d.get("lora_target", "image") == "image"],
        "video_loras": [d for d in loras if d.get("lora_target") == "video"],
    }


@app.get("/api/higgsfield/catalog")
def api_higgsfield_catalog() -> Dict[str, Any]:
    return {"ok": True, **get_higgsfield_catalog_payload()}


@app.post("/api/higgsfield/characters")
def api_save_higgsfield_character(req: CharacterSaveReq) -> Dict[str, Any]:
    app_prompt = req.appearance_prompt.strip()
    if not app_prompt and req.traits:
        app_prompt = build_character_appearance_from_traits(req.traits)
    try:
        saved = character_vault.save_character(
            name=req.name,
            appearance_prompt=app_prompt,
            anchor_image_rel=req.anchor_image_rel,
            voice_id=req.voice_id,
            default_face_side=req.default_face_side,
            traits=req.traits,
            char_id=req.char_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "character": saved, "characters": character_vault.list_characters()}


@app.delete("/api/higgsfield/characters/{char_id}")
def api_delete_higgsfield_character(char_id: str) -> Dict[str, Any]:
    character_vault.delete_character(char_id)
    return {"ok": True, "characters": character_vault.list_characters()}


@app.post("/api/higgsfield/cinema-shot")
def api_higgsfield_cinema_shot(req: CinemaShotReq) -> Dict[str, Any]:
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Describe la escena cinematográfica a fotografiar.")
    chars = [c for cid in req.character_ids if (c := character_vault.get_character(cid)) is not None]
    compiled = compile_cinema_prompt(
        user_prompt=req.prompt,
        camera_id=req.camera_id,
        lens_id=req.lens_id,
        focal_mm=req.focal_mm,
        aperture=req.aperture,
        lighting_id=req.lighting_id,
        characters=chars,
    )
    anchor_paths: List[Path] = []
    if req.base_image_rel:
        bp = _resolve_media_rel(req.base_image_rel)
        if bp:
            anchor_paths.append(bp)
    for ch in chars:
        ap = _resolve_media_rel(ch.get("anchor_image_rel")) if ch.get("anchor_image_rel") else None
        if ap and ap not in anchor_paths:
            anchor_paths.append(ap)

    if req.aspect_ratio == "9:16":
        w, h = 704, 1280
    elif req.aspect_ratio == "1:1":
        w, h = 1024, 1024
    else:
        w, h = 1280, 704

    job = job_manager.submit(
        kind="image",
        title=f"🎬 Cinema Shot ({req.camera_id} · {req.focal_mm}mm {req.aperture})",
        fn=lambda j: generate_or_edit_image(
            prompt=compiled,
            model_id="qwen-image-edit-2511-pack",
            base_image_path=anchor_paths[0] if anchor_paths else None,
            reference_paths=anchor_paths[:3] if len(anchor_paths) > 1 else None,
            width=w,
            height=h,
            steps=4,
            guidance_scale=1.0,
            seed=req.seed,
            use_lightning_lora=True,
            custom_lora_ids=req.image_lora_ids,
            job=j,
        ),
    )
    return {"ok": True, "compiled_prompt": compiled, "job": job.to_dict()}


@app.post("/api/higgsfield/motion-clip")
def api_higgsfield_motion_clip(req: HiggsfieldMotionReq) -> Dict[str, Any]:
    img_p = _resolve_media_rel(req.image_rel)
    if not img_p:
        raise HTTPException(status_code=400, detail=f"No se encontró la imagen inicial: {req.image_rel}")
    end_p = _resolve_media_rel(req.end_image_rel) if req.end_image_rel else None
    aud_p = _resolve_media_rel(req.audio_rel) if req.audio_rel else None

    m_spec = HIGGSFIELD_MOTIONS.get(req.motion_id) or HIGGSFIELD_MOTIONS["dolly_in_dramatic"]
    full_prompt = f"{req.prompt.strip()}, {m_spec['video_prompt']}".strip(", ")

    if req.aspect_ratio == "9:16":
        vw, vh = 704, 1280
    elif req.aspect_ratio == "1:1":
        vw, vh = 960, 960
    else:
        vw, vh = 832, 480

    def _run_hf_motion(j: Any) -> Dict[str, Any]:
        eff = (req.engine_mode or "auto").lower()
        if eff == "auto":
            if catalog_manager.is_downloaded("wan21-vace-14b-fp8"):
                eff = "ai_14b"
            elif catalog_manager.is_downloaded("wan21-vace-1.3b"):
                eff = "ai_fast"
            else:
                eff = "ffmpeg_instant"

        if eff in ("ai_14b", "ai_fast"):
            mid = "wan21-vace-14b-fp8" if eff == "ai_14b" else "wan21-vace-1.3b"
            lid = "lora-wan21-14b-fusionx-phantom" if eff == "ai_14b" else "lora-wan21-1.3b-bidirect2"
            if not catalog_manager.is_downloaded(lid):
                lid = ""
            submode = "flf2v" if end_p is not None else "i2v"
            return generate_video_clip(
                mode="ai",
                video_submode=submode,
                model_id=mid,
                video_lora_id=lid or None,
                extra_video_lora_ids=req.video_lora_ids,
                prompt=full_prompt,
                image_path=img_p,
                end_image_path=end_p,
                width=vw,
                height=vh,
                duration_seconds=req.duration_seconds,
                fps=16,
                steps=6 if lid else 24,
                guidance_scale=1.0 if lid else 5.0,
                seed=req.seed,
                audio_path=aud_p,
                job=j,
            )

        t0 = time.time()
        VIDEOS_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"hf_motion_{req.motion_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        out_p = VIDEOS_OUT_DIR / out_name
        if end_p is not None:
            info = generate_video_clip(
                mode="ffmpeg_motion",
                video_submode="flf2v",
                model_id="ffmpeg-motion-cpu",
                prompt=full_prompt,
                image_path=img_p,
                end_image_path=end_p,
                width=vw,
                height=vh,
                duration_seconds=req.duration_seconds,
                fps=24,
                audio_path=aud_p,
                job=j,
            )
            return info

        info = render_higgsfield_cpu_motion_clip(
            image_path=img_p,
            output_mp4=out_p,
            motion_id=req.motion_id,
            width=vw,
            height=vh,
            fps=24,
            duration_sec=req.duration_seconds,
            audio_path=aud_p,
            job=j,
        )
        meta = {
            "id": out_p.stem,
            "filename": out_name,
            "rel_path": f"outputs/videos/{out_name}",
            "media_url": f"/media/outputs/videos/{out_name}",
            "type": "video",
            "model_id": "higgsfield-ffmpeg-cpu",
            "model_name": f"Higgsfield Motion ({m_spec['label']})",
            "motion_id": req.motion_id,
            "duration_seconds": info["duration_seconds"],
            "width": vw,
            "height": vh,
            "fps": 24,
            "elapsed_seconds": round(time.time() - t0, 2),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        (VIDEOS_OUT_DIR / f"{out_p.stem}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        j.log(f"Clip Higgsfield listo: {out_name} ({info['duration_seconds']}s).", level="success", progress=100.0)
        return meta

    job = job_manager.submit(
        kind="video",
        title=f"🌪️ Higgsfield Motion: {m_spec['label']}",
        fn=_run_hf_motion,
    )
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/higgsfield/smart-clip")
def api_higgsfield_smart_clip(req: SmartClipReq) -> Dict[str, Any]:
    vid_p = _resolve_media_rel(req.video_rel)
    if not vid_p:
        raise HTTPException(status_code=400, detail=f"No se encontró el vídeo: {req.video_rel}")
    job = job_manager.submit(
        kind="video",
        title=f"✂️ Smart Clipper ({req.target_aspect} · {vid_p.name})",
        fn=lambda j: smart_clip_and_reframe_video(
            video_path=vid_p,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            target_aspect=req.target_aspect,
            fade_seconds=req.fade_seconds,
            job=j,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


@app.post("/api/higgsfield/scene-director")
def api_higgsfield_scene_director(req: HiggsfieldSceneDirectorReq) -> Dict[str, Any]:
    if not req.scene_prompt.strip():
        raise HTTPException(status_code=400, detail="Escribe la descripción de la escena para el Auto-Director.")
    d_lines = [dl.model_dump() for dl in req.dialogue_lines]
    job = job_manager.submit(
        kind="lipsync",
        title=f"🎬 Auto-Director Higgsfield: {req.scene_prompt.strip()[:36]}",
        fn=lambda j: run_higgsfield_scene_director(
            job=j,
            scene_prompt=req.scene_prompt,
            resolve_rel_fn=_resolve_media_rel,
            camera_id=req.camera_id,
            lens_id=req.lens_id,
            focal_mm=req.focal_mm,
            aperture=req.aperture,
            lighting_id=req.lighting_id,
            motion_id=req.motion_id,
            video_engine_mode=req.video_engine_mode,
            aspect_ratio=req.aspect_ratio,
            duration_seconds=req.duration_seconds,
            base_image_rel=req.base_image_rel,
            character_ids=req.character_ids,
            dialogue_lines=d_lines,
            ambience_preset=req.ambience_preset,
            apply_lipsync=req.apply_lipsync,
            image_lora_ids=req.image_lora_ids,
            video_lora_ids=req.video_lora_ids,
            seed=req.seed,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


# ==================== COHERENCIA VISUAL, EXPORTAR LOG DE SESIÓN Y ZIP ====================


class CoherenceAnalyzeReq(BaseModel):
    anchor_image_rel: str
    candidate_image_rels: List[str] = Field(min_length=1)
    scene_goal: str = ""
    mode: str = "hybrid_auto"
    strictness_threshold: float = 78.0
    expect_spatial_progression: bool = False


@app.post("/api/coherence/analyze")
def api_analyze_coherence(req: CoherenceAnalyzeReq) -> Dict[str, Any]:
    anchor_p = _resolve_media_rel(req.anchor_image_rel)
    if not anchor_p:
        raise HTTPException(status_code=400, detail=f"No se encontró la imagen ancla: {req.anchor_image_rel}")
    cand_ps: List[Path] = []
    for r in req.candidate_image_rels:
        cp = _resolve_media_rel(r)
        if not cp:
            raise HTTPException(status_code=400, detail=f"No se encontró el fotograma candidato: {r}")
        cand_ps.append(cp)

    job = job_manager.submit(
        kind="coherence",
        title=f"Coherencia ({req.mode} · {len(cand_ps)} fotos vs {anchor_p.name})",
        fn=lambda j: run_coherence_analysis(
            anchor_path=anchor_p,
            candidate_paths=cand_ps,
            scene_goal=req.scene_goal,
            mode=req.mode,
            strictness_threshold=req.strictness_threshold,
            expect_spatial_progression=req.expect_spatial_progression,
            job=j,
        ),
    )
    return {"ok": True, "job": job.to_dict()}


def _generate_current_session_report(fmt: str = "md") -> tuple[str, str]:
    downloaded = [
        {
            "id": m["id"],
            "name": m["name"],
            "category": m["category"],
            "disk_gb": catalog_manager.disk_usage_gb(m["id"]),
        }
        for m in catalog_manager.get_all_definitions()
        if not m.get("builtin_no_download") and catalog_manager.is_downloaded(m["id"])
    ]
    from studio.engines.ltx_gguf_backend import MODEL_ID, gguf_disk_inventory
    gguf = gguf_disk_inventory()
    if gguf["present"]:
        downloaded.append({"id": MODEL_ID, "name": "LTX 2.3 GGUF Q4", "category": "video",
                           "disk_gb": round(gguf["size_bytes"] / 1024**3, 2),
                           "details": f"{gguf['complete_sizes']}/{gguf['total']} componentes con tamaño esperado; hashes no comprobados al exportar"})
    from studio.engines.ltx25_gguf import MODELS as LTX25_MODELS, files_for as ltx25_files, path_for as ltx25_path
    unique_files = {ltx25_path(item): item for mid in LTX25_MODELS for item in ltx25_files(mid)}
    existing = [(path, item) for path, item in unique_files.items() if path.is_file()]
    if existing:
        downloaded.append({"id": "ltx-2.5-gguf-shared-inventory", "name": "LTX 2.5 GGUF, FP8 y componentes compartidos", "category": "video",
                           "disk_gb": round(sum(path.stat().st_size for path, _ in existing) / 1024**3, 2),
                           "details": f"{sum(path.stat().st_size == item[4] for path, item in existing)}/{len(unique_files)} archivos con tamaño esperado; comunes contados una vez; hashes no comprobados al exportar"})
    from studio.disk_inventory import scan_model_files
    external_inventory = scan_model_files()
    return build_full_session_log_document(
        jobs_list=job_manager.list_jobs(limit=500, include_logs=True),
        loaded_summary=memory_manager.status_summary(),
        downloaded_models=downloaded,
        external_model_inventory=external_inventory,
        fmt=fmt,
    )


@app.get("/api/logs/diagnostics")
def api_export_diagnostics() -> FileResponse:
    """Bounded, redacted raw process/tunnel/memory logs; no weights or output media."""
    from studio.diagnostics import export_diagnostic_bundle
    path = export_diagnostic_bundle(DATA_ROOT, TEMP_DIR / f"studio_diagnostics_{uuid.uuid4().hex[:10]}.zip")
    return FileResponse(path, media_type="application/zip", filename=path.name)


@app.get("/api/logs/export")
def api_export_session_log(format: str = "md") -> Response:
    """
    Descarga un documento `.md` o `.txt` con TODO el registro de la sesión desde que se encendió
    Studio IA hasta el instante actual (ideal en móvil para compartir con una IA sin límite de caracteres).
    """
    fmt = "txt" if str(format).lower() == "txt" else "md"
    colab_console_log(f"Generando e imprimiendo documento completo de registro de sesión (.{fmt})...", icon="📄")
    filename, content = _generate_current_session_report(fmt=fmt)
    media_type = "text/plain; charset=utf-8" if fmt == "txt" else "text/markdown; charset=utf-8"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return Response(content=content.encode("utf-8"), media_type=media_type, headers=headers)


@app.get("/api/export/zip")
def api_export_zip() -> StreamingResponse:
    """Empaqueta todas las imágenes, vídeos, voces, montajes y el log completo de sesión en un .zip descargable."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub_name, folder in (
            ("imagenes", IMAGES_OUT_DIR),
            ("videos", VIDEOS_OUT_DIR),
            ("voces_audio", AUDIO_OUT_DIR),
            ("montajes_mp4", MONTAGES_OUT_DIR),
            ("modelos_3d", MODELS_OUT_DIR),
            ("mundos_3d", WORLDS_OUT_DIR),
        ):
            if not folder.exists():
                continue
            for fp in sorted(folder.iterdir()):
                if fp.is_file():
                    zf.write(fp, arcname=f"{sub_name}/{fp.name}")
        try:
            log_fn, log_body = _generate_current_session_report(fmt="md")
            zf.writestr(f"registro_sesion/{log_fn}", log_body.encode("utf-8"))
        except Exception:
            pass
    buf.seek(0)
    _export_tracker["last_export_ts"] = time.time()
    colab_console_log("Archivo .zip de resultados empaquetado y enviado al navegador.", icon="📦")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    headers = {"Content-Disposition": f'attachment; filename="studio_ia_resultados_{stamp}.zip"'}
    return StreamingResponse(buf, media_type="application/zip", headers=headers)


@app.post("/api/system/shutdown")
def api_shutdown_colab() -> Dict[str, Any]:
    memory_manager.unload_all()
    res = request_colab_shutdown()
    return res


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    colab_console_log(f"Servidor FastAPI Studio IA escuchando en puerto {port}.", icon="🟢")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning", access_log=False)
