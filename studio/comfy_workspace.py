"""Managed, built-in-only ComfyUI workspace for Studio and MCP agents.

This service provisions a separate checkout of Studio's pinned official ComfyUI,
then runs a loopback-only process with isolated input/output directories. Custom
nodes are explicitly disabled. The public Studio surface must call these helpers
rather than exposing the Comfy port directly.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from studio.config import (
    AUDIO_OUT_DIR, DATA_ROOT, IMAGES_OUT_DIR, MODELS_DIR, MONTAGES_OUT_DIR,
    UPLOADS_DIR, VIDEOS_OUT_DIR, is_colab_env,
)

ROOT = DATA_ROOT / "runtimes" / "comfyui-studio"
WORKSPACE = DATA_ROOT / "comfy-workspace"
INPUT_DIR = WORKSPACE / "input"
OUTPUT_DIR = WORKSPACE / "output"
TEMP_DIR = WORKSPACE / "temp"
COMFY_MODELS_DIR = MODELS_DIR / "comfyui"
SHARED_MODEL_PATHS = WORKSPACE / "studio_extra_model_paths.yaml"
COMFY_MODEL_CATEGORIES = {
    "checkpoints", "diffusion_models", "loras", "vae", "text_encoders",
    "clip_vision", "controlnet", "embeddings", "upscale_models", "audio_encoders", "diffusers",
}
SAFE_MODEL_SUFFIXES = {
    ".safetensors", ".gguf", ".json", ".txt", ".model", ".vocab", ".merges", ".tiktoken",
}
MAX_COMFY_DOWNLOAD_BYTES = 100 * 1024**3
MAX_GRAPH_NODES = 128
MAX_GRAPH_BYTES = 512 * 1024
NODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_LOCK = threading.RLock()
_PROC: subprocess.Popen | None = None
_PORT: int | None = None
_BASE = ""
_LOG = None
_STATE = "stopped"
_ERROR = ""
_STARTED_AT = 0.0
_UI_URL = ""
_UI_ERROR = ""
_TUNNEL_PROC: subprocess.Popen | None = None
_PROXY_PORT: int | None = None
_PROXY_THREAD: threading.Thread | None = None
_PROXY_STOP = threading.Event()
_PROXY_READY = threading.Event()


def _shared_model_paths(definitions: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map Studio-managed artifacts to stock ComfyUI model folders without copying weights."""
    paths: dict[str, set[str]] = {}
    role_folder = {
        "lora": "loras", "lora_lightning": "loras",
        "transformer_cfg": "diffusion_models", "transformer_fp8": "diffusion_models",
        "transformer_full": "diffusion_models", "text_encoder_bf16": "text_encoders",
        "vae": "vae", "audio_vae": "audio_encoders", "clip_vision": "clip_vision",
        "controlnet": "controlnet", "upscale_model": "upscale_models",
    }
    models_root = MODELS_DIR.resolve()
    for definition in definitions:
        if definition.get("validation_state") == "candidate":
            continue
        model_id = str(definition.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", model_id):
            continue
        for artifact in definition.get("artifacts") or []:
            subdir = str(artifact.get("subdir") or "")
            if not subdir or Path(subdir).is_absolute() or ".." in Path(subdir).parts:
                continue
            artifact_dir = (models_root / model_id / subdir).resolve()
            if models_root not in artifact_dir.parents:
                continue
            role = str(artifact.get("role") or "")
            folder = role_folder.get(role)
            if not folder and role == "base":
                has_diffusers_layout = (
                    artifact.get("verify_file") == "model_index.json"
                    or "model_index.json" in (artifact.get("allow_patterns") or [])
                )
                filename = str(artifact.get("filename") or "").lower()
                if has_diffusers_layout:
                    folder = "diffusers"
                elif filename.endswith(".safetensors"):
                    folder = "checkpoints"
            if folder:
                paths.setdefault(folder, set()).add(str(artifact_dir))
    return paths


def _write_shared_model_paths_config(definitions: list[dict[str, Any]] | None = None) -> Path:
    if definitions is None:
        from studio.catalog import catalog_manager
        definitions = catalog_manager.get_all_definitions()
    paths = _shared_model_paths(definitions)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    lines = ["studio_shared_models:"]
    for folder in sorted(paths):
        lines.append(f"  {folder}: |")
        for model_path in sorted(paths[folder]):
            lines.append(f"    {model_path}")
    config = SHARED_MODEL_PATHS
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def _validate_hf_download(repo_id: str, files: list[str], model_type: str, model_name: str, max_size_gb: float) -> tuple[list[str], str, str, int]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", repo_id or ""):
        raise ValueError("INVALID_HF_REPO_ID")
    if model_type not in COMFY_MODEL_CATEGORIES:
        raise ValueError("INVALID_COMFY_MODEL_CATEGORY")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", model_name or ""):
        raise ValueError("INVALID_COMFY_MODEL_NAME")
    if not isinstance(files, list) or not files or len(files) > 128:
        raise ValueError("COMFY_DOWNLOAD_FILES_REQUIRED: 1-128 rutas exactas")
    clean_files = []
    for item in files:
        if not isinstance(item, str) or not item or "\\" in item:
            raise ValueError("INVALID_HF_FILENAME")
        path = Path(item)
        if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
            raise ValueError("INVALID_HF_FILENAME")
        if path.suffix.lower() not in SAFE_MODEL_SUFFIXES:
            raise ValueError(f"UNSAFE_MODEL_FILE_TYPE:{path.suffix or 'no extension'}")
        clean_files.append(path.as_posix())
    if len(set(clean_files)) != len(clean_files):
        raise ValueError("DUPLICATE_HF_FILENAMES")
    try:
        max_bytes = int(float(max_size_gb) * (1024**3))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("INVALID_MAX_SIZE_GB") from exc
    if max_bytes <= 0 or max_bytes > MAX_COMFY_DOWNLOAD_BYTES:
        raise ValueError("MAX_SIZE_GB_MUST_BE_BETWEEN_0_AND_100")
    return clean_files, model_type, model_name, max_bytes


def download_comfy_model_job(repo_id: str, files: list[str], model_type: str, model_name: str,
                             revision: str = "main", max_size_gb: float = 80.0) -> dict[str, Any]:
    clean_files, model_type, model_name, max_bytes = _validate_hf_download(
        repo_id, files, model_type, model_name, max_size_gb)
    if not isinstance(revision, str) or not revision or len(revision) > 128 or any(c.isspace() for c in revision):
        raise ValueError("INVALID_HF_REVISION")
    from studio.jobs import job_manager

    def _download(job):
        from huggingface_hub import HfApi, hf_hub_download
        from tqdm.auto import tqdm as std_tqdm
        import io

        from studio.catalog import catalog_manager
        token = catalog_manager.get_hf_token()
        api = HfApi(token=token)
        info = api.model_info(repo_id=repo_id, revision=revision, files_metadata=True)
        commit = str(getattr(info, "sha", "") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise RuntimeError("HF_COMMIT_COULD_NOT_BE_PINNED")
        siblings = {str(s.rfilename): int(getattr(s, "size", 0) or 0) for s in (info.siblings or [])}
        missing = [name for name in clean_files if name not in siblings]
        if missing:
            raise ValueError("HF_FILES_NOT_FOUND:" + ",".join(missing[:5]))
        sizes = [siblings[name] for name in clean_files]
        if any(size <= 0 for size in sizes):
            raise ValueError("HF_FILE_SIZE_UNKNOWN")
        total = sum(sizes)
        if total > max_bytes:
            raise ValueError(f"COMFY_DOWNLOAD_LIMIT_EXCEEDED:{total}:{max_bytes}")
        COMFY_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models_root = MODELS_DIR.resolve()
        comfy_root = COMFY_MODELS_DIR.resolve()
        if models_root not in comfy_root.parents:
            raise ValueError("COMFY_MODEL_ROOT_REJECTED")
        free = shutil.disk_usage(COMFY_MODELS_DIR).free
        reserve = max(1024**3, int(total * 0.02))
        if free < total + reserve:
            raise RuntimeError(f"COMFY_DISK_SPACE_LOW: требуется {total / (1024**3):.2f} GiB más espacio adicional de seguridad")
        category_root = (comfy_root / model_type).resolve()
        if comfy_root not in category_root.parents:
            raise ValueError("COMFY_MODEL_CATEGORY_REJECTED")
        target_dir = (category_root / model_name).resolve()
        if category_root not in target_dir.parents:
            raise ValueError("COMFY_MODEL_DESTINATION_REJECTED")
        target_dir.mkdir(parents=True, exist_ok=True)

        class _JobTqdm(std_tqdm):
            def __init__(self, *args, **kwargs):
                self._job = job
                kwargs["file"] = io.StringIO()
                kwargs["disable"] = False
                kwargs.pop("name", None)
                super().__init__(*args, **kwargs)

            def update(self, n=1):
                self._job.check_cancelled()
                result = super().update(n)
                self._job.heartbeat(step=f"Descargando modelo ComfyUI · {model_name}")
                return result

        downloaded = []
        for index, filename in enumerate(clean_files, 1):
            job.check_cancelled()
            job.log(f"Descargando {filename} ({sizes[index - 1] / (1024**3):.2f} GiB), fijado a {commit[:12]}.",
                    step=f"Archivo {index}/{len(clean_files)}")
            path = Path(hf_hub_download(
                repo_id=repo_id, filename=filename, local_dir=str(target_dir),
                token=token, revision=commit, tqdm_class=_JobTqdm,
            ))
            if not path.is_file() or path.stat().st_size != sizes[index - 1]:
                raise RuntimeError(f"COMFY_DOWNLOAD_VERIFY_FAILED:{filename}")
            downloaded.append({"filename": filename, "size_bytes": path.stat().st_size})
        shutil.rmtree(target_dir / ".cache" / "huggingface", ignore_errors=True)
        return {"repo_id": repo_id, "revision": commit, "model_type": model_type,
                "model_name": model_name, "files": downloaded, "total_bytes": total,
                "shared_with_studio_storage": True,
                "studio_engine_compatibility": "requiere una receta Studio compatible; disponible directamente en ComfyUI"}

    job = job_manager.submit(kind="comfy_model_download", title=f"Descargar modelo ComfyUI · {model_name}", fn=_download)
    return {"ok": True, "job_id": job.id, "status": job.status,
            "target": f"models/comfyui/{model_type}/{model_name}", "files": len(clean_files)}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _alive() -> bool:
    return _PROC is not None and _PROC.poll() is None


def _set_state(state: str, error: str = "") -> None:
    global _STATE, _ERROR
    with _LOCK:
        _STATE, _ERROR = state, error[:500]


def _wait_ready(proc: subprocess.Popen, base: str, job: Any, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job.check_cancelled()
        if proc.poll() is not None:
            raise RuntimeError("COMFY_SERVER_EXITED_DURING_START")
        try:
            response = requests.get(base + "/system_stats", timeout=2)
            if response.ok:
                return
        except requests.RequestException:
            pass
        job.heartbeat(step="Iniciando ComfyUI seguro…")
        time.sleep(0.5)
    raise TimeoutError("COMFY_SERVER_START_TIMEOUT")


def _comfy_proxy_authorized(headers: Any, cookies: Any, query: Any) -> bool:
    """El túnel de ComfyUI es otro origen público: exige el mismo token de acceso.

    Sin STUDIO_ACCESS_TOKEN (desarrollo local) se mantiene el comportamiento
    anterior. Con token, vale la cookie de sesión de este origen (se crea al
    entrar una vez con ?acceso=<token> desde la UI autenticada de Studio) o
    la cabecera X-Studio-Access-Token.
    """
    from studio import access_auth

    if not access_auth.access_auth_enabled():
        return True
    if access_auth.session_cookie_is_valid((cookies or {}).get(access_auth.COOKIE_NAME, "")):
        return True
    if access_auth.verify_access_token((headers or {}).get("X-Studio-Access-Token", "")):
        return True
    return access_auth.verify_access_token((query or {}).get("acceso", ""))


def _proxy_target(base: str, request_path: str) -> str:
    return base.rstrip("/") + "/" + request_path.lstrip("/")


def _start_ui_proxy(base: str) -> int:
    """Run a same-origin Comfy reverse proxy for the separate quick-tunnel origin.

    The public quick-tunnel URL is a capability URL; the Comfy server itself stays
    loopback-only. Custom nodes are disabled, and the proxy strips framing headers
    so Studio can show the native ComfyUI canvas in an iframe.
    """
    global _PROXY_PORT, _PROXY_THREAD
    try:
        import aiohttp
        from aiohttp import web
    except ImportError as exc:
        raise RuntimeError("COMFY_PROXY_DEPENDENCY_MISSING:aiohttp") from exc
    with _LOCK:
        if _PROXY_THREAD and _PROXY_THREAD.is_alive() and _PROXY_PORT:
            return _PROXY_PORT
        port = _free_port()
        _PROXY_PORT = port
        _PROXY_STOP.clear()
        _PROXY_READY.clear()

    async def handler(request):
        from studio import access_auth

        if not _comfy_proxy_authorized(request.headers, request.cookies, request.query):
            return web.Response(status=401, text="Acceso no autorizado. Abre ComfyUI desde la interfaz de Studio con sesión iniciada.")
        # Primer acceso con ?acceso=<token>: deja cookie de sesión en este
        # origen y redirige a la URL limpia para que el token no quede en la barra.
        if access_auth.access_auth_enabled() and request.query.get("acceso"):
            clean = request.rel_url.with_query(
                {k: v for k, v in request.query.items() if k != "acceso"})
            resp = web.HTTPFound(str(clean))
            resp.set_cookie(access_auth.COOKIE_NAME, access_auth.make_session_cookie_value(),
                            max_age=access_auth.SESSION_TTL_SECONDS, httponly=True,
                            samesite="Lax", secure=True, path="/")
            raise resp
        target = _proxy_target(base, request.rel_url.raw_path_qs)
        if request.headers.get("Upgrade", "").lower() == "websocket":
            client_ws = web.WebSocketResponse(autoping=True)
            await client_ws.prepare(request)
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(target, headers={"Origin": base}, autoping=True) as upstream:
                        async def from_browser():
                            async for message in client_ws:
                                if message.type == aiohttp.WSMsgType.TEXT:
                                    await upstream.send_str(message.data)
                                elif message.type == aiohttp.WSMsgType.BINARY:
                                    await upstream.send_bytes(message.data)
                                elif message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                        async def from_comfy():
                            async for message in upstream:
                                if message.type == aiohttp.WSMsgType.TEXT:
                                    await client_ws.send_str(message.data)
                                elif message.type == aiohttp.WSMsgType.BINARY:
                                    await client_ws.send_bytes(message.data)
                                elif message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                        tasks = [asyncio.create_task(from_browser()), asyncio.create_task(from_comfy())]
                        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in pending:
                            task.cancel()
            except Exception:
                if not client_ws.closed:
                    await client_ws.close(code=1011, message=b"Comfy proxy failed")
            return client_ws

        blocked = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host"}
        request_headers = {k: v for k, v in request.headers.items() if k.lower() not in blocked}
        if "Origin" in request_headers:
            request_headers["Origin"] = base
        if "Referer" in request_headers:
            request_headers["Referer"] = base + "/"
        body = await request.read() if request.can_read_body else None
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(request.method, target, headers=request_headers, data=body,
                                           allow_redirects=False, timeout=aiohttp.ClientTimeout(total=3600)) as upstream:
                    payload = await upstream.read()
                    response_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in blocked | {"content-length", "content-encoding"}}
                    for header in list(response_headers):
                        if header.lower() == "x-frame-options":
                            response_headers.pop(header, None)
                        elif header.lower() == "content-security-policy":
                            policy = response_headers.pop(header)
                            response_headers[header] = "; ".join(
                                part for part in policy.split(";") if not part.strip().lower().startswith("frame-ancestors")
                            )
                    return web.Response(body=payload, status=upstream.status, headers=response_headers)
        except Exception as exc:
            return web.json_response({"error": f"COMFY_PROXY_ERROR:{type(exc).__name__}"}, status=502)

    async def serve():
        app = web.Application(client_max_size=100 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", handler)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        _PROXY_READY.set()
        while not _PROXY_STOP.is_set():
            await asyncio.sleep(0.2)
        await runner.cleanup()

    thread_errors: list[Exception] = []
    def thread_main():
        try:
            asyncio.run(serve())
        except Exception as exc:
            thread_errors.append(exc)
            _PROXY_READY.set()

    _PROXY_THREAD = threading.Thread(target=thread_main, name="studio-comfy-proxy", daemon=True)
    _PROXY_THREAD.start()
    if not _PROXY_READY.wait(timeout=10):
        raise TimeoutError("COMFY_PROXY_START_TIMEOUT")
    if thread_errors or not _PROXY_THREAD.is_alive():
        error = thread_errors[0] if thread_errors else RuntimeError("proxy thread exited")
        raise RuntimeError(f"COMFY_PROXY_START_FAILED:{type(error).__name__}:{error}")
    return port


def _start_public_tunnel(port: int) -> tuple[subprocess.Popen | None, str | None]:
    # The native editor is served on its own ephemeral Cloudflare origin so its
    # root-relative API and WebSocket routes work without unsafe same-origin proxying.
    if not is_colab_env():
        return None, None
    try:
        from launch_colab import start_cloudflared_tunnel
        return start_cloudflared_tunnel(port)
    except Exception:
        return None, None


def _stop_public_tunnel(proc: subprocess.Popen | None) -> None:
    if not proc or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)
    except OSError:
        pass


def _stop_ui_proxy() -> None:
    global _PROXY_THREAD, _PROXY_PORT
    thread = _PROXY_THREAD
    _PROXY_STOP.set()
    if thread and thread.is_alive():
        thread.join(timeout=3)
    _PROXY_THREAD = None
    _PROXY_PORT = None


def _ensure_official_runtime(job: Any) -> Path:
    """Provision only the pinned upstream ComfyUI repository, with no custom nodes."""
    from studio.engines.ltx_gguf_backend import COMFY_COMMIT, _command, _prepare_venv, _setup_env

    source = ROOT / "comfy"
    marker = ROOT / "ready.json"
    py = ROOT / "venv" / "bin" / "python"
    try:
        ready = json.loads(marker.read_text(encoding="utf-8"))
        head = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        clean = subprocess.run(
            ["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"],
            timeout=10,
        ).returncode == 0
        if ready == {"comfy": COMFY_COMMIT} and head == COMFY_COMMIT and clean and py.is_file() and (source / "main.py").is_file():
            return py
        if head != COMFY_COMMIT or not clean:
            raise RuntimeError("COMFY_RUNTIME_MODIFIED: el runtime oficial fijado cambió; no se ejecutará código modificado")
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    ROOT.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        _command(["git", "clone", "--no-checkout", "https://github.com/Comfy-Org/ComfyUI.git", str(source)],
                 job, stage="Descargando ComfyUI oficial", timeout=600)
    if not (source / ".git").is_dir():
        raise RuntimeError("COMFY_RUNTIME_CONFLICT: el directorio existente no es un checkout oficial gestionado; no se modifica")
    _command(["git", "-C", str(source), "checkout", "--detach", COMFY_COMMIT],
             job, stage="Fijando versión oficial de ComfyUI", timeout=120)
    py = _prepare_venv(job, ROOT)
    _command([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "-r", str(source / "requirements.txt")],
             job, stage="Instalando dependencias oficiales de ComfyUI", timeout=2400, env=_setup_env())
    _command([str(py), str(source / "main.py"), "--help"],
             job, stage="Verificando ComfyUI oficial", timeout=90, env=_setup_env())
    marker.write_text(json.dumps({"comfy": COMFY_COMMIT}), encoding="utf-8")
    return py


def start(job: Any) -> dict[str, Any]:
    """Install the pinned runtime if needed and start a built-in-only workspace."""
    global _PROC, _PORT, _BASE, _LOG, _STARTED_AT, _UI_URL, _UI_ERROR, _TUNNEL_PROC
    with _LOCK:
        if _alive():
            return get_status()
        if _STATE in ("installing", "starting"):
            return get_status()
        _STATE, _ERROR = "installing", ""
    try:
        # Separate root and install only upstream ComfyUI: no GGUF repo, custom
        # node source, extension code, or community requirements are installed.
        from studio.engines.ltx_gguf_backend import _runtime_env

        py = _ensure_official_runtime(job)
        job.check_cancelled()
        for folder in (INPUT_DIR, OUTPUT_DIR, TEMP_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        for folder in (
            "checkpoints", "configs", "loras", "vae", "text_encoders", "diffusion_models",
            "clip_vision", "style_models", "embeddings", "diffusers", "controlnet",
            "upscale_models", "audio_encoders", "model_patches",
        ):
            (COMFY_MODELS_DIR / folder).mkdir(parents=True, exist_ok=True)
        model_paths_config = _write_shared_model_paths_config()
        port = _free_port()
        source = ROOT / "comfy"
        if not py.is_file() or not (source / "main.py").is_file():
            raise RuntimeError("COMFY_PINNED_RUNTIME_MISSING")
        command = [
            str(py), str(source / "main.py"),
            "--listen", "127.0.0.1", "--port", str(port),
            "--input-directory", str(INPUT_DIR),
            "--output-directory", str(OUTPUT_DIR),
            "--temp-directory", str(TEMP_DIR),
            "--models-directory", str(COMFY_MODELS_DIR),
            "--extra-model-paths-config", str(model_paths_config),
            "--disable-auto-launch", "--disable-all-custom-nodes",
        ]
        try:
            import torch  # type: ignore
            if not torch.cuda.is_available():
                command.append("--cpu")
        except Exception:
            command.append("--cpu")
        with _LOCK:
            _STATE = "starting"
            _PORT = port
            _BASE = f"http://127.0.0.1:{port}"
            _LOG = (WORKSPACE / "comfyui.log").open("ab")
            _PROC = subprocess.Popen(
                command,
                cwd=source,
                env=_runtime_env(),
                stdout=_LOG,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            proc, base = _PROC, _BASE
        _wait_ready(proc, base, job)
        _STARTED_AT = time.time()
        _set_state("running")
        try:
            proxy_port = _start_ui_proxy(base)
            tunnel_proc, tunnel_url = _start_public_tunnel(proxy_port)
            with _LOCK:
                _TUNNEL_PROC = tunnel_proc
                _UI_URL = tunnel_url or ""
                _UI_ERROR = "" if tunnel_url else "No se pudo abrir el túnel privado de la interfaz ComfyUI."
            if tunnel_url:
                job.log("Interfaz ComfyUI lista en un origen efímero separado; el servidor de nodos sigue ligado a loopback.", level="success")
            else:
                job.log("El motor ComfyUI está activo, pero no se obtuvo un enlace externo para la interfaz.", level="warning")
        except Exception as proxy_exc:
            with _LOCK:
                _UI_ERROR = f"{type(proxy_exc).__name__}: {proxy_exc}"[:300]
            job.log("ComfyUI API está activa; la interfaz web no pudo iniciarse.", level="warning")
        return get_status()
    except Exception as exc:
        stop()
        _set_state("error", f"{type(exc).__name__}: {exc}")
        raise


def start_job() -> dict[str, Any]:
    """Queue setup/start through Studio's managed job manager."""
    from studio.jobs import job_manager

    with _LOCK:
        if _alive():
            return {"ok": True, "status": "running"}
        if _STATE in ("installing", "starting"):
            running = job_manager.list_jobs(limit=20, include_logs=False)
            current = next((j for j in running if j.get("kind") == "comfy_workspace" and j.get("status") in ("queued", "running")), None)
            return {"ok": True, "status": _STATE, "job_id": current.get("id") if current else None}
    # Keep the pending state in JobManager rather than pre-marking _STATE here:
    # start() must own the installing -> starting -> running transitions. A dedup
    # key makes concurrent calls idempotent while the executor has not entered start().
    job = job_manager.submit(
        kind="comfy_workspace",
        title="ComfyUI integrado · nodos oficiales",
        fn=start,
        dedup_key="comfy_workspace_start",
    )
    return {"ok": True, "status": job.status, "job_id": job.id}


def stop() -> dict[str, Any]:
    global _PROC, _PORT, _BASE, _LOG, _STATE, _STARTED_AT, _TUNNEL_PROC, _UI_URL, _UI_ERROR
    with _LOCK:
        proc, log, tunnel = _PROC, _LOG, _TUNNEL_PROC
        _PROC, _LOG, _PORT, _BASE, _TUNNEL_PROC = None, None, None, "", None
        _UI_URL, _UI_ERROR = "", ""
        _STARTED_AT = 0.0
        _STATE = "stopping" if proc and proc.poll() is None else "stopped"
    _stop_public_tunnel(tunnel)
    _stop_ui_proxy()
    if proc and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=3)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        except ProcessLookupError:
            pass
    if log:
        try:
            log.close()
        except OSError:
            pass
    _set_state("stopped")
    return get_status()


def get_status(include_ui_url: bool = False) -> dict[str, Any]:
    with _LOCK:
        alive = _alive()
        if _STATE == "running" and not alive:
            state = "stopped"
        else:
            state = _STATE
        result = {
            "ok": True,
            "status": state,
            "pid": _PROC.pid if alive and _PROC else None,
            "started_at": _STARTED_AT or None,
            "error": _ERROR,
            "ui_available": bool(_UI_URL),
            "ui_error": _UI_ERROR,
            "custom_nodes_enabled": False,
            "runtime_installed": (ROOT / "ready.json").is_file(),
            "built_in_nodes_only": True,
            "shared_models_root": str(MODELS_DIR),
            "comfy_model_folders": str(COMFY_MODELS_DIR),
            "shared_model_paths_configured": SHARED_MODEL_PATHS.is_file(),
        }
        if include_ui_url:
            # Solo lo pide la API autenticada de Studio: el enlace lleva el
            # token de acceso una vez y el proxy lo cambia por cookie.
            from studio import access_auth

            ui_url = _UI_URL
            if ui_url and access_auth.access_auth_enabled():
                sep = "&" if "?" in ui_url else "?"
                ui_url = f"{ui_url}{sep}acceso={access_auth.expected_access_token()}"
            result["ui_url"] = ui_url
        return result


def _base_url() -> str:
    with _LOCK:
        if not _alive() or not _BASE:
            raise RuntimeError("COMFY_WORKSPACE_NOT_RUNNING")
        return _BASE


def search_nodes(query: str = "", limit: int = 40, offset: int = 0) -> dict[str, Any]:
    base = _base_url()
    response = requests.get(base + "/object_info", timeout=25)
    response.raise_for_status()
    needle = query.strip().casefold()
    all_nodes = []
    for node_id, info in response.json().items():
        module = str(info.get("python_module") or "")
        if "custom_nodes" in module.casefold() or module.casefold().startswith("custom."):
            continue
        label = str(info.get("display_name") or info.get("name") or node_id)
        description = str(info.get("description") or "")
        if needle and needle not in " ".join((node_id, label, description)).casefold():
            continue
        required = info.get("input", {}).get("required", {})
        optional = info.get("input", {}).get("optional", {})
        all_nodes.append({
            "class_type": node_id,
            "name": label,
            "description": description[:400],
            "inputs": {**required, **optional},
            "outputs": info.get("output", []),
            "output_names": info.get("output_name", []),
        })
    safe_limit = max(1, min(100, int(limit)))
    safe_offset = max(0, min(10000, int(offset)))
    page = all_nodes[safe_offset:safe_offset + safe_limit]
    return {
        "ok": True, "count": len(page), "total": len(all_nodes),
        "limit": safe_limit, "offset": safe_offset,
        "built_in_nodes_only": True, "nodes": page,
    }


def get_node_info(class_type: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", class_type):
        raise ValueError("INVALID_COMFY_NODE_CLASS")
    base = _base_url()
    response = requests.get(f"{base}/object_info/{class_type}", timeout=25)
    response.raise_for_status()
    payload = response.json()
    info = payload.get(class_type) if isinstance(payload, dict) else None
    if not isinstance(info, dict):
        raise ValueError("COMFY_NODE_NOT_FOUND")
    module = str(info.get("python_module") or "")
    if "custom_nodes" in module.casefold() or module.casefold().startswith("custom."):
        raise ValueError("CUSTOM_NODE_BLOCKED")
    return {"ok": True, "class_type": class_type, "built_in_nodes_only": True, "node": info}


def validate_graph(graph: Any) -> dict[str, Any]:
    if not isinstance(graph, dict) or not graph:
        raise ValueError("WORKFLOW_GRAPH_REQUIRED")
    if len(graph) > MAX_GRAPH_NODES:
        raise ValueError(f"WORKFLOW_TOO_MANY_NODES: máximo {MAX_GRAPH_NODES}")
    try:
        size = len(json.dumps(graph, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ValueError("WORKFLOW_NOT_JSON_SERIALIZABLE") from exc
    if size > MAX_GRAPH_BYTES:
        raise ValueError(f"WORKFLOW_TOO_LARGE: máximo {MAX_GRAPH_BYTES} bytes")
    base = _base_url()
    response = requests.get(base + "/object_info", timeout=25)
    response.raise_for_status()
    available = response.json()
    errors: list[dict[str, str]] = []
    node_ids = {str(key) for key in graph}
    for raw_id, node in graph.items():
        node_id = str(raw_id)
        if not NODE_ID_RE.fullmatch(node_id):
            errors.append({"node_id": node_id[:64], "error": "INVALID_NODE_ID"})
            continue
        if not isinstance(node, dict) or not isinstance(node.get("inputs", {}), dict):
            errors.append({"node_id": node_id, "error": "INVALID_NODE_SPEC"})
            continue
        class_type = str(node.get("class_type") or "")
        info = available.get(class_type)
        if not info:
            errors.append({"node_id": node_id, "error": f"NODE_NOT_INSTALLED_OR_NOT_BUILT_IN:{class_type[:100]}"})
            continue
        module = str(info.get("python_module") or "")
        if "custom_nodes" in module.casefold() or module.casefold().startswith("custom."):
            errors.append({"node_id": node_id, "error": "CUSTOM_NODE_BLOCKED"})
            continue
        schema = info.get("input", {})
        required = schema.get("required", {}) if isinstance(schema, dict) else {}
        optional = schema.get("optional", {}) if isinstance(schema, dict) else {}
        allowed_inputs = set(required) | set(optional)
        given_inputs = set(node.get("inputs", {}))
        missing = sorted(set(required) - given_inputs)
        unknown = sorted(given_inputs - allowed_inputs)
        if missing:
            errors.append({"node_id": node_id, "error": "MISSING_INPUTS:" + ",".join(missing[:20])})
        if unknown:
            errors.append({"node_id": node_id, "error": "UNKNOWN_INPUTS:" + ",".join(unknown[:20])})
        for value in node.get("inputs", {}).values():
            # Comfy links are [numeric_node_id, output_index]. Ignore ordinary
            # arrays such as [width, height] rather than misreading them as links.
            if (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                    and value[0].isdigit() and type(value[1]) is int):
                source_id = str(value[0])
                if source_id not in node_ids:
                    errors.append({"node_id": node_id, "error": f"BROKEN_LINK:{source_id}"})
                else:
                    source_type = str((graph.get(source_id) or {}).get("class_type") or "")
                    source_info = available.get(source_type) or {}
                    outputs = source_info.get("output") or []
                    if value[1] < 0 or value[1] >= len(outputs):
                        errors.append({"node_id": node_id, "error": f"INVALID_OUTPUT_INDEX:{source_id}:{value[1]}"})
    return {"ok": not errors, "node_count": len(graph), "errors": errors, "bytes": size}


def _prompt_id(prompt_id: str) -> str:
    if not isinstance(prompt_id, str) or not re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", prompt_id
    ):
        raise ValueError("INVALID_COMFY_PROMPT_ID: se requiere el UUID devuelto por ComfyUI")
    return prompt_id


def _queue_entry(entry: Any, state: str) -> dict[str, Any] | None:
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        return None
    prompt = entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else {}
    return {
        "number": entry[0], "prompt_id": str(entry[1]), "status": state,
        "node_count": len(prompt),
    }


def get_queue() -> dict[str, Any]:
    response = requests.get(_base_url() + "/queue", timeout=20)
    response.raise_for_status()
    payload = response.json()
    running = [item for item in (_queue_entry(e, "running") for e in payload.get("queue_running", [])) if item]
    pending = [item for item in (_queue_entry(e, "queued") for e in payload.get("queue_pending", [])) if item]
    return {"ok": True, "running": running, "pending": pending,
            "running_count": len(running), "pending_count": len(pending)}


def cancel_prompt(prompt_id: str) -> dict[str, Any]:
    prompt_id = _prompt_id(prompt_id)
    response = requests.post(f"{_base_url()}/api/jobs/{prompt_id}/cancel", timeout=20)
    response.raise_for_status()
    payload = response.json()
    return {"ok": True, "prompt_id": prompt_id, "cancelled": bool(payload.get("cancelled")),
            "queue": get_queue()}


def interrupt_prompt(prompt_id: str = "") -> dict[str, Any]:
    prompt_id = _prompt_id(prompt_id) if prompt_id else ""
    body = {"prompt_id": prompt_id} if prompt_id else {}
    response = requests.post(_base_url() + "/interrupt", json=body, timeout=20)
    response.raise_for_status()
    return {"ok": True, "prompt_id": prompt_id or None, "message": "Se envió la interrupción a ComfyUI."}


def free_comfy_memory(unload_models: bool = False, free_memory: bool = False) -> dict[str, Any]:
    if type(unload_models) is not bool or type(free_memory) is not bool:
        raise ValueError("COMFY_MEMORY_FLAGS_MUST_BE_BOOLEAN")
    if not unload_models and not free_memory:
        raise ValueError("COMFY_MEMORY_ACTION_REQUIRED")
    response = requests.post(_base_url() + "/free", json={
        "unload_models": unload_models, "free_memory": free_memory,
    }, timeout=20)
    response.raise_for_status()
    return {"ok": True, "unload_models": unload_models, "free_memory": free_memory,
            "message": "Se envió la solicitud de liberación de memoria a ComfyUI."}


def clear_pending_queue(confirm: bool) -> dict[str, Any]:
    if confirm is not True:
        raise ValueError("CONFIRMATION_REQUIRED: establece confirm=true para vaciar los trabajos pendientes")
    before = get_queue()
    response = requests.post(_base_url() + "/queue", json={"clear": True}, timeout=20)
    response.raise_for_status()
    after = get_queue()
    return {"ok": after["pending_count"] == 0, "removed_count": before["pending_count"] - after["pending_count"],
            "queue": after}


def _history_outputs(history: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for node_id, node in (history.get("outputs") or {}).items():
        if not isinstance(node, dict):
            continue
        for kind in ("images", "videos", "audio"):
            for item in node.get(kind, []) if isinstance(node.get(kind), list) else []:
                if not isinstance(item, dict) or item.get("type", "output") != "output":
                    continue
                filename = str(item.get("filename") or "")
                subfolder = str(item.get("subfolder") or "")
                target = (OUTPUT_DIR / subfolder / filename).resolve()
                if not filename or OUTPUT_DIR.resolve() not in target.parents or not target.is_file():
                    continue
                found.append({
                    "node_id": str(node_id), "kind": kind, "filename": filename,
                    "subfolder": subfolder, "rel_path": target.relative_to(DATA_ROOT.resolve()).as_posix(),
                    "media_url": "/media/" + target.relative_to(DATA_ROOT.resolve()).as_posix(),
                    "size_bytes": target.stat().st_size,
                })
    return found


def list_history(limit: int = 20) -> dict[str, Any]:
    safe_limit = max(1, min(100, int(limit)))
    response = requests.get(_base_url() + "/history", params={"max_items": safe_limit}, timeout=25)
    response.raise_for_status()
    payload = response.json()
    entries = []
    for prompt_id, item in payload.items():
        if not isinstance(item, dict):
            continue
        status = item.get("status") if isinstance(item.get("status"), dict) else {}
        entries.append({
            "prompt_id": str(prompt_id),
            "status": status.get("status_str", "completed"),
            "outputs": _history_outputs(item),
            "node_errors": item.get("node_errors", {}),
        })
    return {"ok": True, "count": len(entries), "history": entries}


def delete_history(prompt_id: str) -> dict[str, Any]:
    prompt_id = _prompt_id(prompt_id)
    response = requests.post(_base_url() + "/history", json={"delete": [prompt_id]}, timeout=20)
    response.raise_for_status()
    return {"ok": True, "prompt_id": prompt_id, "deleted": True}


def import_asset(rel_path: str, max_bytes: int = 500 * 1024 * 1024) -> dict[str, Any]:
    """Copy any file from approved Studio asset folders into ComfyUI input."""
    raw = str(rel_path or "").replace("\\", "/").strip()
    if raw.startswith("/media/"):
        raw = raw[len("/media/"):]
    candidate_rel = Path(raw)
    if candidate_rel.is_absolute() or ".." in candidate_rel.parts:
        raise ValueError("COMFY_ASSET_PATH_REJECTED")
    candidate = (DATA_ROOT / candidate_rel).resolve()
    allowed_roots = [p.resolve() for p in (UPLOADS_DIR, IMAGES_OUT_DIR, VIDEOS_OUT_DIR, AUDIO_OUT_DIR, MONTAGES_OUT_DIR)]
    if not any(root == candidate.parent or root in candidate.parents for root in allowed_roots):
        raise ValueError("COMFY_ASSET_SOURCE_NOT_ALLOWED")
    if not candidate.is_file():
        raise ValueError("COMFY_ASSET_NOT_FOUND")
    ext = candidate.suffix.lower()
    media_types = {
        ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".bmp": "image",
        ".gif": "image", ".tif": "image", ".tiff": "image",
        ".mp4": "video", ".webm": "video", ".mov": "video", ".mkv": "video", ".avi": "video", ".m4v": "video",
        ".wav": "audio", ".mp3": "audio", ".flac": "audio", ".ogg": "audio", ".m4a": "audio", ".aac": "audio",
    }
    size = candidate.stat().st_size
    if size <= 0 or size > max_bytes:
        raise ValueError(f"COMFY_ASSET_SIZE_INVALID: recibido {size} bytes; límite {max_bytes} bytes")
    if not re.fullmatch(r"\.[a-z0-9][a-z0-9._+-]{0,30}", ext, re.I):
        ext = ".bin"
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = INPUT_DIR / f"studio_{uuid4().hex}{ext}"
    shutil.copyfile(candidate, dest)
    if dest.stat().st_size != size:
        dest.unlink(missing_ok=True)
        raise ValueError("COMFY_ASSET_COPY_INCOMPLETE")
    return {"ok": True, "filename": dest.name, "media_type": media_types.get(ext, "file"),
            "size_bytes": size, "comfy_input_path": dest.name}


def run_graph(graph: dict[str, Any], client_id: str = "studio-agent") -> dict[str, Any]:
    validation = validate_graph(graph)
    if not validation["ok"]:
        return {"ok": False, "error_code": "WORKFLOW_VALIDATION_FAILED", "validation": validation}
    base = _base_url()
    response = requests.post(base + "/prompt", json={"prompt": graph, "client_id": client_id[:128]}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if payload.get("node_errors"):
        return {"ok": False, "error_code": "COMFY_NODE_ERRORS", "node_errors": payload["node_errors"]}
    return {"ok": True, "prompt_id": payload.get("prompt_id"), "number": payload.get("number"), "validation": validation}


def get_history(prompt_id: str) -> dict[str, Any]:
    prompt_id = _prompt_id(prompt_id)
    base = _base_url()
    response = requests.get(f"{base}/history/{prompt_id}", timeout=20)
    response.raise_for_status()
    history = response.json().get(prompt_id)
    if history:
        status = ((history.get("status") or {}).get("status_str")
                  or (history.get("status") or {}).get("exec_info", {}).get("queue_remaining") and "completed"
                  or "completed")
        return {"ok": True, "prompt_id": prompt_id, "status": status,
                "outputs": _history_outputs(history), "history": history}
    queue_response = requests.get(base + "/queue", timeout=15)
    queue_response.raise_for_status()
    queue = queue_response.json()
    running = queue.get("queue_running") or []
    pending = queue.get("queue_pending") or []
    if any(str(item[1]) == prompt_id for item in running if isinstance(item, (list, tuple)) and len(item) > 1):
        status = "running"
    elif any(str(item[1]) == prompt_id for item in pending if isinstance(item, (list, tuple)) and len(item) > 1):
        status = "queued"
    else:
        status = "unknown"
    return {"ok": True, "prompt_id": prompt_id, "status": status, "history": None}
