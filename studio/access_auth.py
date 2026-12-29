"""Autenticación de acceso a la interfaz/API web de Studio IA.

Diseño (Brian, 2026-12-20): al lanzar la aplicación se genera un token de
acceso que solo se muestra en la terminal que lanza Studio (celda de Colab o
Termux). Quien abre la URL del túnel se encuentra una pantalla que pide ese
token; sin él no se ve la interfaz ni se puede copiar la configuración MCP.

La URL del túnel NO es un secreto (los túneles rápidos pueden descubrirse),
así que la seguridad viene de este token, no de que nadie encuentre la
dirección. El token nunca se sirve por la web: llega al proceso por la
variable de entorno ``STUDIO_ACCESS_TOKEN`` que fija el lanzador.

Si ``STUDIO_ACCESS_TOKEN`` no está definido (desarrollo local), la
autenticación queda desactivada y el comportamiento es el de siempre.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

COOKIE_NAME = "studio_access_session"
SESSION_TTL_SECONDS = 12 * 60 * 60
MAX_CONSECUTIVE_FAILURES = 5
BLOCK_SECONDS = 5 * 60

_lock = threading.Lock()
# ip -> {attempts, successes, failures, consecutive_failures,
#        first_seen, last_seen, last_success, last_failure, blocked_until}
_registry: Dict[str, Dict[str, Any]] = {}


def expected_access_token() -> str:
    return os.environ.get("STUDIO_ACCESS_TOKEN", "").strip()


def access_auth_enabled() -> bool:
    return bool(expected_access_token())


def client_ip(request: Any) -> str:
    """IP real del visitante detrás del túnel.

    Cloudflare pone la IP original en ``CF-Connecting-IP``; si no, el primer
    salto de ``X-Forwarded-For``; si no, el cliente directo (loopback cuando
    el túnel termina en la propia máquina, sin cabeceras de proxy).
    """
    headers = getattr(request, "headers", {}) or {}
    cf_ip = (headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    forwarded = (headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    client = getattr(request, "client", None)
    return (getattr(client, "host", "") or "").strip() or "desconocida"


def verify_access_token(provided: str) -> bool:
    expected = expected_access_token()
    if not expected or not provided:
        return False
    return secrets.compare_digest(provided.strip(), expected)


def _session_signature(expiry: int, nonce: str) -> str:
    key = expected_access_token().encode("utf-8")
    msg = f"studio-access-session:{expiry}:{nonce}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def make_session_cookie_value() -> str:
    """Cookie de sesión firmada con HMAC; el token no viaja en la cookie."""
    expiry = int(time.time()) + SESSION_TTL_SECONDS
    nonce = secrets.token_hex(8)
    return f"{expiry}.{nonce}.{_session_signature(expiry, nonce)}"


def session_cookie_is_valid(value: str) -> bool:
    if not access_auth_enabled() or not value:
        return False
    parts = value.strip().split(".")
    if len(parts) != 3:
        return False
    expiry_raw, nonce, signature = parts
    try:
        expiry = int(expiry_raw)
    except ValueError:
        return False
    if expiry < int(time.time()):
        return False
    return secrets.compare_digest(signature, _session_signature(expiry, nonce))


def request_is_authenticated(request: Any) -> bool:
    """Sesión de navegador válida o token de acceso presentado por cabecera."""
    if not access_auth_enabled():
        return False
    cookies = getattr(request, "cookies", {}) or {}
    if session_cookie_is_valid(cookies.get(COOKIE_NAME, "")):
        return True
    headers = getattr(request, "headers", {}) or {}
    provided = (headers.get("x-studio-access-token") or "").strip()
    if not provided:
        auth = headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    return verify_access_token(provided)


def _iso(ts: Optional[float]) -> Optional[str]:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _entry(ip: str, now: float) -> Dict[str, Any]:
    entry = _registry.get(ip)
    if entry is None:
        entry = {
            "ip": ip,
            "attempts": 0,
            "successes": 0,
            "failures": 0,
            "consecutive_failures": 0,
            "first_seen": now,
            "last_seen": now,
            "last_success": None,
            "last_failure": None,
            "blocked_until": None,
        }
        _registry[ip] = entry
    return entry


def blocked_seconds_remaining(ip: str) -> int:
    with _lock:
        entry = _registry.get(ip)
        if not entry or not entry.get("blocked_until"):
            return 0
        remaining = int(entry["blocked_until"] - time.time())
        return max(0, remaining)


def record_login_attempt(ip: str, success: bool) -> Dict[str, Any]:
    """Registra un intento de acceso y aplica el bloqueo tras 5 fallos seguidos."""
    now = time.time()
    with _lock:
        entry = _entry(ip, now)
        entry["attempts"] += 1
        entry["last_seen"] = now
        if success:
            entry["successes"] += 1
            entry["consecutive_failures"] = 0
            entry["last_success"] = now
            entry["blocked_until"] = None
        else:
            entry["failures"] += 1
            entry["consecutive_failures"] += 1
            entry["last_failure"] = now
            if entry["consecutive_failures"] >= MAX_CONSECUTIVE_FAILURES:
                entry["blocked_until"] = now + BLOCK_SECONDS
        snapshot = dict(entry)
    _log_attempt(ip, success, snapshot)
    return snapshot


def _log_attempt(ip: str, success: bool, entry: Dict[str, Any]) -> None:
    """Aviso visible en terminal/log, nunca con el token."""
    if success:
        message = f"[SEGURIDAD] Acceso a la interfaz concedido desde IP {ip}."
        level = "info"
    else:
        message = (
            f"[SEGURIDAD] Intento de acceso FALLIDO desde IP {ip} "
            f"(fallos seguidos: {entry.get('consecutive_failures', 0)}"
            + (f", IP bloqueada {BLOCK_SECONDS // 60} min" if entry.get("blocked_until") else "")
            + ")."
        )
        level = "warning"
    print(message, flush=True)
    try:
        from studio import app_log

        app_log.log_event(
            "security",
            "access_login_success" if success else "access_login_failed",
            level=level,
            ip=ip,
            attempts=entry.get("attempts"),
            failures=entry.get("failures"),
            consecutive_failures=entry.get("consecutive_failures"),
            blocked=bool(entry.get("blocked_until")),
        )
    except Exception:
        pass


def status_snapshot() -> Dict[str, Any]:
    """Resumen para que Brian vea quién se ha conectado o lo ha intentado."""
    now = time.time()
    with _lock:
        entries = [dict(e) for e in _registry.values()]
    entries.sort(key=lambda e: e.get("last_seen") or 0, reverse=True)
    visitors = []
    for e in entries:
        blocked_until = e.get("blocked_until")
        visitors.append(
            {
                "ip": e["ip"],
                "attempts": e["attempts"],
                "successes": e["successes"],
                "failures": e["failures"],
                "consecutive_failures": e["consecutive_failures"],
                "first_seen": _iso(e.get("first_seen")),
                "last_seen": _iso(e.get("last_seen")),
                "last_success": _iso(e.get("last_success")),
                "last_failure": _iso(e.get("last_failure")),
                "blocked": bool(blocked_until and blocked_until > now),
                "blocked_until": _iso(blocked_until) if blocked_until and blocked_until > now else None,
            }
        )
    return {
        "ok": True,
        "access_auth_enabled": access_auth_enabled(),
        "total_ips": len(visitors),
        "total_attempts": sum(v["attempts"] for v in visitors),
        "total_successes": sum(v["successes"] for v in visitors),
        "total_failures": sum(v["failures"] for v in visitors),
        "blocked_ips": [v["ip"] for v in visitors if v["blocked"]],
        "visitors": visitors,
    }


def reset_registry() -> None:
    """Solo para tests."""
    with _lock:
        _registry.clear()
