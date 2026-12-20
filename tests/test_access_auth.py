"""Autenticación de acceso a la interfaz (token impreso en la terminal).

La URL del túnel no es secreta: sin el token de acceso solo se ve la
pantalla de login, y las cabeceras falsificadas de UI ya no entregan el
token MCP.
"""
import pytest

ACCESS = "st_acceso_test123"
MCP = "st_mcp_test456"


@pytest.fixture
def secured(temp_studio_env, monkeypatch):
    from studio import access_auth

    client, _ = temp_studio_env
    monkeypatch.setenv("STUDIO_ACCESS_TOKEN", ACCESS)
    monkeypatch.setenv("STUDIO_MCP_TOKEN", MCP)
    access_auth.reset_registry()
    client.cookies.clear()
    yield client
    client.cookies.clear()
    access_auth.reset_registry()


def test_sin_token_de_acceso_no_rompe_desarrollo_local(temp_studio_env, monkeypatch):
    client, _ = temp_studio_env
    monkeypatch.delenv("STUDIO_ACCESS_TOKEN", raising=False)
    client.cookies.clear()
    assert client.get("/").status_code == 200
    status = client.get("/api/access/status").json()
    assert status["access_auth_enabled"] is False


def test_sin_sesion_solo_login_y_sin_token_mcp(secured):
    r = secured.get("/")
    assert r.status_code == 401
    assert "Token de acceso" in r.text
    assert MCP not in r.text and ACCESS not in r.text
    assert secured.get("/api/status").status_code == 401
    assert secured.get("/api/access/status").status_code == 401


def test_cabeceras_ui_falsificadas_no_entregan_token_mcp(secured):
    forged = {"X-Studio-UI": "1", "Origin": "https://abc.trycloudflare.com",
              "host": "abc.trycloudflare.com"}
    r = secured.get("/api/mcp/info", headers=forged)
    assert r.status_code == 401
    assert MCP not in r.text

    from starlette.requests import Request

    from studio.mcp_server import _caller_is_trusted

    raw = [(k.lower().encode(), v.encode()) for k, v in forged.items()]
    req = Request({"type": "http", "method": "GET", "path": "/api/mcp/info",
                   "headers": raw, "query_string": b"", "scheme": "https",
                   "server": ("127.0.0.1", 7860), "client": ("127.0.0.1", 12345)})
    assert _caller_is_trusted(req) is False


def test_login_correcto_da_cookie_y_acceso(secured):
    bad = secured.post("/api/login", json={"token": "no-es-este"},
                       headers={"CF-Connecting-IP": "203.0.113.7"})
    assert bad.status_code == 401

    ok = secured.post("/api/login", json={"token": ACCESS},
                      headers={"CF-Connecting-IP": "203.0.113.7"})
    assert ok.status_code == 200
    assert "studio_access_session" in ok.headers.get("set-cookie", "")
    assert "httponly" in ok.headers.get("set-cookie", "").lower()
    assert ACCESS not in ok.headers.get("set-cookie", "")

    assert secured.get("/").status_code == 200
    info = secured.get("/api/mcp/info").json()
    assert info["token_exposed"] is True and info["token"] == MCP

    status = secured.get("/api/access/status").json()
    assert status["access_auth_enabled"] is True
    visitor = next(v for v in status["visitors"] if v["ip"] == "203.0.113.7")
    assert visitor["attempts"] == 2
    assert visitor["successes"] == 1 and visitor["failures"] == 1
    assert visitor["last_success"] and visitor["last_failure"]


def test_token_por_cabecera_tambien_entra(secured):
    r = secured.get("/api/access/status", headers={"X-Studio-Access-Token": ACCESS})
    assert r.status_code == 200


def test_bloqueo_tras_cinco_fallos(secured):
    headers = {"CF-Connecting-IP": "198.51.100.9"}
    for _ in range(5):
        assert secured.post("/api/login", json={"token": "mal"},
                            headers=headers).status_code == 401
    # Ni con el token correcto: IP bloqueada temporalmente.
    blocked = secured.post("/api/login", json={"token": ACCESS}, headers=headers)
    assert blocked.status_code == 429
    # Otra IP no está bloqueada.
    other = secured.post("/api/login", json={"token": ACCESS},
                         headers={"CF-Connecting-IP": "198.51.100.10"})
    assert other.status_code == 200
    status = secured.get("/api/access/status").json()
    assert "198.51.100.9" in status["blocked_ips"]


def test_mcp_sigue_con_su_propio_token(secured):
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert secured.post("/mcp", json=ping).status_code == 401
    assert secured.post("/mcp", json=ping,
                        headers={"Authorization": f"Bearer {ACCESS}"}).status_code == 401
    ok = secured.post("/mcp", json=ping, headers={"Authorization": f"Bearer {MCP}"})
    assert ok.status_code == 200
    # La guía con credenciales tampoco se sirve sin token MCP.
    assert secured.get("/mcp/guia").status_code == 401
    assert MCP not in secured.get("/mcp/bridge.py").text


def test_proxy_comfy_exige_token_de_acceso(monkeypatch):
    from studio import access_auth
    from studio.comfy_workspace import _comfy_proxy_authorized

    monkeypatch.setenv("STUDIO_ACCESS_TOKEN", ACCESS)
    assert _comfy_proxy_authorized({}, {}, {}) is False
    assert _comfy_proxy_authorized({}, {}, {"acceso": "mal"}) is False
    assert _comfy_proxy_authorized({}, {}, {"acceso": ACCESS}) is True
    assert _comfy_proxy_authorized({"X-Studio-Access-Token": ACCESS}, {}, {}) is True
    cookie = {access_auth.COOKIE_NAME: access_auth.make_session_cookie_value()}
    assert _comfy_proxy_authorized({}, cookie, {}) is True
