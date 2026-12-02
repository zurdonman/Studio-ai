"""Registro detallado persistente (studio/app_log.py): eventos JSONL y cola de lectura.

Nota de convención: estas pruebas consumen `temp_studio_env` (conftest) y nunca
importan módulos de Studio a nivel de colección; studio.config congela DATA_ROOT
al primer import y eso contaminaría el resto de la sesión de tests.
"""
import json


def test_log_event_writes_jsonl(temp_studio_env, tmp_path, monkeypatch):
    from studio import app_log

    monkeypatch.setattr(app_log, "_path", tmp_path / "studio_app.log")
    app_log.log_event("test", "hello", message="prueba", width=512, height=320, extra={"a": 1})
    lines = (tmp_path / "studio_app.log").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["scope"] == "test"
    assert record["event"] == "hello"
    assert record["level"] == "info"
    assert record["width"] == 512
    assert record["message"] == "prueba"


def test_log_event_never_raises_on_bad_fields(temp_studio_env, tmp_path, monkeypatch):
    from studio import app_log

    monkeypatch.setattr(app_log, "_path", tmp_path / "studio_app.log")

    class Strange:
        def __repr__(self):
            return "Strange()"

    app_log.log_event("test", "strange", value=Strange())
    record = json.loads((tmp_path / "studio_app.log").read_text(encoding="utf-8").strip())
    assert record["value"] == "Strange()"


def test_tail_returns_latest_lines(temp_studio_env, tmp_path, monkeypatch):
    from studio import app_log

    monkeypatch.setattr(app_log, "_path", tmp_path / "studio_app.log")
    for i in range(5):
        app_log.log_event("test", "tick", i=i)
    tail = app_log.tail(3)
    assert len(tail) == 3
    assert json.loads(tail[-1])["i"] == 4


def test_tail_on_missing_file_returns_empty(temp_studio_env, tmp_path, monkeypatch):
    from studio import app_log

    monkeypatch.setattr(app_log, "_path", tmp_path / "no_existe.log")
    assert app_log.tail(10) == []


def test_log_path_is_a_valid_file_path(temp_studio_env):
    from pathlib import Path

    from studio import app_log

    path = Path(app_log.log_path())
    assert path.name == "studio_app.log"
    assert path.parent.name == "logs"
