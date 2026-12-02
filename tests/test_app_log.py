"""Registro detallado persistente (studio/app_log.py): eventos JSONL y cola de lectura."""
import json

from studio import app_log


def test_log_event_writes_jsonl(tmp_path, monkeypatch):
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


def test_log_event_never_raises_on_bad_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(app_log, "_path", tmp_path / "studio_app.log")

    class Strange:
        def __repr__(self):
            return "Strange()"

    app_log.log_event("test", "strange", value=Strange())
    record = json.loads((tmp_path / "studio_app.log").read_text(encoding="utf-8").strip())
    assert record["value"] == "Strange()"


def test_tail_returns_latest_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(app_log, "_path", tmp_path / "studio_app.log")
    for i in range(5):
        app_log.log_event("test", "tick", i=i)
    tail = app_log.tail(3)
    assert len(tail) == 3
    assert json.loads(tail[-1])["i"] == 4


def test_tail_on_missing_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(app_log, "_path", tmp_path / "no_existe.log")
    assert app_log.tail(10) == []
