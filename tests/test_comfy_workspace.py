from __future__ import annotations

from pathlib import Path

import pytest

from studio import comfy_workspace


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _object_info():
    return {
        "EmptyLatentImage": {
            "python_module": "nodes",
            "input": {"required": {"width": ["INT"], "height": ["INT"]}},
            "output": ["LATENT"],
        },
        "SaveImage": {
            "python_module": "nodes",
            "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}},
            "output": [],
        },
        "MaliciousCustomNode": {
            "python_module": "custom_nodes.arbitrary",
            "input": {"required": {}},
            "output": [],
        },
    }


def test_graph_validation_accepts_builtin_nodes_and_numeric_size_arrays(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response(_object_info()))
    graph = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "studio"}},
    }

    result = comfy_workspace.validate_graph(graph)

    assert result["ok"] is True
    assert result["node_count"] == 2
    assert result["errors"] == []


def test_custom_nodes_are_never_searchable_or_executable(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response(_object_info()))

    found = comfy_workspace.search_nodes("Malicious")
    rejected = comfy_workspace.validate_graph({"1": {"class_type": "MaliciousCustomNode", "inputs": {}}})

    assert found["nodes"] == []
    assert rejected["ok"] is False
    assert rejected["errors"][0]["error"] == "CUSTOM_NODE_BLOCKED"


def test_graph_validation_rejects_missing_links_inputs_and_unlisted_nodes(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response(_object_info()))
    graph = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 512}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["99", 0], "filename_prefix": "studio"}},
        "3": {"class_type": "NotInstalled", "inputs": {}},
    }

    result = comfy_workspace.validate_graph(graph)

    assert result["ok"] is False
    errors = " ".join(item["error"] for item in result["errors"])
    assert "MISSING_INPUTS:height" in errors
    assert "BROKEN_LINK:99" in errors
    assert "NODE_NOT_INSTALLED_OR_NOT_BUILT_IN:NotInstalled" in errors


def test_graph_size_and_node_limits_are_checked_before_network(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: pytest.fail("network should not be reached"))
    with pytest.raises(ValueError, match="WORKFLOW_TOO_MANY_NODES"):
        comfy_workspace.validate_graph({str(i): {} for i in range(129)})
    with pytest.raises(ValueError, match="WORKFLOW_TOO_LARGE"):
        comfy_workspace.validate_graph({"1": {"prompt": "x" * comfy_workspace.MAX_GRAPH_BYTES}})


def test_hf_model_download_accepts_only_exact_safe_model_files():
    files, category, name, max_bytes = comfy_workspace._validate_hf_download(
        "org/model", ["transformer/model.safetensors", "config.json"],
        "diffusers", "ltx-model", 80,
    )
    assert files == ["transformer/model.safetensors", "config.json"]
    assert category == "diffusers" and name == "ltx-model"
    assert max_bytes == 80 * 1024**3
    with pytest.raises(ValueError, match="UNSAFE_MODEL_FILE_TYPE"):
        comfy_workspace._validate_hf_download("org/model", ["nodes.py"], "loras", "bad", 10)
    with pytest.raises(ValueError, match="INVALID_HF_FILENAME"):
        comfy_workspace._validate_hf_download("org/model", ["../weights.safetensors"], "loras", "bad", 10)
    with pytest.raises(ValueError, match="MAX_SIZE_GB"):
        comfy_workspace._validate_hf_download("org/model", ["weights.safetensors"], "loras", "bad", 101)


def test_studio_catalog_artifacts_are_mapped_to_comfy_folders_without_copying(monkeypatch, tmp_path):
    monkeypatch.setattr(comfy_workspace, "MODELS_DIR", tmp_path / "models")
    paths = comfy_workspace._shared_model_paths([
        {"id": "ltx-2.5-distilled-av", "validation_state": "reviewed_recipe", "artifacts": [
            {"role": "base", "subdir": "base", "verify_file": "model_index.json", "allow_patterns": ["model_index.json"]},
        ]},
        {"id": "style-lora", "category": "lora", "artifacts": [
            {"role": "lora", "subdir": "weights", "filename": "style.safetensors"},
        ]},
        {"id": "unreviewed", "validation_state": "candidate", "artifacts": [
            {"role": "base", "subdir": "base", "filename": "candidate.safetensors"},
        ]},
        {"id": "invalid", "artifacts": [{"role": "lora", "subdir": "../outside"}]},
    ])
    assert paths["diffusers"] == {str((tmp_path / "models" / "ltx-2.5-distilled-av" / "base").resolve())}
    assert paths["loras"] == {str((tmp_path / "models" / "style-lora" / "weights").resolve())}
    assert "checkpoints" not in paths


def test_shared_model_paths_config_is_generated_for_comfy_without_copying(monkeypatch, tmp_path):
    monkeypatch.setattr(comfy_workspace, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(comfy_workspace, "WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr(comfy_workspace, "SHARED_MODEL_PATHS", tmp_path / "workspace" / "extra.yaml")
    config = comfy_workspace._write_shared_model_paths_config([{
        "id": "ltx-2.5-distilled-av", "artifacts": [
            {"role": "base", "subdir": "base", "verify_file": "model_index.json"},
        ],
    }])
    content = config.read_text(encoding="utf-8")
    assert "studio_shared_models:" in content
    assert "diffusers: |" in content
    assert str(tmp_path / "models" / "ltx-2.5-distilled-av" / "base") in content


def test_node_search_paginates_without_exposing_custom_nodes(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response(_object_info()))
    page = comfy_workspace.search_nodes(limit=1, offset=1)
    assert page["total"] == 2
    assert page["nodes"][0]["class_type"] == "SaveImage"
    assert page["built_in_nodes_only"] is True


def test_queue_summary_hides_graph_payload(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response({
        "queue_running": [[3, "running-1", {"1": {}, "2": {}}, {}, []]],
        "queue_pending": [[4, "pending-1", {"1": {}}, {}, []]],
    }))
    queue = comfy_workspace.get_queue()
    assert queue["running_count"] == 1
    assert queue["running"][0]["node_count"] == 2
    assert "prompt" not in queue["running"][0]


def test_clear_queue_requires_explicit_confirmation(monkeypatch):
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: pytest.fail("no request without confirmation"))
    with pytest.raises(ValueError, match="CONFIRMATION_REQUIRED"):
        comfy_workspace.clear_pending_queue(False)


def test_prompt_cancel_uses_pinned_comfy_job_api_and_uuid(monkeypatch):
    prompt_id = "12345678-1234-1234-1234-123456789abc"
    monkeypatch.setattr(comfy_workspace, "_base_url", lambda: "http://comfy.test")
    calls = []
    monkeypatch.setattr(comfy_workspace.requests, "post", lambda url, **_k: calls.append(url) or _Response({"cancelled": True}))
    monkeypatch.setattr(comfy_workspace.requests, "get", lambda *_a, **_k: _Response({"queue_running": [], "queue_pending": []}))
    result = comfy_workspace.cancel_prompt(prompt_id)
    assert result["cancelled"] is True
    assert calls == [f"http://comfy.test/api/jobs/{prompt_id}/cancel"]
    with pytest.raises(ValueError, match="INVALID_COMFY_PROMPT_ID"):
        comfy_workspace.cancel_prompt("not-a-uuid")


def test_import_asset_only_accepts_files_inside_studio_asset_folders(monkeypatch, tmp_path):
    data_root = tmp_path / "data"
    uploads = data_root / "uploads"
    uploads.mkdir(parents=True)
    source = uploads / "reference.png"
    source.write_bytes(b"png-data")
    monkeypatch.setattr(comfy_workspace, "DATA_ROOT", data_root)
    monkeypatch.setattr(comfy_workspace, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(comfy_workspace, "IMAGES_OUT_DIR", data_root / "outputs" / "images")
    monkeypatch.setattr(comfy_workspace, "VIDEOS_OUT_DIR", data_root / "outputs" / "videos")
    monkeypatch.setattr(comfy_workspace, "AUDIO_OUT_DIR", data_root / "outputs" / "audio")
    monkeypatch.setattr(comfy_workspace, "MONTAGES_OUT_DIR", data_root / "outputs" / "montages")
    monkeypatch.setattr(comfy_workspace, "INPUT_DIR", data_root / "comfy-workspace" / "input")

    imported = comfy_workspace.import_asset("uploads/reference.png")
    assert imported["media_type"] == "image"
    assert (comfy_workspace.INPUT_DIR / imported["filename"]).read_bytes() == b"png-data"
    with pytest.raises(ValueError, match="COMFY_ASSET_PATH_REJECTED"):
        comfy_workspace.import_asset("../secret.png")


def test_start_job_from_stopped_and_uninstalled_state_queues_without_state_error(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from studio.jobs import job_manager

    monkeypatch.setattr(comfy_workspace, "ROOT", tmp_path / "runtime")
    monkeypatch.setattr(comfy_workspace, "_PROC", None)
    monkeypatch.setattr(comfy_workspace, "_STATE", "stopped")
    monkeypatch.setattr(comfy_workspace, "_ERROR", "")
    assert comfy_workspace.get_status()["runtime_installed"] is False

    submitted = []

    def fake_submit(**kwargs):
        submitted.append(kwargs)
        return SimpleNamespace(id="queued-comfy-start", status="queued")

    monkeypatch.setattr(job_manager, "submit", fake_submit)

    result = comfy_workspace.start_job()

    assert result == {"ok": True, "status": "queued", "job_id": "queued-comfy-start"}
    assert len(submitted) == 1
    assert submitted[0]["kind"] == "comfy_workspace"
    assert submitted[0]["dedup_key"] == "comfy_workspace_start"
    assert submitted[0]["fn"] is comfy_workspace.start
    # Scheduling must not claim the runtime is installing before the worker starts.
    assert comfy_workspace.get_status()["status"] == "stopped"


def test_history_outputs_are_limited_to_comfy_output_root(monkeypatch, tmp_path):
    data_root = tmp_path / "data"
    output_root = data_root / "comfy-workspace" / "output"
    output_root.mkdir(parents=True)
    (output_root / "render.png").write_bytes(b"image")
    monkeypatch.setattr(comfy_workspace, "DATA_ROOT", data_root)
    monkeypatch.setattr(comfy_workspace, "OUTPUT_DIR", output_root)
    outputs = comfy_workspace._history_outputs({"outputs": {
        "4": {"images": [{"filename": "render.png", "subfolder": "", "type": "output"}]},
        "5": {"images": [{"filename": "../../secret.png", "subfolder": "", "type": "output"}]},
    }})
    assert len(outputs) == 1
    assert outputs[0]["rel_path"] == "comfy-workspace/output/render.png"
