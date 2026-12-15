import base64
import hashlib
import json
import uuid

import pytest


def _upload(client, filename, payload, content_type="application/octet-stream"):
    return client.post("/api/assets/upload", files={"file": (filename, payload, content_type)})


def test_arbitrary_uploads_preserve_bytes_and_return_hashes(temp_studio_env):
    import app
    client, _data_root = temp_studio_env
    # Exercise the reported sizes using inexpensive repeated bytes, without storing fixtures in Git.
    glb = (b"glTF\x02\x00\x00\x00" + bytes(range(256)) * 28672)[:7 * 1024 * 1024]
    zip_payload = bytes(range(256)) * (28 * 1024 * 1024 // 256)
    for filename, payload in (("brian-rigged-lite.glb", glb), ("assets.zip", zip_payload),
                              ("weights.safetensors", b"safe-weights"), ("script.py", b"print('uploaded only')\n")):
        response = _upload(client, filename, payload)
        assert response.status_code == 200, response.text
        asset = response.json()["asset"]
        assert asset["size_bytes"] == len(payload)
        assert asset["sha256"] == hashlib.sha256(payload).hexdigest()
        assert asset["md5"] == hashlib.md5(payload, usedforsecurity=False).hexdigest()
        assert asset["type"] == "file"
        assert "/" not in asset["filename"] and ".." not in asset["filename"]
        assert (app.UPLOADS_DIR / asset["filename"]).read_bytes() == payload


def test_upload_limit_returns_received_and_limit_bytes(temp_studio_env, monkeypatch):
    import app

    client, _ = temp_studio_env
    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 32)
    response = _upload(client, "too-big.glb", b"x" * 33)
    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["code"] == "UPLOAD_TOO_LARGE"
    assert detail["limit_bytes"] == 32
    assert detail["received_bytes"] == 33


def test_chunked_upload_resumes_and_finalizes_hash(temp_studio_env):
    import app
    client, _data_root = temp_studio_env
    payload = b"glTF-model-data"
    digest = hashlib.sha256(payload).hexdigest()
    filename = f"model-{uuid.uuid4().hex}.glb"
    initialized = client.post("/api/uploads/init", json={
        "filename": filename, "total_size": len(payload), "chunk_size": 4,
        "expected_sha256": digest,
    })
    assert initialized.status_code == 200, initialized.text
    info = initialized.json()
    upload_id = info["upload_id"]
    status_url = f"/api/uploads/{upload_id}"

    first = client.put(f"{status_url}/chunks/0", content=payload[:4], headers={"Content-Type": "application/octet-stream"})
    assert first.status_code == 200
    state = client.get(status_url).json()
    assert state["received_bytes"] == 4
    assert state["missing_chunks"] == [1, 2, 3]

    # Starting the same hash/filename after a disconnect resumes the old session.
    resumed = client.post("/api/uploads/init", json={
        "filename": filename, "total_size": len(payload), "chunk_size": 4,
        "expected_sha256": digest,
    }).json()
    assert resumed["upload_id"] == upload_id
    assert resumed["resumed"] is True

    for index in range(1, info["total_chunks"]):
        start = index * 4
        response = client.put(f"{status_url}/chunks/{index}", content=payload[start:start + 4])
        assert response.status_code == 200, response.text
    finalized = client.post(f"{status_url}/finalize")
    assert finalized.status_code == 200, finalized.text
    asset = finalized.json()["asset"]
    assert asset["sha256"] == digest
    assert asset["size_bytes"] == len(payload)
    assert (app.UPLOADS_DIR / asset["filename"]).read_bytes() == payload
    assert client.get(status_url).json()["complete"] is True


def test_incomplete_chunk_reports_received_bytes_and_can_be_retried(temp_studio_env):
    client, _ = temp_studio_env
    payload = b"12345678"
    initialized = client.post("/api/uploads/init", json={
        "filename": "data.bin", "total_size": len(payload), "chunk_size": 4,
    }).json()
    upload_id = initialized["upload_id"]
    response = client.put(f"/api/uploads/{upload_id}/chunks/0", content=b"12")
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "UPLOAD_CHUNK_INCOMPLETE"
    assert detail["received_bytes"] == 2
    assert detail["expected_bytes"] == 4
    assert client.get(f"/api/uploads/{upload_id}").json()["missing_chunks"] == [0, 1]


def test_media_uploads_are_still_validated_and_invalid_media_is_not_saved(temp_studio_env):
    import app
    client, _data_root = temp_studio_env
    response = _upload(client, "broken.png", b"not a real image", "image/png")
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "UPLOAD_MEDIA_INVALID"
    assert not list(app.UPLOADS_DIR.glob("broken_*"))


def test_mcp_base64_accepts_generic_file_and_returns_integrity_hash(temp_studio_env):
    from studio.mcp_server import _execute_mcp_tool

    payload = b"PK\x03\x04 arbitrary zip payload"
    result = _execute_mcp_tool("studio_upload_file_base64", {
        "filename": "project.zip", "data_base64": base64.b64encode(payload).decode("ascii"),
    })
    data = json.loads(result["content"][0]["text"])
    asset = data["asset"]
    assert asset["type"] == "file"
    assert asset["sha256"] == hashlib.sha256(payload).hexdigest()
    assert asset["size_bytes"] == len(payload)


def test_local_bridge_retries_lost_chunk_ack_and_verifies_hash(tmp_path):
    from studio_mcp import BridgeTransportError, StudioColabBridge

    class FakeBridge(StudioColabBridge):
        def __init__(self):
            super().__init__("https://studio.invalid")
            self.chunk_size = 4 * 1024 * 1024
            self.chunks = {}
            self.lost_ack = True
            self.expected = ""

        def _http_json(self, method, path, payload=None, timeout=65.0):
            if path == "/api/uploads/init":
                self.expected = payload["expected_sha256"]
                return {"upload_id": "a" * 32, "chunk_size": self.chunk_size,
                        "total_chunks": (payload["total_size"] + self.chunk_size - 1) // self.chunk_size}
            if method == "GET" and path == "/api/uploads/" + "a" * 32:
                return {"complete": False, "received_chunks": [
                    {"index": idx, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                    for idx, data in self.chunks.items()
                ]}
            if method == "POST" and path.endswith("/finalize"):
                data = b"".join(self.chunks[index] for index in sorted(self.chunks))
                return {"asset": {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
                                  "rel_path": "uploads/large.glb"}}
            raise AssertionError((method, path))

        def _http_binary(self, method, path, data, timeout=120.0):
            index = int(path.rsplit("/", 1)[1])
            self.chunks[index] = data
            if index == 0 and self.lost_ack:
                self.lost_ack = False
                raise BridgeTransportError("synthetic lost response")
            return {"ok": True}

    local_path = tmp_path / "large.glb"
    local_path.write_bytes(b"gltf" * (3 * 1024 * 1024))
    bridge = FakeBridge()
    asset = bridge.upload_local_file(str(local_path))
    assert asset["sha256"] == hashlib.sha256(local_path.read_bytes()).hexdigest()
    assert asset["size_bytes"] == local_path.stat().st_size
    assert len(bridge.chunks) == 3


def test_comfy_import_accepts_arbitrary_assets_but_keeps_path_guard(tmp_path, monkeypatch):
    from studio import comfy_workspace as comfy

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = uploads / "rig.glb"
    source.write_bytes(b"glTF arbitrary input")
    input_dir = tmp_path / "comfy-input"
    monkeypatch.setattr(comfy, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(comfy, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(comfy, "IMAGES_OUT_DIR", tmp_path / "images")
    monkeypatch.setattr(comfy, "VIDEOS_OUT_DIR", tmp_path / "videos")
    monkeypatch.setattr(comfy, "AUDIO_OUT_DIR", tmp_path / "audio")
    monkeypatch.setattr(comfy, "MONTAGES_OUT_DIR", tmp_path / "montages")
    monkeypatch.setattr(comfy, "INPUT_DIR", input_dir)

    result = comfy.import_asset("uploads/rig.glb")
    assert result["media_type"] == "file"
    assert (input_dir / result["comfy_input_path"]).read_bytes() == source.read_bytes()
    with pytest.raises(ValueError, match="COMFY_ASSET_PATH_REJECTED"):
        comfy.import_asset("uploads/../secret.py")
