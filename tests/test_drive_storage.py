from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from studio import drive_storage


def _prepare(monkeypatch, tmp_path):
    data_root = tmp_path / "studio_data"
    drive_root = tmp_path / "drive" / "MyDrive"
    drive_root.mkdir(parents=True)
    monkeypatch.setattr(drive_storage, "DATA_ROOT", data_root)
    monkeypatch.setattr(drive_storage, "MYDRIVE", drive_root)
    drive_storage._write_json(drive_storage._drive_state_dir() / "mount.json", {"status": "mounted"})
    (drive_root / "Studio outputs").mkdir()
    drive_storage.configure("Studio outputs", auto_sync=False)
    drive_storage._OBSERVED.clear()
    return drive_root


def test_drive_copy_is_verified_and_keeps_local_source(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    images = tmp_path / "outputs" / "images"
    images.mkdir(parents=True)
    source = images / "generated.png"
    source.write_bytes(b"image fixture bytes")

    count = drive_storage.sync_outputs({"images": images}, force=True)

    copied = drive_root / "Studio outputs" / "images" / source.name
    assert count == 1
    assert source.is_file()  # local original is never removed
    assert copied.read_bytes() == source.read_bytes()
    status = drive_storage.get_status()
    assert status["copied_count"] == 1
    assert status["pending_count"] == 0
    receipt = drive_storage._read_json(drive_storage._drive_state_dir() / "sync.json")["receipts"]["images/generated.png"]
    assert receipt["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_drive_copy_does_not_overwrite_a_different_file(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    images = tmp_path / "outputs" / "images"
    images.mkdir(parents=True)
    source = images / "same.png"
    source.write_bytes(b"new result")
    dest = drive_root / "Studio outputs" / "images"
    dest.mkdir(parents=True)
    existing = dest / source.name
    existing.write_bytes(b"user's existing file")

    drive_storage.sync_outputs({"images": images}, force=True)

    assert existing.read_bytes() == b"user's existing file"
    suffix = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    assert (dest / f"same_{suffix}.png").read_bytes() == source.read_bytes()


def test_changing_destination_copies_existing_outputs_to_new_folder(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    images = tmp_path / "outputs" / "images"
    images.mkdir(parents=True)
    source = images / "generated.png"
    source.write_bytes(b"fixture")
    drive_storage.sync_outputs({"images": images}, force=True)

    (drive_root / "Second destination").mkdir()
    drive_storage.configure("Second destination", auto_sync=False)
    drive_storage.sync_outputs({"images": images}, force=True)

    assert (drive_root / "Second destination" / "images" / source.name).read_bytes() == b"fixture"
    assert (drive_root / "Studio outputs" / "images" / source.name).read_bytes() == b"fixture"
    assert drive_storage.get_status()["copied_count"] == 1


def test_automatic_sync_skips_baseline_until_manual_copy(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    images = tmp_path / "outputs" / "images"
    images.mkdir(parents=True)
    source = images / "older.png"
    source.write_bytes(b"old output")
    signature = f"{source.stat().st_size}:{source.stat().st_mtime_ns}"
    drive_storage.configure("Studio outputs", auto_sync=True)
    drive_storage._write_json(drive_storage._drive_state_dir() / "sync.json", {
        "receipts": {}, "recent": [], "failures": {},
        "auto_baseline_initialized": True,
        "auto_baseline": {f"images/{source.name}": signature},
    })

    assert drive_storage.sync_outputs({"images": images}, force=False) == 0
    assert not (drive_root / "Studio outputs" / "images" / source.name).exists()
    assert drive_storage.sync_outputs({"images": images}, force=True) == 1
    assert (drive_root / "Studio outputs" / "images" / source.name).read_bytes() == b"old output"


def test_shared_drive_shortcuts_are_visible_and_configurable(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    shortcut_target = drive_root.parent / ".shortcut-targets-by-id" / "shared-folder-id" / "Studio Agent Bridge"
    for name in ("inbox", "processing", "results"):
        (shortcut_target / name).mkdir(parents=True)
    (drive_root / "Studio Agent Bridge").symlink_to(shortcut_target, target_is_directory=True)

    folders = drive_storage.list_folders("")["folders"]
    assert "Studio Agent Bridge" in folders
    assert drive_storage.list_folders("Studio Agent Bridge")["folders"] == ["inbox", "processing", "results"]
    assert drive_storage.configure("Studio Agent Bridge", auto_sync=False)["destination"] == "Studio Agent Bridge"
    assert drive_storage._resolve_mydrive_folder("Studio Agent Bridge/inbox").is_dir()


def test_arbitrary_symlink_outside_drive_is_not_listed_or_resolved(monkeypatch, tmp_path):
    drive_root = _prepare(monkeypatch, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (drive_root / "outside-link").symlink_to(outside, target_is_directory=True)

    assert "outside-link" not in drive_storage.list_folders("")["folders"]
    with pytest.raises(ValueError):
        drive_storage._resolve_mydrive_folder("outside-link")


def test_drive_folder_paths_reject_traversal_and_absolute_paths():
    with pytest.raises(ValueError):
        drive_storage._safe_relative_folder("../outside")
    with pytest.raises(ValueError):
        drive_storage._safe_relative_folder("/content/drive/MyDrive")
