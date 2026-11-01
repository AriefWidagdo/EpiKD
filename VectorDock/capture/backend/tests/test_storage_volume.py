"""Stage A2: ModalVolumeStorage commits through the exact mounted Volume handle.

SDK fakes/spies prove the same handle is committed without contacting Modal.
"""

from __future__ import annotations

import pytest


from app.config import ConfigError
from app.storage import LocalDirectoryStorage, ModalVolumeStorage, build_storage


class FakeVolumeHandle:
    """Spy standing in for a hydrated modal.Volume; no Modal contact."""

    def __init__(self, name: str = "vectordock-capture") -> None:
        self.name = name
        self.commits = 0
        self.saved: list[str] = []

    def commit(self) -> None:
        self.commits += 1


def test_save_commits_the_exact_configured_handle(tmp_path):
    handle = FakeVolumeHandle("vectordock-capture")
    storage = ModalVolumeStorage(handle, str(tmp_path), expected_volume_name="vectordock-capture")
    storage.save("uploads/abc/original.jpg", b"data")
    assert handle.commits == 1
    assert handle.saved == []
    # The committed handle is the same object that was passed in (identity).
    assert storage.volume is handle
    assert storage.read("uploads/abc/original.jpg") == b"data"


def test_mismatched_handle_name_fails_closed(tmp_path):
    handle = FakeVolumeHandle("some-other-volume")
    with pytest.raises(ConfigError) as error:
        ModalVolumeStorage(handle, str(tmp_path), expected_volume_name="vectordock-capture")
    assert "mismatch" in str(error.value)


def test_handle_without_commit_fails_closed(tmp_path):
    class NoCommit:
        name = "vectordock-capture"

    with pytest.raises(ConfigError) as error:
        ModalVolumeStorage(NoCommit(), str(tmp_path), expected_volume_name="vectordock-capture")
    assert "commit" in str(error.value)


def test_unmounted_root_fails_closed(tmp_path):
    handle = FakeVolumeHandle()
    with pytest.raises(ConfigError):
        ModalVolumeStorage(handle, str(tmp_path / "does-not-exist"))


def test_build_storage_never_constructs_a_volume_from_configuration_alone(tmp_path, monkeypatch):
    """Configuration alone cannot produce a Volume handle: fail closed."""
    monkeypatch.setenv("CAPTURE_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 's.sqlite3'}")
    monkeypatch.setenv("CAPTURE_STORAGE_BACKEND", "modal_volume")
    monkeypatch.setenv("CAPTURE_VOLUME_NAME", "vectordock-capture")
    monkeypatch.setenv("CAPTURE_VOLUME_MOUNT", str(tmp_path))
    from app.config import load_settings

    with pytest.raises(ConfigError) as error:
        build_storage(load_settings())
    assert "Volume handle" in str(error.value)


def test_production_storage_requires_the_mounted_handle(tmp_path, monkeypatch):
    from app.config import load_settings
    from app.main import _production_storage

    monkeypatch.setenv("CAPTURE_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'p.sqlite3'}")
    monkeypatch.setenv("CAPTURE_VOLUME_NAME", "vectordock-capture")
    monkeypatch.setenv("CAPTURE_VOLUME_MOUNT", str(tmp_path))
    settings = load_settings()
    with pytest.raises(ConfigError):
        _production_storage(settings)  # no handle: fail closed
    handle = FakeVolumeHandle("vectordock-capture")
    storage = _production_storage(settings, volume=handle)
    assert storage.volume is handle


def test_local_storage_still_works_for_tests_and_development(tmp_path):
    storage = LocalDirectoryStorage(tmp_path / "s")
    storage.save("uploads/x/original.jpg", b"abc")
    assert storage.exists("uploads/x/original.jpg")


def test_checkpoint_volume_is_never_the_capture_target(tmp_path):
    handle = FakeVolumeHandle("sam3-checkpoint")
    with pytest.raises(ConfigError):
        ModalVolumeStorage(handle, str(tmp_path), expected_volume_name="vectordock-capture")