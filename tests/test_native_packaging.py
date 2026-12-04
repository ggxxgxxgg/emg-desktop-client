"""Frozen application model and writable-data regressions."""

import sys

from emg_client.platform_adapters.packaged_runtime import packaged_data_root
from emg_client.vision.mediapipe_runner import resolve_hand_landmarker_model_path


def test_frozen_model_resolves_from_bundle_with_spaces(tmp_path, monkeypatch):
    root = tmp_path / "Application bundle"
    model = root / "assets" / "hand_landmarker.task"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"packaged model")
    monkeypatch.setattr(sys, "_MEIPASS", str(root), raising=False)
    monkeypatch.delenv("EMG_HAND_LANDMARKER_MODEL_PATH", raising=False)
    assert resolve_hand_landmarker_model_path() == model
    explicit = tmp_path / "selected.task"
    explicit.write_bytes(b"explicit model")
    assert resolve_hand_landmarker_model_path(explicit) == explicit


def test_packaged_relative_data_is_bound_to_config_directory(tmp_path, monkeypatch):
    elsewhere = tmp_path / "launch directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = tmp_path / "config" / "settings.json"
    assert packaged_data_root("sessions", config) == str(config.parent / "sessions")
    assert packaged_data_root(str(tmp_path / "data"), config) == str(tmp_path / "data")


def test_packaged_streams_honor_explicit_log_directory(tmp_path, monkeypatch):
    from emg_client.platform_adapters.packaged_runtime import prepare_packaged_runtime

    logs = tmp_path / "explicit logs"
    monkeypatch.setenv("EMG_LOG_DIR", str(logs))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    prepare_packaged_runtime()
    try:
        assert sys.stdout.name == str(logs / "launcher.log")
        assert sys.stderr.name == str(logs / "launcher.log")
    finally:
        sys.stdout.close()
        sys.stderr.close()
