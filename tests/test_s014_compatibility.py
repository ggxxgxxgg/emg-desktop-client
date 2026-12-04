"""S014 offline platform compatibility and release-boundary tests."""

from __future__ import annotations

import json
from pathlib import Path

from emg_client.vision.mediapipe_runner import load_hand_landmarker_model_bytes


def test_model_asset_buffer_accepts_space_and_unicode_paths(tmp_path: Path) -> None:
    model_path = tmp_path / "模型 asset with spaces.task"
    model_path.write_bytes(b"offline-model")

    assert load_hand_landmarker_model_bytes(model_path) == b"offline-model"


def test_example_config_and_release_manifest_are_loadable() -> None:
    root = Path(__file__).resolve().parents[1]
    example = json.loads((root / "config" / "example.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (root / "packaging" / "release-manifest.json").read_text(encoding="utf-8")
    )

    from emg_client.config import AppConfig

    AppConfig.from_dict(example)
    from emg_client import __version__

    assert manifest["version"] == __version__
    assert set(manifest["platforms"]) == {"ubuntu", "windows", "macos"}
