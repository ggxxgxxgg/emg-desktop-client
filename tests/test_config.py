"""Unit tests for configuration models and JSON serialization/validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from emg_client.config import (
    AppConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
    EmgConfig,
    VisionConfig,
)


def test_default_app_config_validates_and_roundtrips(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.validate()
    assert cfg.emg.sample_rate_hz == 1000
    assert cfg.emg.channels == 16
    assert cfg.vision.target_fps == 60
    assert cfg.vision.camera_id == "cam0"
    assert cfg.discrete.sub_mode == "fast_transition"
    assert cfg.gui.theme == "light"
    assert cfg.cloud.source == "desktop"

    json_path = tmp_path / "config.json"
    cfg.save_json(json_path)
    loaded = AppConfig.load_json(json_path)
    assert loaded.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("sample_rate_hz", [1000, 1500, 2000])
def test_emg_sample_rate_1000_to_2000_accepted(sample_rate_hz: int) -> None:
    cfg = EmgConfig(sample_rate_hz=sample_rate_hz)
    cfg.validate()


@pytest.mark.parametrize("bad_rate", [500, 999, 2001, 4000])
def test_emg_sample_rate_out_of_bounds_rejected(bad_rate: int) -> None:
    cfg = EmgConfig(sample_rate_hz=bad_rate)
    with pytest.raises(ConfigValidationError):
        cfg.validate()


@pytest.mark.parametrize("fps", [30, 60, 90, 120])
def test_vision_fps_30_to_120_accepted(fps: int) -> None:
    cfg = VisionConfig(target_fps=fps)
    cfg.validate()


@pytest.mark.parametrize("bad_fps", [15, 29, 121, 240])
def test_vision_fps_out_of_bounds_rejected(bad_fps: int) -> None:
    cfg = VisionConfig(target_fps=bad_fps)
    with pytest.raises(ConfigValidationError):
        cfg.validate()


def test_discrete_dual_sub_modes_and_bounds() -> None:
    fast = DiscreteCollectionConfig(sub_mode="fast_transition")
    fast.validate()

    fixed = DiscreteCollectionConfig(sub_mode="fixed_window")
    fixed.validate()

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(sub_mode="invalid_mode").validate()

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(max_actions_per_session=25).validate()
