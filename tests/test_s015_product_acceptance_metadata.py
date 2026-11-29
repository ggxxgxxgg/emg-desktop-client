"""Operator choices must survive the normal product acceptance path and its bundles."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from emg_client.config.models import AppConfig


@pytest.mark.parametrize("hand_side,record_video", [("right", True), ("left", False)])
def test_product_preserves_hand_and_configured_video_without_native_devices(
    tmp_path, hand_side, record_video,
):
    repo = Path(__file__).resolve().parents[1]
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text('''
import bleak
import cv2
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.acceptance.host_scan import HciMonitor
def forbidden(*args, **kwargs):
    raise AssertionError("Mock product attempted native BLE, HCI or camera")
BleakGattTransport.__init__ = forbidden
bleak.BleakScanner = forbidden
bleak.BleakClient = forbidden
HciMonitor.start = forbidden
cv2.VideoCapture = forbidden
''')
    config = AppConfig()
    config.vision.record_raw_video = record_video
    config.vision.offline_full_frame_backfill = False
    # Values distinct from defaults prove the saved calibration is carried into the run.
    config.discrete.finger_motion_on = 0.067
    config.discrete.finger_motion_off = 0.036
    settings = tmp_path / "operator settings.json"
    config.save_json(settings)
    original = settings.read_bytes()
    extra = ["--hand-side", hand_side] if hand_side == "left" else []
    result = subprocess.run([
        sys.executable, str(repo / "scripts/ble_acceptance.py"),
        "--mode", "mock", "--suite", "product", "--close-after-product",
        "--motion-modes", "both", "--config", str(settings), "--tick-unit", "us",
        "--output-root", str(tmp_path / "reports"), *extra,
    ], env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": os.pathsep.join((str(guard), str(repo / "src")))},
        capture_output=True, text=True, timeout=90)
    assert "Error in sitecustomize" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stdout + result.stderr
    assert settings.read_bytes() == original
    (report_path,) = (tmp_path / "reports").glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert report["outcome"] == "completed"
    assert report["simulated"] and report["hardware_acceptance"] == "not_evaluated"
    assert report["cleanup"]["workers"] == {"P2-EMG": 0, "P3-VISION": 0, "P4-STORAGE": 0}
    assert report["product_config"]["vision"]["record_raw_video"] is record_video
    assert report["product_config"]["discrete"]["finger_motion_on"] == 0.067
    assert report["product_config"]["discrete"]["finger_motion_off"] == 0.036
    assert len(report["artifacts"]) == 5
    for artifact in report["artifacts"]:
        assert artifact["manifest"]["hand_side"] == hand_side
        assert all(artifact["checks"].values())
        recording = artifact["quality"].get("video_recording")
        if record_video:
            assert recording["enabled"] and recording["finalized"]
            assert recording["written_frames"] == recording["submitted_frames"] > 0
            assert recording["dropped_frames"] == recording["write_errors"] == 0
            video = Path(recording["video_path"])
            assert video.is_file() and video.stat().st_size > 0
            with Path(recording["frames_csv_path"]).open() as stream:
                frames = list(csv.DictReader(stream))
            assert len(frames) == recording["written_frames"]
            timestamps = [int(frame["t_host_mono_ns"]) for frame in frames]
            assert all(b > a for a, b in zip(timestamps, timestamps[1:], strict=False))
        else:
            assert not recording or not recording["enabled"]
    if not record_video:
        assert not (report_path.parent / "sessions/videos").exists()
    hand_name = "左手" if hand_side == "left" else "右手"
    assert f"保持{hand_name}在摄像头内" in result.stdout
