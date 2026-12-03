"""Offscreen verification of the live camera monitor and discrete capture guidance."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.config.models import DiscreteCollectionConfig
from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.gui.camera_monitor import CameraMonitor
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.discrete_gesture import DiscreteTrialItem, DiscreteTrialPlan
from emg_client.vision.gesture_state_machine import DiscreteGestureStateMachine, DiscretePhase
from emg_client.vision.quality import CaptureQuality

_TWO_FRAME_GIF = (
    "R0lGODlhAgACAPAAAP8AAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQADAAAACH/C0ltYWdlTWFnaWNrDmdh"
    "bW1hPTAuNDU0NTQ1ACwAAAAAAgACAAACAoRRACH5BAAMAAAAIf8LSW1hZ2VNYWdpY2sOZ2FtbWE9MC40NTQ1"
    "NDUALAAAAAACAAIAgAAA/wAAAAIChFEAOw=="
)


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch) -> Iterator[CameraMonitor]:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    widget = CameraMonitor()
    widget.resize(460, 330)
    widget.show()
    app.processEvents()
    yield widget
    widget.close_monitor()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


def _send_frame(monitor: CameraMonitor, seq: int, t_ns: int) -> None:
    rgb = np.zeros((80, 160, 3), dtype=np.uint8)
    rgb[:, :, 2] = 200
    monitor.set_preview_frame(
        rgb,
        SharedMemoryPreviewHeader(
            active_slot=seq % 2, seq_num=seq, timestamp_mono_ns=t_ns,
            width=160, height=80, channels=3, slot_stride_bytes=rgb.nbytes,
        ),
    )


def _landmarks(seq: int, t_ns: int, *, detected: bool = True) -> HandLandmarkFrame:
    points = np.full((21, 2), 0.5)
    points[0] = (0.25, 0.25)
    return HandLandmarkFrame(
        camera_id="cam0", seq_num=seq, t_host_mono_ns=t_ns, timestamp_s=0.0,
        hand_detected=detected, world_landmarks_m=None,
        norm_landmarks_xy=points if detected else None, handedness="Right",
        handedness_score=0.98, inference_latency_ms=1.0,
        quality=CaptureQuality.evaluate("Right", 0.98, points) if detected
        else CaptureQuality.no_hand(),
    )


def test_paint_only_latest_frame_and_align_tracking_to_letterbox(monitor: CameraMonitor) -> None:
    stamp = host_monotonic_ns()
    for seq in range(1, 9):
        _send_frame(monitor, seq, stamp)
    monitor.set_session_started(stamp - 1)
    monitor.set_landmarks(_landmarks(8, stamp))
    image = monitor.grab().toImage()
    assert monitor.last_painted_seq == 8
    assert monitor.painted_frames == 1
    assert monitor.last_paint_latency_ms is not None and monitor.last_paint_latency_ms >= 0
    assert image.pixelColor(115, 107).red() > 150
    assert image.pixelColor(115, 20) != QColor(0, 0, 200)
    assert image.pixelColor(170, 230) == QColor(0, 0, 200)

    # A result from beyond the latest displayed sequence never appears in an earlier frame.
    monitor.set_landmarks(_landmarks(9, stamp))
    assert monitor.grab().toImage().pixelColor(115, 107) == QColor(0, 0, 200)

    _send_frame(monitor, 9, stamp)
    monitor.set_landmarks(_landmarks(9, stamp, detected=False))
    assert monitor.grab().toImage().pixelColor(115, 107) == QColor(0, 0, 200)
    monitor.set_landmarks(_landmarks(9, stamp))
    QTest.qWait(165)
    assert monitor.grab().toImage().pixelColor(115, 107) == QColor(0, 0, 200)
    assert not monitor._landmark_expiry.isActive()


def test_trial_asset_switch_and_countdown_without_new_snapshot(
    monitor: CameraMonitor, tmp_path: Path
) -> None:
    png = tmp_path / "gesture.png"
    image = QImage(20, 10, QImage.Format.Format_RGB888)
    image.fill(QColor("#F68623"))
    assert image.save(str(png))
    gif = tmp_path / "gesture.gif"
    gif.write_bytes(b64decode(_TWO_FRAME_GIF))
    plan = DiscreteTrialPlan([
        DiscreteTrialItem(1, 1, "左", str(png)),
        DiscreteTrialItem(2, 2, "右", str(gif)),
        DiscreteTrialItem(3, 3, "前", str(tmp_path / "missing.gif")),
    ])
    state = DiscreteGestureStateMachine(trial_plan=plan)
    now = host_monotonic_ns()
    monitor.set_mode("discrete")
    monitor.set_discrete_snapshot(state.start(now))
    assert monitor._clock.isActive()
    assert monitor._asset.isNull() and monitor._movie is None

    snap = state.advance_time(now + 1_000_000_000)
    monitor.set_discrete_snapshot(snap)
    assert snap.phase is DiscretePhase.PREPARE
    assert monitor._asset.pixelColor(0, 0) == QColor("#F68623")
    assert monitor.grab().toImage().pixelColor(230, 130) == QColor("#F68623")

    remaining, progress = monitor._countdown(snap.to_dict(), snap.t_host_mono_ns + 750_000_000)
    assert remaining == pytest.approx(2.25)
    assert progress == pytest.approx(0.25)

    state.advance_time(now + 4_000_000_000)
    snap = state.advance_time(now + 7_000_000_000)
    # Timer-only progression provides no visual evidence of stillness.
    assert snap.last_detection_status == "uncertain"
    assert "无法确认" in snap.prompt_subtitle
    assert not snap.action_completed_check
    monitor.set_discrete_snapshot(snap)
    movie = monitor._movie
    assert movie is not None and movie.currentFrameNumber() == 0
    assert movie.jumpToFrame(1)
    assert movie.currentImage().pixelColor(0, 0) == QColor("#0000FF")

    state.advance_time(now + 10_000_000_000)
    monitor.set_discrete_snapshot(state.advance_time(now + 13_000_000_000))
    assert monitor._movie is None and monitor._asset.isNull()
    monitor.grab()
    monitor.set_mode("continuous")
    assert not monitor._clock.isActive()


@pytest.mark.parametrize("sub_mode", ["fast_transition", "fixed_window"])
def test_success_cue_and_stop(monitor: CameraMonitor, sub_mode: str) -> None:
    state = DiscreteGestureStateMachine(DiscreteCollectionConfig(sub_mode=sub_mode))
    now = host_monotonic_ns()
    state.start(now)
    state.advance_time(now + 1_000_000_000)
    action_start = now + 4_000_000_000
    state.advance_time(action_start)
    snap = state.snapshot()
    for step in range(161):
        elapsed = step / 60.0
        if elapsed < 0.4:
            x = 0.0
        elif elapsed < 0.9:
            x = (elapsed - 0.4) * 0.6
        else:
            x = 0.3
        snap = state.update(
            (x, 0.0, 0.0),
            action_start + round(elapsed * 1_000_000_000),
        )[0]
        if snap.action_completed_check:
            break
    assert snap.action_completed_check
    if sub_mode == "fast_transition":
        assert snap.phase is DiscretePhase.FAST_TRANSITION_HOLD
    else:
        assert snap.phase is DiscretePhase.ACTION_WINDOW

    monitor.set_mode("discrete")
    monitor.set_discrete_snapshot(snap)
    assert monitor._clock.isActive()
    image = monitor.grab().toImage()
    assert image.pixelColor(300, 305).green() > image.pixelColor(300, 305).red()
    monitor.close_monitor()
    assert not monitor._clock.isActive()
    assert not monitor._landmark_expiry.isActive()
    assert monitor.last_painted_seq == 0
