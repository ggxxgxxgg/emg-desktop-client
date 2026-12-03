"""S042 preview copy, visibility, and bounded camera cache checks."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.gui.camera_monitor import CameraMonitor
from emg_client.gui.preview_bridge import CameraPreviewBridge
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.vision.discrete_gesture import DiscreteTrialItem, DiscreteTrialPlan
from emg_client.vision.gesture_state_machine import DiscreteGestureStateMachine
from emg_client.vision.shm_preview import SharedMemoryPreviewWriter


def _wait_until(app: QApplication, check, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if check():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(check())


def test_bridge_skips_hidden_copies_and_refreshes_the_latest_slot() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    name = f"emg_s042_hidden_{os.getpid()}"
    ready = threading.Event()
    received: list[int] = []
    bridge = CameraPreviewBridge()
    bridge.frame_ready.connect(lambda: received.append(bridge.take_latest()[0].seq_num))
    try:
        with SharedMemoryPreviewWriter(name=name, width=8, height=8, channels=3) as writer:
            bridge.attach(name, ready_event=ready)
            bridge.set_preview_visible(False)
            time.sleep(0.05)
            for seq in range(1, 7):
                writer.publish_frame(np.full((8, 8, 3), seq, dtype=np.uint8), seq_num=seq)
                ready.set()
            time.sleep(0.05)
            assert bridge.frames_copied == 0
            bridge.set_preview_visible(True)
            ready.set()
            assert _wait_until(app, lambda: received == [6])
    finally:
        bridge.close()
        app.processEvents()


def test_bridge_does_not_copy_the_same_publication_while_notification_is_pending() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    name = f"emg_s042_pending_{os.getpid()}"
    ready = threading.Event()
    bridge = CameraPreviewBridge()
    try:
        with SharedMemoryPreviewWriter(name=name, width=8, height=8, channels=3) as writer:
            bridge.attach(name, ready_event=ready)
            writer.publish_frame(np.zeros((8, 8, 3), dtype=np.uint8), seq_num=1)
            ready.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and bridge.frames_copied < 1:
                time.sleep(0.005)
            assert bridge.frames_copied == 1
            for _ in range(10):
                ready.set()
                time.sleep(0.005)
            assert bridge.frames_copied == 1
            app.processEvents()
    finally:
        bridge.close()


def test_camera_monitor_reuses_viewport_cache_and_pauses_visual_timers(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monitor = CameraMonitor()
    monitor.resize(460, 330)
    monitor.show()
    try:
        pixels = np.zeros((80, 160, 3), dtype=np.uint8)
        pixels[:, :, 2] = 200
        header = SharedMemoryPreviewHeader(
            active_slot=0, seq_num=1, timestamp_mono_ns=host_monotonic_ns(),
            width=160, height=80, channels=3, slot_stride_bytes=pixels.nbytes,
        )
        monitor.set_preview_frame(pixels, header)
        monitor.grab()
        assert monitor.preview_cache_rebuilds == 1
        monitor.grab()
        assert monitor.preview_cache_rebuilds == 1
        monitor.resize(620, 330)
        monitor.grab()
        assert monitor.preview_cache_rebuilds == 2
        assert monitor.preview_cache_bytes > 0

        prompt = tmp_path / "prompt.png"
        image = QImage(20, 10, QImage.Format.Format_RGB888)
        image.fill(QColor("#F68623"))
        assert image.save(str(prompt))
        plan = DiscreteTrialPlan([DiscreteTrialItem(1, 1, "左", str(prompt))])
        state = DiscreteGestureStateMachine(trial_plan=plan)
        monitor.set_mode("discrete")
        monitor.set_discrete_snapshot(state.start(host_monotonic_ns()))
        assert monitor._clock.isActive()
        monitor.set_display_visible(False)
        assert not monitor._clock.isActive()
        monitor.set_display_visible(True)
        assert monitor._clock.isActive()
    finally:
        monitor.close_monitor()
        monitor.close()
        monitor.deleteLater()
        QCoreApplication.sendPostedEvents(monitor, QEvent.Type.DeferredDelete)
        app.processEvents()
