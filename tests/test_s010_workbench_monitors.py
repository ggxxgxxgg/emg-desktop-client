"""Verify the normal workbench streams EMG and camera data into both monitors."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.config.models import AppConfig
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes.supervisor import ProcessSupervisor


def _wait(check: Callable[[], bool], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline
        QTest.qWait(10)


def test_workbench_feeds_live_emg_and_camera_monitors(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    config = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    config.vision.width = 64
    config.vision.height = 48
    config.vision.target_fps = 60
    config.vision.mediapipe_workers = 1
    window = EmgMainWindow(config)
    supervisor = ProcessSupervisor(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, None)
    window.show()
    controller.start()

    try:
        _wait(window.task_panel.start_button.isEnabled)
        window.task_panel.start_button.click()
        _wait(lambda: controller._state == "active")
        _wait(lambda: window.waveform_monitor.sample_count > 0)
        _wait(lambda: window.camera_monitor.last_painted_seq > 0)
        assert window.waveform_monitor.channels == 16
        assert window.waveform_monitor.sample_count <= window.waveform_monitor.capacity
        assert window.camera_monitor.last_painted_seq > 0

        window.task_panel.stop_button.click()
        _wait(window.task_panel.save_button.isEnabled)
        window.task_panel.save_button.click()
        _wait(lambda: controller._state == "idle")
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []
