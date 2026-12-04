"""Native camera identities survive index changes without opening the wrong device."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from emg_client.config.models import VisionConfig
from emg_client.gui.panels.camera_vision import CameraVisionPanel
from emg_client.platform_adapters.base import CameraDeviceInfo
from emg_client.vision.capture import OpenCvCameraSource


@pytest.fixture(params=[("windows", "msmf", 1400), ("macos", "avfoundation", 1200)])
def native(request, monkeypatch):
    platform, backend, api = request.param
    first = CameraDeviceInfo(f"{platform}-{'a' * 24}", 0, "USB Camera", None, backend)
    selected = CameraDeviceInfo(f"{platform}-{'b' * 24}", 1, "USB Camera", None, backend)
    state = SimpleNamespace(first=first, selected=selected, devices=[first, selected], api=api)
    state.adapter = SimpleNamespace(
        discover_devices=lambda: list(state.devices),
        backend_name=lambda: backend,
        preferred_opencv_api_preference=lambda: api,
    )

    def forbid_hardware(*args, **kwargs):
        raise AssertionError("Selection regressions must not open a physical camera")

    monkeypatch.setattr(cv2, "VideoCapture", forbid_hardware)
    return state


@pytest.fixture
def make_panel(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    panels = []

    def create(config):
        panel = CameraVisionPanel(config)
        panels.append(panel)
        return panel

    yield create
    for panel in panels:
        panel.close()
        panel.deleteLater()
        QCoreApplication.sendPostedEvents(panel, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_native_gui_refresh_keeps_identity_and_updates_reassigned_index(native, make_panel):
    config = VisionConfig(source_kind="opencv", camera_id=native.selected.camera_id, device_index=1)
    panel = make_panel(config)
    panel.set_devices(native.devices)
    changed = []
    panel.changed.connect(lambda: changed.append((config.camera_id, config.device_index)))

    moved_selected = replace(native.selected, device_index=0)
    moved_first = replace(native.first, device_index=1)
    panel.set_devices([moved_selected, moved_first])

    assert panel.device_row.device.currentData() == moved_selected
    assert config.camera_id == native.selected.camera_id
    assert config.device_index == 0 and config.device_path is None
    assert changed == [(native.selected.camera_id, 0)]
    assert panel.device_row.device.itemData(0) is None  # Mock remains selectable.


def test_native_gui_missing_selection_does_not_adopt_reused_index(native, make_panel):
    config = VisionConfig(source_kind="opencv", camera_id=native.selected.camera_id, device_index=1)
    panel = make_panel(config)
    panel.set_devices(native.devices)
    replacement = replace(native.first, device_index=1)
    panel.set_devices([replacement])

    assert panel.device_row.device.currentData().camera_id == native.selected.camera_id
    assert "未发现" in panel.device_row.device.currentText()
    assert config.source_kind == "opencv"
    assert (config.camera_id, config.device_index) == (native.selected.camera_id, 1)

    panel.device_row.device.setCurrentIndex(0)
    assert config.source_kind == "synthetic"
    assert config.camera_id == "cam0" and config.device_path is None


def test_native_gui_legacy_selection_migrates_by_saved_index(native, make_panel):
    config = VisionConfig(source_kind="opencv", camera_id="cam0", device_index=1)
    panel = make_panel(config)
    panel.set_devices(native.devices)

    assert panel.device_row.device.currentData() == native.selected
    assert config.camera_id == native.selected.camera_id
    assert config.device_index == 1


@pytest.fixture
def captures():
    created = []

    class FakeCapture:
        def __init__(self, target, api):
            self.target = target
            self.api = api
            self.released = False
            self.properties = {}
            created.append(self)

        def isOpened(self):
            return not self.released

        def set(self, key, value):
            self.properties[key] = value
            return True

        def get(self, key):
            return self.properties.get(key, 0)

        def release(self):
            self.released = True

    return created, FakeCapture


def test_native_capture_resolves_identity_again_before_opening(native, captures):
    created, factory = captures
    source = OpenCvCameraSource(
        camera_id=native.selected.camera_id, device_index=1,
        camera_adapter=native.adapter, capture_factory=factory,
    )
    # The OS reorders devices after the GUI scan and before the worker opens one.
    native.devices = [
        replace(native.selected, device_index=0), replace(native.first, device_index=1),
    ]
    try:
        profile = source.open()
        assert len(created) == 1
        assert (created[0].target, created[0].api) == (0, native.api)
        assert profile.camera_id == native.selected.camera_id
        assert profile.device_index == 0 and profile.device_path is None
    finally:
        source.close()
    assert created[0].released


def test_native_capture_missing_identity_never_opens_reused_index(native, captures):
    created, factory = captures
    source = OpenCvCameraSource(
        camera_id=native.selected.camera_id, device_index=1,
        camera_adapter=native.adapter, capture_factory=factory,
    )
    native.devices = [replace(native.first, device_index=1)]
    with pytest.raises(RuntimeError, match="Selected camera is unavailable"):
        source.open()
    assert created == []
    assert not source.is_open


@pytest.mark.parametrize("devices_available", [True, False])
def test_native_capture_legacy_default_keeps_index_compatibility(
    native, captures, devices_available,
):
    created, factory = captures
    if not devices_available:
        native.devices = []
    source = OpenCvCameraSource(
        camera_id="cam0", device_index=0,
        camera_adapter=native.adapter, capture_factory=factory,
    )
    try:
        profile = source.open()
        assert (created[0].target, created[0].api) == (0, native.api)
        assert profile.device_index == 0
    finally:
        source.close()
