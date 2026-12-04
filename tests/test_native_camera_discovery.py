"""Native device metadata discovery without hardware or platform dependencies."""

from __future__ import annotations

import re
import sys
import types

import pytest

from emg_client.platform_adapters.camera_discovery import (
    discover_macos_cameras,
    discover_windows_cameras,
)


def test_windows_discovery_keeps_msmf_order_and_stable_filename_safe_ids(monkeypatch):
    devices = [
        types.SimpleNamespace(index=0, name="Web Camera", path=r"\\?\usb#camera-a"),
        types.SimpleNamespace(index=1, name="Web Camera", path=r"\\?\usb#camera-b"),
    ]
    calls = []
    module = types.ModuleType("cv2_enumerate_cameras")

    def enumerate_cameras(backend):
        calls.append(backend)
        return devices

    module.enumerate_cameras = enumerate_cameras
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", module)
    first = discover_windows_cameras()
    assert calls == [1400]
    assert [item.device_index for item in first] == [0, 1]
    assert len({item.camera_id for item in first}) == 2
    assert all(re.fullmatch(r"windows-[0-9a-f]{24}", item.camera_id) for item in first)
    assert all(item.device_path is None and item.backend_name == "msmf" for item in first)

    devices[:] = [devices[1], devices[0]]
    for index, device in enumerate(devices):
        device.index = index
    second = discover_windows_cameras()
    assert [item.camera_id for item in second] == [first[1].camera_id, first[0].camera_id]
    assert [item.device_index for item in second] == [0, 1]


def test_windows_discovery_does_not_invent_default_camera(monkeypatch):
    module = types.ModuleType("cv2_enumerate_cameras")
    module.enumerate_cameras = lambda backend: []
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", module)
    assert discover_windows_cameras() == []


def test_list_cameras_cli_outputs_metadata_without_capture(monkeypatch, capsys):
    from emg_client.__main__ import main
    from emg_client.platform_adapters import registry

    monkeypatch.setattr(registry, "get_platform_bundle", lambda: types.SimpleNamespace(
        camera=types.SimpleNamespace(discover_devices=lambda: [])
    ))
    assert main(["--list-cameras"]) == 0
    assert capsys.readouterr().out.strip() == "[]"


def test_windows_discovery_rejects_missing_device_identity(monkeypatch):
    module = types.ModuleType("cv2_enumerate_cameras")
    module.enumerate_cameras = lambda backend: [
        types.SimpleNamespace(index=0, name="Web Camera", path="")
    ]
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", module)
    with pytest.raises(RuntimeError, match="device identifier"):
        discover_windows_cameras()


def test_macos_discovery_matches_opencv_video_muxed_set_and_unique_id_order(monkeypatch):
    calls = []

    class Device:
        def __init__(self, identifier):
            self.identifier = identifier

        def uniqueID(self):
            return self.identifier

        def localizedName(self):
            return "Web Camera"

    devices = {"video": [Device("z-camera"), Device("b-camera")],
               "muxed": [Device("a-camera")]}

    class CaptureDevice:
        @staticmethod
        def devicesWithMediaType_(media_type):
            calls.append(media_type)
            return devices[media_type]

    module = types.ModuleType("AVFoundation")
    module.AVCaptureDevice = CaptureDevice
    module.AVMediaTypeVideo = "video"
    module.AVMediaTypeMuxed = "muxed"
    monkeypatch.setitem(sys.modules, "AVFoundation", module)
    foundation = types.ModuleType("Foundation")
    foundation.NSRunLoop = types.SimpleNamespace(currentRunLoop=lambda: types.SimpleNamespace(
        runUntilDate_=lambda when: calls.append(("runloop", when))
    ))
    foundation.NSDate = types.SimpleNamespace(
        dateWithTimeIntervalSinceNow_=lambda interval: interval
    )
    monkeypatch.setitem(sys.modules, "Foundation", foundation)

    first = discover_macos_cameras()
    assert calls == [("runloop", 0), "video", "muxed"]
    assert [item.device_index for item in first] == [0, 1, 2]
    assert all(re.fullmatch(r"macos-[0-9a-f]{24}", item.camera_id) for item in first)
    assert all(item.device_path is None and item.backend_name == "avfoundation" for item in first)

    # Reordering the underlying collection must not change OpenCV index mapping.
    devices["video"].reverse()
    assert discover_macos_cameras() == first
    devices["muxed"] = []
    remaining = discover_macos_cameras()
    assert [item.camera_id for item in remaining] == [item.camera_id for item in first[1:]]
    assert [item.device_index for item in remaining] == [0, 1]
    devices["video"] = []
    assert discover_macos_cameras() == []
