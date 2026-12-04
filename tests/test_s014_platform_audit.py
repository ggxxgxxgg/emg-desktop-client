"""Offline compatibility audit coverage for S014."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

import emg_client.platform_adapters.registry as registry
from emg_client.config.models import AppConfig
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import (
    KeyringCredentialStoreAdapter,
    LinuxCameraAdapter,
    WindowsTimerAdapter,
)
from emg_client.platform_adapters.self_check import (
    _credential_check,
    _path_check,
    run_startup_self_check,
)


def test_linux_camera_discovery_accepts_injected_space_path(tmp_path: Path) -> None:
    """The V4L2 adapter must preserve stable paths containing spaces."""
    sysfs_root = tmp_path / "sys root" / "class" / "video4linux"
    video_node = sysfs_root / "video0"
    video_node.mkdir(parents=True)
    (video_node / "index").write_text("0\n", encoding="utf-8")
    (video_node / "name").write_text("Audited camera\n", encoding="utf-8")

    device_root = tmp_path / "device root"
    devices = LinuxCameraAdapter(sysfs_root=sysfs_root, device_root=device_root).discover_devices()

    assert len(devices) == 1
    assert devices[0].camera_id == "cam0"
    assert devices[0].device_path == str(device_root / "video0")
    assert devices[0].display_name == "Audited camera"


def test_linux_discovers_multiple_cameras_in_numeric_order(tmp_path: Path) -> None:
    sysfs_root = tmp_path / "video4linux"
    for number in (6, 7, 8, 9, 10, 11):
        node = sysfs_root / f"video{number}"
        node.mkdir(parents=True)
        (node / "index").write_text(str(number % 2), encoding="utf-8")
        (node / "name").write_text("Web Camera", encoding="utf-8")
    (sysfs_root / "video-invalid").mkdir()
    devices = LinuxCameraAdapter(sysfs_root=sysfs_root).discover_devices()
    assert [device.device_index for device in devices] == [6, 8, 10]
    assert [device.device_path for device in devices] == [
        "/dev/video6", "/dev/video8", "/dev/video10",
    ]
    assert len({device.camera_id for device in devices}) == 3


def test_credential_adapter_marks_process_local_fallback(monkeypatch) -> None:
    """A missing native keyring remains usable while exposing the fallback state."""
    fake_keyring = types.ModuleType("keyring")
    fake_errors = types.ModuleType("keyring.errors")

    class FakeKeyringError(Exception):
        pass

    fake_errors.KeyringError = FakeKeyringError

    def fail(*_args, **_kwargs):
        raise RuntimeError("native credential store unavailable")

    fake_keyring.get_password = fail
    fake_keyring.set_password = fail
    fake_keyring.delete_password = fail
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)
    monkeypatch.setitem(sys.modules, "keyring.errors", fake_errors)

    adapter = KeyringCredentialStoreAdapter(HostPlatform.LINUX)
    adapter.set_secret("s014", "user", "token")

    assert adapter.fallback_active is True
    assert adapter.get_secret("s014", "user") == "token"
    adapter.delete_secret("s014", "user")
    assert adapter.get_secret("s014", "user") is None


@pytest.mark.parametrize(("native_value", "expected"), [("offline-probe", "ok"), (None, "warning")])
def test_credential_check_reads_back_from_native_store(monkeypatch, native_value, expected) -> None:
    fake_keyring = types.ModuleType("keyring")
    fake_errors = types.ModuleType("keyring.errors")
    fake_errors.KeyringError = RuntimeError
    calls = []

    def read(*_args):
        calls.append("read")
        return native_value

    fake_keyring.set_password = lambda *_: calls.append("write")
    fake_keyring.get_password = read
    fake_keyring.delete_password = lambda *_: calls.append("delete")
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)
    monkeypatch.setitem(sys.modules, "keyring.errors", fake_errors)

    check = _credential_check(registry.get_platform_bundle(HostPlatform.LINUX))

    assert calls == ["write", "read", "delete"]
    assert check.status == expected


def test_runtime_path_requires_a_directory_or_a_creatable_subpath(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    future = tmp_path / "实验 数据" / "sessions"

    assert _path_check(AppConfig(data_root_dir=str(blocker))).status == "error"
    assert _path_check(AppConfig(data_root_dir=str(blocker / "sessions"))).status == "error"
    assert _path_check(AppConfig(data_root_dir=str(future))).status == "ok"
    assert not future.exists()


def test_startup_self_check_covers_all_platform_boundaries() -> None:
    config = AppConfig(data_root_dir="session data/实验")
    expected_backends = {
        "linux": ("v4l2", "bluez"),
        "windows": ("msmf", "winrt"),
        "macos": ("avfoundation", "corebluetooth"),
    }

    for target, (camera_backend, ble_backend) in expected_backends.items():
        report = run_startup_self_check(
            config,
            target=target,
            simulate_gpu_available=False,
        )
        assert report.passed
        assert report.camera_backend == camera_backend
        assert report.ble_backend == ble_backend
        assert report.accelerator_delegate == "cpu"
        assert any(item.name == "runtime_path" for item in report.checks)
        assert any(item.name == "ble_identifier" for item in report.checks)


def test_windows_timer_pairs_one_millisecond_period(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    class FakeWinmm:
        def timeBeginPeriod(self, value: int) -> None:
            calls.append(("begin", value))

        def timeEndPeriod(self, value: int) -> None:
            calls.append(("end", value))

    monkeypatch.setattr(
        registry.ctypes,
        "windll",
        types.SimpleNamespace(winmm=FakeWinmm()),
        raising=False,
    )
    timer = WindowsTimerAdapter()
    assert timer.enter_high_resolution() is True
    assert timer.enter_high_resolution() is True
    timer.exit_high_resolution()
    timer.exit_high_resolution()

    assert calls == [("begin", 1), ("end", 1)]

