"""Unit tests for cross-platform OS adapters and zero sys.platform leakage."""

from __future__ import annotations

from pathlib import Path

import pytest

from emg_client.platform_adapters import (
    CAP_AVFOUNDATION,
    CAP_MSMF,
    CAP_V4L2,
    HostPlatform,
    get_platform_bundle,
    is_valid_ble_device_id,
    normalize_ble_device_id,
)


def test_all_three_platform_bundles_resolve_correctly() -> None:
    linux_bundle = get_platform_bundle("linux")
    assert linux_bundle.platform == HostPlatform.LINUX
    assert linux_bundle.camera.backend_name() == "v4l2"
    assert linux_bundle.camera.preferred_opencv_api_preference() == CAP_V4L2
    assert linux_bundle.ble.backend_name() == "bluez"

    win_bundle = get_platform_bundle("windows")
    assert win_bundle.platform == HostPlatform.WINDOWS
    assert win_bundle.camera.backend_name() == "msmf"
    assert win_bundle.camera.preferred_opencv_api_preference() == CAP_MSMF
    assert win_bundle.ble.backend_name() == "winrt"

    mac_bundle = get_platform_bundle("macos")
    assert mac_bundle.platform == HostPlatform.MACOS
    assert mac_bundle.camera.backend_name() == "avfoundation"
    assert mac_bundle.camera.preferred_opencv_api_preference() == CAP_AVFOUNDATION
    assert mac_bundle.ble.backend_name() == "corebluetooth"


def test_ble_device_id_supports_mac_and_macos_uuid_and_mock() -> None:
    assert is_valid_ble_device_id("f4:4e:fc:8c:dd:1f")
    assert normalize_ble_device_id("f4-4e-fc-8c-dd-1f") == "F4:4E:FC:8C:DD:1F"

    mac_uuid = "123e4567-e89b-12d3-a456-426614174000"
    assert is_valid_ble_device_id(mac_uuid)
    assert normalize_ble_device_id(mac_uuid) == mac_uuid.upper()

    assert is_valid_ble_device_id("mock:wristband-2000hz")
    assert not is_valid_ble_device_id("not_a_valid_id")

    with pytest.raises(ValueError):
        normalize_ble_device_id("invalid")


def test_compute_accelerator_policy_gpu_and_cpu_fallback() -> None:
    bundle = get_platform_bundle("linux")

    decision_no_gpu = bundle.accelerator.resolve(
        preference="auto",
        requested_workers=3,
        simulate_gpu_available=False,
    )
    assert decision_no_gpu.selected_delegate == "cpu"
    assert not decision_no_gpu.gpu_available
    assert decision_no_gpu.recommended_cpu_workers >= 1
    assert decision_no_gpu.fallback_reason is not None

    decision_with_gpu = bundle.accelerator.resolve(
        preference="auto",
        requested_workers=2,
        simulate_gpu_available=True,
    )
    assert decision_with_gpu.selected_delegate == "gpu"
    assert decision_with_gpu.gpu_available

    decision_forced_cpu = bundle.accelerator.resolve(
        preference="cpu",
        requested_workers=2,
        simulate_gpu_available=True,
    )
    assert decision_forced_cpu.selected_delegate == "cpu"


def test_timer_and_credential_adapters_work_offline() -> None:
    for target in ("linux", "windows", "macos"):
        bundle = get_platform_bundle(target)
        with bundle.timer as timer:
            assert timer.platform == bundle.platform
        bundle.credentials.set_secret("emg-test-svc", "user1", "token-xyz")
        assert bundle.credentials.get_secret("emg-test-svc", "user1") == "token-xyz"
        bundle.credentials.delete_secret("emg-test-svc", "user1")


def test_no_sys_platform_scattered_outside_platform_adapters() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "emg_client"
    allowed_file = src_root / "platform_adapters" / "registry.py"

    offenders: list[str] = []
    for py_file in src_root.rglob("*.py"):
        if py_file == allowed_file:
            continue
        text = py_file.read_text(encoding="utf-8")
        if "sys.platform" in text:
            offenders.append(str(py_file.relative_to(src_root)))

    assert offenders == [], f"sys.platform found outside platform_adapters/registry.py: {offenders}"
