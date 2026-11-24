"""Cross-platform OS adapters package (Linux / Windows / macOS)."""

from __future__ import annotations

from emg_client.platform_adapters.base import (
    AcceleratorDecision,
    BleAdapter,
    CameraAdapter,
    CameraDeviceInfo,
    ComputeAcceleratorPolicy,
    CredentialStoreAdapter,
    HostPlatform,
    TimerAdapter,
    is_valid_ble_device_id,
    normalize_ble_device_id,
)
from emg_client.platform_adapters.registry import (
    CAP_ANY,
    CAP_AVFOUNDATION,
    CAP_MSMF,
    CAP_V4L2,
    DefaultComputeAcceleratorPolicy,
    KeyringCredentialStoreAdapter,
    LinuxCameraAdapter,
    MacOSCameraAdapter,
    PlatformBundle,
    PosixTimerAdapter,
    StandardBleAdapter,
    WindowsCameraAdapter,
    WindowsTimerAdapter,
    detect_host_platform,
    get_platform_bundle,
)
from emg_client.platform_adapters.self_check import (
    StartupCheck,
    StartupCheckReport,
    run_startup_self_check,
)

__all__ = [
    "CAP_ANY",
    "CAP_AVFOUNDATION",
    "CAP_MSMF",
    "CAP_V4L2",
    "AcceleratorDecision",
    "BleAdapter",
    "CameraAdapter",
    "CameraDeviceInfo",
    "ComputeAcceleratorPolicy",
    "CredentialStoreAdapter",
    "DefaultComputeAcceleratorPolicy",
    "HostPlatform",
    "KeyringCredentialStoreAdapter",
    "LinuxCameraAdapter",
    "MacOSCameraAdapter",
    "PlatformBundle",
    "PosixTimerAdapter",
    "StandardBleAdapter",
    "TimerAdapter",
    "WindowsCameraAdapter",
    "WindowsTimerAdapter",
    "detect_host_platform",
    "get_platform_bundle",
    "is_valid_ble_device_id",
    "normalize_ble_device_id",
    "StartupCheck",
    "StartupCheckReport",
    "run_startup_self_check",
]
