"""Cross-platform OS adapters package (Linux / Windows / macOS).

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AcceleratorDecision": ("emg_client.platform_adapters.base", "AcceleratorDecision"),
    "BleAdapter": ("emg_client.platform_adapters.base", "BleAdapter"),
    "CAP_ANY": ("emg_client.platform_adapters.registry", "CAP_ANY"),
    "CAP_AVFOUNDATION": ("emg_client.platform_adapters.registry", "CAP_AVFOUNDATION"),
    "CAP_MSMF": ("emg_client.platform_adapters.registry", "CAP_MSMF"),
    "CAP_V4L2": ("emg_client.platform_adapters.registry", "CAP_V4L2"),
    "CameraAdapter": ("emg_client.platform_adapters.base", "CameraAdapter"),
    "CameraDeviceInfo": ("emg_client.platform_adapters.base", "CameraDeviceInfo"),
    "ComputeAcceleratorPolicy": ("emg_client.platform_adapters.base", "ComputeAcceleratorPolicy"),
    "CredentialStoreAdapter": ("emg_client.platform_adapters.base", "CredentialStoreAdapter"),
    "DefaultComputeAcceleratorPolicy": (
        "emg_client.platform_adapters.registry",
        "DefaultComputeAcceleratorPolicy",
    ),
    "HostPlatform": ("emg_client.platform_adapters.base", "HostPlatform"),
    "KeyringCredentialStoreAdapter": (
        "emg_client.platform_adapters.registry",
        "KeyringCredentialStoreAdapter",
    ),
    "LinuxCameraAdapter": ("emg_client.platform_adapters.registry", "LinuxCameraAdapter"),
    "MacOSCameraAdapter": ("emg_client.platform_adapters.registry", "MacOSCameraAdapter"),
    "PlatformBundle": ("emg_client.platform_adapters.registry", "PlatformBundle"),
    "PosixTimerAdapter": ("emg_client.platform_adapters.registry", "PosixTimerAdapter"),
    "StandardBleAdapter": ("emg_client.platform_adapters.registry", "StandardBleAdapter"),
    "StartupCheck": ("emg_client.platform_adapters.self_check", "StartupCheck"),
    "StartupCheckReport": ("emg_client.platform_adapters.self_check", "StartupCheckReport"),
    "TimerAdapter": ("emg_client.platform_adapters.base", "TimerAdapter"),
    "WindowsCameraAdapter": ("emg_client.platform_adapters.registry", "WindowsCameraAdapter"),
    "WindowsTimerAdapter": ("emg_client.platform_adapters.registry", "WindowsTimerAdapter"),
    "detect_host_platform": ("emg_client.platform_adapters.registry", "detect_host_platform"),
    "get_platform_bundle": ("emg_client.platform_adapters.registry", "get_platform_bundle"),
    "is_valid_ble_device_id": ("emg_client.platform_adapters.base", "is_valid_ble_device_id"),
    "normalize_ble_device_id": ("emg_client.platform_adapters.base", "normalize_ble_device_id"),
    "run_startup_self_check": ("emg_client.platform_adapters.self_check", "run_startup_self_check"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
