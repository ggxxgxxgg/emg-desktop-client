"""Abstract interfaces and domain types for cross-platform OS adapters (Linux / Windows / macOS)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

_MAC_RE = re.compile(r"^[0-9A-Fa-f]{2}([:\-][0-9A-Fa-f]{2}){5}$")
_UUID_RE = re.compile(
    r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"
)
_MOCK_ID_RE = re.compile(r"^mock:[A-Za-z0-9._\-]+$")


class HostPlatform(StrEnum):
    """Supported desktop operating system platforms."""

    LINUX = "linux"
    WINDOWS = "windows"
    MACOS = "macos"


@dataclass(frozen=True, slots=True)
class CameraDeviceInfo:
    """Platform-neutral camera device descriptor."""

    camera_id: str
    device_index: int
    display_name: str
    device_path: str | None = None
    backend_name: str = "any"


@dataclass(frozen=True, slots=True)
class AcceleratorDecision:
    """Resolved compute accelerator strategy for MediaPipe and signal processing."""

    requested_preference: str
    selected_delegate: str
    gpu_available: bool
    recommended_cpu_workers: int
    fallback_reason: str | None = None


def is_valid_ble_device_id(device_id: str) -> bool:
    """Validate opaque BLE device identifier across BlueZ/WinRT MAC, CoreBluetooth UUID, or Mock."""
    cleaned = device_id.strip()
    if not cleaned:
        return False
    return bool(
        _MAC_RE.match(cleaned)
        or _UUID_RE.match(cleaned)
        or _MOCK_ID_RE.match(cleaned)
    )


def normalize_ble_device_id(device_id: str) -> str:
    """Normalize MAC separators/case or UUID case into canonical opaque identifier."""
    cleaned = device_id.strip()
    if not is_valid_ble_device_id(cleaned):
        raise ValueError(
            f"Invalid BLE device_id {device_id!r}; expected MAC (Linux/Windows), "
            f"UUID (macOS CoreBluetooth), or mock:<id>"
        )
    if _MAC_RE.match(cleaned):
        return cleaned.replace("-", ":").upper()
    if _UUID_RE.match(cleaned):
        return cleaned.upper()
    return cleaned


class CameraAdapter(ABC):
    """OS-specific camera discovery and OpenCV backend selector."""

    @property
    @abstractmethod
    def platform(self) -> HostPlatform:
        """Return target platform."""

    @abstractmethod
    def backend_name(self) -> str:
        """Return human-readable capture backend name (v4l2 / msmf / avfoundation)."""

    @abstractmethod
    def preferred_opencv_api_preference(self) -> int:
        """Return cv2.CAP_* constant suitable for this OS."""

    @abstractmethod
    def discover_devices(self) -> list[CameraDeviceInfo]:
        """Discover available capture cameras without opening metadata-only nodes."""


class BleAdapter(ABC):
    """OS-specific BLE adapter metadata and identifier handling."""

    @property
    @abstractmethod
    def platform(self) -> HostPlatform:
        """Return target platform."""

    @abstractmethod
    def backend_name(self) -> str:
        """Return underlying bleak backend identifier (bluez / winrt / corebluetooth)."""

    def validate_device_id(self, device_id: str) -> bool:
        return is_valid_ble_device_id(device_id)

    def normalize_device_id(self, device_id: str) -> str:
        return normalize_ble_device_id(device_id)


class TimerAdapter(ABC):
    """OS-specific high-resolution timer context adapter."""

    @property
    @abstractmethod
    def platform(self) -> HostPlatform:
        """Return target platform."""

    @abstractmethod
    def enter_high_resolution(self) -> bool:
        """Enable OS high-resolution scheduler tick if applicable (e.g. Windows 1ms)."""

    @abstractmethod
    def exit_high_resolution(self) -> None:
        """Restore default OS scheduler tick."""

    def __enter__(self) -> TimerAdapter:
        self.enter_high_resolution()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.exit_high_resolution()


class CredentialStoreAdapter(ABC):
    """OS credential store wrapper (Secret Service / Credential Manager / Keychain)."""

    @property
    @abstractmethod
    def platform(self) -> HostPlatform:
        """Return target platform."""

    @abstractmethod
    def get_secret(self, service: str, username: str) -> str | None:
        """Retrieve secret token from OS credential store."""

    @abstractmethod
    def set_secret(self, service: str, username: str, secret: str) -> None:
        """Persist secret token into OS credential store."""

    @abstractmethod
    def delete_secret(self, service: str, username: str) -> None:
        """Delete secret token from OS credential store if present."""


class ComputeAcceleratorPolicy(ABC):
    """Cross-platform GPU/CPU accelerator selector with safe CPU fallback (DEC-010, CTX-009)."""

    @property
    @abstractmethod
    def platform(self) -> HostPlatform:
        """Return target platform."""

    @abstractmethod
    def resolve(
        self,
        preference: str = "auto",
        requested_workers: int = 2,
        *,
        simulate_gpu_available: bool | None = None,
    ) -> AcceleratorDecision:
        """Resolve whether to use GPU delegate or multi-core CPU inference."""
