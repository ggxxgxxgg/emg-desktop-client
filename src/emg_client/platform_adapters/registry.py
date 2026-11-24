"""Concrete OS adapter implementations and platform dispatcher."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from emg_client.platform_adapters.base import (
    AcceleratorDecision,
    BleAdapter,
    CameraAdapter,
    CameraDeviceInfo,
    ComputeAcceleratorPolicy,
    CredentialStoreAdapter,
    HostPlatform,
    TimerAdapter,
)

# OpenCV VideoCapture backend numeric constants (compatible even before cv2 import)
CAP_ANY = 0
CAP_V4L2 = 200
CAP_MSMF = 1400
CAP_AVFOUNDATION = 1200


def detect_host_platform(raw_platform: str | None = None) -> HostPlatform:
    """Map sys.platform string to canonical HostPlatform enum."""
    plat = (raw_platform if raw_platform is not None else sys.platform).lower()
    if plat.startswith("linux"):
        return HostPlatform.LINUX
    if plat.startswith(("win", "cygwin", "msys")):
        return HostPlatform.WINDOWS
    if plat.startswith("darwin") or plat == "macos":
        return HostPlatform.MACOS
    raise ValueError(f"Unsupported platform identifier: {plat!r}")


class LinuxCameraAdapter(CameraAdapter):
    def __init__(
        self,
        *,
        sysfs_root: str | Path = "/sys/class/video4linux",
        device_root: str | Path = "/dev",
    ) -> None:
        # Injectable roots keep the adapter deterministic in offline compatibility
        # checks and allow paths containing spaces to be audited without touching
        # the host camera stack.
        self._sysfs_root = Path(sysfs_root)
        self._device_root = Path(device_root)

    @property
    def platform(self) -> HostPlatform:
        return HostPlatform.LINUX

    def backend_name(self) -> str:
        return "v4l2"

    def preferred_opencv_api_preference(self) -> int:
        return CAP_V4L2

    def discover_devices(self) -> list[CameraDeviceInfo]:
        sysfs_root = self._sysfs_root
        devices: list[CameraDeviceInfo] = []
        if not sysfs_root.exists():
            return devices
        for node in sorted(sysfs_root.glob("video*")):
            suffix = node.name.removeprefix("video")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            # In Linux V4L2, index attribute '0' marks primary video capture vs '1' metadata
            index_attr = node / "index"
            if index_attr.exists():
                try:
                    if int(index_attr.read_text(encoding="utf-8").strip()) != 0:
                        continue
                except ValueError:
                    pass
            name_file = node / "name"
            display_name = (
                name_file.read_text(encoding="utf-8").strip()
                if name_file.exists()
                else f"V4L2 Camera {idx}"
            )
            devices.append(
                CameraDeviceInfo(
                    camera_id=f"cam{len(devices)}",
                    device_index=idx,
                    display_name=display_name,
                    device_path=str(self._device_root / f"video{idx}"),
                    backend_name="v4l2",
                )
            )
        return devices


class WindowsCameraAdapter(CameraAdapter):
    @property
    def platform(self) -> HostPlatform:
        return HostPlatform.WINDOWS

    def backend_name(self) -> str:
        return "msmf"

    def preferred_opencv_api_preference(self) -> int:
        return CAP_MSMF

    def discover_devices(self) -> list[CameraDeviceInfo]:
        return [
            CameraDeviceInfo(
                camera_id="cam0",
                device_index=0,
                display_name="Windows Default Camera (MSMF)",
                device_path=None,
                backend_name="msmf",
            )
        ]


class MacOSCameraAdapter(CameraAdapter):
    @property
    def platform(self) -> HostPlatform:
        return HostPlatform.MACOS

    def backend_name(self) -> str:
        return "avfoundation"

    def preferred_opencv_api_preference(self) -> int:
        return CAP_AVFOUNDATION

    def discover_devices(self) -> list[CameraDeviceInfo]:
        return [
            CameraDeviceInfo(
                camera_id="cam0",
                device_index=0,
                display_name="macOS Default Camera (AVFoundation)",
                device_path=None,
                backend_name="avfoundation",
            )
        ]


class StandardBleAdapter(BleAdapter):
    def __init__(self, host_platform: HostPlatform, backend: str) -> None:
        self._platform = host_platform
        self._backend = backend

    @property
    def platform(self) -> HostPlatform:
        return self._platform

    def backend_name(self) -> str:
        return self._backend


class PosixTimerAdapter(TimerAdapter):
    def __init__(self, host_platform: HostPlatform) -> None:
        self._platform = host_platform
        self._active = False

    @property
    def platform(self) -> HostPlatform:
        return self._platform

    def enter_high_resolution(self) -> bool:
        self._active = True
        return True

    def exit_high_resolution(self) -> None:
        self._active = False


class WindowsTimerAdapter(TimerAdapter):
    def __init__(self) -> None:
        self._active = False

    @property
    def platform(self) -> HostPlatform:
        return HostPlatform.WINDOWS

    def enter_high_resolution(self) -> bool:
        if self._active:
            return True
        winmm = getattr(ctypes, "windll", None)
        if winmm is not None and hasattr(winmm, "winmm"):
            try:
                winmm.winmm.timeBeginPeriod(1)
            except OSError:
                pass
        self._active = True
        return True

    def exit_high_resolution(self) -> None:
        if not self._active:
            return
        winmm = getattr(ctypes, "windll", None)
        if winmm is not None and hasattr(winmm, "winmm"):
            try:
                winmm.winmm.timeEndPeriod(1)
            except OSError:
                pass
        self._active = False


class KeyringCredentialStoreAdapter(CredentialStoreAdapter):
    """Keyring-backed credential store with safe in-memory fallback for headless CI/tests."""

    def __init__(self, host_platform: HostPlatform) -> None:
        self._platform = host_platform
        self._memory_fallback: dict[tuple[str, str], str] = {}
        self._fallback_active = False

    @property
    def backend_name(self) -> str:
        """Return the native credential backend expected on this platform."""
        return {
            HostPlatform.LINUX: "secretservice",
            HostPlatform.WINDOWS: "windows-credential-manager",
            HostPlatform.MACOS: "keychain",
        }[self._platform]

    @property
    def fallback_active(self) -> bool:
        """Whether an unavailable native backend caused memory fallback."""
        return self._fallback_active

    def _mark_fallback(self) -> None:
        self._fallback_active = True

    @property
    def platform(self) -> HostPlatform:
        return self._platform

    def get_secret(self, service: str, username: str) -> str | None:
        if (service, username) in self._memory_fallback:
            return self._memory_fallback[(service, username)]
        try:
            import keyring
            from keyring.errors import KeyringError

            return keyring.get_password(service, username)
        except (ImportError, KeyringError, RuntimeError):
            self._mark_fallback()
            return self._memory_fallback.get((service, username))
        except Exception:
            self._mark_fallback()
            return self._memory_fallback.get((service, username))

    def set_secret(self, service: str, username: str, secret: str) -> None:
        self._memory_fallback[(service, username)] = secret
        try:
            import keyring
            from keyring.errors import KeyringError

            keyring.set_password(service, username, secret)
        except (ImportError, KeyringError, RuntimeError):
            self._mark_fallback()
            pass
        except Exception:
            self._mark_fallback()

    def delete_secret(self, service: str, username: str) -> None:
        self._memory_fallback.pop((service, username), None)
        try:
            import keyring
            from keyring.errors import KeyringError

            keyring.delete_password(service, username)
        except (ImportError, KeyringError, RuntimeError):
            self._mark_fallback()
            pass
        except Exception:
            self._mark_fallback()


class DefaultComputeAcceleratorPolicy(ComputeAcceleratorPolicy):
    """Resolves GPU delegate vs multi-core CPU inference across Linux / Windows / macOS."""

    def __init__(self, host_platform: HostPlatform) -> None:
        self._platform = host_platform

    @property
    def platform(self) -> HostPlatform:
        return self._platform

    def _detect_hardware_gpu_delegate_support(self) -> tuple[bool, str | None]:
        if self._platform == HostPlatform.WINDOWS:
            # Experimental finding CTX-006: MediaPipe Python Windows wheels disable GPU delegate
            return (
                False,
                "MediaPipe Windows wheel builds disable GPU delegate; using multi-core CPU",
            )
        if self._platform == HostPlatform.LINUX:
            has_nvidia = Path("/dev/nvidiactl").exists() or bool(
                os.environ.get("EMG_FORCE_GPU_AVAILABLE") == "1"
            )
            if not has_nvidia:
                return False, "No discrete NVIDIA GPU detected on Linux host; fallback to CPU"
            return True, None
        if self._platform == HostPlatform.MACOS:
            return True, None
        return False, "Unknown host accelerator capability"

    def resolve(
        self,
        preference: str = "auto",
        requested_workers: int = 2,
        *,
        simulate_gpu_available: bool | None = None,
    ) -> AcceleratorDecision:
        cpu_count = os.cpu_count() or 4
        workers = max(1, min(requested_workers, cpu_count))

        if simulate_gpu_available is not None:
            gpu_ok = simulate_gpu_available
            reason = None if gpu_ok else "Simulated environment without supported GPU delegate"
        else:
            gpu_ok, reason = self._detect_hardware_gpu_delegate_support()

        if preference == "cpu":
            return AcceleratorDecision(
                requested_preference=preference,
                selected_delegate="cpu",
                gpu_available=gpu_ok,
                recommended_cpu_workers=workers,
                fallback_reason=None,
            )

        if preference in ("auto", "gpu"):
            if gpu_ok:
                return AcceleratorDecision(
                    requested_preference=preference,
                    selected_delegate="gpu",
                    gpu_available=True,
                    recommended_cpu_workers=workers,
                    fallback_reason=None,
                )
            return AcceleratorDecision(
                requested_preference=preference,
                selected_delegate="cpu",
                gpu_available=False,
                recommended_cpu_workers=workers,
                fallback_reason=reason or "GPU delegate unavailable; fell back to CPU",
            )

        raise ValueError(f"Unsupported accelerator preference: {preference!r}")


@dataclass(frozen=True, slots=True)
class PlatformBundle:
    """Aggregated OS adapters for a target desktop platform."""

    platform: HostPlatform
    camera: CameraAdapter
    ble: BleAdapter
    timer: TimerAdapter
    credentials: CredentialStoreAdapter
    accelerator: ComputeAcceleratorPolicy


def get_platform_bundle(target: HostPlatform | str | None = None) -> PlatformBundle:
    """Construct the full set of OS adapters for the current or specified platform."""
    host = target if isinstance(target, HostPlatform) else detect_host_platform(target)

    if host == HostPlatform.LINUX:
        return PlatformBundle(
            platform=host,
            camera=LinuxCameraAdapter(),
            ble=StandardBleAdapter(host, "bluez"),
            timer=PosixTimerAdapter(host),
            credentials=KeyringCredentialStoreAdapter(host),
            accelerator=DefaultComputeAcceleratorPolicy(host),
        )
    if host == HostPlatform.WINDOWS:
        return PlatformBundle(
            platform=host,
            camera=WindowsCameraAdapter(),
            ble=StandardBleAdapter(host, "winrt"),
            timer=WindowsTimerAdapter(),
            credentials=KeyringCredentialStoreAdapter(host),
            accelerator=DefaultComputeAcceleratorPolicy(host),
        )
    if host == HostPlatform.MACOS:
        return PlatformBundle(
            platform=host,
            camera=MacOSCameraAdapter(),
            ble=StandardBleAdapter(host, "corebluetooth"),
            timer=PosixTimerAdapter(host),
            credentials=KeyringCredentialStoreAdapter(host),
            accelerator=DefaultComputeAcceleratorPolicy(host),
        )
    raise ValueError(f"Unhandled HostPlatform: {host!r}")
