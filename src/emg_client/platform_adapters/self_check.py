"""Offline-safe startup compatibility checks for the desktop client.

The checks describe the selected platform boundary and never require a real BLE
device, camera, or GPU.  Hardware validation remains the responsibility of the
S015 acceptance step.
"""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from emg_client.config.models import AppConfig
from emg_client.platform_adapters.base import HostPlatform, is_valid_ble_device_id
from emg_client.platform_adapters.registry import (
    PlatformBundle,
    detect_host_platform,
    get_platform_bundle,
)
from emg_client.vision.mediapipe_runner import load_hand_landmarker_model_bytes


@dataclass(frozen=True, slots=True)
class StartupCheck:
    """One deterministic startup check result."""

    name: str
    status: str
    detail: str


@dataclass(frozen=True, slots=True)
class StartupCheckReport:
    """Structured report suitable for logs, CLI JSON, and GUI diagnostics."""

    platform: str
    checks: tuple[StartupCheck, ...]
    camera_backend: str
    ble_backend: str
    accelerator_delegate: str

    @property
    def errors(self) -> tuple[StartupCheck, ...]:
        return tuple(item for item in self.checks if item.status == "error")

    @property
    def warnings(self) -> tuple[StartupCheck, ...]:
        return tuple(item for item in self.checks if item.status == "warning")

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "passed": self.passed,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "camera_backend": self.camera_backend,
            "ble_backend": self.ble_backend,
            "accelerator_delegate": self.accelerator_delegate,
            "checks": [
                {"name": item.name, "status": item.status, "detail": item.detail}
                for item in self.checks
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _check(name: str, status: str, detail: str) -> StartupCheck:
    if status not in {"ok", "warning", "error"}:
        raise ValueError(f"Unsupported startup check status: {status!r}")
    return StartupCheck(name=name, status=status, detail=detail)


def _platform_value(target: HostPlatform | str | None) -> HostPlatform | str | None:
    return target.value if isinstance(target, HostPlatform) else target


def _path_check(config: AppConfig) -> StartupCheck:
    data_root = getattr(config, "data_root_dir", "sessions")
    try:
        if isinstance(data_root, str) and not data_root.strip():
            return _check("runtime_path", "error", "data_root_dir is empty")
        configured = Path(data_root).expanduser()
        # P4 can create a missing directory, provided an existing parent is a directory.
        for path in (configured, *configured.parents):
            try:
                info = path.stat()
            except FileNotFoundError:
                if path.is_symlink():
                    return _check("runtime_path", "error", f"Missing link target: {path}")
                continue
            if not stat.S_ISDIR(info.st_mode):
                return _check("runtime_path", "error", f"Not a directory: {path}")
            break
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return _check("runtime_path", "error", str(exc))
    if " " in str(configured):
        return _check("runtime_path", "ok", f"path with spaces accepted: {configured}")
    return _check("runtime_path", "ok", f"data root: {configured}")


def _model_asset_check(config: AppConfig) -> StartupCheck:
    vision = getattr(config, "vision", None)
    configured = getattr(vision, "model_asset_path", None)
    try:
        resolved_bytes = load_hand_landmarker_model_bytes(configured)
    except FileNotFoundError as exc:
        return _check("model_asset", "warning", str(exc))
    except (OSError, RuntimeError, ValueError) as exc:
        return _check("model_asset", "error", str(exc))
    path_text = configured or "discovered hand_landmarker.task"
    path_note = "path with spaces accepted" if " " in path_text else "path accepted"
    return _check("model_asset", "ok", f"{path_note}; {len(resolved_bytes)} bytes loaded")


def _ble_check(bundle: PlatformBundle) -> StartupCheck:
    sample = {
        HostPlatform.LINUX: "F4:4E:FC:8C:DD:1F",
        HostPlatform.WINDOWS: "F4-4E-FC-8C-DD-1F",
        HostPlatform.MACOS: "123E4567-E89B-12D3-A456-426614174000",
    }[bundle.platform]
    normalized = bundle.ble.normalize_device_id(sample)
    if not is_valid_ble_device_id(normalized):
        return _check("ble_identifier", "error", f"invalid normalized identifier: {normalized}")
    return _check(
        "ble_identifier",
        "ok",
        f"{bundle.ble.backend_name()} accepts opaque identifier {normalized}",
    )


def _credential_check(bundle: PlatformBundle) -> StartupCheck:
    service = "emg-desktop-client.startup-check"
    username = f"probe-{uuid4().hex}"
    secret = "offline-probe"
    try:
        bundle.credentials.set_secret(service, username, secret)
        loaded = bundle.credentials.get_secret(service, username)
        bundle.credentials.delete_secret(service, username)
    except Exception as exc:  # pragma: no cover - defensive adapter boundary
        backend = getattr(bundle.credentials, "backend_name", "native credential store")
        return _check("credentials", "warning", f"{backend} unavailable: {exc}")
    if loaded != secret:
        return _check(
            "credentials",
            "warning",
            f"{getattr(bundle.credentials, 'backend_name', 'native credential store')} "
            "returned no value; login remains available",
        )
    if getattr(bundle.credentials, "fallback_active", False):
        return _check(
            "credentials",
            "warning",
            f"{getattr(bundle.credentials, 'backend_name', 'native credential store')} "
            "unavailable; using process-local fallback",
        )
    return _check(
        "credentials",
        "ok",
        f"{getattr(bundle.credentials, 'backend_name', 'native credential store')} "
        "round-trip available",
    )


def run_startup_self_check(
    config: AppConfig | None = None,
    *,
    target: HostPlatform | str | None = None,
    simulate_gpu_available: bool | None = None,
) -> StartupCheckReport:
    """Run platform checks without opening a real camera or BLE connection."""
    cfg = config or AppConfig()
    checks: list[StartupCheck] = []
    config_valid = True
    try:
        cfg.validate()
        checks.append(_check("configuration", "ok", "configuration validated"))
    except Exception as exc:
        config_valid = False
        checks.append(_check("configuration", "error", str(exc)))

    bundle = get_platform_bundle(_platform_value(target))
    checks.append(
        _check(
            "platform_adapters",
            "ok",
            f"camera={bundle.camera.backend_name()}, ble={bundle.ble.backend_name()}",
        )
    )
    try:
        if bundle.platform != detect_host_platform():
            raise RuntimeError("native camera enumeration requires the selected operating system")
        camera_devices = bundle.camera.discover_devices()
    except (OSError, ImportError, RuntimeError) as exc:
        camera_devices = []
        checks.append(
            _check("camera_discovery", "warning", f"camera enumeration unavailable: {exc}")
        )
    else:
        camera_status = "ok" if camera_devices else "warning"
        camera_detail = (
            f"discovered {len(camera_devices)} capture device(s)"
            if camera_devices
            else "no camera discovered; synthetic source remains available"
        )
        checks.append(_check("camera_discovery", camera_status, camera_detail))
    checks.append(_ble_check(bundle))
    checks.append(_credential_check(bundle))
    checks.append(_path_check(cfg))
    checks.append(_model_asset_check(cfg))

    try:
        vision = getattr(cfg, "vision", None)
        decision = bundle.accelerator.resolve(
            preference=getattr(vision, "accelerator_preference", "auto"),
            requested_workers=getattr(vision, "mediapipe_workers", 2),
            simulate_gpu_available=simulate_gpu_available,
        )
    except (AttributeError, ValueError, TypeError) as exc:
        if config_valid:
            checks.append(_check("accelerator", "error", str(exc)))
        decision = bundle.accelerator.resolve(
            preference="auto",
            requested_workers=2,
            simulate_gpu_available=False,
        )
    accelerator_status = "ok" if decision.selected_delegate == "gpu" else "warning"
    accelerator_detail = (
        f"delegate={decision.selected_delegate}, workers={decision.recommended_cpu_workers}"
        if decision.fallback_reason is None
        else f"delegate={decision.selected_delegate}, {decision.fallback_reason}"
    )
    checks.append(_check("accelerator", accelerator_status, accelerator_detail))
    return StartupCheckReport(
        platform=bundle.platform.value,
        checks=tuple(checks),
        camera_backend=bundle.camera.backend_name(),
        ble_backend=bundle.ble.backend_name(),
        accelerator_delegate=decision.selected_delegate,
    )

