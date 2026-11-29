"""Process management and spawn supervisor package.

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ManagedWorker": ("emg_client.processes.supervisor", "ManagedWorker"),
    "P2EmgRuntime": ("emg_client.processes.p2_emg", "P2EmgRuntime"),
    "P3VisionRuntime": ("emg_client.processes.p3_vision", "P3VisionRuntime"),
    "P4StorageRuntime": ("emg_client.processes.p4_storage", "P4StorageRuntime"),
    "ProcessSupervisor": ("emg_client.processes.supervisor", "ProcessSupervisor"),
    "WORKER_ROLES": ("emg_client.processes.supervisor", "WORKER_ROLES"),
    "build_detector_backend_from_config": (
        "emg_client.processes.p3_vision",
        "build_detector_backend_from_config",
    ),
    "build_emg_source_from_config": ("emg_client.processes.p2_emg", "build_emg_source_from_config"),
    "run_p2_emg_worker": ("emg_client.processes.p2_emg", "run_p2_emg_worker"),
    "run_p3_vision_worker": ("emg_client.processes.p3_vision", "run_p3_vision_worker"),
    "run_p4_storage_worker": ("emg_client.processes.p4_storage", "run_p4_storage_worker"),
    "worker_entrypoint": ("emg_client.processes.workers", "worker_entrypoint"),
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
