"""Process management and spawn supervisor package."""

from __future__ import annotations

from emg_client.processes.p2_emg import (
    P2EmgRuntime,
    build_emg_source_from_config,
    run_p2_emg_worker,
)
from emg_client.processes.p3_vision import (
    P3VisionRuntime,
    build_detector_backend_from_config,
    run_p3_vision_worker,
)
from emg_client.processes.p4_storage import (
    P4StorageRuntime,
    run_p4_storage_worker,
)
from emg_client.processes.supervisor import (
    WORKER_ROLES,
    ManagedWorker,
    ProcessSupervisor,
)
from emg_client.processes.workers import worker_entrypoint

__all__ = [
    "ManagedWorker",
    "P2EmgRuntime",
    "P3VisionRuntime",
    "P4StorageRuntime",
    "ProcessSupervisor",
    "WORKER_ROLES",
    "build_detector_backend_from_config",
    "build_emg_source_from_config",
    "run_p2_emg_worker",
    "run_p3_vision_worker",
    "run_p4_storage_worker",
    "worker_entrypoint",
]
