"""Process management and spawn supervisor package."""

from __future__ import annotations

from emg_client.processes.p2_emg import (
    P2EmgRuntime,
    build_emg_source_from_config,
    run_p2_emg_worker,
)
from emg_client.processes.supervisor import (
    WORKER_ROLES,
    ManagedWorker,
    ProcessSupervisor,
)
from emg_client.processes.workers import worker_entrypoint

__all__ = [
    "WORKER_ROLES",
    "ManagedWorker",
    "P2EmgRuntime",
    "ProcessSupervisor",
    "build_emg_source_from_config",
    "run_p2_emg_worker",
    "worker_entrypoint",
]
