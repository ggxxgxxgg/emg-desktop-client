"""IPC and data contracts package."""

from __future__ import annotations

from emg_client.contracts.ipc import (
    SHM_HEADER_SIZE,
    SHM_PREVIEW_MAGIC,
    SHM_PREVIEW_VERSION,
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    SharedMemoryPreviewHeader,
    StatusEvent,
    StatusEventType,
)

__all__ = [
    "SHM_HEADER_SIZE",
    "SHM_PREVIEW_MAGIC",
    "SHM_PREVIEW_VERSION",
    "ControlCommand",
    "ControlCommandType",
    "ProcessRole",
    "QueueAccounting",
    "SharedMemoryPreviewHeader",
    "StatusEvent",
    "StatusEventType",
]
