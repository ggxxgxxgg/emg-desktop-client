"""Cross-process IPC contracts, queue accounting, and shared_memory double-buffer header."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from emg_client.platform_adapters.clock import host_monotonic_ns


class ProcessRole(StrEnum):
    """Four isolated process roles in the spawn architecture."""

    P1_GUI = "P1-GUI"
    P2_EMG = "P2-EMG"
    P3_VISION = "P3-VISION"
    P4_STORAGE = "P4-STORAGE"


class ControlCommandType(StrEnum):
    """Control commands sent from P1 supervisor to worker processes."""

    PING = "ping"
    START_SESSION = "start_session"
    STOP_SESSION = "stop_session"
    UPDATE_CONFIG = "update_config"
    DISCOVER_DEVICES = "discover_devices"
    CONFIGURE_DEVICE = "configure_device"
    CANCEL_DISCOVERY = "cancel_discovery"
    PREPARE_CAMERA = "prepare_camera"
    SHUTDOWN = "shutdown"


class StatusEventType(StrEnum):
    """Status and telemetry events emitted by worker processes back to P1."""

    READY = "ready"
    PONG = "pong"
    HEARTBEAT = "heartbeat"
    EMG_QUALITY = "emg_quality"
    SESSION_STARTED = "session_started"
    SESSION_STOPPING = "session_stopping"
    SESSION_STOPPED = "session_stopped"
    CONFIG_UPDATED = "config_updated"
    DEVICES_DISCOVERED = "devices_discovered"
    SCAN_PROGRESS = "scan_progress"
    CAMERA_PREPARED = "camera_prepared"
    DEVICE_CONFIGURED = "device_configured"
    ERROR = "error"
    SHUTTING_DOWN = "shutting_down"


@dataclass(slots=True)
class QueueAccounting:
    """Explicit queue conservation accounting (produced == consumed + drop_overflow + in_flight)."""

    queue_name: str
    produced: int = 0
    enqueued: int = 0
    consumed: int = 0
    drop_overflow: int = 0

    @property
    def in_flight(self) -> int:
        return self.enqueued - self.consumed

    def record_put_success(self, count: int = 1) -> None:
        self.produced += count
        self.enqueued += count

    def record_put_drop(self, count: int = 1) -> None:
        self.produced += count
        self.drop_overflow += count

    def record_get(self, count: int = 1) -> None:
        self.consumed += count

    def is_conserved(self) -> bool:
        return (
            self.produced == self.enqueued + self.drop_overflow
            and self.enqueued >= self.consumed
        )


@dataclass(slots=True)
class ControlCommand:
    """Typed IPC control command message."""

    command_type: ControlCommandType
    target_role: ProcessRole
    command_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_mono_ns: int = field(default_factory=host_monotonic_ns)


@dataclass(slots=True)
class StatusEvent:
    """Typed IPC worker status event message."""

    event_type: StatusEventType
    source_role: ProcessRole
    pid: int
    correlation_id: str | None = None
    accounting: QueueAccounting | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_mono_ns: int = field(default_factory=host_monotonic_ns)
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


SHM_PREVIEW_MAGIC = b"EMGV"
SHM_PREVIEW_VERSION = 1
_SHM_HEADER_STRUCT = struct.Struct("<4sHHQQIIII")
SHM_HEADER_SIZE = _SHM_HEADER_STRUCT.size


@dataclass(slots=True)
class SharedMemoryPreviewHeader:
    """Binary header for zero-lag shared_memory double-buffered camera preview (DEC-007)."""

    active_slot: int
    seq_num: int
    timestamp_mono_ns: int
    width: int
    height: int
    channels: int
    slot_stride_bytes: int
    version: int = SHM_PREVIEW_VERSION

    def pack(self) -> bytes:
        if self.active_slot not in (0, 1):
            raise ValueError(f"active_slot must be 0 or 1, got {self.active_slot}")
        return _SHM_HEADER_STRUCT.pack(
            SHM_PREVIEW_MAGIC,
            self.version,
            self.active_slot,
            self.seq_num,
            self.timestamp_mono_ns,
            self.width,
            self.height,
            self.channels,
            self.slot_stride_bytes,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> SharedMemoryPreviewHeader:
        raw = bytes(buf[:SHM_HEADER_SIZE])
        if len(raw) < SHM_HEADER_SIZE:
            raise ValueError(f"Buffer too small for header: {len(raw)} < {SHM_HEADER_SIZE}")
        (
            magic,
            version,
            active_slot,
            seq_num,
            timestamp_mono_ns,
            width,
            height,
            channels,
            slot_stride_bytes,
        ) = _SHM_HEADER_STRUCT.unpack(raw)
        if magic != SHM_PREVIEW_MAGIC:
            raise ValueError(f"Invalid shared memory magic {magic!r}")
        return cls(
            active_slot=active_slot,
            seq_num=seq_num,
            timestamp_mono_ns=timestamp_mono_ns,
            width=width,
            height=height,
            channels=channels,
            slot_stride_bytes=slot_stride_bytes,
            version=version,
        )

    @staticmethod
    def total_buffer_size(width: int, height: int, channels: int = 3) -> int:
        slot_bytes = width * height * channels
        return SHM_HEADER_SIZE + 2 * slot_bytes
