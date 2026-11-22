"""Unit tests for IPC contracts, shared_memory header, and 4-process spawn supervisor."""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

from emg_client.config import AppConfig
from emg_client.contracts import (
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    SharedMemoryPreviewHeader,
    StatusEventType,
)
from emg_client.processes import WORKER_ROLES, ProcessSupervisor


def test_queue_accounting_conservation() -> None:
    acc = QueueAccounting(queue_name="p2_to_p4")
    acc.record_put_success(10)
    acc.record_put_drop(2)
    acc.record_get(7)
    assert acc.produced == 12
    assert acc.enqueued == 10
    assert acc.consumed == 7
    assert acc.drop_overflow == 2
    assert acc.in_flight == 3
    assert acc.is_conserved()


def test_shared_memory_preview_header_pack_unpack() -> None:
    header = SharedMemoryPreviewHeader(
        active_slot=1,
        seq_num=42,
        timestamp_mono_ns=1234567890,
        width=1920,
        height=1080,
        channels=3,
        slot_stride_bytes=1920 * 1080 * 3,
    )
    packed = header.pack()
    unpacked = SharedMemoryPreviewHeader.unpack(packed)
    assert unpacked == header
    assert SharedMemoryPreviewHeader.total_buffer_size(1920, 1080, 3) > 2 * 1920 * 1080 * 3


def test_spawn_four_process_supervisor_lifecycle_and_clean_shutdown(tmp_path: Path) -> None:
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    supervisor = ProcessSupervisor(config=cfg, heartbeat_interval_sec=0.1)
    t0 = time.monotonic()

    ready_pids = supervisor.start_all(timeout_sec=10.0)
    assert set(ready_pids.keys()) == set(WORKER_ROLES)
    assert all(pid > 0 for pid in ready_pids.values())

    # Round-trip PING -> PONG across all 3 worker processes
    pongs = supervisor.ping_all(timeout_sec=5.0)
    assert set(pongs.keys()) == set(WORKER_ROLES)
    for role, ev in pongs.items():
        assert ev.source_role == role
        assert ev.event_type == StatusEventType.PONG
        assert ev.accounting is not None
        assert ev.accounting.is_conserved()

    # Round-trip START_SESSION and STOP_SESSION without restarting worker processes
    for role in WORKER_ROLES:
        supervisor.send_command(role, ControlCommandType.START_SESSION, {"session_id": "s1"})
        supervisor.send_command(role, ControlCommandType.STOP_SESSION)

    t_shutdown_start = time.monotonic()
    exit_codes = supervisor.shutdown_all(timeout_sec=5.0)
    shutdown_elapsed = time.monotonic() - t_shutdown_start

    assert shutdown_elapsed < 5.0
    assert exit_codes == {
        ProcessRole.P2_EMG: 0,
        ProcessRole.P3_VISION: 0,
        ProcessRole.P4_STORAGE: 0,
    }
    assert all(not w.process.is_alive() for w in supervisor.workers.values())
    assert mp.active_children() == []
    assert (time.monotonic() - t0) < 15.0
