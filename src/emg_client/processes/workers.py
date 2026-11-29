"""Spawned worker entrypoints for P2 (EMG), P3 (Vision), and P4 (Storage)."""

from __future__ import annotations

import os
import queue
import time
from typing import Any

from emg_client.config.models import AppConfig, ConfigValidationError
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    StatusEvent,
    StatusEventType,
)
from emg_client.logging_setup import configure_process_logging
from emg_client.platform_adapters.registry import get_platform_bundle


def _emit_status(
    status_queue: Any,
    accounting: QueueAccounting,
    event_type: StatusEventType,
    role: ProcessRole,
    pid: int,
    correlation_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> None:
    accounting.record_put_success(1)
    snapshot = QueueAccounting(
        queue_name=accounting.queue_name,
        produced=accounting.produced,
        enqueued=accounting.enqueued,
        consumed=accounting.consumed,
        drop_overflow=accounting.drop_overflow,
    )
    event = StatusEvent(
        event_type=event_type,
        source_role=role,
        pid=pid,
        correlation_id=correlation_id,
        accounting=snapshot,
        payload=payload or {},
    )
    try:
        status_queue.put_nowait(event)
    except queue.Full:
        # Roll back enqueued count and record explicit overflow drop
        accounting.enqueued -= 1
        accounting.drop_overflow += 1


def worker_entrypoint(
    role_value: str,
    cmd_queue: Any,
    status_queue: Any,
    config_dict: dict[str, Any],
    heartbeat_interval_sec: float = 0.5,
    emg_data_queue: Any | None = None,
    emg_waveform_spec: Any | None = None,
    vision_data_queue: Any | None = None,
    vision_gui_queue: Any | None = None,
    preview_ready_event: Any | None = None,
) -> None:
    """Top-level picklable entrypoint for spawn worker processes (P2 / P3 / P4)."""
    role = ProcessRole(role_value)
    if role == ProcessRole.P2_EMG:
        from emg_client.processes.p2_emg import run_p2_emg_worker

        run_p2_emg_worker(
            cmd_queue=cmd_queue,
            status_queue=status_queue,
            config_dict=config_dict,
            heartbeat_interval_sec=heartbeat_interval_sec,
            emg_data_queue=emg_data_queue,
            emg_waveform_spec=emg_waveform_spec,
        )
        return
    if role == ProcessRole.P3_VISION:
        from emg_client.processes.p3_vision import run_p3_vision_worker

        run_p3_vision_worker(
            cmd_queue=cmd_queue,
            status_queue=status_queue,
            config_dict=config_dict,
            heartbeat_interval_sec=heartbeat_interval_sec,
            vision_data_queue=vision_data_queue,
            vision_gui_queue=vision_gui_queue,
            preview_ready_event=preview_ready_event,
        )
        return
    if role == ProcessRole.P4_STORAGE:
        from emg_client.processes.p4_storage import run_p4_storage_worker

        run_p4_storage_worker(
            cmd_queue=cmd_queue,
            status_queue=status_queue,
            config_dict=config_dict,
            heartbeat_interval_sec=heartbeat_interval_sec,
            emg_data_queue=emg_data_queue,
            vision_data_queue=vision_data_queue,
        )
        return

    pid = os.getpid()
    logger = configure_process_logging(process_role=role.value)
    bundle = get_platform_bundle()
    config = AppConfig.from_dict(config_dict)
    accounting = QueueAccounting(queue_name=f"{role.value}->P1.status")
    session_active = False

    with bundle.timer:
        logger.info("Worker started on platform=%s", bundle.platform.value)
        _emit_status(
            status_queue,
            accounting,
            StatusEventType.READY,
            role,
            pid,
            payload={"platform": bundle.platform.value},
        )
        last_heartbeat = time.monotonic()

        while True:
            now = time.monotonic()
            if now - last_heartbeat >= heartbeat_interval_sec:
                _emit_status(
                    status_queue,
                    accounting,
                    StatusEventType.HEARTBEAT,
                    role,
                    pid,
                    payload={"session_active": session_active},
                )
                last_heartbeat = now

            try:
                cmd = cmd_queue.get(timeout=0.02)
            except queue.Empty:
                continue

            if not isinstance(cmd, ControlCommand):
                continue

            if cmd.command_type == ControlCommandType.PING:
                _emit_status(
                    status_queue,
                    accounting,
                    StatusEventType.PONG,
                    role,
                    pid,
                    correlation_id=cmd.command_id,
                    payload={"echo": cmd.payload},
                )
            elif cmd.command_type == ControlCommandType.START_SESSION:
                session_active = True
                _emit_status(
                    status_queue,
                    accounting,
                    StatusEventType.SESSION_STARTED,
                    role,
                    pid,
                    correlation_id=cmd.command_id,
                    payload={"session_id": cmd.payload.get("session_id", "default")},
                )
            elif cmd.command_type == ControlCommandType.STOP_SESSION:
                session_active = False
                _emit_status(
                    status_queue,
                    accounting,
                    StatusEventType.SESSION_STOPPED,
                    role,
                    pid,
                    correlation_id=cmd.command_id,
                )
            elif cmd.command_type == ControlCommandType.UPDATE_CONFIG:
                try:
                    config = AppConfig.from_dict(cmd.payload.get("config", config.to_dict()))
                    _emit_status(
                        status_queue,
                        accounting,
                        StatusEventType.CONFIG_UPDATED,
                        role,
                        pid,
                        correlation_id=cmd.command_id,
                    )
                except ConfigValidationError as exc:
                    _emit_status(
                        status_queue,
                        accounting,
                        StatusEventType.ERROR,
                        role,
                        pid,
                        correlation_id=cmd.command_id,
                        payload={"error": str(exc)},
                    )
            elif cmd.command_type == ControlCommandType.SHUTDOWN:
                _emit_status(
                    status_queue,
                    accounting,
                    StatusEventType.SHUTTING_DOWN,
                    role,
                    pid,
                    correlation_id=cmd.command_id,
                )
                logger.info("Worker shutting down cleanly")
                break
