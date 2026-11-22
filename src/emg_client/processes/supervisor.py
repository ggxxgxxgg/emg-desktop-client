"""Four-process spawn supervisor with anti-deadlock queue draining shutdown."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import uuid
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import Any

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    StatusEvent,
    StatusEventType,
)
from emg_client.processes.workers import worker_entrypoint

WORKER_ROLES: tuple[ProcessRole, ...] = (
    ProcessRole.P2_EMG,
    ProcessRole.P3_VISION,
    ProcessRole.P4_STORAGE,
)


@dataclass(slots=True)
class ManagedWorker:
    """Runtime handle for a single spawned worker process."""

    role: ProcessRole
    process: BaseProcess
    cmd_queue: Any


class ProcessSupervisor:
    """Manages P2/P3/P4 using multiprocessing('spawn') and guarantees deadlock-free shutdown."""

    def __init__(
        self,
        config: AppConfig | None = None,
        status_queue_maxsize: int = 2048,
        heartbeat_interval_sec: float = 0.5,
    ) -> None:
        self.config = config or AppConfig()
        self.config.validate()
        self._ctx = mp.get_context("spawn")
        self._status_queue: Any = self._ctx.Queue(maxsize=status_queue_maxsize)
        self._workers: dict[ProcessRole, ManagedWorker] = {}
        self._heartbeat_interval_sec = heartbeat_interval_sec
        self.status_accounting = QueueAccounting(queue_name="P1.status_consumer")
        self.received_events: list[StatusEvent] = []

    @property
    def workers(self) -> dict[ProcessRole, ManagedWorker]:
        return self._workers

    def drain_status_events(self, max_items: int = 500) -> list[StatusEvent]:
        """Drain pending status events from worker processes to prevent feeder-thread deadlock."""
        drained: list[StatusEvent] = []
        for _ in range(max_items):
            try:
                event = self._status_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, StatusEvent):
                self.status_accounting.record_get(1)
                self.received_events.append(event)
                drained.append(event)
        return drained

    def start_all(
        self,
        roles: tuple[ProcessRole, ...] = WORKER_ROLES,
        timeout_sec: float = 10.0,
    ) -> dict[ProcessRole, int]:
        """Spawn worker processes and wait for READY event from each while draining status queue."""
        cfg_dict = self.config.to_dict()
        for role in roles:
            if role in self._workers and self._workers[role].process.is_alive():
                continue
            cmd_q = self._ctx.Queue(maxsize=256)
            proc = self._ctx.Process(
                target=worker_entrypoint,
                args=(
                    role.value,
                    cmd_q,
                    self._status_queue,
                    cfg_dict,
                    self._heartbeat_interval_sec,
                ),
                name=role.value,
                daemon=False,
            )
            proc.start()
            self._workers[role] = ManagedWorker(role=role, process=proc, cmd_queue=cmd_q)

        ready_pids: dict[ProcessRole, int] = {}
        deadline = time.monotonic() + timeout_sec
        while len(ready_pids) < len(roles) and time.monotonic() < deadline:
            for ev in self.drain_status_events():
                if ev.event_type == StatusEventType.READY and ev.source_role in roles:
                    ready_pids[ev.source_role] = ev.pid
            if len(ready_pids) < len(roles):
                time.sleep(0.01)

        if len(ready_pids) < len(roles):
            missing = [r.value for r in roles if r not in ready_pids]
            self.shutdown_all(timeout_sec=2.0)
            raise TimeoutError(f"Timed out waiting for READY from workers: {missing}")

        return ready_pids

    def send_command(
        self,
        role: ProcessRole,
        command_type: ControlCommandType,
        payload: dict[str, Any] | None = None,
    ) -> str:
        """Enqueue a control command to a target worker process."""
        worker = self._workers.get(role)
        if worker is None or not worker.process.is_alive():
            raise RuntimeError(f"Worker {role.value} is not running")
        command_id = uuid.uuid4().hex
        cmd = ControlCommand(
            command_type=command_type,
            target_role=role,
            command_id=command_id,
            payload=payload or {},
        )
        worker.cmd_queue.put(cmd, timeout=1.0)
        return command_id

    def ping_all(self, timeout_sec: float = 5.0) -> dict[ProcessRole, StatusEvent]:
        """Send PING to all running workers and wait for matching PONG events."""
        expected_ids: dict[str, ProcessRole] = {}
        for role, worker in self._workers.items():
            if worker.process.is_alive():
                cmd_id = self.send_command(role, ControlCommandType.PING, {"ts": time.monotonic()})
                expected_ids[cmd_id] = role

        pongs: dict[ProcessRole, StatusEvent] = {}
        deadline = time.monotonic() + timeout_sec
        while len(pongs) < len(expected_ids) and time.monotonic() < deadline:
            for ev in self.drain_status_events():
                if (
                    ev.event_type == StatusEventType.PONG
                    and ev.correlation_id in expected_ids
                ):
                    pongs[ev.source_role] = ev
            if len(pongs) < len(expected_ids):
                time.sleep(0.01)

        if len(pongs) < len(expected_ids):
            missing = [r.value for r in expected_ids.values() if r not in pongs]
            raise TimeoutError(f"Timed out waiting for PONG from: {missing}")

        return pongs

    def shutdown_all(self, timeout_sec: float = 5.0) -> dict[ProcessRole, int]:
        """Gracefully shut down workers while draining queues to prevent deadlock."""
        for role, worker in self._workers.items():
            if worker.process.is_alive():
                try:
                    self.send_command(role, ControlCommandType.SHUTDOWN)
                except Exception:
                    pass

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            self.drain_status_events()
            if all(not w.process.is_alive() for w in self._workers.values()):
                break
            time.sleep(0.01)

        exit_codes: dict[ProcessRole, int] = {}
        for role, worker in self._workers.items():
            if worker.process.is_alive():
                worker.process.terminate()
            worker.process.join(timeout=1.0)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(timeout=0.5)
            self.drain_status_events()
            exit_codes[role] = (
                worker.process.exitcode if worker.process.exitcode is not None else -1
            )
            worker.cmd_queue.close()
            worker.cmd_queue.cancel_join_thread()

        self._status_queue.close()
        self._status_queue.cancel_join_thread()
        return exit_codes
