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
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.workers import worker_entrypoint
from emg_client.vision.contracts import HandLandmarkFrame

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
        emg_data_queue_maxsize: int = 8192,
        vision_data_queue_maxsize: int = 2048,
        heartbeat_interval_sec: float = 0.5,
    ) -> None:
        self.config = config or AppConfig()
        self.config.validate()
        self._ctx = mp.get_context("spawn")
        self._status_queue: Any = self._ctx.Queue(maxsize=status_queue_maxsize)
        self._emg_data_queue: Any = self._ctx.Queue(maxsize=emg_data_queue_maxsize)
        self._vision_data_queue: Any = self._ctx.Queue(maxsize=vision_data_queue_maxsize)
        self._waveform_owner: EmgWaveformShmWriter | None = None
        self._waveform_reader: EmgWaveformShmReader | None = None
        self._waveform_previous_consumed = 0
        self._waveform_previous_overwritten = 0
        self._vision_gui_queue: Any = self._ctx.Queue(maxsize=16)
        self.preview_ready_event = self._ctx.Event()
        self.enable_gui_streams = False
        self._workers: dict[ProcessRole, ManagedWorker] = {}
        self._heartbeat_interval_sec = heartbeat_interval_sec
        self.status_accounting = QueueAccounting(queue_name="P1.status_consumer")
        self.emg_data_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_data")
        self.emg_sample_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_samples")
        self.vision_data_accounting = QueueAccounting(queue_name="P3-VISION->P4.vision_data")
        self.vision_tracked_accounting = QueueAccounting(
            queue_name="P3-VISION->P4.tracked_landmarks"
        )
        self.received_events: list[StatusEvent] = []
        self.received_emg_batches: list[EmgBatch] = []
        self.received_vision_frames: list[HandLandmarkFrame] = []

    @property
    def workers(self) -> dict[ProcessRole, ManagedWorker]:
        return self._workers

    @property
    def emg_data_queue(self) -> Any:
        return self._emg_data_queue

    @property
    def vision_data_queue(self) -> Any:
        return self._vision_data_queue

    @property
    def emg_waveform_stats(self) -> dict[str, int]:
        reader = self._waveform_reader
        return {
            "consumed_samples": self._waveform_previous_consumed + (
                reader.consumed_samples if reader else 0),
            "overwritten_samples": self._waveform_previous_overwritten + (
                reader.overwritten_samples if reader else 0),
            "busy_reads": reader.busy_reads if reader else 0,
        }

    def _close_waveform(self) -> None:
        if self._waveform_reader is not None:
            self._waveform_previous_consumed += self._waveform_reader.consumed_samples
            self._waveform_previous_overwritten += self._waveform_reader.overwritten_samples
            self._waveform_reader.close()
            self._waveform_reader = None
        if self._waveform_owner is not None:
            self._waveform_owner.close()
            self._waveform_owner = None

    @property
    def vision_gui_queue(self) -> Any:
        return self._vision_gui_queue

    def drain_emg_gui_batches(self, max_items: int = 500) -> list[tuple[EmgBatch, int]]:
        """Read bounded SHM snapshots; GUI overwrite is separate from recording loss."""
        return self._waveform_reader.read(max_items) if self._waveform_reader is not None else []

    def drain_vision_gui_updates(self, max_items: int = 64) -> list[Any]:
        """Drain GUI-only vision results, retaining only the freshest result for overlays."""
        latest: list[Any] = []
        for _ in range(max_items):
            try:
                update = self._vision_gui_queue.get_nowait()
            except queue.Empty:
                break
            latest.append(update)
        return latest[-1:]

    def drain_status_events(
        self, max_items: int = 500, *, retain: bool = True
    ) -> list[StatusEvent]:
        """Drain pending status events from worker processes to prevent feeder-thread deadlock."""
        drained: list[StatusEvent] = []
        for _ in range(max_items):
            try:
                event = self._status_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, StatusEvent):
                self.status_accounting.record_get(1)
                if retain:
                    self.received_events.append(event)
                drained.append(event)
        return drained

    def drain_emg_batches(
        self,
        max_items: int = 1000,
        *,
        retain: bool = False,
    ) -> list[EmgBatch]:
        """Drain pending EmgBatch items produced by P2-EMG from emg_data_queue."""
        drained: list[EmgBatch] = []
        for _ in range(max_items):
            try:
                batch = self._emg_data_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(batch, EmgBatch):
                self.emg_data_accounting.record_get(1)
                self.emg_sample_accounting.record_get(batch.sample_count)
                if retain:
                    self.received_emg_batches.append(batch)
                drained.append(batch)
        return drained

    def drain_vision_frames(
        self,
        max_items: int = 1000,
        *,
        retain: bool = False,
    ) -> list[HandLandmarkFrame]:
        """Drain pending HandLandmarkFrame items produced by P3-VISION from vision_data_queue."""
        drained: list[HandLandmarkFrame] = []
        for _ in range(max_items):
            try:
                frame = self._vision_data_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(frame, HandLandmarkFrame):
                self.vision_data_accounting.record_get(1)
                if frame.should_write_csv_row():
                    self.vision_tracked_accounting.record_get(1)
                if retain:
                    self.received_vision_frames.append(frame)
                drained.append(frame)
        return drained

    def start_all(
        self,
        roles: tuple[ProcessRole, ...] = WORKER_ROLES,
        timeout_sec: float = 10.0,
    ) -> dict[ProcessRole, int]:
        """Spawn worker processes and wait for READY event from each while draining status queue."""
        cfg_dict = self.config.to_dict()
        ready_pids: dict[ProcessRole, int] = {}
        for role in roles:
            if role in self._workers and self._workers[role].process.is_alive():
                ready_pids[role] = self._workers[role].process.pid
                continue
            if role in self._workers:
                previous = self._workers[role]
                previous.process.join(timeout=0)
                previous.cmd_queue.close()
                previous.cmd_queue.cancel_join_thread()
            if role == ProcessRole.P2_EMG:
                self._close_waveform()
                if self.enable_gui_streams:
                    self._waveform_owner = EmgWaveformShmWriter.create()
                    try:
                        self._waveform_reader = EmgWaveformShmReader(self._waveform_owner.spec)
                    except BaseException:
                        self._close_waveform()
                        raise
            cmd_q = self._ctx.Queue(maxsize=256)
            proc = self._ctx.Process(
                target=worker_entrypoint,
                args=(
                    role.value,
                    cmd_q,
                    self._status_queue,
                    cfg_dict,
                    self._heartbeat_interval_sec,
                    self._emg_data_queue
                    if role in (ProcessRole.P2_EMG, ProcessRole.P4_STORAGE)
                    else None,
                    self._waveform_owner.spec
                    if self._waveform_owner is not None and role == ProcessRole.P2_EMG else None,
                    self._vision_data_queue
                    if role in (ProcessRole.P3_VISION, ProcessRole.P4_STORAGE)
                    else None,
                    self._vision_gui_queue
                    if self.enable_gui_streams and role == ProcessRole.P3_VISION else None,
                    self.preview_ready_event
                    if self.enable_gui_streams and role == ProcessRole.P3_VISION else None,
                ),
                name=role.value,
                daemon=False,
            )
            try:
                proc.start()
            except BaseException:
                cmd_q.close()
                cmd_q.cancel_join_thread()
                self.shutdown_all(timeout_sec=2.0)
                raise
            self._workers[role] = ManagedWorker(role=role, process=proc, cmd_queue=cmd_q)

        deadline = time.monotonic() + timeout_sec
        while len(ready_pids) < len(roles) and time.monotonic() < deadline:
            for ev in self.drain_status_events():
                if (ev.event_type == StatusEventType.READY and ev.source_role in roles
                        and ev.pid == self._workers[ev.source_role].process.pid):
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
        *,
        timeout_sec: float = 1.0,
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
        worker.cmd_queue.put(cmd, block=timeout_sec > 0, timeout=timeout_sec)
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
            self.drain_emg_batches(max_items=5000)
            self.drain_vision_frames(max_items=5000)
            self.drain_emg_gui_batches(max_items=5000)
            self.drain_vision_gui_updates(max_items=5000)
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
            self.drain_emg_batches(max_items=5000)
            self.drain_vision_frames(max_items=5000)
            self.drain_emg_gui_batches(max_items=5000)
            self.drain_vision_gui_updates(max_items=5000)
            exit_codes[role] = (
                worker.process.exitcode if worker.process.exitcode is not None else -1
            )
            worker.cmd_queue.close()
            worker.cmd_queue.cancel_join_thread()

        self._status_queue.close()
        self._status_queue.cancel_join_thread()
        self._emg_data_queue.close()
        self._emg_data_queue.cancel_join_thread()
        self._vision_data_queue.close()
        self._vision_data_queue.cancel_join_thread()
        self._close_waveform()
        self._vision_gui_queue.close()
        self._vision_gui_queue.cancel_join_thread()
        return exit_codes
