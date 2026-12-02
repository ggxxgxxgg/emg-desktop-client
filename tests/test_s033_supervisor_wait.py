"""Spawn/feeder shutdown invariants, including active storage and opaque discard."""

import json
import multiprocessing as mp
import time
from zipfile import ZipFile

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.processes.supervisor import ProcessSupervisor


def fail_if_unpickled():
    raise AssertionError("Discard must not deserialize payloads")


class Poison:
    def __reduce__(self):
        return fail_if_unpickled, ()


def test_raw_discard_skips_deserialization_and_releases_queue_capacity():
    channel = mp.get_context("spawn").Queue(maxsize=1)
    try:
        for _ in range(3):
            channel.put(Poison(), timeout=.5)
            assert channel._reader.poll(1)
            assert ProcessSupervisor._discard_queue_bytes(channel) == 1
            assert ProcessSupervisor._discard_queue_bytes(channel) == 0
    finally:
        channel.close()
        channel.join_thread()


def test_shutdown_never_takes_data_from_live_storage_and_saves_all_producer_samples(
    tmp_path, monkeypatch,
):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.sample_rate_hz = 2000
    supervisor = ProcessSupervisor(cfg, heartbeat_interval_sec=.05)
    supervisor.enable_gui_streams = True
    supervisor.start_all(roles=(Role.P2_EMG, Role.P4_STORAGE))
    original = supervisor._discard_queue_bytes

    def checked_discard(channel, max_items=5000):
        if channel in (supervisor.emg_data_queue, supervisor.vision_data_queue):
            assert not supervisor.workers[Role.P4_STORAGE].process.is_alive()
        return original(channel, max_items)

    monkeypatch.setattr(supervisor, "_discard_queue_bytes", checked_discard)
    try:
        supervisor.send_command(Role.P4_STORAGE, Command.START_SESSION, {"session_id": "active"})
        supervisor.send_command(Role.P2_EMG, Command.START_SESSION, {"session_id": "active"})
        deadline = time.monotonic() + 5
        while True:
            events = supervisor.drain_status_events()
            if any(e.source_role == Role.P2_EMG and
                   e.payload.get("sample_accounting", {}).get("enqueued", 0) >= 500
                   for e in events):
                break
            assert time.monotonic() < deadline
            supervisor._wait_for_activity(deadline)
        codes = supervisor.shutdown_all(timeout_sec=5)
        assert codes == {Role.P2_EMG: 0, Role.P4_STORAGE: 0}
        final = next(e.payload for e in supervisor.received_events
                     if e.source_role == Role.P2_EMG and e.event_type == Event.SESSION_STOPPED)
        with ZipFile(tmp_path / "active.zip") as bundle:
            quality = json.loads(bundle.read("quality.json"))
            rows = len(bundle.read("emg.csv").splitlines()) - 1
            raw_rows = len(bundle.read("emg_raw.csv").splitlines()) - 1
            assert raw_rows >= 500
            assert raw_rows == final["sample_accounting"]["enqueued"]
            assert raw_rows == final["sample_accounting"]["produced"]
            assert rows == final["standardized_rows"]
            assert rows == final["standardized_accounting"]["produced"]
            assert 0 < rows < raw_rows
            assert quality["emg_rows_written"] == rows
            expected_quality = json.loads(json.dumps(final["quality_metrics"]))
            assert quality["emg_quality_metrics"] == expected_quality
            for key in (
                "standardized_samples_written", "sample_status_counts", "delay_calibration_ms",
            ):
                assert quality["resampling_quality"][key] == final["resampling_quality"][key]
        assert supervisor.shutdown_all() == codes  # deterministic, idempotent cleanup
        assert not mp.active_children()
    finally:
        supervisor.shutdown_all()


def test_nonretaining_shutdown_discards_backlogged_data_without_unpickling(tmp_path):
    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    supervisor.start_all(roles=(Role.P2_EMG,))
    supervisor.emg_data_queue.put(Poison())
    supervisor.vision_data_queue.put(Poison())
    supervisor.vision_gui_queue.put(Poison())
    assert supervisor.emg_data_queue._reader.poll(1)
    before = len(supervisor.received_events)
    assert supervisor.shutdown_all(retain=False) == {Role.P2_EMG: 0}
    assert len(supervisor.received_events) == before
    assert not mp.active_children()


def test_ready_and_ping_waits_ignore_unconsumed_gui_channel(tmp_path, monkeypatch):
    import emg_client.processes.supervisor as module

    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    calls = []
    monkeypatch.setattr(module, "wait", lambda handles, timeout: calls.append(handles))
    try:
        supervisor._wait_for_activity(time.monotonic() + 1)
        assert supervisor._vision_gui_queue._reader not in calls[-1]
        supervisor._wait_for_activity(time.monotonic() + 1, discard_gui=True)
        assert supervisor._vision_gui_queue._reader in calls[-1]
    finally:
        supervisor.shutdown_all()


def test_shutdown_retains_exit_signal_when_last_worker_exits_before_wait(tmp_path, monkeypatch):
    """The process exits between the loop's liveness check and assembling wait handles."""
    from types import SimpleNamespace

    import emg_client.processes.supervisor as module

    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    exit_signal = object()
    waited = []

    class ExitingProcess:
        sentinel = exit_signal
        exitcode = 0
        alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            pass

    process = ExitingProcess()
    commands = SimpleNamespace(close=lambda: None, cancel_join_thread=lambda: None)
    supervisor._workers = {
        Role.P4_STORAGE: SimpleNamespace(role=Role.P4_STORAGE, process=process, cmd_queue=commands),
    }
    monkeypatch.setattr(supervisor, "send_command", lambda *_a, **_kw: "stop")

    monkeypatch.setattr(supervisor, "drain_status_events", lambda **_kw: [])
    original_wait = supervisor._wait_for_activity

    def exit_before_wait(*args, **kwargs):
        process.alive = False
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(supervisor, "_wait_for_activity", exit_before_wait)

    def wait(handles, timeout):
        assert exit_signal in handles, "Lost the last process exit; would wait until deadline"
        waited.append(handles)
        return [exit_signal]

    monkeypatch.setattr(module, "wait", wait)
    assert supervisor.shutdown_all(timeout_sec=60) == {Role.P4_STORAGE: 0}
    assert len(waited) == 1
