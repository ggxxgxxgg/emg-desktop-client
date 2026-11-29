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
            assert rows >= 500
            assert rows == final["sample_accounting"]["enqueued"]
            assert rows == final["sample_accounting"]["produced"]
            assert quality["emg_rows_written"] == rows
            expected_quality = json.loads(json.dumps(final["quality_metrics"]))
            assert quality["emg_quality_metrics"] == expected_quality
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
