"""Initial GATT failures must be diagnosable and allow a fresh explicit retry."""

import json
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg.ble_source import (
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.processes.p2_emg import P2EmgRuntime

TARGET = "FA:05:9D:5C:23:C4"
ERROR = "failed to discover services, device disconnected"


@pytest.mark.parametrize("failure_source", ["scan_cache", "source_cache"])
def test_initial_failure_invalidates_descriptor_before_explicit_retry(tmp_path, failure_source):
    stale, fresh = object(), object()
    old = BleDiscoveredDevice(TARGET, "CQUT BCI LowPower", raw_device=stale)
    new = BleDiscoveredDevice(TARGET, "CQUT BCI LowPower", raw_device=fresh)

    class Transport(SimulatedBleGattTransport):
        find_calls = 0

        def find_device(self, device_id, timeout_s):
            self.find_calls += 1
            return super().find_device(device_id, timeout_s)

        def connect(self, device_id, *, raw_device=None, **kwargs):
            if raw_device is stale:
                raise RuntimeError(ERROR)
            return super().connect(device_id, raw_device=raw_device, **kwargs)

    transport = Transport(discovered_devices=[new])
    config = AppConfig(data_root_dir=str(tmp_path))
    config.emg.source_kind = "ble"
    config.emg.target_device_id = TARGET
    statuses = queue.Queue()
    runtime = P2EmgRuntime(config, queue.Queue(), statuses, ble_transport=transport)
    if failure_source == "scan_cache":
        runtime._ble_devices[TARGET] = old
    else:
        runtime.source.cache_discovered_device(old)
    command = ControlCommand(ControlCommandType.CONFIGURE_DEVICE, ProcessRole.P2_EMG,
                             "connect", {"connect": True, "emg_config": asdict(config.emg)})
    try:
        runtime.handle_command(command)
        failed = statuses.get_nowait()
        assert failed.event_type == StatusEventType.ERROR
        assert ERROR in failed.payload["error"]
        assert transport.find_calls == 0
        runtime.handle_command(command)
        recovered = statuses.get_nowait()
        assert recovered.event_type == StatusEventType.DEVICE_CONFIGURED
        assert recovered.payload["is_connected"]
        assert transport.find_calls == 1
        assert transport._last_raw_device is fresh
    finally:
        runtime.handle_command(ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG,
                                              "shutdown"))


@pytest.mark.parametrize("writable", [True, False])
def test_failed_device_command_persists_error_and_preserves_failure_when_disk_blocked(
    tmp_path, writable,
):
    transport = SimulatedBleGattTransport()
    config = AppConfig(data_root_dir=str(tmp_path))
    config.emg.source_kind = "ble"
    config.emg.target_device_id = TARGET
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue(), ble_transport=transport)
    if not writable:
        (tmp_path / "diagnostics").write_text("keep existing file")
    try:
        runtime.handle_command(ControlCommand(
            ControlCommandType.CONFIGURE_DEVICE, ProcessRole.P2_EMG, "connect",
            {"connect": True, "emg_config": asdict(config.emg)},
        ))
        event = runtime._status_queue.get_nowait()
        assert event.event_type == StatusEventType.ERROR
        assert "BLE target was not discovered" in event.payload["error"]
        if writable:
            report = json.loads(Path(event.payload["diagnostic_path"]).read_text())
            assert report["error_type"] == "ConnectionError"
            assert "_connect_source" in report["traceback"]
            assert report["device_id"] == TARGET
            assert report["last_native_connection_events"] == []
        else:
            assert event.payload["diagnostic_write_error"]
            assert "diagnostic_path" not in event.payload
            assert (tmp_path / "diagnostics").read_text() == "keep existing file"
    finally:
        runtime.handle_command(ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG,
                                              "shutdown"))


def test_connection_evidence_can_be_read_during_callbacks():
    transport = BleakGattTransport()
    snapshots = []
    # Callback consumers may take a snapshot themselves.
    transport.diagnostic_callback = lambda *_: snapshots.append(transport.connection_events)
    def record():
        for i in range(1000):
            transport._diagnostic_event("native_disconnected", index=i)

    writer = threading.Thread(target=record, daemon=True)
    writer.start()
    deadline = time.monotonic() + 5
    while writer.is_alive():
        assert time.monotonic() < deadline, "Connection diagnostic callback deadlocked"
        snapshot = transport.connection_events
        assert len(snapshot) <= 32
        writer.join(timeout=0.001)
    assert len(snapshots) == 1000
    assert transport.connection_events[-1]["index"] == 999
