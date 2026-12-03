"""Diagnostic lifecycle, cached metadata, bounded reads, and real spawn rehearsal."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_client.acceptance import gatt_diagnostic as cli
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.emg.contracts import BleConstants
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle


@pytest.mark.parametrize("case", ["ok", "missing", "readonly_absent", "error", "timeout"])
def test_native_probe_uses_resolved_metadata_and_one_uncached_read(monkeypatch, case):
    def forbidden(*args, **kwargs):
        pytest.fail("No real BLE")
    monkeypatch.setattr("bleak.BleakClient", forbidden)
    monkeypatch.setattr("bleak.BleakScanner", forbidden)
    calls = []
    characteristic = SimpleNamespace(uuid=BleConstants.CHAR_BATTERY_LEVEL, handle=17,
                                     properties=[] if case == "readonly_absent" else ["read"])
    filtered = SimpleNamespace(get_characteristic=lambda uuid: None)
    all_services = SimpleNamespace(get_characteristic=lambda uuid:
                                   None if case == "missing" else characteristic)

    class Manager:
        async def get_services(self, path, use_cached, requested):
            calls.append(("metadata", path, use_cached, requested))
            return all_services

    async def manager():
        return Manager()

    async def read(char, *, use_cached):
        calls.append(("read", char, use_cached))
        if case == "error":
            raise RuntimeError("ATT read failed")
        if case == "timeout":
            await asyncio.sleep(5)
        return bytearray([88])

    monkeypatch.setitem(sys.modules, "bleak.backends.bluezdbus.manager",
                        SimpleNamespace(get_global_bluez_manager=manager))
    transport = BleakGattTransport(get_platform_bundle(HostPlatform.LINUX).ble)
    transport._client = SimpleNamespace(
        is_connected=True, services=filtered, read_gatt_char=read,
        _backend=SimpleNamespace(_device_path="/org/bluez/hci0/dev_target"),
    )
    try:
        if case in ("error", "timeout"):
            with pytest.raises(RuntimeError if case == "error" else TimeoutError):
                transport.read_gatt_probe(timeout_s=0.01)
        else:
            result = transport.read_gatt_probe()
            if case == "ok":
                assert result["value_hex"] == "58" and result["use_cached"] is False
                assert result["handle"] == 17
            else:
                assert result is None
        assert calls[0] == ("metadata", "/org/bluez/hci0/dev_target", False, None)
        assert len(calls) == (1 if case in ("missing", "readonly_absent") else 2)
        assert transport._client.services is filtered
    finally:
        transport._client = None
        transport.close()
    assert not transport.async_errors


def test_check_never_constructs_transport_or_monitor_or_evidence(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Check must be read-only and offline")
    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)
    monkeypatch.setattr(cli, "HciMonitor", forbidden)
    monkeypatch.setattr(cli, "EvidenceRun", forbidden)
    assert cli.main(["--check", "--output-root", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []


def test_preflight_failure_between_runs_stops_without_another_connection(tmp_path, monkeypatch):
    calls = []

    def preflight(args):
        calls.append("check")
        if len(calls) == 4:
            raise ValueError("controller disappeared")
        return {}

    def run(route, args, conditions):
        calls.append(route)
        evidence = EvidenceRun(tmp_path, "mock", {})
        evidence.report["outcome"] = "gatt_hold_completed"
        return evidence

    monkeypatch.setattr(cli, "preflight", preflight)
    monkeypatch.setattr(cli, "run_one", run)
    assert cli.main(["--output-root", str(tmp_path)]) == 2
    assert calls == ["check", "check", "L", "check"]


@pytest.mark.parametrize("outcome,inside,expected", [
    ("gatt_hold_completed", True, ["L", "P"]),
    ("gatt_hold_completed", False, ["L"]),
    ("hold_disconnected", True, ["L"]),
    ("no_target", True, ["L"]),
    ("incomparable", True, ["L"]),
    ("cancelled", True, ["L"]),
])
def test_batch_stops_on_failure_counterexample_or_incomplete_evidence(
    tmp_path, monkeypatch, outcome, inside, expected,
):
    routes = []

    def run(route, args, conditions):
        routes.append(route)
        evidence = EvidenceRun(tmp_path, "mock", {})
        evidence.report.update(outcome=outcome, hci_analysis={"interval_within_request": inside})
        return evidence

    monkeypatch.setattr(cli, "run_one", run)
    code = cli.main(["--output-root", str(tmp_path)])
    assert routes == expected
    assert code == (0 if len(expected) == 2 else 130 if outcome == "cancelled" else 2)


@pytest.mark.parametrize("failure", [None, "probe", "cancel", "monitor", "monitor_timeout"])
def test_monitor_ready_precedes_probe_and_cleanup_precedes_monitor_stop(
    tmp_path, monkeypatch, failure,
):
    order = []

    class Monitor:
        def __init__(self, path, adapter, duration):
            assert duration == 100  # HciMonitor adds 20, total 120 seconds
            self.trace = path / "capture"
            self.ready = False
            self.result = {}

        def start(self):
            order.append("monitor_start")
            if failure == "monitor":
                raise RuntimeError("no permission")
            self.ready = True

        def stop(self):
            order.append("monitor_stop")
            self.result.update(stopped=True, exit_code=124 if failure == "monitor_timeout" else 0)

    def run(options):
        assert order == ["monitor_start"]
        order.append("probe")
        try:
            if failure == "cancel":
                raise KeyboardInterrupt()
            if failure == "probe":
                raise RuntimeError("GATT error")
            return {"outcome": "gatt_hold_completed"}
        finally:
            order.append("transport_cleanup")

    monkeypatch.setattr(cli, "HciMonitor", Monitor)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "run_direct_probe", run)
    monkeypatch.setattr(cli, "extract_trace", lambda *a, **k: {
        "classification": "target_trace_recorded", "hold_supervision_windows": 3,
        "fresh_read_confirmed": True, "issues": [], "interval_within_request": True,
    })
    evidence = cli.run_one("L", SimpleNamespace(
        mode="real", adapter="hci0", output_root=tmp_path, config=None,
    ), {"device_id": "AA:BB:CC:DD:EE:01"})
    assert order == (["monitor_start", "monitor_stop"] if failure == "monitor" else
                     ["monitor_start", "probe", "transport_cleanup", "monitor_stop"])
    if failure == "monitor_timeout":
        assert evidence.report["outcome"] == "incomparable"
    elif failure is None:
        assert evidence.report["outcome"] == "gatt_hold_completed"


@pytest.mark.parametrize("cancel", [False, True])
def test_four_process_mock_cli_cannot_open_native_ble_and_keeps_ready(tmp_path, cancel):
    harness = tmp_path / "guarded_entry.py"
    harness.write_text('''
import bleak
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.acceptance.host_scan import HciMonitor
def forbidden(*args, **kwargs):
    raise AssertionError("Mock attempted native BLE/HCI")
bleak.BleakClient = forbidden
bleak.BleakScanner = forbidden
BleakGattTransport.__init__ = forbidden
HciMonitor.start = forbidden
import multiprocessing, os, time
if os.environ.get("CANCEL_PROBE_TEST"):
    from emg_client.acceptance.gatt_probe import GattProbe
    original_sleep = GattProbe.sleep
    def slow_sleep(self, seconds):
        if multiprocessing.current_process().name == "P2-EMG":
            time.sleep(seconds)
        original_sleep(self, seconds)
    GattProbe.sleep = slow_sleep
    from emg_client.gui.app import EmgMainWindow
    from PySide6.QtCore import QTimer
    from pathlib import Path
    original_show = EmgMainWindow.show
    def show(self):
        original_show(self)
        self.cancel_timer = QTimer(self)
        def cancel_when_holding():
            for path in Path(os.environ["PROBE_TEST_RUNS"]).glob("*/gatt-timeline.jsonl"):
                if ("hold_started" in path.read_text()
                        and not (path.parent / "gatt-probe.json").exists()):
                    self.cancel_timer.stop()
                    self.close()
                    return
        self.cancel_timer.timeout.connect(cancel_when_holding)
        self.cancel_timer.start(50)
    EmgMainWindow.show = show
from emg_client.acceptance.gatt_diagnostic import main
if __name__ == "__main__":
    raise SystemExit(main())
''')
    result = subprocess.run(
        [sys.executable, str(harness), "--output-root", str(tmp_path / "runs")],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "CANCEL_PROBE_TEST": "1" if cancel else "",
             "PROBE_TEST_RUNS": str(tmp_path / "runs"), "PYTHONPATH": str(
            Path(__file__).resolve().parents[1] / "src")},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == (130 if cancel else 0), result.stdout + result.stderr
    reports = [json.loads(path.read_text()) for path in (tmp_path / "runs").glob("*/report.json")]
    assert len(reports) == 2
    product = next(report for report in reports if report["config"]["route"] == "P")
    assert product["outcome"] == ("cancelled" if cancel else "gatt_hold_completed")
    assert product["gatt_probe"]["outcome"] == product["outcome"]
    assert product["cleanup"]["workers"] == {"P2-EMG": 0, "P3-VISION": 0, "P4-STORAGE": 0}
    assert product["simulated"] and product["hardware_acceptance"] == "not_evaluated"
    folder = Path(product["comparison_runs"][-1])
    statuses = [json.loads(line) for line in
                (folder / "product-status.jsonl").read_text().splitlines()]
    ready = [item for item in statuses if item["event_type"] == "ready"]
    assert {item["source_role"] for item in ready} == {"P2-EMG", "P3-VISION", "P4-STORAGE"}
    vision = next(item for item in ready if item["source_role"] == "P3-VISION")
    initialized = vision["payload"]["model_initialization"]["finished_mono_ns"]
    assert initialized <= vision["created_mono_ns"]
    assert all("created_utc" in item for item in ready)
    assert all(not item["payload"].get("is_open") for item in statuses
               if item["source_role"] == "P3-VISION")
    assert not list(folder.rglob("*.zip"))
