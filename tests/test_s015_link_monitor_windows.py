"""Two bounded HCI windows cover early command failures without timing out at the prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import BleakGattTransport


class Monitor:
    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.ready = False
        self.result = {}

    def start(self):
        self.ready = True
        self.result["ready"] = True
        self.events.append(self.name + "_start")

    def stop(self):
        if not self.result.get("stopped"):
            self.events.append(self.name + "_stop")
            self.result.update(stopped=True, exit_code=0)


@pytest.mark.parametrize("failure", [None, "stop", "cancel"])
def test_initial_capture_covers_stop_failure_and_does_not_run_during_operator_wait(
    tmp_path, failure,
):
    events = []
    initial, recovery = Monitor("initial", events), Monitor("recovery", events)
    initial.start()
    evidence = EvidenceRun(tmp_path, "mock", {})

    def confirm(prompt):
        assert initial.result["stopped"]
        assert not recovery.ready
        events.append("confirmation")
        if failure == "cancel":
            raise KeyboardInterrupt()
        return ""

    def hook(phase, runner):
        if phase == "stop_hold" and failure == "stop":
            assert not initial.result.get("stopped")
            raise AcceptanceFailure("stream_stop_failed", "injected no stop ACK")
        if phase == "recovered_stream":
            assert recovery.ready and not recovery.result.get("stopped")

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1), evidence,
        initial_monitor=initial, recovery_monitor=recovery,
        confirmation_fn=confirm, phase_hook=hook,
    )
    if failure is not None:
        with pytest.raises(KeyboardInterrupt if failure == "cancel" else AcceptanceFailure):
            runner.run()
    else:
        runner.run()
        assert events == ["initial_start", "initial_stop", "confirmation",
                          "recovery_start", "recovery_stop"]
    assert initial.result["stopped"] and recovery.result["stopped"]
    assert evidence.report["cleanup"]["ble"]["disconnected"]


def test_cli_link_starts_initial_capture_before_discovery_and_keeps_both_results(
    tmp_path, monkeypatch,
):
    def no_radio(*args, **kwargs):
        pytest.fail("No native BLE in monitoring regression")

    monkeypatch.setattr(BleakGattTransport, "__init__", no_radio)
    events = []
    evidence = EvidenceRun(tmp_path, "real", {})

    class FakeMonitor(Monitor):
        def __init__(self, directory, controller, seconds):
            assert controller == "hci0"
            super().__init__("initial" if Path(directory).name == "hci-initial" else "recovery",
                             events)

    class Runner:
        def __init__(self, options, evidence, *, initial_monitor, recovery_monitor):
            assert initial_monitor.ready and not recovery_monitor.ready

        def run(self):
            events.append("runner")
            raise AcceptanceFailure("stream_stop_failed", "injected no stop ACK")

    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "HciMonitor", FakeMonitor)
    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    assert cli.main(["--mode", "real", "--suite", "link", "--hci-monitor",
                     "--duration-seconds", "30", "--output-root", str(tmp_path)]) == 2
    report = json.loads((evidence.path / "report.json").read_text())
    assert events.index("initial_start") < events.index("runner") < events.index("initial_stop")
    assert report["hci_initial_monitor"]["ready"]
    assert report["hci_initial_monitor"]["stopped"]
    assert report["hci_initial_analysis"]["classification"] == "initial_link_trace_recorded"
    assert not report["hci_monitor"].get("ready")
