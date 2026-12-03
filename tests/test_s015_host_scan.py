"""Controller diagnostics are tested with saved text and fake processes, never radio I/O."""

from __future__ import annotations

import json
import signal

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance
from emg_client.acceptance.evidence import AcceptanceFailure
from emg_client.emg.ble_source import SimulatedBleGattTransport
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle


def test_zero_broadcast_is_failure_not_scan_success(tmp_path, monkeypatch):
    transport = SimulatedBleGattTransport(discovered_devices=[])
    monkeypatch.setattr(
        cli,
        "LinkAcceptance",
        lambda options, evidence: LinkAcceptance(
            options,
            evidence,
            transport=transport,
        ),
    )
    code = cli.main(["--mode", "mock", "--suite", "scan", "--output-root", str(tmp_path)])
    (path,) = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text())
    assert code == 2
    assert report["outcome"] == "no_advertisements"
    assert report["scan"]["classification"] == "no_advertisements"


def test_mock_cannot_request_privileged_monitor(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(
            ["--mode", "mock", "--suite", "scan", "--hci-monitor", "--output-root", str(tmp_path)]
        )
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_cli_link_starts_initial_monitor_but_defers_recovery_until_readiness(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    from emg_client.acceptance import host_scan
    from emg_client.acceptance.evidence import EvidenceRun

    evidence = EvidenceRun(tmp_path, "real", {})
    created = []

    def fake_process(command, **kwargs):
        created.append(command)
        return FakeMonitorProcess(command, **kwargs)

    monkeypatch.setattr(host_scan.subprocess, "Popen", fake_process)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)

    class Runner:
        def __init__(self, options, evidence, *, recovery_monitor, initial_monitor):
            assert options.scan_adapter == "hci0"
            assert len(created) == 1 and initial_monitor.ready
            assert not recovery_monitor.ready
            self.monitor = recovery_monitor

        def run(self):
            # Cancellation before confirmation must release the initial capture too.
            raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    code = cli.main(["--mode", "real", "--suite", "link", "--hci-monitor",
                     "--scan-adapter", "hci0", "--output-root", str(tmp_path)])
    assert code == 130
    assert len(created) == 1
    assert evidence.report["hci_initial_monitor"]["ready"]
    assert evidence.report["hci_initial_monitor"]["stopped"]
    assert evidence.report["hci_scope"] == "controlled_disconnect"
    assert evidence.report["hci_monitor"]["stopped"]


SCAN_TRACE = """Bluetooth monitor ver 5.72
= New Index: F4:4E:FC:8C:DD:1F (Primary,USB,hci0) [hci0]
< HCI Command: LE Set Scan Parameters (0x08|0x000b) plen 7 [hci0]
        Type: Active (0x01)
> HCI Event: Command Complete (0x0e) plen 4 [hci0]
      LE Set Scan Parameters (0x08|0x000b) ncmd 1
        Status: Success (0x00)
< HCI Command: LE Set Scan Enable (0x08|0x000c) plen 2 [hci0]
        Scanning: Enabled (0x01)
> HCI Event: Command Complete (0x0e) plen 4 [hci0]
      LE Set Scan Enable (0x08|0x000c) ncmd 1
        Status: Success (0x00)
"""


@pytest.mark.parametrize(
    "tail, expected",
    [
        ("", "controller_enabled_without_advertisements"),
        (
            "> HCI Event: LE Meta Event (0x3e) plen 43 [hci0]\n"
            "      LE Advertising Report (0x02)\n",
            "hci_reports_without_application_callbacks",
        ),
    ],
)
def test_hci_layer_classification(tmp_path, tail, expected):
    from emg_client.acceptance.host_scan import inspect_hci_trace

    path = tmp_path / "hci-monitor.txt"
    path.write_text(SCAN_TRACE + tail)
    result = inspect_hci_trace(path, application_advertisements=0, controller="hci0")
    assert result["classification"] == expected
    assert result["scan_enable_confirmed"] is True


def test_hci_rejection_and_empty_trace_are_not_hardware_success(tmp_path):
    from emg_client.acceptance.host_scan import inspect_hci_trace

    path = tmp_path / "hci-monitor.txt"
    path.write_text(
        SCAN_TRACE.replace("Status: Success (0x00)", "Status: Unknown HCI Command (0x01)")
    )
    result = inspect_hci_trace(path, application_advertisements=0, controller="hci0")
    assert result["classification"] == "controller_rejected_scan"
    assert len(result["scan_failures"]) == 2
    path.write_text("Bluetooth monitor ver 5.72\n")
    result = inspect_hci_trace(path, application_advertisements=0, controller="hci0")
    assert result["classification"] == "scan_enable_not_confirmed"


def test_successful_scan_disable_does_not_count_as_enable(tmp_path):
    from emg_client.acceptance.host_scan import inspect_hci_trace

    path = tmp_path / "hci-monitor.txt"
    path.write_text(SCAN_TRACE.replace("Scanning: Enabled", "Scanning: Disabled"))
    result = inspect_hci_trace(path, application_advertisements=0, controller="hci0")
    assert not result["scan_enable_confirmed"]


def test_host_snapshot_reads_only_supplied_sysfs(tmp_path):
    from emg_client.acceptance.host_scan import host_bluetooth_snapshot

    controller = tmp_path / "class/bluetooth/hci0"
    usb = controller / "device"
    usb.mkdir(parents=True)
    (usb / "idVendor").write_text("10d7\n")
    (usb / "idProduct").write_text("b012\n")
    (usb / "manufacturer").write_text("Actions\n")
    rfkill = tmp_path / "class/rfkill/rfkill1"
    rfkill.mkdir(parents=True)
    for name, value in {"name": "hci0", "type": "bluetooth", "soft": "0", "hard": "0"}.items():
        (rfkill / name).write_text(value)
    result = host_bluetooth_snapshot(sysfs_root=tmp_path)
    assert result["controllers"][0]["usb_id"] == "10d7:b012"
    assert result["rfkill"][0]["hard"] == "0"


class FakeMonitorProcess:
    def __init__(self, command, *, stdout, stderr, **kwargs):
        assert kwargs["start_new_session"] is False
        self.returncode = None
        self.stdout_file = stdout
        self.signals = []
        self.command = command
        stdout.write(SCAN_TRACE)
        stdout.flush()

    def poll(self):
        return self.returncode

    def send_signal(self, value):
        self.signals.append(value)
        self.returncode = 0

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_monitor_fixed_command_scope_readiness_and_cleanup(tmp_path, monkeypatch):
    from emg_client.acceptance import host_scan

    created = []

    def start(command, **kwargs):
        process = FakeMonitorProcess(command, **kwargs)
        created.append(process)
        return process

    monkeypatch.setattr(host_scan.subprocess, "Popen", start)
    monitor = host_scan.HciMonitor(tmp_path, "hci0", 30)
    monitor.start()
    assert monitor.ready
    monitor.stop()
    command = created[0].command
    assert command[:2] == ["/usr/bin/sudo", "-n"]
    assert "/usr/bin/timeout" in command and "/usr/bin/btmon" in command
    assert not any(word in command for word in ("systemctl", "modprobe", "hciconfig"))
    assert created[0].signals == [signal.SIGINT]
    assert (tmp_path / "hci-monitor.txt").read_text().startswith("Bluetooth monitor")


def test_monitor_failure_blocks_scan_before_operator_broadcast(tmp_path, monkeypatch):
    from emg_client.acceptance import host_scan

    class FailedProcess(FakeMonitorProcess):
        def __init__(self, command, **kwargs):
            super().__init__(command, **kwargs)
            kwargs["stdout"].seek(0)
            kwargs["stdout"].truncate()
            kwargs["stdout"].write("Failed to bind channel: Operation not permitted\n")
            kwargs["stdout"].flush()
            self.returncode = 1

    monkeypatch.setattr(host_scan.subprocess, "Popen", FailedProcess)
    monitor = host_scan.HciMonitor(tmp_path, "hci0", 30)
    with pytest.raises(AcceptanceFailure, match="monitor"):
        monitor.start()
    monitor.stop()
    assert not monitor.ready


def test_cli_monitor_and_scanner_use_same_controller_and_preserve_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    from emg_client.acceptance import host_scan
    from emg_client.acceptance.evidence import EvidenceRun

    evidence = EvidenceRun(tmp_path, "real", {})

    def fake_process(command, **kwargs):
        return FakeMonitorProcess(command, **kwargs)

    monkeypatch.setattr(host_scan.subprocess, "Popen", fake_process)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {"controllers": ["hci0"]})

    class Runner:
        def __init__(self, options, evidence):
            assert options.scan_adapter == "hci0"
            self.evidence = evidence

        def run(self, *, scan_only):
            assert scan_only
            self.evidence.report["scan"] = {
                "advertisement_count": 0,
                "classification": "no_advertisements",
            }

    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    # Reuse evidence created before Popen was replaced, keeping its git probe out of this fake.
    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)
    code = cli.main(
        [
            "--mode",
            "real",
            "--suite",
            "scan",
            "--hci-monitor",
            "--scan-adapter",
            "hci0",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert code == 2
    assert evidence.report["hci_monitor"]["ready"]
    assert evidence.report["hci_monitor"]["stopped"]
    assert evidence.report["hci_analysis"]["classification"] == (
        "controller_enabled_without_advertisements"
    )


def test_explicit_controller_is_passed_to_fake_bleak_scanner(monkeypatch):
    from emg_client.emg.ble_source import BleakGattTransport

    class Scanner:
        def __init__(self, detection_callback, scanning_mode, *, bluez):
            assert bluez == {"adapter": "hci3"}

        async def start(self):
            pass

        async def stop(self):
            pass

    monkeypatch.setattr("bleak.BleakScanner", Scanner)
    transport = BleakGattTransport(
        get_platform_bundle(HostPlatform.LINUX).ble, bluez_adapter="hci3",
    )
    try:
        assert transport.scan_devices(0.001) == []
    finally:
        transport.close()
