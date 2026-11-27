"""Mock scanner regressions for raw discovery evidence and scanner-ready timing."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.emg.ble_source import (
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants


def advertisement(name=None, uuids=(), **extra):
    return SimpleNamespace(
        local_name=name,
        service_uuids=list(uuids),
        rssi=-52,
        manufacturer_data={0x1234: b"\x01\xfe"},
        service_data={},
        tx_power=None,
        **extra,
    )


def install_scanner(monkeypatch, updates, *, fail_start=False):
    class Scanner:
        instance = None

        def __init__(self, detection_callback, *, scanning_mode, **kwargs):
            assert scanning_mode == "active"
            assert not kwargs.get("service_uuids")
            self.callback = detection_callback
            self.started = False
            self.stopped = 0
            Scanner.instance = self

        async def start(self):
            if fail_start:
                raise RuntimeError("Mock scanner start failed")
            self.started = True
            for device, adv in updates:
                asyncio.get_running_loop().call_soon(self.callback, device, adv)

        async def stop(self):
            self.stopped += 1
            self.started = False

        @classmethod
        async def discover(cls, timeout, return_adv):
            # BlueZ removes vanished entries from seen_devices before discover() returns.
            return {}

    def forbidden(*args, **kwargs):
        pytest.fail("Discovery must never construct a real BLE client")

    monkeypatch.setattr("bleak.BleakScanner", Scanner)
    monkeypatch.setattr("bleak.BleakClient", forbidden)
    return Scanner


def device(address="AA:BB:CC:DD:EE:01", name=None):
    return SimpleNamespace(
        address=address,
        name=name,
        details={"path": "/org/bluez/hci0/dev_" + address.replace(":", "_")},
    )


def test_discover_retains_short_lived_advertisement_and_partial_updates(monkeypatch):
    raw = device()
    scanner = install_scanner(
        monkeypatch,
        [
            (raw, advertisement(uuids=(BleConstants.SERVICE_UUID_PRIMARY,))),
            (raw, advertisement("New EMG Firmware")),
        ],
    )
    transport = BleakGattTransport()
    try:
        found = transport.discover(0.02)
        assert len(found) == 1
        assert found[0].name == "New EMG Firmware"
        assert found[0].matched_by_service
        assert found[0].raw_device is raw
        assert scanner.instance.stopped == 1
    finally:
        transport.close()


def test_scan_event_ready_follows_start_and_keeps_unfiltered_payloads(monkeypatch):
    raw = device()
    scanner = install_scanner(monkeypatch, [(raw, advertisement("New EMG Firmware"))])
    events = []

    def record(name, details):
        if name == "scan_ready":
            assert scanner.instance.started
        events.append((name, details))

    transport = BleakGattTransport()
    try:
        found = transport.scan_devices(0.02, on_event=record)
        assert len(found) == 1
        assert [name for name, _ in events] == [
            "scan_requested",
            "scan_ready",
            "scan_advertisement",
            "scan_finished",
        ]
        row = events[2][1]
        assert row["manufacturer_data"] == {"4660": "01fe"}
        assert row["service_uuids"] == []
        assert row["local_name"] == "New EMG Firmware"
        assert row["platform_path"].startswith("/org/bluez/hci0/")
        assert events[-1][1]["advertisement_count"] == 1
    finally:
        transport.close()


def test_start_failure_does_not_announce_ready(monkeypatch):
    scanner = install_scanner(monkeypatch, [], fail_start=True)
    events = []
    transport = BleakGattTransport()
    try:
        with pytest.raises(RuntimeError, match="start failed"):
            transport.scan_devices(0.02, on_event=lambda name, details: events.append(name))
        assert "scan_ready" not in events
        assert scanner.instance.stopped == 1
        assert "scan_finished" in events
    finally:
        transport.close()


def test_exact_target_returns_immediately_and_preserves_other_raw_devices(monkeypatch):
    unrelated = device("AA:BB:CC:DD:EE:02", "Speaker")
    target = device("AA:BB:CC:DD:EE:01", "New EMG Firmware")
    scanner = install_scanner(
        monkeypatch, [(unrelated, advertisement()), (target, advertisement())]
    )
    transport = BleakGattTransport()
    started = time.monotonic()
    try:
        found = transport.find_device("aa:bb:cc:dd:ee:01", 30)
        assert found.raw_device is target
        assert time.monotonic() - started < 1
        assert scanner.instance.stopped == 1
    finally:
        transport.close()


def test_invalid_platform_id_is_recorded_and_excluded_from_connection_candidates(monkeypatch):
    install_scanner(monkeypatch, [(device("bad-address"), advertisement("wristband2"))])
    transport = BleakGattTransport()
    events = []
    try:
        assert (
            transport.scan_devices(0.02, on_event=lambda name, row: events.append((name, row)))
            == []
        )
        assert events[2][1]["valid_id"] is False
        assert events[-1][1]["invalid_id_count"] == 1
    finally:
        transport.close()


@pytest.mark.parametrize(
    "raw_devices, classification",
    [
        ([], "no_advertisements"),
        (
            [BleDiscoveredDevice("AA:BB:CC:DD:EE:02", "New EMG Firmware")],
            "advertisements_without_match",
        ),
    ],
)
def test_scan_only_report_distinguishes_empty_from_rejected(
    tmp_path, monkeypatch, raw_devices, classification
):
    transport = SimulatedBleGattTransport(discovered_devices=raw_devices)

    def forbidden(*args, **kwargs):
        pytest.fail("Scan-only must never connect or prompt for selection")

    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)
    monkeypatch.setattr(transport, "connect", forbidden)
    monkeypatch.setattr(
        cli,
        "LinkAcceptance",
        lambda options, evidence: LinkAcceptance(
            options,
            evidence,
            transport=transport,
            input_fn=forbidden,
        ),
    )
    result = cli.main(["--mode", "mock", "--suite", "scan", "--output-root", str(tmp_path)])
    (report_path,) = tmp_path.glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert result == 2
    assert report["outcome"] == ("no_advertisements" if not raw_devices else "no_target")
    assert report["scan"]["classification"] == classification
    assert len(report["scan"]["raw_devices"]) == len(raw_devices)
    assert report["scan"]["matched_devices"] == []
    assert report["hardware_acceptance"] == "not_evaluated"
    assert [phase["name"] for phase in report["phases"]] == ["discovery"]


def test_scan_only_matching_device_still_never_connects(tmp_path, monkeypatch):
    transport = SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "wristband2"),
        ]
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Scan-only must not connect even when target matches")

    monkeypatch.setattr(transport, "connect", forbidden)
    evidence = EvidenceRun(tmp_path, "mock", {})
    runner = LinkAcceptance(LinkOptions(), evidence, transport=transport, input_fn=forbidden)
    runner.run(scan_only=True)
    assert evidence.report["scan"]["classification"] == "target_candidates"
    assert evidence.report["scan"]["raw_devices"][0]["match_reasons"] == ["configured_device_name"]
    assert runner.source is None


def test_partial_discovery_evidence_survives_callback_failure(tmp_path, monkeypatch):
    raw = device()
    install_scanner(monkeypatch, [(raw, advertisement("New EMG Firmware"))])
    evidence = EvidenceRun(tmp_path, "mock", {})
    transport = BleakGattTransport()
    # Exercise the real adapter code with only a fake scanner; no radio/backend is created.
    runner = LinkAcceptance(
        LinkOptions(mode="real", scan_seconds=0.02), evidence, transport=transport
    )
    original = evidence.event

    def interrupt(event_name, *args, **kwargs):
        original(event_name, *args, **kwargs)
        if event_name == "scan_advertisement":
            raise RuntimeError("Mock event sink failed")

    monkeypatch.setattr(evidence, "event", interrupt)
    with pytest.raises(RuntimeError, match="sink failed"):
        runner.run(scan_only=True)
    report = json.loads((evidence.path / "report.json").read_text())
    assert report["scan"]["raw_devices"][0]["name"] == "New EMG Firmware"
    assert report["cleanup"]["ble"]["disconnected"]
