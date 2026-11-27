"""Operator readiness must not block active sampling or consume the recovery deadline."""

from __future__ import annotations

import json

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.emg.ble_source import BleakGattTransport


def forbid_real_transport(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Operator readiness tests must never touch native BLE")

    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)
    monkeypatch.setattr("bleak.BleakScanner", forbidden)
    monkeypatch.setattr("bleak.BleakClient", forbidden)


def test_waits_stopped_without_spending_recovery_window_then_recovers(tmp_path, monkeypatch):
    forbid_real_transport(monkeypatch)
    evidence = EvidenceRun(tmp_path, "mock", {})
    calls = []

    def confirm(prompt):
        assert "Enter" in prompt
        assert runner.source.is_connected
        assert not runner.source.is_streaming
        assert runner.transport.fad3_subscribed
        assert not runner.source._accept_fad3
        assert runner.source.notification_accounting()["pending"] == 0
        assert (
            runner.runtime.sample_accounting.enqueued == runner.runtime.sample_accounting.consumed
        )
        calls.append("confirmed")
        runner.clock.sleep(180)
        return ""

    runner = LinkAcceptance(
        LinkOptions(
            duration_seconds=0.1,
            restart_seconds=0.1,
            stop_seconds=0.1,
            recovery_seconds=5,
            tick_unit="us",
        ),
        evidence,
        confirmation_fn=confirm,
    )
    assert runner.run() == "AA:BB:CC:DD:EE:01"
    assert calls == ["confirmed"]
    phases = {p["name"]: p for p in evidence.report["phases"]}
    ready = phases["disconnect_readiness"]
    recovery = phases["controlled_disconnect"]
    assert ready["operator_ready"] and ready["elapsed_s"] >= 180
    assert recovery["start_mono_ns"] > ready["end_mono_ns"]
    assert recovery["elapsed_s"] < 5 and recovery["recovery_observed"]
    assert phases["disconnect_baseline"]["samples"] > 0
    assert evidence.report["cleanup"]["ble"]["disconnected"]


@pytest.mark.parametrize("cancel", [KeyboardInterrupt, EOFError])
def test_cancel_at_readiness_preserves_evidence_and_does_not_request_disconnect(
    tmp_path,
    monkeypatch,
    cancel,
):
    forbid_real_transport(monkeypatch)

    def confirmation(_):
        raise cancel()

    monkeypatch.setattr(
        cli,
        "LinkAcceptance",
        lambda options, evidence: LinkAcceptance(
            options,
            evidence,
            confirmation_fn=confirmation,
        ),
    )
    code = cli.main(
        [
            "--mode",
            "mock",
            "--suite",
            "link",
            "--duration-seconds",
            "0.1",
            "--restart-seconds",
            "0.1",
            "--stop-seconds",
            "0.1",
            "--output-root",
            str(tmp_path),
        ]
    )
    (report_path,) = tmp_path.glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert code == 130 and report["outcome"] == "cancelled"
    assert report["phases"][-1]["name"] == "disconnect_readiness"
    assert report["cleanup"]["ble"]["disconnected"]
    events = [
        json.loads(line)
        for line in (report_path.parent / "timeline.jsonl").read_text().splitlines()
    ]
    assert not any(e["event"] == "user_disconnect_requested" for e in events)


def test_skip_disconnect_does_not_request_readiness(tmp_path, monkeypatch):
    forbid_real_transport(monkeypatch)

    def unexpected(_):
        pytest.fail("Skip must bypass operator confirmation")

    evidence = EvidenceRun(tmp_path, "mock", {})
    runner = LinkAcceptance(
        LinkOptions(
            duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1, skip_disconnect=True
        ),
        evidence,
        confirmation_fn=unexpected,
    )
    runner.run()
    assert evidence.report["recovery_validation"] == "skipped_by_operator"
    assert not any(p["name"] == "disconnect_readiness" for p in evidence.report["phases"])
