"""No-ACK heartbeats must not block valid EMG or manufacture a physical disconnect."""

from __future__ import annotations

import json

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource


def streaming_source():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    events = []
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(sampling_rate=2000, tick_unit="us", handshake_timeout_ms=100),
        event_callback=lambda name, at, details: events.append((name, details)),
        max_packets_per_read=2,
    )
    source.connect()
    source.start_stream()
    return source, transport, clock, events


def test_missing_heartbeat_ack_keeps_draining_fresh_data_without_forced_reconnect():
    source, transport, clock, events = streaming_source()
    packets = MockEmgSource(sample_rate_hz=2000, tick_unit="us")
    write = transport.write_fad1

    def missing_heartbeat(payload, **kwargs):
        heartbeat = json.loads(payload)["cmd"] == 4
        transport.auto_ack_fad2 = not heartbeat
        write(payload, **kwargs)
        transport.auto_ack_fad2 = True

    transport.write_fad1 = missing_heartbeat
    try:
        clock.sleep(5.1)
        for _ in range(30):
            transport.push_fad3_packet(packets.build_next_fad3_packet(20))
            before = clock.now()
            batch = source.read_batch(0)
            assert batch is not None and batch.sample_count == 20
            assert clock.now() == before, "Waiting for a FAD2 reply must not stop the data reader"
            clock.sleep(0.01)
        assert source.link_diagnostics.reconnect_attempt_count == 0
        assert source.link_diagnostics.heartbeat_ack_timeout_count == 1
        assert source.link_diagnostics.cmd4_heartbeat_sent_count == 1
        assert source.notification_accounting()["pending"] == 0
        assert source.diagnostics.valid_samples == 600
        assert any(name == "heartbeat_ack_missing" for name, _ in events)
        source.stop_stream()  # Heartbeat pending state must not steal the stop ACK.
        assert source.is_connected and not source.is_streaming
    finally:
        source.disconnect()


def test_heartbeat_reply_is_audited_and_cannot_satisfy_another_command():
    source, transport, clock, events = streaming_source()
    try:
        clock.sleep(5.1)
        source.read_batch(0)
        assert source.link_diagnostics.heartbeat_ack_count == 1
        assert source.link_diagnostics.command_ack_count == 3  # cmd7, cmd8, cmd3 only
        assert any(name == "fad2_response" for name, _ in events)
    finally:
        source.disconnect()


def test_no_heartbeat_ack_does_not_disable_the_real_data_stall_watchdog():
    source, transport, clock, _ = streaming_source()
    original_write = transport.write_fad1

    def without_heartbeat_ack(payload, **kwargs):
        transport.auto_ack_fad2 = json.loads(payload)["cmd"] != 4
        original_write(payload, **kwargs)
        transport.auto_ack_fad2 = True

    transport.write_fad1 = without_heartbeat_ack
    try:
        clock.sleep(5.1)
        source.read_batch(0)
        clock.sleep(5.0)
        source.read_batch(0)
        assert source.link_diagnostics.cmd4_heartbeat_sent_count == 2
        assert source.link_diagnostics.reconnect_attempt_count == 0
        clock.sleep(5.0)
        source.read_batch(0)
        assert source.link_diagnostics.watchdog_trigger_count == 1
        assert source.link_diagnostics.reconnect_success_count == 1
    finally:
        source.disconnect()


def test_real_disconnect_drains_old_epoch_before_reconnecting_and_never_discards_packets():
    source, transport, clock, _ = streaming_source()
    packets = MockEmgSource(sample_rate_hz=2000, tick_unit="us")
    try:
        for _ in range(5):
            transport.push_fad3_packet(packets.build_next_fad3_packet(20))
        transport.simulate_unexpected_disconnect()
        old = []
        while source.notification_accounting()["pending"]:
            batch = source.read_batch(0)
            assert batch is not None
            old.append(batch)
            assert source.link_diagnostics.reconnect_attempt_count == 0
        assert sum(batch.sample_count for batch in old) == 100
        assert len({batch.clock_epoch_id for batch in old}) == 1
        source.read_batch(0)
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.notification_accounting()["discarded"] == 0
        packets = MockEmgSource(sample_rate_hz=2000, tick_unit="us")
        transport.push_fad3_packet(packets.build_next_fad3_packet(20))
        new = source.read_batch(0)
        assert new.clock_epoch_id != old[0].clock_epoch_id and new.seq_start == 100
    finally:
        source.disconnect()


def test_recovery_during_stable_window_invalidates_stable_rate_claim(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})

    def hook(phase, runner):
        if phase == "stable_stream":
            runner.transport.simulate_unexpected_disconnect()

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=6, restart_seconds=0.1, stop_seconds=0.1,
                    skip_disconnect=True), evidence, phase_hook=hook,
    )
    runner.run()
    stable = next(p for p in evidence.report["phases"] if p["name"] == "stable_stream")
    assert stable["samples"] > 0
    assert stable["stable_rate_window"] is False
    assert "automatic_recovery" in stable["rate_window_invalid_reasons"]
