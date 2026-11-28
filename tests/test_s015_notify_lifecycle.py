"""Exercise the observed third-subscription timeout and command acknowledgements offline."""

from __future__ import annotations

import json
import struct

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource


class NotifyTransport(SimulatedBleGattTransport):
    def __init__(self):
        super().__init__()
        self.subscriptions = 0
        self.unsubscriptions = 0

    def subscribe_fad3(self, callback):
        self.subscriptions += 1
        if self.subscriptions == 3:
            raise TimeoutError()
        super().subscribe_fad3(callback)

    def unsubscribe_fad3(self):
        self.unsubscriptions += 1
        super().unsubscribe_fad3()


def make_source(transport):
    clock = VirtualClock()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(handshake_timeout_ms=100, tick_unit="us"),
    )
    source.connect()
    return source, clock


def test_three_streams_share_subscription_but_stopped_notifications_do_not_accumulate():
    transport = NotifyTransport()
    source, _ = make_source(transport)
    packets = MockEmgSource(tick_unit="us")
    try:
        for _ in range(3):
            source.start_stream()
            transport.push_fad3_packet(packets.build_next_fad3_packet())
            assert source.read_batch(0).sample_count == 10
            source.stop_stream()
            assert source.is_connected and not source.is_streaming
            assert transport.fad3_subscribed
            # A misbehaving/late device still must not grow the idle queue or next session.
            for _ in range(100):
                transport.push_fad3_packet(packets.build_next_fad3_packet())
            assert source.notification_accounting()["pending"] == 0
        assert transport.subscriptions == 1 and transport.unsubscriptions == 0
        assert source.notification_accounting()["inactive"] == 300
        assert source.diagnostics.valid_samples == 30
        source.start_stream()
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert transport.subscriptions == 2
        assert source.link_diagnostics.reconnect_success_count == 1
    finally:
        source.disconnect()


@pytest.mark.parametrize("response", [None, {"ok": 0, "status": "error"},
                                       {"ok": 1, "status": "success", "sr": 500}])
def test_missing_rejected_or_wrong_rate_config_ack_never_starts_sampling(response):
    transport = SimulatedBleGattTransport()
    source, _ = make_source(transport)
    original_write = transport.write_fad1

    def write(payload, **kwargs):
        command = json.loads(payload)
        if command["cmd"] == 8:
            transport.auto_ack_fad2 = False
            original_write(payload, **kwargs)
            transport.auto_ack_fad2 = True
            if response is not None:
                transport._fad2_cb(json.dumps({"cmd": 8, "req": 100, **response}).encode())
        else:
            original_write(payload, **kwargs)

    transport.write_fad1 = write
    try:
        with pytest.raises(RuntimeError, match="cmd=8"):
            source.start_stream()
        assert not source.is_streaming
        assert not any(c["cmd"] == 3 for c in transport.written_commands)
    finally:
        source.disconnect()


def test_load_config_ack_finishes_before_config_write_and_unrelated_acks_are_ignored():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(auto_ack_fad2=False)
    pending = []

    def write(payload, **kwargs):
        command = json.loads(payload)
        assert not pending, "Commands must not overlap a pending application response"
        SimulatedBleGattTransport.write_fad1(transport, payload, **kwargs)
        transport._fad2_cb(b'{"cmd":8,"req":999,"status":"error"}')
        pending.append(command)

    def sleep(seconds):
        clock.sleep(seconds)
        if pending:
            command = pending.pop()
            transport._fad2_cb(json.dumps({"cmd": command["cmd"],
                "req": command.get("req", 4), "status": "success", "ok": 1}).encode())

    transport.write_fad1 = write
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=sleep,
    )
    try:
        source.connect()
        source.start_stream()
        assert not pending and source.is_streaming
        source.stop_stream()
        assert [command["cmd"] for command in pending] == [5]
        assert not source.is_streaming and source.is_connected
    finally:
        source.disconnect()


def test_failed_subscribe_stops_partial_stream_preserves_type_and_drains_raw_evidence(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})
    transport = SimulatedBleGattTransport()
    packets = MockEmgSource(tick_unit="us")

    def fail_subscribe(callback):
        # Bleak installs a callback before the StartNotify method reply; real data can arrive.
        SimulatedBleGattTransport.subscribe_fad3(transport, callback)
        for _ in range(4):
            transport.push_fad3_packet(packets.build_next_fad3_packet())
        raise TimeoutError()

    transport.subscribe_fad3 = fail_subscribe
    runner = LinkAcceptance(
        LinkOptions(device_id="AA:BB:CC:DD:EE:01", tick_unit="us"),
        evidence, transport=transport,
    )
    with pytest.raises(AcceptanceFailure, match="FAD3.*TimeoutError") as error:
        runner.run()
    assert error.value.outcome == "stream_start_failed"
    assert [c["cmd"] for c in transport.written_commands][-1] == 5
    assert evidence.report["link_final"]["notifications"]["pending"] == 0
    assert evidence.report["raw_fad3_capture"]["packet_count"] == 4
    assert evidence.report["cleanup"]["ble"]["disconnected"]
    assert evidence.report["cleanup"]["ble"]["drained_samples"] == 40
    raw = (evidence.path / "fad3-packets.bin").read_bytes()
    assert raw[:8] == b"EMGFAD3\x01"
    assert struct.unpack_from("<QI", raw, 8)[1] == 421


def test_phase2_failure_during_reconnect_does_not_disable_later_auto_reconnect():
    class FailOnce(SimulatedBleGattTransport):
        subscriptions = 0

        def subscribe_fad3(self, callback):
            self.subscriptions += 1
            super().subscribe_fad3(callback)
            if self.subscriptions == 2:
                raise TimeoutError()

    transport = FailOnce()
    source, _ = make_source(transport)
    try:
        source.start_stream()
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert source.is_streaming and source.is_connected
        assert source.link_diagnostics.reconnect_failure_count == 1
        assert not source._manual_disconnect
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert source.link_diagnostics.unexpected_disconnect_count == 2
        assert source.link_diagnostics.reconnect_success_count == 2
    finally:
        source.disconnect()


def test_unacknowledged_stop_keeps_link_without_claiming_device_acknowledgement():
    transport = SimulatedBleGattTransport()
    source, _ = make_source(transport)
    source.start_stream()
    transport.auto_ack_fad2 = False
    try:
        source.stop_stream()
        assert not source.is_streaming and source.is_connected
        assert transport.is_connected()
        assert source.link_diagnostics.command_ack_timeout_count == 0
        assert source.link_diagnostics.stop_response_status == "unconfirmed"
    finally:
        source.disconnect()


def test_disconnect_during_heartbeat_ack_enters_recovery_instead_of_aborting_read():
    transport = SimulatedBleGattTransport()
    source, clock = make_source(transport)
    original_write = transport.write_fad1

    def write(payload, **kwargs):
        if json.loads(payload)["cmd"] == 4:
            transport.auto_ack_fad2 = False
            original_write(payload, **kwargs)
            transport.simulate_unexpected_disconnect()
            transport.auto_ack_fad2 = True
        else:
            original_write(payload, **kwargs)

    transport.write_fad1 = write
    try:
        source.start_stream()
        clock.sleep(5.1)
        source.read_batch(0)
        source.read_batch(0)
        assert source.link_diagnostics.unexpected_disconnect_count == 1
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.is_streaming and source.is_connected
    finally:
        source.disconnect()
