"""Unit and integration tests for BleakEmgSource (3-platform BLE state machine) and P2-EMG."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from typing import Any

import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg import (
    BleakEmgSource,
    BleConnectionPhase,
    BleConstants,
    BleDeviceConfig,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
    calculate_reconnect_backoff_ms,
)
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.processes import P2EmgRuntime, ProcessSupervisor


class VirtualClock:
    """Deterministic monotonic & wall clock for instant BLE heartbeat and watchdog tests."""

    def __init__(
        self,
        start_mono_ns: int = 1_000_000_000,
        start_wall_ms: int = 1_700_000_000_000,
    ) -> None:
        self.mono_ns = int(start_mono_ns)
        self.wall_ms = int(start_wall_ms)
        self.sleep_calls_s: list[float] = []

    def now_mono_ns(self) -> int:
        return self.mono_ns

    def now_wall_ms(self) -> int:
        return self.wall_ms

    def advance_ms(self, delta_ms: float) -> None:
        delta_ns = int(round(delta_ms * 1_000_000.0))
        self.mono_ns += delta_ns
        self.wall_ms += int(round(delta_ms))

    def sleep(self, seconds: float) -> None:
        self.sleep_calls_s.append(float(seconds))
        self.advance_ms(seconds * 1000.0)


def test_ble_discovery_priority_fade_fadd_name_and_three_platform_ids() -> None:
    """Verify FADE > FADD > device_name discovery ranking and MAC/macOS UUID normalization."""
    candidates = [
        BleDiscoveredDevice(
            device_id="11:22:33:44:55:99",
            name="Unrelated Speaker",
            rssi=-30,
            service_uuids=("0000180a-0000-1000-8000-00805f9b34fb",),
        ),
        BleDiscoveredDevice(
            device_id="aa-bb-cc-dd-ee-03",
            name="Wristband2-NameOnly",
            rssi=-40,
            service_uuids=(),
        ),
        BleDiscoveredDevice(
            device_id="aa-bb-cc-dd-ee-02",
            name="Unknown",
            rssi=-55,
            service_uuids=(BleConstants.SERVICE_UUID_ALTERNATE,),
        ),
        BleDiscoveredDevice(
            device_id="3f2504e0-4f89-11d3-9a0c-0305e82c3301",
            name="Unknown",
            rssi=-70,
            service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
        ),
        BleDiscoveredDevice(
            device_id="aa:bb:cc:dd:ee:01",
            name="wristband2-primary",
            rssi=-60,
            service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
        ),
    ]
    transport = SimulatedBleGattTransport(discovered_devices=candidates)

    for platform_enum, expected_backend in (
        (HostPlatform.LINUX, "bluez"),
        (HostPlatform.WINDOWS, "winrt"),
        (HostPlatform.MACOS, "corebluetooth"),
    ):
        adapter = get_platform_bundle(platform_enum).ble
        assert adapter.backend_name() == expected_backend

        source = BleakEmgSource(
            device_id="3f2504e0-4f89-11d3-9a0c-0305e82c3301"
            if platform_enum == HostPlatform.MACOS
            else "aa-bb-cc-dd-ee-01",
            sample_rate_hz=2000,
            ble_adapter=adapter,
            transport=transport,
        )
        assert source.source_kind == "ble"
        assert source.link_diagnostics.backend_name == expected_backend

        discovered = source.discover_devices(timeout_s=1.0)
        # Unrelated device filtered out; remaining 4 ranked by FADE (RSSI -60, -70) -> FADD -> Name
        assert [d.device_id for d in discovered] == [
            "AA:BB:CC:DD:EE:01",
            "3F2504E0-4F89-11D3-9A0C-0305E82C3301",
            "AA:BB:CC:DD:EE:02",
            "AA:BB:CC:DD:EE:03",
        ]
        assert discovered[0].matched_by_service is True
        assert discovered[1].matched_by_service is True
        assert discovered[2].matched_by_service is True
        assert discovered[3].matched_by_service is False


def test_ble_two_phase_handshake_5s_heartbeat_and_stop_stream_persistent_link() -> None:
    """Verify Phase 1 connect, Phase 2 2000Hz start, 5s cmd=4 heartbeat, and cmd=5 persistence."""
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(battery_level=91, negotiated_mtu=502)
    ble_cfg = BleDeviceConfig(
        sampling_rate=2000,
        time_sync_interval_ms=5_000,
        time_sync_secret="emg_sync",
    )
    source = BleakEmgSource(
        device_id="aa:bb:cc:dd:ee:01",
        sample_rate_hz=2000,
        ble_config=ble_cfg,
        transport=transport,
        clock_fn=clock.now_mono_ns,
        wall_clock_ms_fn=clock.now_wall_ms,
        sleep_fn=clock.sleep,
    )

    # Cannot start stream before Phase 1 connect
    with pytest.raises(RuntimeError, match="before connect"):
        source.start_stream()

    # Phase 1: connect() establishes GATT, subscribes FAD2, reads battery, sends cmd=7
    source.connect()
    assert source.is_connected is True
    assert source.is_streaming is False
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.phase1_ready is True
    assert source.link_diagnostics.phase2_streaming is False
    assert source.link_diagnostics.fad2_subscribed is True
    assert source.link_diagnostics.fad3_subscribed is False
    assert source.link_diagnostics.battery_level == 91
    assert source.link_diagnostics.negotiated_mtu == 502
    assert source.link_diagnostics.cmd7_load_config_sent_count == 1
    assert transport.last_requested_services == (
        BleConstants.SERVICE_UUID_PRIMARY,
        BleConstants.SERVICE_UUID_ALTERNATE,
    )

    # Phase 2: start_stream() sends cmd=8 (sr=2000) -> delay -> cmd=3 -> delay -> subscribes FAD3
    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert source.link_diagnostics.cmd8_config_sent_count == 1
    assert source.link_diagnostics.last_cmd8_sampling_rate == 2000
    assert source.link_diagnostics.cmd3_start_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert [c["cmd"] for c in transport.written_commands] == [7, 8, 3]
    assert transport.written_commands[1]["sr"] == 2000

    # Deliver a 2-segment FAD3 notification packet
    seg0_uv = np.linspace(-100.0, 100.0, 16)
    seg1_uv = np.linspace(-50.0, 150.0, 16)
    transport.push_fad3_segments([(1000, seg0_uv), (1001, seg1_uv)])

    batch1 = source.read_batch(timeout_s=0.01)
    assert batch1 is not None
    assert batch1.source_kind == "ble"
    assert batch1.device_id == "AA:BB:CC:DD:EE:01"
    assert batch1.sample_count == 2
    assert batch1.raw_uv.shape == (2, 16)
    np.testing.assert_allclose(batch1.raw_uv[0], seg0_uv, atol=BleConstants.EMG_UV_SCALE)
    np.testing.assert_allclose(batch1.raw_uv[1], seg1_uv, atol=BleConstants.EMG_UV_SCALE)

    # Advance virtual clock by 5.1s -> read_batch triggers cmd=4 time-sync heartbeat
    clock.advance_ms(5_100)
    transport.push_fad3_segments([(6100, seg0_uv)])
    batch2 = source.read_batch(timeout_s=0.01)
    assert batch2 is not None
    assert source.link_diagnostics.cmd4_heartbeat_sent_count == 1
    assert transport.written_commands[-1]["cmd"] == 4
    assert transport.written_commands[-1]["secret"] == "emg_sync"

    # Stop collection: acknowledge cmd=5, retain the subscription and close sample ingress.
    source.stop_stream()
    assert source.is_streaming is False
    assert source.is_connected is True
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.cmd5_stop_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert not source._accept_fad3
    assert transport.is_connected() is True
    assert transport.disconnect_call_count == 0

    # Restart collection immediately on existing Phase 1 link without reconnecting GATT
    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert transport.connect_call_count == 1
    assert source.link_diagnostics.cmd8_config_sent_count == 2
    assert source.link_diagnostics.cmd3_start_sent_count == 2

    # Full disconnect stops stream and closes GATT link
    source.disconnect()
    assert source.is_streaming is False
    assert source.is_connected is False
    assert source.phase == BleConnectionPhase.IDLE
    assert source.link_diagnostics.cmd5_stop_sent_count == 2
    assert transport.disconnect_call_count == 1


def test_ble_watchdog_stall_and_unexpected_disconnect_auto_reconnect_recovers_phase2() -> None:
    """Verify exponential backoff (2s..30s) and automatic Phase 2 replay on stall or link loss."""
    assert [
        calculate_reconnect_backoff_ms(attempt, base_ms=2_000, max_ms=30_000)
        for attempt in range(1, 7)
    ] == [2_000, 4_000, 8_000, 16_000, 30_000, 30_000]

    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    ble_cfg = BleDeviceConfig(
        sampling_rate=2000,
        stall_timeout_ms=15_000,
        reconnect_backoff_base_ms=2_000,
        reconnect_backoff_max_ms=30_000,
    )
    source = BleakEmgSource(
        device_id="AA:BB:CC:DD:EE:01",
        sample_rate_hz=2000,
        ble_config=ble_cfg,
        transport=transport,
        max_reconnect_attempts=4,
        clock_fn=clock.now_mono_ns,
        wall_clock_ms_fn=clock.now_wall_ms,
        sleep_fn=clock.sleep,
    )

    source.connect()
    source.start_stream()
    transport.push_fad3_segments([(1000, np.zeros(16))])
    assert source.read_batch(timeout_s=0.01) is not None

    # 1. Inject 2 transient connect failures, then advance clock past 15s stall_timeout_ms
    transport.connect_failures_remaining = 2
    clock.advance_ms(15_500)

    # read_batch detects stall -> triggers watchdog -> retries with 2s, 4s (fail), 8s (succeeds!)
    assert source.read_batch(timeout_s=0.01) is None
    diag = source.link_diagnostics
    assert diag.watchdog_trigger_count == 1
    assert diag.reconnect_attempt_count == 3
    assert diag.reconnect_failure_count == 2
    assert diag.reconnect_success_count == 1
    assert diag.reconnect_backoff_delays_ms == [2_000, 4_000, 8_000]
    # Phase 2 was automatically replayed upon reconnect!
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert diag.cmd8_config_sent_count == 2
    assert diag.cmd3_start_sent_count == 2

    # Push packet after watchdog recovery and confirm streaming works immediately
    transport.push_fad3_segments([(2000, np.ones(16) * 25.0)])
    recovered_batch = source.read_batch(timeout_s=0.01)
    assert recovered_batch is not None
    assert recovered_batch.sample_count == 1

    # 2. Simulate unexpected radio link loss callback during active streaming
    transport.simulate_unexpected_disconnect()
    assert diag.unexpected_disconnect_count == 1

    # Next read_batch automatically reconnects Phase 1 + replays Phase 2
    assert source.read_batch(timeout_s=0.01) is None
    assert diag.reconnect_success_count == 2
    assert source.is_connected is True
    assert source.is_streaming is True
    assert diag.cmd8_config_sent_count == 3
    assert diag.cmd3_start_sent_count == 3

    transport.push_fad3_segments([(3000, np.ones(16) * 50.0)])
    post_loss_batch = source.read_batch(timeout_s=0.01)
    assert post_loss_batch is not None
    assert post_loss_batch.sample_count == 1
    source.disconnect()


def test_p2_emg_runtime_2000hz_5min_equivalent_conservation_and_hot_reload() -> None:
    """Verify 5-min 2000Hz equivalent (600,000 samples / 60,000 packets) 0-drop & hot reload."""
    cfg = AppConfig()
    cfg.emg.source_kind = "mock"
    cfg.emg.sample_rate_hz = 2000

    cmd_q: queue.Queue[Any] = queue.Queue()
    status_q: queue.Queue[Any] = queue.Queue()
    data_q: queue.Queue[Any] = queue.Queue(maxsize=4096)

    runtime = P2EmgRuntime(
        config=cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        emg_data_queue=data_q,
        realtime_mock_pacing=False,
        segments_per_packet=10,
    )

    # Start session
    cmd_q.put(
        ControlCommand(
            command_type=ControlCommandType.START_SESSION,
            target_role=ProcessRole.P2_EMG,
            command_id="start-5min",
            payload={"session_id": "stress-2000hz-5min"},
        )
    )
    assert runtime.process_pending_commands() is True
    assert runtime.session_active is True
    assert runtime.source.is_connected is True
    assert runtime.source.is_streaming is True

    total_packets_target = 60_000  # 60,000 packets * 10 samples = 600,000 samples (5 min @ 2000Hz)
    half_packets = 30_000
    consumed_batches = 0
    consumed_samples = 0
    expected_seq = 0

    for _ in range(half_packets):
        batch = runtime.acquire_and_process_once(read_timeout_s=0.0)
        assert batch is not None
        item = data_q.get_nowait()
        assert item.seq_start == expected_seq
        assert item.sample_count == 10
        assert item.filtered_uv is not None
        expected_seq += item.sample_count
        consumed_batches += 1
        consumed_samples += item.sample_count

    # Hot-reload filter config mid-stream at sample 300,000 and verify latency < 200ms
    t_reload_start = time.monotonic()
    cmd_q.put(
        ControlCommand(
            command_type=ControlCommandType.UPDATE_CONFIG,
            target_role=ProcessRole.P2_EMG,
            command_id="hot-reload-mid",
            payload={
                "pipeline_config": {
                    "lowcut_hz": 25.0,
                    "highcut_hz": 420.0,
                    "rectify_mode": "full_wave",
                    "update_strategy": "preserve_zi",
                }
            },
        )
    )
    assert runtime.process_pending_commands() is True
    reload_elapsed_ms = (time.monotonic() - t_reload_start) * 1000.0
    assert reload_elapsed_ms < 200.0
    assert runtime.pipeline.epoch_id == 1
    assert runtime.pipeline.latest_epoch.sample_seq_at_change == 300_000
    assert runtime.pipeline.config.rectify_mode == "full_wave"

    # Run remaining 30,000 packets (second 2.5 minutes at 2000Hz)
    for _ in range(total_packets_target - half_packets):
        batch = runtime.acquire_and_process_once(read_timeout_s=0.0)
        assert batch is not None
        item = data_q.get_nowait()
        assert item.seq_start == expected_seq
        assert item.sample_count == 10
        assert item.filtered_uv is not None
        assert np.all(item.filtered_uv >= 0.0)  # full_wave rectification active!
        expected_seq += item.sample_count
        consumed_batches += 1
        consumed_samples += item.sample_count

    # Stop session -> source stays connected (persistent link)
    cmd_q.put(
        ControlCommand(
            command_type=ControlCommandType.STOP_SESSION,
            target_role=ProcessRole.P2_EMG,
            command_id="stop-5min",
        )
    )
    assert runtime.process_pending_commands() is True
    assert runtime.session_active is False
    assert runtime.source.is_streaming is False
    assert runtime.source.is_connected is True

    runtime.data_accounting.record_get(consumed_batches)
    runtime.sample_accounting.record_get(consumed_samples)

    assert consumed_batches == 60_000
    assert consumed_samples == 600_000
    assert runtime.data_accounting.produced == 60_000
    assert runtime.data_accounting.enqueued == 60_000
    assert runtime.data_accounting.drop_overflow == 0
    assert runtime.data_accounting.is_conserved()
    assert runtime.sample_accounting.produced == 600_000
    assert runtime.sample_accounting.enqueued == 600_000
    assert runtime.sample_accounting.drop_overflow == 0
    assert runtime.sample_accounting.is_conserved()


def test_spawn_p2_emg_process_2000hz_live_streaming_hot_reload_and_clean_exit() -> None:
    """Verify spawned P2-EMG subprocess at 2000Hz over mp.Queue with hot reload and 0 drops."""
    cfg = AppConfig()
    cfg.emg.source_kind = "mock"
    cfg.emg.sample_rate_hz = 2000

    supervisor = ProcessSupervisor(
        config=cfg,
        emg_data_queue_maxsize=8192,
        heartbeat_interval_sec=0.1,
    )
    ready_pids = supervisor.start_all(roles=(ProcessRole.P2_EMG,), timeout_sec=10.0)
    assert ProcessRole.P2_EMG in ready_pids

    # Start 2000Hz session in spawned P2 process
    start_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {"session_id": "spawn-2000hz"},
    )

    started_ev = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and started_ev is None:
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.SESSION_STARTED
                and ev.correlation_id == start_cmd_id
            ):
                started_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if started_ev is None:
            time.sleep(0.01)

    assert started_ev is not None
    assert started_ev.payload["source_kind"] == "mock"
    assert started_ev.payload["sample_rate_hz"] == 2000
    assert started_ev.payload["is_connected"] is True
    assert started_ev.payload["is_streaming"] is True

    # Collect ~0.15s of real-time 2000Hz data before hot-reload
    t_collect1 = time.monotonic() + 0.15
    while time.monotonic() < t_collect1:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    # Hot-update filter config in spawned P2 process and verify <200ms round-trip
    t_update_sent = time.monotonic()
    update_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.UPDATE_CONFIG,
        {
            "pipeline_config": {
                "lowcut_hz": 30.0,
                "highcut_hz": 400.0,
                "rectify_mode": "full_wave",
                "update_strategy": "preserve_zi",
            }
        },
    )
    updated_ev = None
    while time.monotonic() < t_update_sent + 2.0 and updated_ev is None:
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.CONFIG_UPDATED
                and ev.correlation_id == update_cmd_id
            ):
                updated_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if updated_ev is None:
            time.sleep(0.002)

    update_latency_ms = (time.monotonic() - t_update_sent) * 1000.0
    assert updated_ev is not None
    assert update_latency_ms < 200.0
    assert updated_ev.payload["filter_epoch_id"] == 1
    assert updated_ev.payload["latest_epoch"]["config_snapshot"]["rectify_mode"] == "full_wave"

    # Send an invalid filter config (above Nyquist) and verify ERROR event without stream crash
    bad_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.UPDATE_CONFIG,
        {"pipeline_config": {"highcut_hz": 1200.0}},
    )
    error_ev = None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and error_ev is None:
        for ev in supervisor.drain_status_events():
            if ev.event_type == StatusEventType.ERROR and ev.correlation_id == bad_cmd_id:
                error_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if error_ev is None:
            time.sleep(0.005)
    assert error_ev is not None

    # Collect another ~0.15s of real-time 2000Hz data
    t_collect2 = time.monotonic() + 0.15
    while time.monotonic() < t_collect2:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    # Stop session and verify persistent link + 100% queue conservation
    stop_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.STOP_SESSION,
    )
    stopped_ev = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and stopped_ev is None:
        supervisor.drain_emg_batches(retain=True)
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.SESSION_STOPPED
                and ev.correlation_id == stop_cmd_id
            ):
                stopped_ev = ev
        if stopped_ev is None:
            time.sleep(0.005)

    # Drain any final in-flight batches flushed before SESSION_STOPPED
    time.sleep(0.02)
    supervisor.drain_emg_batches(max_items=5000, retain=True)

    assert stopped_ev is not None
    assert stopped_ev.payload["is_connected"] is True
    assert stopped_ev.payload["is_streaming"] is False

    p2_data_acc = stopped_ev.payload["data_accounting"]
    p2_sample_acc = stopped_ev.payload["sample_accounting"]
    assert p2_data_acc["drop_overflow"] == 0
    assert p2_data_acc["produced"] == p2_data_acc["enqueued"]
    assert p2_sample_acc["drop_overflow"] == 0
    assert p2_sample_acc["produced"] == p2_sample_acc["enqueued"]
    assert p2_sample_acc["produced"] >= 400  # >=0.2s at 2000Hz

    assert supervisor.emg_data_accounting.consumed == p2_data_acc["enqueued"]
    assert supervisor.emg_sample_accounting.consumed == p2_sample_acc["enqueued"]

    # Verify contiguous sequence numbers and dual raw_uv + filtered_uv across all drained batches
    expected_seq = 0
    for batch in supervisor.received_emg_batches:
        assert batch.source_kind == "mock"
        assert batch.seq_start == expected_seq
        assert batch.raw_uv.shape == (batch.sample_count, 16)
        assert batch.filtered_uv is not None
        assert batch.filtered_uv.shape == (batch.sample_count, 16)
        assert np.all(np.isfinite(batch.raw_uv))
        assert np.all(np.isfinite(batch.filtered_uv))
        expected_seq = batch.seq_end
    assert expected_seq == p2_sample_acc["enqueued"]

    exit_codes = supervisor.shutdown_all(timeout_sec=5.0)
    assert exit_codes == {ProcessRole.P2_EMG: 0}
    assert mp.active_children() == []
