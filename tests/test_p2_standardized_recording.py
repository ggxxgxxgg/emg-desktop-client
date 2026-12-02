"""Session locks, source-arrival clocks and FIR/filter boundaries through P2 commands."""

import queue
from dataclasses import replace

import numpy as np
import pytest

from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_IIR_INTERP_INFLUENCED,
    BIT_RATE_DEGRADED,
    ResamplingQualityAccumulator,
)
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.p2_emg import P2EmgRuntime


def command(runtime, kind, payload=None):
    runtime.handle_command(ControlCommand(kind, ProcessRole.P2_EMG, kind.value, payload or {}))
    return runtime._status_queue.get_nowait()


def runtime_for(config=None, **kwargs):
    return P2EmgRuntime(config or AppConfig(), queue.Queue(), queue.Queue(),
                        emg_data_queue=queue.Queue(), realtime_mock_pacing=False, **kwargs)


def raw(times_ms, epoch, seq, *, arrivals=None):
    times = np.asarray(times_ms) / 1000
    host = np.asarray(arrivals) if arrivals is not None else np.rint(times * 1e9)
    uv = np.full((len(times), 16), 10.0 + 50 * epoch)
    return EmgBatch("mock", "mock:p2", seq, host, times, uv, tick_unit="us", clock_epoch_id=epoch)


@pytest.mark.parametrize("payload", [
    {"sample_rate_hz": 2000}, {"resampler.enabled": False}, {"target_sample_rate_hz": 550},
    {"resampler": {"n_half": 10}}, {"emg_config": {"resampler": {"max_interp_gap_ms": 3}}},
    {"config": AppConfig(emg=EmgConfig(source_kind="ble")).to_dict()},
    {"pipeline_config": {"fs": 1000}}, {"fs": 1000}, {"emg_config": {"bluez_adapter": "hci2"}},
    {"fs": 1000, "pipeline_config": {"rectify_mode": "full_wave"}},
    {"pipeline_config": {"lowcut_hz": 222}},
])
def test_rejected_update_preserves_pending_raw_filter_and_session(payload):
    runtime = runtime_for(micro_batch_seconds=5)
    command(runtime, ControlCommandType.START_SESSION)
    runtime.acquire_and_process_once(0)
    original = runtime.config.to_dict()
    event = command(runtime, ControlCommandType.UPDATE_CONFIG, payload)
    assert event.event_type == StatusEventType.ERROR
    assert runtime.config.to_dict() == original
    assert runtime.pipeline.epoch_id == runtime.pipeline.total_samples_processed == 0
    assert runtime.build_telemetry_payload()["pending_micro_batch_samples"] == 10
    assert runtime.session_active and runtime._emg_data_queue.empty()
    for kind in (ControlCommandType.START_SESSION, ControlCommandType.CONFIGURE_DEVICE):
        event = command(runtime, kind, {"connect": False})
        assert event.event_type == StatusEventType.ERROR
        assert runtime.session_active and runtime._emg_data_queue.empty()
    command(runtime, ControlCommandType.STOP_SESSION)


def test_prestart_acquisition_update_applies_to_source_and_new_session():
    runtime = runtime_for()
    update = command(runtime, ControlCommandType.UPDATE_CONFIG, {
        "sample_rate_hz": 2000, "resampler.target_sample_rate_hz": 1000,
    })
    assert update.event_type == StatusEventType.CONFIG_UPDATED
    start = command(runtime, ControlCommandType.START_SESSION)
    assert start.payload["sample_rate_hz"] == 2000
    assert start.payload["filter_epoch_id"] == 0
    assert start.payload["filter_epochs"][0]["config_snapshot"]["fs"] == 1000
    assert start.payload["resampling_quality"]["target_sample_rate_hz"] == 1000
    command(runtime, ControlCommandType.STOP_SESSION)


@pytest.mark.parametrize("wrapper", ["config", "emg_config", "pipeline_config", "flat"])
def test_filter_only_commands_use_next_output_row_and_reset_session_audit(wrapper):
    runtime = runtime_for()
    command(runtime, ControlCommandType.START_SESSION)
    for _ in range(10):
        runtime.acquire_and_process_once(0)
    before = runtime.pipeline.total_samples_processed
    assert 0 < before < 50
    cfg = replace(runtime.config.emg, rectify_mode="full_wave")
    payload = {
        "config": {"config": AppConfig(emg=cfg).to_dict()},
        "emg_config": {"emg_config": cfg},
        "pipeline_config": {"pipeline_config": EmgPipelineConfig.from_emg_config(
            cfg, effective_rate=True,
        ).to_dict()},
        "flat": {"rectify_mode": "full_wave"},
    }[wrapper]
    event = command(runtime, ControlCommandType.UPDATE_CONFIG, payload)
    assert event.event_type == StatusEventType.CONFIG_UPDATED
    assert event.payload["latest_epoch"]["sample_seq_at_change"] == before
    stopped = command(runtime, ControlCommandType.STOP_SESSION)
    assert stopped.payload["standardized_rows"] == 50
    tail = list(runtime._emg_data_queue.queue)[-1]
    assert tail.raw_batch is None and tail.standardized_batch.seq_start == before
    assert np.all(tail.standardized_batch.sample_status & BIT_FILTER_WARMUP)
    started = command(runtime, ControlCommandType.START_SESSION)
    assert started.payload["total_samples_processed"] == started.payload["filter_epoch_id"] == 0
    assert started.payload["resampling_quality"]["raw_samples_received"] == 0
    assert started.payload["resampling_quality"]["instant_rate_hz"] is None
    runtime.acquire_and_process_once(0)
    closed = command(runtime, ControlCommandType.SHUTDOWN)
    assert closed.event_type == StatusEventType.SESSION_STOPPED
    assert closed.payload["standardized_rows"] == 55
    assert list(runtime._emg_data_queue.queue)[-1].standardized_batch.seq_start == 0


def test_mixed_epoch_output_final_status_and_shm_share_grid():
    owner = EmgWaveformShmWriter.create(1024)
    reader = EmgWaveformShmReader(owner.spec)
    runtime = runtime_for(emg_waveform_spec=owner.spec)
    command(runtime, ControlCommandType.START_SESSION)
    try:
        first = np.r_[np.arange(96), np.arange(100, 200), np.arange(225, 324)]
        second = np.arange(600, 800)
        runtime._process_raw_batch(raw(first, 0, 0))
        runtime._process_raw_batch(raw(second, 1, len(first)))
        stopped = command(runtime, ControlCommandType.STOP_SESSION)
        packets = list(runtime._emg_data_queue.queue)
        recorded = [p.standardized_batch for p in packets if p.standardized_batch is not None]
        assert [s.clock_epoch_id for s in recorded] == [0, 0, 1, 1]
        raw_starts = [p.raw_batch.seq_start for p in packets if p.raw_batch is not None]
        assert raw_starts == [0, len(first)]
        np.testing.assert_allclose(np.concatenate([b.t_stream_s for b in recorded]),
                                   np.r_[np.arange(0, 324, 2), second[::2]] / 1000)
        status = np.concatenate([s.sample_status for s in recorded])
        assert status.size == stopped.payload["standardized_rows"] == 262
        assert np.count_nonzero(status & BIT_AFTER_EPOCH_BREAK) == 1
        assert np.any(status & BIT_IIR_INTERP_INFLUENCED) and np.any(status & BIT_DROPOUT_FILL)
        assert np.any(status & BIT_DIRECT_INTERPOLATED)
        values = np.vstack([s.filtered_uv for s in recorded])
        assert not values[status & BIT_DROPOUT_FILL != 0].any()
        final = ResamplingQualityAccumulator()
        final.observe_status(status)
        metrics = stopped.payload["resampling_quality"]
        assert metrics["sample_status_counts"] == final.snapshot()["sample_status_counts"]
        assert metrics["raw_samples_received"] == len(first) + len(second)
        assert metrics["clock_epoch_breaks"] == metrics["dropout_interval_count"] == 1
        shown = [batch for batch, _ in reader.read(max_batches=32)]
        assert all(batch.sample_rate_hz == 500 for batch in shown)
        np.testing.assert_array_equal(np.concatenate([b.sample_status for b in shown]), status)
        np.testing.assert_array_equal(np.vstack([b.filtered_uv for b in shown]), values)
        offset = 0
        for batch in recorded:
            assert batch.seq_start == offset
            offset += batch.sample_count
    finally:
        command(runtime, ControlCommandType.SHUTDOWN)
        reader.close()
        owner.close()


def test_merged_arrival_timestamps_drive_rate_bits_and_passthrough_gap_reset():
    emg = EmgConfig(resampler=EmgResamplerConfig(enabled=False), warmup_seconds=.002)
    runtime = runtime_for(AppConfig(emg=emg))
    command(runtime, ControlCommandType.START_SESSION)
    # 1000 nominal device rows/s. Host notifications slow to 20 rows per 100 ms.
    host = np.repeat(np.r_[np.arange(0, 500, 20), np.arange(500, 1600, 100)], 20) * 1_000_000
    t = np.arange(len(host))
    t[600:] += 15
    runtime._process_raw_batch(raw(t, 0, 0, arrivals=host))
    stopped = command(runtime, ControlCommandType.STOP_SESSION)
    metrics = stopped.payload["resampling_quality"]
    assert metrics["instant_rate_hz"] == 200
    standard = runtime._emg_data_queue.get_nowait().standardized_batch
    assert not np.any(standard.sample_status[:500] & BIT_RATE_DEGRADED)
    assert np.all(standard.sample_status[-20:] & BIT_RATE_DEGRADED)
    assert np.all(standard.sample_status[600:602] & BIT_FILTER_WARMUP)
    assert not np.any(standard.sample_status[602:] & BIT_FILTER_WARMUP)
    np.testing.assert_array_equal(standard.t_stream_s, t / 1000)


def test_full_recording_queue_marks_incomplete_even_if_only_fir_tail_dropped():
    runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue(),
                           emg_data_queue=queue.Queue(maxsize=1), realtime_mock_pacing=False)
    command(runtime, ControlCommandType.START_SESSION)
    runtime.acquire_and_process_once(0)
    final = command(runtime, ControlCommandType.STOP_SESSION).payload
    assert final["sample_accounting"]["drop_overflow"] == 0
    assert final["standardized_accounting"]["drop_overflow"] == 5
    assert final["session_success"] is False
    runtime._emg_data_queue.get_nowait()
    command(runtime, ControlCommandType.START_SESSION)
    assert command(runtime, ControlCommandType.STOP_SESSION).payload["session_success"]
