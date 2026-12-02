"""Session-local raw arrival measurement and standardized EMG recording stream."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from emg_client.config.models import EmgConfig
from emg_client.emg.contracts import EmgBatch, EmgResampledBatch, EmgStandardizedBatch
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import ResamplingQualityAccumulator
from emg_client.emg.rate_audit import DeviceWindowRates
from emg_client.emg.resampler import (
    GridPolyphaseResampler,
    PassthroughResampler,
    SlidingRateMonitor,
)


class EmgRecordingStream:
    def __init__(self, emg: EmgConfig, hardware_rate: int, pipeline: EmgPipeline) -> None:
        config = emg.resampler
        self.resampler = (
            GridPolyphaseResampler(hardware_rate, config) if config.enabled else
            PassthroughResampler(hardware_rate, filter_reset_gap_ms=config.filter_reset_gap_ms)
        )
        self.pipeline = pipeline
        self.rate = SlidingRateMonitor(
            self.resampler.target_sample_rate_hz, window_seconds=emg.rate_window_seconds,
        )
        self.device_rates = DeviceWindowRates(
            self.rate.target_sample_rate_hz, emg.rate_window_seconds,
        )
        self.quality = ResamplingQualityAccumulator()

    def push(self, raw: EmgBatch) -> EmgResampledBatch | None:
        # A micro-batch may contain several notifications. Arrival times belong to
        # the source, including during offline replay and after the radio has stopped.
        arrivals = raw.t_host_mono_ns
        if arrivals[0] == arrivals[-1]:
            degraded = self.rate.observe(int(arrivals[0]) / 1e9, raw.sample_count)
        else:
            boundaries = np.flatnonzero(arrivals[1:] != arrivals[:-1]) + 1
            degraded = np.empty(raw.sample_count, dtype=np.bool_)
            start = 0
            for stop in [*boundaries.tolist(), raw.sample_count]:
                degraded[start:stop] = self.rate.observe(int(arrivals[start]) / 1e9, stop - start)
                start = stop
        output = self.resampler.push(raw, rate_degraded=degraded)
        self.device_rates.observe(raw.t_stream_s, raw.clock_epoch_id)
        return output

    def filter(self, batch: EmgResampledBatch) -> Iterator[EmgStandardizedBatch]:
        filtered, status = self.pipeline.process_segmented_batch(
            batch.resampled_uv, batch.status_mask, reset_before_indices=batch.reset_before_indices,
        )
        self.quality.observe_status(status)
        config = self.pipeline.config
        has_filter = (self.pipeline.total_sos_sections or config.rectify_mode != "none"
                      or config.normalize_mode != "none" or self.pipeline.extra_stages)
        epochs = batch.clock_epoch_ids
        boundaries = np.flatnonzero(epochs[1:] != epochs[:-1]) + 1
        start = 0
        for stop in [*boundaries.tolist(), batch.sample_count]:
            yield EmgStandardizedBatch(
                source_kind=batch.source_kind, device_id=batch.device_id,
                seq_start=batch.seq_start + start, clock_epoch_id=int(epochs[start]),
                sample_rate_hz=batch.sample_rate_hz, t_stream_s=batch.t_stream_s[start:stop],
                resampled_uv=batch.resampled_uv[start:stop],
                filtered_uv=filtered[start:stop] if has_filter else None,
                sample_status=status[start:stop],
            )
            start = stop

    def quality_snapshot(self) -> dict[str, Any]:
        snapshot = self.resampler.quality_snapshot()
        final = self.quality.snapshot()
        for key in ("sample_status_counts", "sample_status_ratios"):
            snapshot[key] = final[key]
        group_delay = self.pipeline.iir_group_delay_ms_by_frequency_hz
        snapshot["delay_calibration_ms"].update({
            "filter_epoch_id": self.pipeline.epoch_id,
            "iir_group_delay_ms_by_frequency_hz": group_delay.copy(),
        })
        return {**snapshot, **self.rate.snapshot(), "instant_rate_hz": self.rate.rate_hz,
                "device_window_rates": self.device_rates.snapshot()}

    def live_quality_snapshot(self, arrival_rate: float | None) -> dict[str, Any]:
        return {
            "hardware_sample_rate_hz": self.resampler.hardware_sample_rate_hz,
            "target_sample_rate_hz": self.resampler.target_sample_rate_hz,
            "rate_window_seconds": self.rate.window_seconds,
            "instant_rate_hz": arrival_rate,
            "standardized_samples_written": self.quality.standardized_samples_written,
            "sample_status_ratios": self.quality.snapshot()["sample_status_ratios"],
        }
