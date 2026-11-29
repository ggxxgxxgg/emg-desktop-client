"""Pluggable real-time EMG preprocessing pipeline with dual-stream preservation and hot reload."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from copy import copy
from typing import Any

import numpy as np
from scipy import signal

from emg_client.emg.contracts import BleConstants, EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig, FilterEpochEvent
from emg_client.emg.stages import (
    BandpassStage,
    EmgStage,
    NormalizeStage,
    NotchStage,
    RectifyStage,
    SosFilterStage,
    fuse_sos_stages,
)


class EmgPipeline:
    """Real-time 16-channel EMG preprocessing pipeline without the 40-section SOS limit.

    Guarantees:
    - Mathematical equivalence (< 1e-10 double precision) with Android `libemg_filter.so`
      at default 1000 Hz settings;
    - Dynamic sample-rate linkage across 1000..2000 Hz with Nyquist safety enforcement;
    - 100% preservation of unfiltered `EmgBatch.raw_uv` (zero warmup sample dropping);
    - Sub-millisecond batch hot-reload (`update_config`) with `FilterEpochEvent` audit trail.
    """

    def __init__(
        self,
        config: EmgPipelineConfig | None = None,
        *,
        extra_stages: Sequence[EmgStage] = (),
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
        clock_fn: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if num_channels <= 0:
            raise ValueError(f"num_channels must be > 0, got {num_channels}")
        self._num_channels = int(num_channels)
        self._clock_fn = clock_fn
        self._config: EmgPipelineConfig = config if config is not None else EmgPipelineConfig()
        if not isinstance(self._config, EmgPipelineConfig):
            raise ValueError(f"config must be an EmgPipelineConfig, got {self._config!r}")

        self._extra_stages: list[EmgStage] = list(extra_stages)
        for stage in self._extra_stages:
            if not isinstance(stage, EmgStage):
                raise ValueError(f"extra_stages items must subclass EmgStage, got {stage!r}")
            if stage.num_channels != self._num_channels:
                raise ValueError(
                    f"Stage {stage.name!r} num_channels={stage.num_channels} "
                    f"!= {self._num_channels}"
                )

        (
            self._bandpass_stage,
            self._notch_stage,
            self._rectify_stage,
            self._normalize_stage,
            self._full_sos,
            self._full_zi,
        ) = self._build_pipeline_components(self._config, preserve_from=None)

        self._warmup_remaining: int = int(self._config.warmup_samples)
        self._total_samples_processed: int = 0
        self._last_sample_seq: int = 0
        self._last_process_time_ms: float = 0.0
        self._max_process_time_ms: float = 0.0

        self._epoch_id: int = 0
        initial_event = FilterEpochEvent(
            epoch_id=0,
            applied_mono_ns=self._clock_fn(),
            sample_seq_at_change=0,
            config_snapshot=self._config.to_dict(),
            total_sos_sections=int(self._full_sos.shape[0]),
            warmup_samples=self._config.warmup_samples,
        )
        self._epoch_history: list[FilterEpochEvent] = [initial_event]

    def _build_pipeline_components(
        self,
        cfg: EmgPipelineConfig,
        *,
        preserve_from: tuple[BandpassStage, NotchStage, RectifyStage, NormalizeStage] | None,
    ) -> tuple[BandpassStage, NotchStage, RectifyStage, NormalizeStage, np.ndarray, np.ndarray]:
        previous_cfg = getattr(self, "_config", None)
        bp_keys = ("fs", "enable_bandpass", "lowcut_hz", "highcut_hz", "bandpass_order")
        notch_keys = ("fs", "notch_strategy", "notch_freq_hz", "notch_width_mode",
                      "notch_bandwidth_hz", "notch_q", "notch_order", "notch_ripple_db",
                      "highcut_hz", "nyquist_margin_hz", "comb_max_freq_hz")

        def unchanged(keys: tuple[str, ...]) -> bool:
            return previous_cfg is not None and all(
                getattr(previous_cfg, key) == getattr(cfg, key) for key in keys)

        if hasattr(self, "_bandpass_stage") and unchanged(bp_keys):
            bp_stage = copy(self._bandpass_stage)
            SosFilterStage.__init__(bp_stage, bp_stage.name, bp_stage.sos,
                                   enabled=bp_stage.enabled, num_channels=self._num_channels)
        else:
            bp_stage = BandpassStage.from_config(cfg, num_channels=self._num_channels)
        if hasattr(self, "_notch_stage") and unchanged(notch_keys):
            notch_stage = copy(self._notch_stage)
            SosFilterStage.__init__(notch_stage, notch_stage.name, notch_stage.sos,
                                   enabled=notch_stage.enabled, num_channels=self._num_channels)
        else:
            notch_stage = NotchStage.from_config(cfg, num_channels=self._num_channels)
        rectify_stage = RectifyStage.from_config(cfg, num_channels=self._num_channels)
        normalize_stage = NormalizeStage.from_config(cfg, num_channels=self._num_channels)

        if preserve_from is not None:
            old_bp, old_notch, old_rectify, old_normalize = preserve_from
            bp_stage.migrate_state_from(old_bp)
            notch_stage.migrate_state_from(old_notch)
            rectify_stage.migrate_state_from(old_rectify)
            normalize_stage.migrate_state_from(old_normalize)

        full_sos = fuse_sos_stages((bp_stage, notch_stage))
        full_zi = np.zeros(
            (full_sos.shape[0], 2, self._num_channels),
            dtype=np.float64,
        )

        cursor = 0
        if bp_stage.enabled and bp_stage.num_sections > 0:
            end = cursor + bp_stage.num_sections
            full_zi[cursor:end, :, :] = bp_stage.zi
            bp_stage.bind_zi_view(full_zi[cursor:end, :, :])
            cursor = end

        if notch_stage.enabled and notch_stage.num_sections > 0:
            end = cursor + notch_stage.num_sections
            full_zi[cursor:end, :, :] = notch_stage.zi
            notch_stage.bind_zi_view(full_zi[cursor:end, :, :])
            cursor = end

        return bp_stage, notch_stage, rectify_stage, normalize_stage, full_sos, full_zi

    @property
    def config(self) -> EmgPipelineConfig:
        return self._config

    @property
    def num_channels(self) -> int:
        return self._num_channels

    @property
    def bandpass_stage(self) -> BandpassStage:
        return self._bandpass_stage

    @property
    def notch_stage(self) -> NotchStage:
        return self._notch_stage

    @property
    def rectify_stage(self) -> RectifyStage:
        return self._rectify_stage

    @property
    def normalize_stage(self) -> NormalizeStage:
        return self._normalize_stage

    @property
    def extra_stages(self) -> tuple[EmgStage, ...]:
        return tuple(self._extra_stages)

    @property
    def stages(self) -> tuple[EmgStage, ...]:
        return (
            self._bandpass_stage,
            self._notch_stage,
            self._rectify_stage,
            self._normalize_stage,
            *self._extra_stages,
        )

    @property
    def full_sos(self) -> np.ndarray:
        return self._full_sos

    @property
    def full_zi(self) -> np.ndarray:
        return self._full_zi

    @property
    def total_sos_sections(self) -> int:
        return int(self._full_sos.shape[0])

    @property
    def warmup_remaining(self) -> int:
        return self._warmup_remaining

    @property
    def is_warming_up(self) -> bool:
        return self._warmup_remaining > 0

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def epoch_history(self) -> tuple[FilterEpochEvent, ...]:
        return tuple(self._epoch_history)

    @property
    def latest_epoch(self) -> FilterEpochEvent:
        return self._epoch_history[-1]

    @property
    def total_samples_processed(self) -> int:
        return self._total_samples_processed

    @property
    def last_process_time_ms(self) -> float:
        return self._last_process_time_ms

    @property
    def max_process_time_ms(self) -> float:
        return self._max_process_time_ms

    def register_stage(self, stage: EmgStage) -> None:
        """Append a custom `EmgStage` to the post-SOS preprocessing chain."""
        if not isinstance(stage, EmgStage):
            raise ValueError(f"stage must subclass EmgStage, got {stage!r}")
        if stage.num_channels != self._num_channels:
            raise ValueError(
                f"Stage {stage.name!r} num_channels={stage.num_channels} != {self._num_channels}"
            )
        self._extra_stages.append(stage)

    def reset(self) -> None:
        """Reset all filter states (`zi` and sliding buffers) and restore warmup counter."""
        self._full_zi.fill(0.0)
        for stage in self.stages:
            stage.reset()
        self._warmup_remaining = int(self._config.warmup_samples)

    def update_config(
        self,
        new_config: EmgPipelineConfig | dict[str, Any],
    ) -> FilterEpochEvent:
        """Hot-reload preprocessing configuration without dropping samples or corrupting state.

        If `new_config` fails validation, raises `ValueError` while keeping the current
        pipeline configuration and internal `zi` state completely intact.
        """
        if isinstance(new_config, dict):
            validated = EmgPipelineConfig.from_dict(new_config)
        elif isinstance(new_config, EmgPipelineConfig):
            validated = new_config
        else:
            raise ValueError(
                f"new_config must be an EmgPipelineConfig or dict, got {new_config!r}"
            )

        preserve_source: tuple[BandpassStage, NotchStage, RectifyStage, NormalizeStage] | None = (
            (
                self._bandpass_stage,
                self._notch_stage,
                self._rectify_stage,
                self._normalize_stage,
            )
            if validated.update_strategy in ("preserve_zi", "warm_start")
            else None
        )

        (
            new_bp,
            new_notch,
            new_rectify,
            new_normalize,
            new_full_sos,
            new_full_zi,
        ) = self._build_pipeline_components(validated, preserve_from=preserve_source)

        if validated.update_strategy == "reset":
            for extra_stage in self._extra_stages:
                extra_stage.reset()

        self._config = validated
        self._bandpass_stage = new_bp
        self._notch_stage = new_notch
        self._rectify_stage = new_rectify
        self._normalize_stage = new_normalize
        self._full_sos = new_full_sos
        self._full_zi = new_full_zi
        self._warmup_remaining = int(validated.warmup_samples)

        self._epoch_id += 1
        event = FilterEpochEvent(
            epoch_id=self._epoch_id,
            applied_mono_ns=self._clock_fn(),
            sample_seq_at_change=self._last_sample_seq,
            config_snapshot=validated.to_dict(),
            total_sos_sections=int(new_full_sos.shape[0]),
            warmup_samples=validated.warmup_samples,
        )
        self._epoch_history.append(event)
        return event

    def sync_sample_rate(
        self,
        sample_rate_hz: float | int,
        *,
        clamp_highcut: bool = True,
    ) -> FilterEpochEvent | None:
        """Dynamically synchronize pipeline `fs` with device sample rate (1000..2000Hz)."""
        target_fs = float(sample_rate_hz)
        if target_fs == self._config.fs:
            return None
        updated_cfg = self._config.with_sample_rate(target_fs, clamp_highcut=clamp_highcut)
        return self.update_config(updated_cfg)

    def _transform_2d(self, raw_2d: np.ndarray) -> np.ndarray:
        n_samples = raw_2d.shape[0]
        if n_samples == 0:
            return np.empty((0, self._num_channels), dtype=np.float64)

        if self._full_sos.shape[0] > 0:
            working, next_zi = signal.sosfilt(
                self._full_sos,
                raw_2d,
                axis=0,
                zi=self._full_zi,
            )
            self._full_zi[...] = next_zi
            working = np.asarray(working, dtype=np.float64)
        else:
            working = raw_2d.copy()

        if self._rectify_stage.enabled:
            working = self._rectify_stage.process_chunk(working)

        if self._normalize_stage.enabled:
            working = self._normalize_stage.process_chunk(working)

        for extra_stage in self._extra_stages:
            if extra_stage.enabled:
                working = extra_stage.process_chunk(working)

        return working

    def process_array(self, raw_uv: np.ndarray) -> np.ndarray:
        """Filter a `(N, num_channels)` or `(num_channels,)` array and return `filtered_uv`."""
        start_ns = self._clock_fn()
        arr = np.asarray(raw_uv, dtype=np.float64)
        single_sample = False
        if arr.ndim == 1:
            if arr.shape != (self._num_channels,):
                raise ValueError(
                    f"1D raw_uv must have shape ({self._num_channels},), got {arr.shape}"
                )
            arr_2d = arr[np.newaxis, :]
            single_sample = True
        elif arr.ndim == 2 and arr.shape[1] == self._num_channels:
            arr_2d = arr
        else:
            raise ValueError(
                f"raw_uv must have shape (N, {self._num_channels}) or ({self._num_channels},), "
                f"got {arr.shape}"
            )

        n_samples = int(arr_2d.shape[0])
        filtered_2d = self._transform_2d(arr_2d)

        self._warmup_remaining = max(0, self._warmup_remaining - n_samples)
        self._total_samples_processed += n_samples
        self._last_sample_seq += n_samples

        elapsed_ms = max(0.0, (self._clock_fn() - start_ns) / 1_000_000.0)
        self._last_process_time_ms = elapsed_ms
        if elapsed_ms > self._max_process_time_ms:
            self._max_process_time_ms = elapsed_ms

        return filtered_2d[0] if single_sample else filtered_2d

    def process_batch(self, batch: EmgBatch) -> EmgBatch:
        """Process an `EmgBatch`, preserving 100% of `raw_uv` and populating `filtered_uv`."""
        start_ns = self._clock_fn()
        if batch.raw_uv.shape[1] != self._num_channels:
            raise ValueError(
                f"Batch channel count {batch.raw_uv.shape[1]} != pipeline {self._num_channels}"
            )

        n_samples = batch.sample_count
        filtered_uv = np.asarray(self._transform_2d(batch.raw_uv), dtype=np.float64)
        if filtered_uv.shape != batch.raw_uv.shape:
            raise ValueError(f"filtered_uv shape {filtered_uv.shape} != {batch.raw_uv.shape}")

        self._warmup_remaining = max(0, self._warmup_remaining - n_samples)
        self._total_samples_processed += n_samples
        self._last_sample_seq = max(self._last_sample_seq, batch.seq_end)

        elapsed_ms = max(0.0, (self._clock_fn() - start_ns) / 1_000_000.0)
        self._last_process_time_ms = elapsed_ms
        if elapsed_ms > self._max_process_time_ms:
            self._max_process_time_ms = elapsed_ms

        return EmgBatch(
            source_kind=batch.source_kind,
            device_id=batch.device_id,
            seq_start=batch.seq_start,
            t_host_mono_ns=batch.t_host_mono_ns,
            t_device_s=batch.t_device_s,
            raw_uv=batch.raw_uv,
            tick_ms=batch.tick_ms,
            filtered_uv=filtered_uv,
            tick_raw=batch.tick_raw, tick_unit=batch.tick_unit, clock_epoch_id=batch.clock_epoch_id,
            t_stream_s=batch.t_stream_s, _trusted=True,
        )
