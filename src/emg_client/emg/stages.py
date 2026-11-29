"""Pluggable real-time EMG preprocessing stages (Bandpass, Notch, Rectify, Normalize)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from scipy import signal

from emg_client.emg.contracts import BleConstants
from emg_client.emg.filter_config import (
    EmgPipelineConfig,
    NormalizeMode,
    NotchStrategy,
    NotchWidthMode,
    RectifyMode,
)


def _validate_chunk_2d(chunk_uv: np.ndarray, num_channels: int) -> np.ndarray:
    arr = np.asarray(chunk_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != num_channels:
        raise ValueError(
            f"Expected EMG chunk of shape (N, {num_channels}), got {arr.shape}"
        )
    return arr


class EmgStage(ABC):
    """Abstract base class for a pluggable real-time EMG preprocessing stage."""

    def __init__(
        self,
        name: str,
        *,
        enabled: bool = True,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        if num_channels <= 0:
            raise ValueError(f"num_channels must be > 0, got {num_channels}")
        self._name = str(name)
        self._enabled = bool(enabled)
        self._num_channels = int(num_channels)

    @property
    def name(self) -> str:
        return self._name

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def num_channels(self) -> int:
        return self._num_channels

    @abstractmethod
    def reset(self) -> None:
        """Reset internal streaming state (filter delay lines or sliding buffers) to zero."""

    def migrate_state_from(self, previous: EmgStage) -> None:
        """Migrate streaming state from `previous` stage during warm-start hot reload."""
        _ = previous

    @abstractmethod
    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        """Transform a batch of shape `(N, num_channels)` and return a `float64` array."""


class SosFilterStage(EmgStage):
    """Base class for IIR Second-Order Sections (SOS) filter stages with per-channel `zi`."""

    def __init__(
        self,
        name: str,
        sos: np.ndarray,
        *,
        enabled: bool = True,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        super().__init__(name, enabled=enabled, num_channels=num_channels)
        sos_arr = np.asarray(sos, dtype=np.float64)
        if sos_arr.size == 0:
            sos_arr = np.empty((0, 6), dtype=np.float64)
        elif sos_arr.ndim != 2 or sos_arr.shape[1] != 6:
            raise ValueError(f"SOS matrix must have shape (n_sections, 6), got {sos_arr.shape}")
        self._sos: np.ndarray = np.ascontiguousarray(sos_arr, dtype=np.float64)
        self._zi: np.ndarray = np.zeros(
            (self._sos.shape[0], 2, self._num_channels),
            dtype=np.float64,
        )

    @property
    def sos(self) -> np.ndarray:
        return self._sos

    @property
    def zi(self) -> np.ndarray:
        return self._zi

    @property
    def num_sections(self) -> int:
        return int(self._sos.shape[0])

    def bind_zi_view(self, zi_view: np.ndarray) -> None:
        """Bind `self._zi` to a slice view of a fused pipeline `full_zi` array."""
        expected_shape = (self.num_sections, 2, self._num_channels)
        if zi_view.shape != expected_shape:
            raise ValueError(f"zi_view shape {zi_view.shape} != expected {expected_shape}")
        self._zi = zi_view

    def reset(self) -> None:
        self._zi.fill(0.0)

    def migrate_state_from(self, previous: EmgStage) -> None:
        if not isinstance(previous, SosFilterStage):
            return
        if previous.num_channels != self._num_channels:
            return
        common_sections = min(self.num_sections, previous.num_sections)
        self._zi.fill(0.0)
        if common_sections > 0:
            self._zi[:common_sections, :, :] = previous.zi[:common_sections, :, :]

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        arr = _validate_chunk_2d(chunk_uv, self._num_channels)
        if not self._enabled or self.num_sections == 0 or arr.shape[0] == 0:
            return arr.copy()
        filtered, next_zi = signal.sosfilt(self._sos, arr, axis=0, zi=self._zi)
        self._zi[...] = next_zi
        return np.asarray(filtered, dtype=np.float64)


class BandpassStage(SosFilterStage):
    """Butterworth bandpass stage aligned with Android `design_butterworth_bandpass`."""

    def __init__(
        self,
        *,
        fs: float = 1000.0,
        lowcut_hz: float = 20.0,
        highcut_hz: float = 450.0,
        order: int = 4,
        enabled: bool = True,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        self._fs = float(fs)
        self._lowcut_hz = float(lowcut_hz)
        self._highcut_hz = float(highcut_hz)
        self._order = int(order)

        if enabled:
            sos = signal.butter(
                self._order,
                [self._lowcut_hz, self._highcut_hz],
                btype="bandpass",
                output="sos",
                fs=self._fs,
            )
        else:
            sos = np.empty((0, 6), dtype=np.float64)

        super().__init__(
            "bandpass",
            sos,
            enabled=enabled,
            num_channels=num_channels,
        )

    @property
    def fs(self) -> float:
        return self._fs

    @property
    def lowcut_hz(self) -> float:
        return self._lowcut_hz

    @property
    def highcut_hz(self) -> float:
        return self._highcut_hz

    @property
    def order(self) -> int:
        return self._order

    @classmethod
    def from_config(
        cls,
        config: EmgPipelineConfig,
        *,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> BandpassStage:
        return cls(
            fs=config.fs,
            lowcut_hz=config.lowcut_hz,
            highcut_hz=config.highcut_hz,
            order=config.bandpass_order,
            enabled=config.enable_bandpass,
            num_channels=num_channels,
        )


class NotchStage(SosFilterStage):
    """Chebyshev-I bandstop notch stage (`none` / `single` / `comb`) with no 40-section limit."""

    def __init__(
        self,
        *,
        fs: float = 1000.0,
        strategy: NotchStrategy = "comb",
        freq_hz: float = 50.0,
        width_mode: NotchWidthMode = "bandwidth",
        bandwidth_hz: float = 4.0,
        q_factor: float = 12.5,
        order: int = 4,
        ripple_db: float = 1.0,
        highcut_hz: float = 450.0,
        nyquist_margin_hz: float = 5.0,
        comb_max_freq_hz: float | None = None,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        self._fs = float(fs)
        self._strategy: NotchStrategy = strategy
        self._freq_hz = float(freq_hz)
        self._width_mode: NotchWidthMode = width_mode
        self._bandwidth_hz = float(bandwidth_hz)
        self._q_factor = float(q_factor)
        self._order = int(order)
        self._ripple_db = float(ripple_db)
        self._highcut_hz = float(highcut_hz)
        self._nyquist_margin_hz = float(nyquist_margin_hz)
        self._comb_max_freq_hz = (
            float(comb_max_freq_hz) if comb_max_freq_hz is not None else None
        )

        specs = self._compute_harmonic_specs()
        self._harmonic_specs: tuple[tuple[float, float], ...] = specs

        if strategy != "none" and specs:
            sos_blocks: list[np.ndarray] = []
            for harmonic_freq, bw in specs:
                low = harmonic_freq - (bw / 2.0)
                high = harmonic_freq + (bw / 2.0)
                block = signal.cheby1(
                    self._order,
                    self._ripple_db,
                    [low, high],
                    btype="bandstop",
                    output="sos",
                    fs=self._fs,
                )
                sos_blocks.append(np.asarray(block, dtype=np.float64))
            sos = np.vstack(sos_blocks)
            enabled = True
        else:
            sos = np.empty((0, 6), dtype=np.float64)
            enabled = False

        super().__init__(
            "notch",
            sos,
            enabled=enabled,
            num_channels=num_channels,
        )

    def _bandwidth_at(self, freq_hz: float) -> float:
        if self._width_mode == "q":
            return float(freq_hz) / self._q_factor
        return self._bandwidth_hz

    def _compute_harmonic_specs(self) -> tuple[tuple[float, float], ...]:
        if self._strategy == "none":
            return ()
        nyquist_hz = self._fs / 2.0
        if self._strategy == "single":
            bw = self._bandwidth_at(self._freq_hz)
            low = self._freq_hz - (bw / 2.0)
            high = self._freq_hz + (bw / 2.0)
            if not (0.0 < low < high < nyquist_hz):
                raise ValueError(
                    f"Single notch stopband [{low}, {high}] Hz out of range (0, {nyquist_hz})"
                )
            return ((self._freq_hz, bw),)

        base_upper = (
            self._comb_max_freq_hz
            if self._comb_max_freq_hz is not None
            else self._highcut_hz
        )
        upper_limit = min(base_upper, nyquist_hz - self._nyquist_margin_hz)
        specs: list[tuple[float, float]] = []
        freq = self._freq_hz
        while freq <= upper_limit + 1e-9:
            bw = self._bandwidth_at(freq)
            low = freq - (bw / 2.0)
            high = freq + (bw / 2.0)
            if low > 0.0 and high < nyquist_hz:
                specs.append((freq, bw))
            freq += self._freq_hz
        return tuple(specs)

    @property
    def strategy(self) -> NotchStrategy:
        return self._strategy

    @property
    def width_mode(self) -> NotchWidthMode:
        return self._width_mode

    @property
    def harmonic_specs(self) -> tuple[tuple[float, float], ...]:
        return self._harmonic_specs

    @property
    def harmonic_frequencies_hz(self) -> tuple[float, ...]:
        return tuple(freq for freq, _ in self._harmonic_specs)

    @classmethod
    def from_config(
        cls,
        config: EmgPipelineConfig,
        *,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> NotchStage:
        return cls(
            fs=config.fs,
            strategy=config.notch_strategy,
            freq_hz=config.notch_freq_hz,
            width_mode=config.notch_width_mode,
            bandwidth_hz=config.notch_bandwidth_hz,
            q_factor=config.notch_q,
            order=config.notch_order,
            ripple_db=config.notch_ripple_db,
            highcut_hz=config.highcut_hz,
            nyquist_margin_hz=config.nyquist_margin_hz,
            comb_max_freq_hz=config.comb_max_freq_hz,
            num_channels=num_channels,
        )


class _RollingMoments:
    """Fixed storage and blockwise sliding sums; O(N*C), including periodic rebasing.

    Recompute once per ring turn to bound floating-point drift independent of stream
    length. Z-score moments are centered on an observed value to avoid DC cancellation.
    """

    def __init__(self, window: int, channels: int, *, centered: bool) -> None:
        self.window = window
        self.centered = centered
        self.ring = np.zeros((window, channels), dtype=np.float64)
        self.total = np.zeros(channels, dtype=np.float64)
        self.total_sq = np.zeros(channels, dtype=np.float64)
        self.suffix = np.zeros((window + 1, channels), dtype=np.float64)
        self.suffix_sq = np.zeros_like(self.suffix) if centered else None
        self.previous_origin = np.zeros(channels, dtype=np.float64)
        self.steps = np.arange(1, window + 1)[:, None]
        self.origin = np.zeros(channels, dtype=np.float64)
        self.compensation = np.zeros(channels, dtype=np.float64)
        self.position = 0
        self.seen = 0

    def reset(self) -> None:
        self.ring.fill(0.0)
        self.total.fill(0.0)
        self.total_sq.fill(0.0)
        self.suffix.fill(0.0)
        if self.suffix_sq is not None:
            self.suffix_sq.fill(0.0)
        self.previous_origin.fill(0.0)
        self.compensation.fill(0.0)
        self.origin.fill(0.0)
        self.position = 0
        self.seen = 0

    def migrate(self, previous: _RollingMoments) -> None:
        keep = min(self.window - 1, previous.window - 1, previous.seen)
        if not keep:
            return
        start = (previous.position - keep) % previous.window
        split = min(keep, previous.window - start)
        self.ring[:split] = previous.ring[start:start + split]
        self.ring[split:keep] = previous.ring[:keep - split]
        self.seen = keep
        self.position = keep
        self._rebase()

    def _rebase(self) -> None:
        count = min(self.seen, self.window)
        valid = self.ring[:count]
        if self.centered:
            if count == self.window:
                # Both halves are centered on a value inside that half. Merging
                # their variances avoids subtracting large, almost equal moments
                # when the signal settles to a constant after a large transient.
                self.previous_origin[:] = valid[-1]
                centered = valid[::-1] - self.previous_origin
                self.suffix[:-1] = np.cumsum(centered, axis=0)[::-1]
                self.suffix_sq[:-1] = np.cumsum(np.square(centered), axis=0)[::-1]
                self.total.fill(0.0)
                self.total_sq.fill(0.0)
            else:
                self.origin[:] = valid[0]
                centered = valid - self.origin
                self.total[:] = centered.sum(axis=0)
                self.total_sq[:] = np.square(centered).sum(axis=0)
        else:
            # Prefix of the new turn + suffix of the previous turn. All terms are
            # nonnegative, avoiding catastrophic subtraction as a signal goes quiet.
            if count == self.window:
                reverse = valid[::-1]
                sums = np.cumsum(reverse - reverse[0], axis=0)
                sums += self.steps[:count] * reverse[0]
                self.suffix[:-1] = np.maximum(sums[::-1], 0.0)
                self.total.fill(0.0)
                self.compensation.fill(0.0)
            else:
                self.total[:] = valid.sum(axis=0)

    def transform(self, values: np.ndarray, *, eps: float = 0.0) -> np.ndarray:
        result = np.empty_like(values)
        offset = 0
        while offset < len(values):
            size = min(len(values) - offset, self.window - self.position)
            incoming = values[offset:offset + size]
            slot = self.ring[self.position:self.position + size]
            counts = np.minimum(self.window, self.seen + self.steps[:size])
            if self.centered:
                if self.position == 0:
                    self.origin[:] = incoming[0]
                current = incoming - self.origin
                sums = np.cumsum(current, axis=0) + self.total
                sq_sums = np.cumsum(np.square(current), axis=0) + self.total_sq
                count_new = self.position + self.steps[:size]
                count_old = counts - count_new
                tail = self.suffix[self.position + 1:self.position + size + 1]
                tail_sq = self.suffix_sq[self.position + 1:self.position + size + 1]
                mean_new = sums / count_new
                mean_old = tail / np.maximum(count_old, 1)
                difference = (self.origin - self.previous_origin) + mean_new - mean_old
                weight_old = count_old / counts
                mean = mean_new - difference * weight_old
                m2_new = np.maximum(sq_sums - sums * mean_new, 0)
                m2_old = np.maximum(tail_sq - tail * mean_old, 0)
                variance = ((m2_new + m2_old + np.square(difference) * count_new * weight_old)
                            / counts)
                result[offset:offset + size] = (current - mean) / np.maximum(
                    np.sqrt(variance), eps)
                self.total_sq[:] = sq_sums[-1]
            else:
                partial = np.cumsum(incoming - incoming[0], axis=0)
                partial += self.steps[:size] * incoming[0]
                corrected = partial - self.compensation
                sums = corrected + self.total
                self.compensation[:] = (sums[-1] - self.total) - corrected[-1]
                tails = self.suffix[self.position + 1:self.position + size + 1]
                result[offset:offset + size] = np.sqrt(np.maximum((sums + tails) / counts, 0))
            self.total[:] = sums[-1]
            slot[:] = incoming
            self.seen += size
            self.position += size
            offset += size
            if self.position == self.window:
                self.position = 0
                self._rebase()
        return result


class RectifyStage(EmgStage):
    """Optional EMG rectification stage (`none` / `full_wave` / causal sliding-window `rms`)."""

    def __init__(
        self,
        *,
        mode: RectifyMode = "none",
        fs: float = 1000.0,
        rms_window_ms: float = 50.0,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        super().__init__(
            "rectify",
            enabled=(mode != "none"),
            num_channels=num_channels,
        )
        self._mode: RectifyMode = mode
        self._fs = float(fs)
        self._rms_window_ms = float(rms_window_ms)
        self._window_samples = max(1, int(round(self._fs * self._rms_window_ms / 1000.0)))
        self._moments = _RollingMoments(self._window_samples, self._num_channels, centered=False)

    @property
    def mode(self) -> RectifyMode:
        return self._mode

    @property
    def window_samples(self) -> int:
        return self._window_samples

    def reset(self) -> None:
        self._moments.reset()

    def migrate_state_from(self, previous: EmgStage) -> None:
        if (isinstance(previous, RectifyStage) and previous.mode == self._mode == "rms"
                and previous.num_channels == self._num_channels):
            self._moments.migrate(previous._moments)

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        arr = _validate_chunk_2d(chunk_uv, self._num_channels)
        if not self._enabled or self._mode == "none" or len(arr) == 0:
            return arr.copy()
        if self._mode == "full_wave" or self._window_samples == 1:
            return np.abs(arr)
        return self._moments.transform(np.square(arr))

    @classmethod
    def from_config(
        cls,
        config: EmgPipelineConfig,
        *,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> RectifyStage:
        return cls(
            mode=config.rectify_mode,
            fs=config.fs,
            rms_window_ms=config.rms_window_ms,
            num_channels=num_channels,
        )


class NormalizeStage(EmgStage):
    """Optional EMG normalization stage (`none` / linear `scale` / causal sliding `zscore`)."""

    def __init__(
        self,
        *,
        mode: NormalizeMode = "none",
        scale_factor: float = 100.0,
        fs: float = 1000.0,
        zscore_window_ms: float = 500.0,
        zscore_eps: float = 1e-8,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> None:
        super().__init__(
            "normalize",
            enabled=(mode != "none"),
            num_channels=num_channels,
        )
        if scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}")
        self._mode: NormalizeMode = mode
        self._scale_factor = float(scale_factor)
        self._fs = float(fs)
        self._zscore_window_ms = float(zscore_window_ms)
        self._zscore_eps = float(zscore_eps)
        self._window_samples = max(2, int(round(self._fs * self._zscore_window_ms / 1000.0)))
        self._moments = _RollingMoments(self._window_samples, self._num_channels, centered=True)

    @property
    def mode(self) -> NormalizeMode:
        return self._mode

    @property
    def scale_factor(self) -> float:
        return self._scale_factor

    @property
    def window_samples(self) -> int:
        return self._window_samples

    def reset(self) -> None:
        self._moments.reset()

    def migrate_state_from(self, previous: EmgStage) -> None:
        if (isinstance(previous, NormalizeStage) and previous.mode == self._mode == "zscore"
                and previous.num_channels == self._num_channels):
            self._moments.migrate(previous._moments)

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        arr = _validate_chunk_2d(chunk_uv, self._num_channels)
        if not self._enabled or self._mode == "none" or len(arr) == 0:
            return arr.copy()
        if self._mode == "scale":
            return arr / self._scale_factor
        return self._moments.transform(arr, eps=self._zscore_eps)

    @classmethod
    def from_config(
        cls,
        config: EmgPipelineConfig,
        *,
        num_channels: int = BleConstants.EMG_CHANNEL_COUNT,
    ) -> NormalizeStage:
        return cls(
            mode=config.normalize_mode,
            scale_factor=config.scale_factor,
            fs=config.fs,
            zscore_window_ms=config.zscore_window_ms,
            zscore_eps=config.zscore_eps,
            num_channels=num_channels,
        )


def fuse_sos_stages(stages: Sequence[SosFilterStage]) -> np.ndarray:
    """Concatenate SOS matrices from enabled `SosFilterStage`s into a single `(M, 6)` matrix."""
    blocks = [
        stage.sos
        for stage in stages
        if stage.enabled and stage.num_sections > 0
    ]
    if not blocks:
        return np.empty((0, 6), dtype=np.float64)
    return np.ascontiguousarray(np.vstack(blocks), dtype=np.float64)
