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
        self._history_sq: np.ndarray = np.zeros(
            (max(0, self._window_samples - 1), self._num_channels),
            dtype=np.float64,
        )
        self._seen_samples: int = 0

    @property
    def mode(self) -> RectifyMode:
        return self._mode

    @property
    def window_samples(self) -> int:
        return self._window_samples

    def reset(self) -> None:
        self._history_sq.fill(0.0)
        self._seen_samples = 0

    def migrate_state_from(self, previous: EmgStage) -> None:
        if not isinstance(previous, RectifyStage):
            return
        if previous.mode != self._mode or previous.num_channels != self._num_channels:
            return
        if (
            self._mode == "rms"
            and self._history_sq.shape[0] > 0
            and previous._history_sq.shape[0] > 0
        ):
            keep = min(self._history_sq.shape[0], previous._history_sq.shape[0])
            self._history_sq.fill(0.0)
            self._history_sq[-keep:, :] = previous._history_sq[-keep:, :]
            self._seen_samples = min(previous._seen_samples, keep)

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        arr = _validate_chunk_2d(chunk_uv, self._num_channels)
        n_samples = arr.shape[0]
        if not self._enabled or self._mode == "none" or n_samples == 0:
            return arr.copy()

        if self._mode == "full_wave":
            return np.abs(arr)

        # Causal sliding-window RMS continuous across batch boundaries
        sq = np.square(arr, dtype=np.float64)
        win = self._window_samples
        if win <= 1:
            self._seen_samples += n_samples
            return np.sqrt(sq)

        padded = np.vstack([self._history_sq, sq])
        csum = np.vstack(
            [
                np.zeros((1, self._num_channels), dtype=np.float64),
                np.cumsum(padded, axis=0, dtype=np.float64),
            ]
        )
        window_sum = csum[win : win + n_samples] - csum[0:n_samples]
        sample_counts = np.minimum(
            float(win),
            np.arange(
                self._seen_samples + 1,
                self._seen_samples + n_samples + 1,
                dtype=np.float64,
            ),
        )[:, np.newaxis]

        self._history_sq = padded[-(win - 1) :].copy()
        self._seen_samples += n_samples
        return np.sqrt(np.maximum(window_sum / sample_counts, 0.0))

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
        self._history: np.ndarray = np.zeros(
            (self._window_samples - 1, self._num_channels),
            dtype=np.float64,
        )
        self._seen_samples: int = 0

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
        self._history.fill(0.0)
        self._seen_samples = 0

    def migrate_state_from(self, previous: EmgStage) -> None:
        if not isinstance(previous, NormalizeStage):
            return
        if previous.mode != self._mode or previous.num_channels != self._num_channels:
            return
        if self._mode == "zscore":
            keep = min(self._history.shape[0], previous._history.shape[0])
            self._history.fill(0.0)
            if keep > 0:
                self._history[-keep:, :] = previous._history[-keep:, :]
            self._seen_samples = min(previous._seen_samples, keep)

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        arr = _validate_chunk_2d(chunk_uv, self._num_channels)
        n_samples = arr.shape[0]
        if not self._enabled or self._mode == "none" or n_samples == 0:
            return arr.copy()

        if self._mode == "scale":
            return arr / self._scale_factor

        # Causal sliding-window channel-wise Z-score continuous across batch boundaries
        win = self._window_samples
        padded = np.vstack([self._history, arr])
        padded_sq = np.square(padded, dtype=np.float64)

        zero_row = np.zeros((1, self._num_channels), dtype=np.float64)
        csum = np.vstack([zero_row, np.cumsum(padded, axis=0, dtype=np.float64)])
        csum_sq = np.vstack([zero_row, np.cumsum(padded_sq, axis=0, dtype=np.float64)])

        win_sum = csum[win : win + n_samples] - csum[0:n_samples]
        win_sum_sq = csum_sq[win : win + n_samples] - csum_sq[0:n_samples]

        counts = np.minimum(
            float(win),
            np.arange(
                self._seen_samples + 1,
                self._seen_samples + n_samples + 1,
                dtype=np.float64,
            ),
        )[:, np.newaxis]

        mean = win_sum / counts
        var = np.maximum((win_sum_sq / counts) - np.square(mean), 0.0)
        std = np.sqrt(var)

        self._history = padded[-(win - 1) :].copy()
        self._seen_samples += n_samples
        return (arr - mean) / np.maximum(std, self._zscore_eps)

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
