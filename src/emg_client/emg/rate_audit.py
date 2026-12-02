"""Session rate distributions from counts in equal-duration windows."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


class WindowSampleCounts:
    """Store frequencies of integer sample counts, never a list of observations."""

    def __init__(self, window_seconds: float) -> None:
        self.window_seconds = window_seconds
        self.frequencies: Counter[int] = Counter()

    def distribution(self) -> dict[str, float | None]:
        if not self.frequencies:
            return dict.fromkeys(("min", "max", "mean", "p05", "median"))

        counts = sorted(self.frequencies)
        weights = [self.frequencies[count] for count in counts]
        total = sum(weights)
        ends = np.cumsum(weights)

        def quantile(probability: float) -> float:
            rank = (total - 1) * probability
            lower = counts[ends.searchsorted(math.floor(rank), side="right")]
            upper = counts[ends.searchsorted(math.ceil(rank), side="right")]
            return (lower + (upper - lower) * (rank % 1)) / self.window_seconds

        return {
            "min": counts[0] / self.window_seconds,
            "max": counts[-1] / self.window_seconds,
            "mean": sum(c * w for c, w in zip(counts, weights, strict=True))
            / (total * self.window_seconds),
            "p05": quantile(0.05),
            "median": quantile(0.5),
        }


class DeviceWindowRates:
    """Nonoverlapping [start, end) windows on t_stream_s within each clock epoch."""

    def __init__(self, target_hz: int, window_seconds: float) -> None:
        self.target_hz = target_hz
        self.window_seconds = window_seconds
        self.counts = WindowSampleCounts(window_seconds)
        self._epoch: int | None = None
        self._origin = 0.0
        self._index = 0
        self._partial = 0
        self._windows = 0
        self._low_windows = 0
        self._low_events = 0
        self._low = False
        self._min_count: int | None = None
        self._min_interval: dict[str, float | int] | None = None

    def _complete(self, count: int, repetitions: int) -> None:
        self.counts.frequencies[count] += repetitions
        self._windows += repetitions
        if self._min_count is None or count < self._min_count:
            self._min_count = count
            start = self._origin + self._index * self.window_seconds
            assert self._epoch is not None
            self._min_interval = {"clock_epoch": self._epoch, "start_s": start,
                                  "end_s": start + self.window_seconds}
        low = count < self.target_hz * self.window_seconds
        if low:
            self._low_windows += repetitions
            self._low_events += int(not self._low)
        self._low = low
        self._index += repetitions

    def observe(self, times: np.ndarray, epoch: int) -> None:
        if self._epoch != epoch:
            # Drop the incomplete trailing window and never count a disconnection as silence.
            self._epoch = epoch
            self._origin = float(times[0])
            self._index = self._partial = 0
            self._low = False

        end = self._origin + (self._index + 1) * self.window_seconds
        # Stream times are in seconds and may have been accumulated from device ticks.
        epsilon_s = 1e-10
        if times[-1] < end - epsilon_s:
            self._partial += len(times)
            return

        indices = np.floor((times - self._origin + epsilon_s) / self.window_seconds).astype(int)
        boundaries = np.flatnonzero(indices[1:] != indices[:-1]) + 1
        start = 0
        for stop in [*boundaries.tolist(), len(times)]:
            index = int(indices[start])
            if index > self._index:
                self._complete(self._partial, 1)
                if index > self._index:
                    self._complete(0, index - self._index)
                self._partial = 0
            self._partial += stop - start
            start = stop

    def snapshot(self) -> dict:
        rates = self.counts.distribution()
        return {
            "rate_window_seconds": self.window_seconds, "complete_window_count": self._windows,
            "min_window_rate_hz": rates["min"], "min_window_range_s": self._min_interval,
            "p05_window_rate_hz": rates["p05"], "p50_window_rate_hz": rates["median"],
            "mean_arrival_hz": rates["mean"], "below_target_window_count": self._low_windows,
            "below_target_event_count": self._low_events,
            "below_target_duration_s": self._low_windows * self.window_seconds,
            "below_target_ratio": self._low_windows / self._windows if self._windows else 0.0,
        }
