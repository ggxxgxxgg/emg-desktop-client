"""EMG time anchor buffer and bracketed linear interpolation for cross-stream time alignment."""

from __future__ import annotations

import bisect
import math
import threading
from dataclasses import asdict, dataclass
from typing import Any

NOMINAL_NS_TO_S_SLOPE = 1.0e-9
MIN_VALID_SLOPE_S_PER_NS = 0.2e-9
MAX_VALID_SLOPE_S_PER_NS = 5.0e-9


@dataclass(frozen=True, slots=True)
class EmgTimeAnchor:
    """Single cross-clock correspondence between host monotonic ns and EMG device/stream seconds."""

    t_host_mono_ns: int
    emg_timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmgTimeAnchorBuffer:
    """Sliding anchor buffer mapping vision host monotonic timestamps to the EMG time axis.

    Fixes Android GestureAnalyzer.kt:227-230's defective end-of-trial anchoring
    (`trialDuration = offsetMs - trialStartMs`, `eventEndTs = currentEmgTs`) by storing
    `(t_host_mono_ns, emg_timestamp_s)` anchors and performing binary-search bracketed
    linear interpolation (with local-slope linear extrapolation outside anchor bounds
    and session-relative fallback when no EMG anchors exist).
    """

    def __init__(
        self,
        *,
        max_anchors: int = 8192,
        session_start_host_mono_ns: int | None = None,
    ) -> None:
        if max_anchors < 2:
            raise ValueError(f"max_anchors must be >= 2, got {max_anchors}")
        self._max_anchors = int(max_anchors)
        self._session_start_host_mono_ns: int | None = (
            int(session_start_host_mono_ns)
            if session_start_host_mono_ns is not None
            else None
        )
        self._lock = threading.Lock()
        self._host_ns: list[int] = []
        self._emg_s: list[float] = []
        self._start_index = 0

    @property
    def max_anchors(self) -> int:
        return self._max_anchors

    @property
    def session_start_host_mono_ns(self) -> int | None:
        with self._lock:
            return self._session_start_host_mono_ns

    def set_session_start_host_mono_ns(self, t_host_mono_ns: int | None) -> None:
        with self._lock:
            self._session_start_host_mono_ns = (
                int(t_host_mono_ns) if t_host_mono_ns is not None else None
            )

    @property
    def anchor_count(self) -> int:
        with self._lock:
            return len(self._host_ns) - self._start_index

    def clear(self, *, session_start_host_mono_ns: int | None = None) -> None:
        """Clear all recorded anchors and optionally reset session start reference."""
        with self._lock:
            self._host_ns.clear()
            self._emg_s.clear()
            self._start_index = 0
            if session_start_host_mono_ns is not None:
                self._session_start_host_mono_ns = int(session_start_host_mono_ns)

    def record_anchor(
        self,
        t_host_mono_ns: int,
        emg_timestamp_s: float,
    ) -> EmgTimeAnchor:
        """Record a `(t_host_mono_ns, emg_timestamp_s)` time correspondence anchor."""
        t_ns = int(t_host_mono_ns)
        emg_s = float(emg_timestamp_s)
        if t_ns < 0:
            raise ValueError(f"t_host_mono_ns must be >= 0, got {t_ns}")
        if not math.isfinite(emg_s):
            raise ValueError(f"emg_timestamp_s must be finite, got {emg_s}")

        anchor = EmgTimeAnchor(t_host_mono_ns=t_ns, emg_timestamp_s=emg_s)
        with self._lock:
            if not self._host_ns or t_ns > self._host_ns[-1]:
                self._host_ns.append(t_ns)
                self._emg_s.append(emg_s)
            elif t_ns == self._host_ns[-1]:
                self._emg_s[-1] = emg_s
            else:
                idx = bisect.bisect_left(self._host_ns, t_ns, lo=self._start_index)
                if idx < len(self._host_ns) and self._host_ns[idx] == t_ns:
                    self._emg_s[idx] = emg_s
                else:
                    self._host_ns.insert(idx, t_ns)
                    self._emg_s.insert(idx, emg_s)

            overflow = len(self._host_ns) - self._start_index - self._max_anchors
            if overflow > 0:
                self._start_index += overflow
            # Binary search stays O(log A); retire the prefix once per A evictions,
            # instead of shifting both 8192-entry lists on every incoming anchor.
            if self._start_index >= self._max_anchors:
                del self._host_ns[:self._start_index]
                del self._emg_s[:self._start_index]
                self._start_index = 0

        return anchor

    @staticmethod
    def _compute_safe_slope(t0_ns: int, emg0_s: float, t1_ns: int, emg1_s: float) -> float:
        dt_ns = t1_ns - t0_ns
        if dt_ns <= 0:
            return NOMINAL_NS_TO_S_SLOPE
        raw_slope = (emg1_s - emg0_s) / float(dt_ns)
        if not (MIN_VALID_SLOPE_S_PER_NS <= raw_slope <= MAX_VALID_SLOPE_S_PER_NS):
            return NOMINAL_NS_TO_S_SLOPE
        return raw_slope

    def find_bracketing_anchors(
        self,
        t_host_mono_ns: int,
    ) -> tuple[EmgTimeAnchor | None, EmgTimeAnchor | None]:
        """Return the `(left_anchor, right_anchor)` bracketing `t_host_mono_ns`."""
        t_ns = int(t_host_mono_ns)
        with self._lock:
            n = len(self._host_ns)
            first = self._start_index
            if n == first:
                return (None, None)
            if n - first == 1:
                only = EmgTimeAnchor(self._host_ns[first], self._emg_s[first])
                return (only, only)
            pos = bisect.bisect_right(self._host_ns, t_ns, lo=first)
            if pos <= first:
                left = EmgTimeAnchor(self._host_ns[first], self._emg_s[first])
                right = EmgTimeAnchor(self._host_ns[first + 1], self._emg_s[first + 1])
                return (left, right)
            if pos >= n:
                prev_a = EmgTimeAnchor(self._host_ns[n - 2], self._emg_s[n - 2])
                last_a = EmgTimeAnchor(self._host_ns[n - 1], self._emg_s[n - 1])
                return (prev_a, last_a)
            left = EmgTimeAnchor(self._host_ns[pos - 1], self._emg_s[pos - 1])
            right = EmgTimeAnchor(self._host_ns[pos], self._emg_s[pos])
            return (left, right)

    def map_host_ns_to_emg_s(self, t_host_mono_ns: int) -> float:
        """Map a vision host monotonic timestamp (ns) to the EMG time axis (seconds)."""
        t_ns = int(t_host_mono_ns)
        with self._lock:
            n = len(self._host_ns)
            first = self._start_index
            if n == first:
                base_ns = (
                    self._session_start_host_mono_ns
                    if self._session_start_host_mono_ns is not None
                    else 0
                )
                return max(0.0, (t_ns - base_ns) * NOMINAL_NS_TO_S_SLOPE)

            if n - first == 1:
                t0_ns = self._host_ns[first]
                emg0_s = self._emg_s[first]
                return max(0.0, emg0_s + (t_ns - t0_ns) * NOMINAL_NS_TO_S_SLOPE)

            pos = bisect.bisect_right(self._host_ns, t_ns, lo=first)
            if pos <= first:
                # Left boundary linear extrapolation using first two anchors
                t0_ns, t1_ns = self._host_ns[first], self._host_ns[first + 1]
                emg0_s, emg1_s = self._emg_s[first], self._emg_s[first + 1]
                slope = self._compute_safe_slope(t0_ns, emg0_s, t1_ns, emg1_s)
                return max(0.0, emg0_s + (t_ns - t0_ns) * slope)

            if pos >= n:
                # Right boundary linear extrapolation using last two anchors
                t0_ns, t1_ns = self._host_ns[n - 2], self._host_ns[n - 1]
                emg0_s, emg1_s = self._emg_s[n - 2], self._emg_s[n - 1]
                slope = self._compute_safe_slope(t0_ns, emg0_s, t1_ns, emg1_s)
                return max(0.0, emg1_s + (t_ns - t1_ns) * slope)

            # Exact bracketed linear interpolation: host_ns[pos - 1] <= t_ns < host_ns[pos]
            t0_ns = self._host_ns[pos - 1]
            t1_ns = self._host_ns[pos]
            emg0_s = self._emg_s[pos - 1]
            emg1_s = self._emg_s[pos]
            dt_ns = t1_ns - t0_ns
            if dt_ns <= 0:
                return emg0_s
            ratio = (t_ns - t0_ns) / float(dt_ns)
            return emg0_s + ratio * (emg1_s - emg0_s)

    def align_interval(
        self,
        onset_host_mono_ns: int,
        offset_host_mono_ns: int,
    ) -> tuple[float, float]:
        """Map an `(onset_host_mono_ns, offset_host_mono_ns)` interval to `(start_s, end_s)`."""
        start_s = self.map_host_ns_to_emg_s(onset_host_mono_ns)
        end_s = self.map_host_ns_to_emg_s(offset_host_mono_ns)
        if end_s < start_s:
            end_s = start_s
        return (start_s, end_s)

    def snapshot_anchors(self) -> list[EmgTimeAnchor]:
        with self._lock:
            return [
                EmgTimeAnchor(t_host_mono_ns=self._host_ns[i], emg_timestamp_s=self._emg_s[i])
                for i in range(self._start_index, len(self._host_ns))
            ]


__all__ = [
    "EmgTimeAnchor",
    "EmgTimeAnchorBuffer",
    "MAX_VALID_SLOPE_S_PER_NS",
    "MIN_VALID_SLOPE_S_PER_NS",
    "NOMINAL_NS_TO_S_SLOPE",
]
