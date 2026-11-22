"""Cross-FPS (30-120Hz) dt-normalized physical velocity (m/s) motion onset/offset detector."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from emg_client.vision.contracts import HandLandmarkFrame

THUMB_TIP_INDEX = 4
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9

DEFAULT_REFERENCE_FPS = 30.0
DEFAULT_EMA_ALPHA_AT_REF_FPS = 0.3
# Continuous-time filter time constant tau_s so that 1 - exp(-(1/30) / tau_s) == 0.3 (~0.093455 s)
DEFAULT_EMA_TAU_S = -(1.0 / DEFAULT_REFERENCE_FPS) / math.log(1.0 - DEFAULT_EMA_ALPHA_AT_REF_FPS)


class MotionState(StrEnum):
    """Hysteresis state for physical hand motion detection."""

    STILL = "STILL"
    MOVING = "MOVING"


@dataclass(frozen=True, slots=True)
class MotionSampleResult:
    """Per-frame output of DtNormalizedMotionDetector."""

    state: MotionState
    raw_velocity_m_s: float
    smoothed_velocity_m_s: float
    dt_s: float
    t_host_mono_ns: int
    onset_host_mono_ns: int | None = None
    offset_host_mono_ns: int | None = None
    latched: bool = False
    normalized_progress: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload


@dataclass(frozen=True, slots=True)
class MotionWindowResult:
    """Aggregated motion detection state for a single discrete trial action window."""

    onset_host_mono_ns: int | None
    offset_host_mono_ns: int | None
    latched: bool
    active_onset_host_mono_ns: int | None
    peak_velocity_m_s: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _HistoryEntry:
    t_host_mono_ns: int
    raw_velocity_m_s: float
    smoothed_velocity_m_s: float


class DtNormalizedMotionDetector:
    """Physical velocity (m/s) motion onset/offset detector invariant across 30-120Hz frame rates.

    Fixes Android MotionAnalyzer.kt's per-frame displacement frame-rate coupling by:
    1. Dividing 3D world-space meter displacement `sqrt(dx^2 + dy^2 + 0.5*dz^2)` by actual `dt_s`;
    2. Using continuous-time exponential smoothing `alpha_dt = 1 - exp(-dt_s / tau_s)`;
    3. Sub-frame linear interpolation across hysteresis thresholds;
    4. Single-window latch (`latched=True`): locks the first valid `onset -> offset` interval
       and ignores any subsequent hand movements within the same action window (DEC-001, REQ-005).
    """

    def __init__(
        self,
        *,
        threshold_on_m_s: float = 0.15,
        threshold_off_m_s: float = 0.08,
        min_motion_duration_ms: float = 80.0,
        min_still_duration_ms: float = 50.0,
        ema_alpha: float = DEFAULT_EMA_ALPHA_AT_REF_FPS,
        reference_fps: float = DEFAULT_REFERENCE_FPS,
        ema_tau_s: float | None = None,
        history_buffer_size: int = 16,
        landmark_index: int = THUMB_TIP_INDEX,
        z_weight: float = 0.5,
    ) -> None:
        if threshold_on_m_s <= 0.0 or threshold_off_m_s <= 0.0:
            raise ValueError("threshold_on_m_s and threshold_off_m_s must be > 0")
        if threshold_off_m_s >= threshold_on_m_s:
            raise ValueError(
                f"threshold_off_m_s ({threshold_off_m_s}) must be < "
                f"threshold_on_m_s ({threshold_on_m_s})"
            )
        if min_motion_duration_ms < 0.0 or min_still_duration_ms < 0.0:
            raise ValueError("min_motion_duration_ms and min_still_duration_ms must be >= 0")
        if not (0.0 < ema_alpha < 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1), got {ema_alpha}")
        if reference_fps <= 0.0:
            raise ValueError(f"reference_fps must be > 0, got {reference_fps}")
        if history_buffer_size < 2:
            raise ValueError("history_buffer_size must be >= 2")

        self._threshold_on_m_s = float(threshold_on_m_s)
        self._threshold_off_m_s = float(threshold_off_m_s)
        self._min_motion_duration_ns = int(round(min_motion_duration_ms * 1_000_000.0))
        self._min_still_duration_ns = int(round(min_still_duration_ms * 1_000_000.0))
        self._ema_alpha = float(ema_alpha)
        self._reference_fps = float(reference_fps)
        self._ema_tau_s = (
            float(ema_tau_s)
            if ema_tau_s is not None
            else -(1.0 / self._reference_fps) / math.log(1.0 - self._ema_alpha)
        )
        if self._ema_tau_s <= 0.0:
            raise ValueError(f"ema_tau_s must be > 0, got {self._ema_tau_s}")

        self._history_buffer_size = int(history_buffer_size)
        self._landmark_index = int(landmark_index)
        self._z_weight = float(z_weight)

        self._current_state: MotionState = MotionState.STILL
        self._smoothed_velocity_m_s: float = 0.0
        self._prev_point_m: tuple[float, float, float] | None = None
        self._prev_point_t_ns: int | None = None
        self._last_sample_t_ns: int | None = None
        self._history: deque[_HistoryEntry] = deque(maxlen=self._history_buffer_size)

        self._pending_onset_ns: int | None = None
        self._last_still_since_ns: int | None = None
        self._window_onset_ns: int | None = None
        self._window_offset_ns: int | None = None
        self._latched: bool = False
        self._peak_velocity_m_s: float = 0.0
        self._sample_count: int = 0

    @property
    def threshold_on_m_s(self) -> float:
        return self._threshold_on_m_s

    @property
    def threshold_off_m_s(self) -> float:
        return self._threshold_off_m_s

    @property
    def ema_tau_s(self) -> float:
        return self._ema_tau_s

    @property
    def current_state(self) -> MotionState:
        return self._current_state

    @property
    def smoothed_velocity_m_s(self) -> float:
        return self._smoothed_velocity_m_s

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def peak_velocity_m_s(self) -> float:
        return self._peak_velocity_m_s

    def compute_alpha_for_dt(self, dt_s: float) -> float:
        """Compute continuous-time EMA smoothing factor alpha(dt) = 1 - exp(-dt / tau)."""
        if dt_s <= 0.0:
            return self._ema_alpha
        alpha = 1.0 - math.exp(-dt_s / self._ema_tau_s)
        return min(1.0, max(1e-6, alpha))

    @staticmethod
    def _coerce_point_3d(
        point_m: tuple[float, float, float] | Sequence[float] | np.ndarray | None,
    ) -> tuple[float, float, float] | None:
        if point_m is None:
            return None
        if isinstance(point_m, np.ndarray):
            if point_m.size < 3:
                return None
            flat = point_m.reshape(-1)
            return (float(flat[0]), float(flat[1]), float(flat[2]))
        if len(point_m) < 3:
            return None
        return (float(point_m[0]), float(point_m[1]), float(point_m[2]))

    def extract_point_from_frame(
        self,
        frame: HandLandmarkFrame,
    ) -> tuple[float, float, float] | None:
        """Extract 3D meter coordinate of target landmark (default thumb tip lm[4]) from frame."""
        if not frame.hand_detected or frame.world_landmarks_m is None:
            return None
        pts = frame.world_landmarks_m
        if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
            return None
        idx = self._landmark_index if 0 <= self._landmark_index < pts.shape[0] else 0
        row = pts[idx]
        return (float(row[0]), float(row[1]), float(row[2]))

    def update_from_landmark_frame(self, frame: HandLandmarkFrame) -> MotionSampleResult:
        """Update detector directly from a MediaPipe HandLandmarkFrame using frame capture clock."""
        point = self.extract_point_from_frame(frame)
        return self.update(point, int(frame.t_host_mono_ns))

    def update(
        self,
        point_m: tuple[float, float, float] | Sequence[float] | np.ndarray | None,
        t_host_mono_ns: int,
    ) -> MotionSampleResult:
        """Process one timestamped 3D meter coordinate sample and update hysteresis state."""
        t_ns = int(t_host_mono_ns)
        pt = self._coerce_point_3d(point_m)
        self._sample_count += 1

        if self._last_sample_t_ns is not None and t_ns > self._last_sample_t_ns:
            sample_dt_s = (t_ns - self._last_sample_t_ns) / 1_000_000_000.0
        else:
            sample_dt_s = 0.0
        self._last_sample_t_ns = t_ns

        raw_velocity_m_s = 0.0
        effective_dt_s = sample_dt_s
        if pt is not None:
            if self._prev_point_m is not None and self._prev_point_t_ns is not None:
                point_dt_ns = t_ns - self._prev_point_t_ns
                if point_dt_ns > 1_000:  # > 1 microsecond
                    point_dt_s = point_dt_ns / 1_000_000_000.0
                    effective_dt_s = point_dt_s
                    dx = pt[0] - self._prev_point_m[0]
                    dy = pt[1] - self._prev_point_m[1]
                    dz = pt[2] - self._prev_point_m[2]
                    disp_m = math.sqrt(dx * dx + dy * dy + self._z_weight * dz * dz)
                    raw_velocity_m_s = disp_m / point_dt_s
            self._prev_point_m = pt
            self._prev_point_t_ns = t_ns

        if self._sample_count == 1 or effective_dt_s <= 0.0:
            alpha_dt = self._ema_alpha
            self._smoothed_velocity_m_s = (
                raw_velocity_m_s
                if self._sample_count == 1
                else (
                    alpha_dt * raw_velocity_m_s
                    + (1.0 - alpha_dt) * self._smoothed_velocity_m_s
                )
            )
        else:
            alpha_dt = self.compute_alpha_for_dt(effective_dt_s)
            self._smoothed_velocity_m_s = (
                alpha_dt * raw_velocity_m_s
                + (1.0 - alpha_dt) * self._smoothed_velocity_m_s
            )

        self._history.append(
            _HistoryEntry(
                t_host_mono_ns=t_ns,
                raw_velocity_m_s=raw_velocity_m_s,
                smoothed_velocity_m_s=self._smoothed_velocity_m_s,
            )
        )
        if not self._latched:
            self._peak_velocity_m_s = max(
                self._peak_velocity_m_s,
                self._smoothed_velocity_m_s,
                raw_velocity_m_s,
            )

        onset_ns: int | None = None
        offset_ns: int | None = None

        # Single-window single-record invariant (DEC-001): once latched, do not trigger again
        if not self._latched:
            if self._current_state == MotionState.STILL:
                if self._smoothed_velocity_m_s >= self._threshold_on_m_s:
                    candidate_onset_ns = self._interpolate_boundary_ns(
                        self._threshold_on_m_s,
                        rising=True,
                    )
                    still_duration_ns = (
                        (candidate_onset_ns - self._last_still_since_ns)
                        if self._last_still_since_ns is not None
                        else self._min_still_duration_ns
                    )
                    if still_duration_ns >= self._min_still_duration_ns:
                        self._current_state = MotionState.MOVING
                        self._pending_onset_ns = candidate_onset_ns
                        onset_ns = candidate_onset_ns
            elif self._current_state == MotionState.MOVING:
                if self._smoothed_velocity_m_s <= self._threshold_off_m_s:
                    candidate_offset_ns = self._interpolate_boundary_ns(
                        self._threshold_off_m_s,
                        rising=False,
                    )
                    start_ns = self._pending_onset_ns
                    if (
                        start_ns is not None
                        and (candidate_offset_ns - start_ns) >= self._min_motion_duration_ns
                    ):
                        offset_ns = candidate_offset_ns
                        self._window_onset_ns = start_ns
                        self._window_offset_ns = candidate_offset_ns
                        self._latched = True
                    self._pending_onset_ns = None
                    self._current_state = MotionState.STILL
                    self._last_still_since_ns = candidate_offset_ns
        else:
            # Keep live state tracking for UI indicator without overwriting latched window result
            if (
                self._current_state == MotionState.MOVING
                and self._smoothed_velocity_m_s <= self._threshold_off_m_s
            ):
                self._current_state = MotionState.STILL

        norm_progress = min(
            1.0,
            max(0.0, self._smoothed_velocity_m_s / self._threshold_on_m_s),
        )
        return MotionSampleResult(
            state=self._current_state,
            raw_velocity_m_s=raw_velocity_m_s,
            smoothed_velocity_m_s=self._smoothed_velocity_m_s,
            dt_s=effective_dt_s,
            t_host_mono_ns=t_ns,
            onset_host_mono_ns=onset_ns,
            offset_host_mono_ns=offset_ns,
            latched=self._latched,
            normalized_progress=norm_progress,
        )

    def _interpolate_boundary_ns(self, threshold: float, *, rising: bool) -> int:
        if len(self._history) < 2:
            return self._history[-1].t_host_mono_ns if self._history else 0

        entries = list(self._history)
        for idx in range(len(entries) - 1, 0, -1):
            curr = entries[idx]
            prev = entries[idx - 1]
            crossed = (
                (
                    curr.smoothed_velocity_m_s >= threshold
                    and prev.smoothed_velocity_m_s < threshold
                )
                if rising
                else (
                    curr.smoothed_velocity_m_s <= threshold
                    and prev.smoothed_velocity_m_s > threshold
                )
            )
            if not crossed:
                continue

            delta_v = curr.smoothed_velocity_m_s - prev.smoothed_velocity_m_s
            if abs(delta_v) <= 1e-12:
                return curr.t_host_mono_ns

            ratio = min(1.0, max(0.0, (threshold - prev.smoothed_velocity_m_s) / delta_v))
            dt_ns = curr.t_host_mono_ns - prev.t_host_mono_ns
            return prev.t_host_mono_ns + int(round(dt_ns * ratio))

        return entries[-1].t_host_mono_ns

    def get_window_result(self) -> MotionWindowResult:
        """Return current action window detection summary."""
        return MotionWindowResult(
            onset_host_mono_ns=self._window_onset_ns,
            offset_host_mono_ns=self._window_offset_ns,
            latched=self._latched,
            active_onset_host_mono_ns=self._pending_onset_ns if not self._latched else None,
            peak_velocity_m_s=self._peak_velocity_m_s,
            sample_count=self._sample_count,
        )

    def reset_window(self) -> None:
        """Reset per-window onset/offset latch while preserving landmark continuity."""
        self._current_state = MotionState.STILL
        self._smoothed_velocity_m_s = 0.0
        self._history.clear()
        self._pending_onset_ns = None
        self._last_still_since_ns = None
        self._window_onset_ns = None
        self._window_offset_ns = None
        self._latched = False
        self._peak_velocity_m_s = 0.0
        self._sample_count = 0

    def reset(self) -> None:
        """Full reset clearing both window state and previous 3D point memory."""
        self._prev_point_m = None
        self._prev_point_t_ns = None
        self._last_sample_t_ns = None
        self.reset_window()


__all__ = [
    "DEFAULT_EMA_ALPHA_AT_REF_FPS",
    "DEFAULT_EMA_TAU_S",
    "DEFAULT_REFERENCE_FPS",
    "DtNormalizedMotionDetector",
    "MIDDLE_MCP_INDEX",
    "MotionSampleResult",
    "MotionState",
    "MotionWindowResult",
    "THUMB_TIP_INDEX",
    "WRIST_INDEX",
]
