"""Cross-FPS motion detection in explicit hand-relative or normalized image coordinates."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from emg_client.config.models import DiscreteCollectionConfig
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
    """Per-frame output. Legacy *_m_s fields use the detector's explicit metric_unit."""

    state: MotionState
    raw_velocity_m_s: float
    smoothed_velocity_m_s: float
    dt_s: float
    t_host_mono_ns: int
    onset_host_mono_ns: int | None = None
    offset_host_mono_ns: int | None = None
    latched: bool = False
    normalized_progress: float = 0.0
    input_status: str = "valid"
    evidence_state: str = "idle"
    candidate_duration_ms: float = 0.0
    net_velocity_m_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = {name: getattr(self, name) for name in self.__dataclass_fields__}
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
    uncertain: bool = False
    unconfirmed_candidates: int = 0
    rejected_transients: int = 0
    ambiguous_candidates: int = 0
    invalid_samples: int = 0
    valid_observation_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        # All fields are immutable scalars; recursive dataclass copying is unnecessary.
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class _HistoryEntry:
    t_host_mono_ns: int
    raw_velocity_m_s: float
    smoothed_velocity_m_s: float


class DtNormalizedMotionDetector:
    """Motion onset/offset detector invariant across 30-120Hz frame rates.

    Fixes Android MotionAnalyzer.kt's per-frame displacement frame-rate coupling by:
    1. Dividing world-space or normalized image feature displacement by actual `dt_s`;
    2. Smoothing signed velocities before taking their norm (no rectified jitter bias);
    3. Confirming sustained motion/net displacement and sustained stillness;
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
        z_weight: float = 0.5,
        motion_mode: str = "finger_wrist",
        max_tracking_gap_ms: float = 250.0,
        image_z_weight: float = 0.25,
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

        if motion_mode not in {"finger_wrist", "whole_hand"}:
            raise ValueError("Unknown motion feature mode")
        self.motion_mode = motion_mode
        self.metric_unit = "image/s" if motion_mode == "whole_hand" else "m/s"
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
        self._z_weight = float(z_weight)
        self._image_z_weight = float(image_z_weight)
        self._max_tracking_gap_ns = int(round(max_tracking_gap_ms * 1e6))

        self._current_state: MotionState = MotionState.STILL
        self._smoothed_velocity_m_s: float = 0.0
        self._prev_point_m: np.ndarray | None = None
        self._prev_point_t_ns: int | None = None
        self._last_sample_t_ns: int | None = None
        self._history: deque[_HistoryEntry] = deque(maxlen=self._history_buffer_size)

        self._pending_onset_ns: int | None = None
        self._window_onset_ns: int | None = None
        self._window_offset_ns: int | None = None
        self._latched: bool = False
        self._peak_velocity_m_s: float = 0.0
        self._sample_count: int = 0
        self._vector_velocity: np.ndarray | None = None
        self._candidate_start_ns: int | None = None
        self._candidate_onset_ns: int | None = None
        self._candidate_point: np.ndarray | None = None
        self._quiet_start_ns: int | None = None
        self._pending_offset_ns: int | None = None
        self._unconfirmed_candidates = 0
        self._rejected_transients = 0
        self._ambiguous_candidates = 0
        self._invalid_samples = 0
        self._valid_observation_ns = 0
        self._first_valid_host_ns: int | None = None
        self._candidate_duration_ms = 0.0
        self._net_velocity_m_s = 0.0

    @classmethod
    def from_config(cls, config: DiscreteCollectionConfig) -> DtNormalizedMotionDetector:
        config.validate()
        prefix = "image" if config.motion_mode == "whole_hand" else "finger"
        return cls(
            motion_mode=config.motion_mode,
            threshold_on_m_s=getattr(config, f"{prefix}_motion_on"),
            threshold_off_m_s=getattr(config, f"{prefix}_motion_off"),
            min_motion_duration_ms=config.min_motion_duration_ms,
            min_still_duration_ms=config.min_still_duration_ms,
            ema_tau_s=config.motion_ema_tau_s,
            max_tracking_gap_ms=config.max_tracking_gap_ms,
            z_weight=config.finger_z_weight, image_z_weight=config.image_z_weight,
        )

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
    def _coerce_point_3d(point_m) -> np.ndarray | None:
        if point_m is None:
            return None
        points = np.asarray(point_m, dtype=np.float64)
        if points.ndim == 1 and points.size >= 3:
            points = points[:3].reshape(1, 3)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            return None
        return points.copy()

    def extract_point_from_frame(self, frame: HandLandmarkFrame) -> np.ndarray | None:
        """Return features in the selected metric, never pretend image motion is meters.

        Whole-hand uses fixed palm center XY and log palm scale (a depth proxy,
        also affected by rotation/perspective). Finger/wrist uses five wrist-relative tips.
        """
        if not frame.hand_detected:
            return None
        if self.motion_mode == "whole_hand":
            points = frame.norm_landmarks_xy
            if points is None or points.shape != (21, 2) or not np.isfinite(points).all():
                return None
            if points.dtype != np.float64:
                # Keep the public frame API's original source-dtype rounding. The
                # MediaPipe backend produces float64 and uses the scalar hot path.
                palm = points[[0, 5, 9, 13, 17]]
                center = palm.mean(axis=0)
                scale = float(np.sqrt(np.mean(np.sum((palm - center)**2, axis=1))))
                if scale <= 1e-6:
                    return None
                return np.array([[center[0], center[1], math.log(scale)]])
            palm = [(float(points[i, 0]), float(points[i, 1])) for i in (0, 5, 9, 13, 17)]
            cx = sum(p[0] for p in palm) / 5
            cy = sum(p[1] for p in palm) / 5
            scale = math.sqrt(sum((x - cx)**2 + (y - cy)**2 for x, y in palm) / 5)
            if scale <= 1e-6:
                return None
            return np.array([[cx, cy, math.log(scale)]])
        points = frame.world_landmarks_m
        if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
            return None
        features = points[[4, 8, 12, 16, 20]]
        np.subtract(features, points[0], out=features)
        return features.astype(np.float64, copy=False)

    def settings(self) -> dict[str, Any]:
        return {
            "motion_mode": self.motion_mode, "metric_unit": self.metric_unit,
            "algorithm": "directional_ema_confirmed_motion_v2",
            "rejection_policy": "resolved_short_candidates_are_not_uncertainty_v1",
            "onset_evidence": "continuous_threshold_and_net_displacement",
            "offset_evidence": "continuous_raw_and_smoothed_stillness",
            "threshold_on": self._threshold_on_m_s, "threshold_off": self._threshold_off_m_s,
            "ema_tau_s": self._ema_tau_s, "min_motion_duration_ms":
                self._min_motion_duration_ns / 1e6,
            "feature": "palm_center_xy_log_scale" if self.motion_mode == "whole_hand"
                else "five_wrist_relative_tips_rms",
            "depth_proxy": self.motion_mode == "whole_hand",
            "min_still_duration_ms": self._min_still_duration_ns / 1e6,
            "z_weight": (self._image_z_weight
                         if self.motion_mode == "whole_hand" else self._z_weight),
            "max_tracking_gap_ms": self._max_tracking_gap_ns / 1e6,
        }

    def update_from_landmark_frame(self, frame: HandLandmarkFrame) -> MotionSampleResult:
        """Update detector directly from a MediaPipe HandLandmarkFrame using frame capture clock."""
        point = self.extract_point_from_frame(frame)
        return self._update_validated_point(point, int(frame.t_host_mono_ns))

    def update(
        self,
        point_m: tuple[float, float, float] | Sequence[float] | np.ndarray | None,
        t_host_mono_ns: int,
    ) -> MotionSampleResult:
        """Process one timestamped feature in the selected metric; confirm temporal evidence."""
        return self._update_validated_point(self._coerce_point_3d(point_m), t_host_mono_ns)

    def _update_validated_point(
        self, pt: np.ndarray | None, t_host_mono_ns: int,
    ) -> MotionSampleResult:
        """Consume an owned, finite feature array from coercion or frame extraction.

        The state machine shares this path after extracting frame features once.
        Public update() still validates and copies caller-owned mutable arrays.
        """
        t_ns = int(t_host_mono_ns)
        if self._last_sample_t_ns is not None and t_ns <= self._last_sample_t_ns:
            return MotionSampleResult(
                state=self._current_state, raw_velocity_m_s=0,
                smoothed_velocity_m_s=self._smoothed_velocity_m_s, dt_s=0,
                t_host_mono_ns=t_ns, latched=self._latched, input_status="stale_ignored",
                evidence_state=self.evidence_state,
            )
        self._sample_count += 1
        # A missing/invalid frame cannot prove stillness. Reacquisition starts a fresh
        # difference segment instead of comparing against a stale pose.
        gap = (self._prev_point_t_ns is not None
               and t_ns - self._prev_point_t_ns > self._max_tracking_gap_ns)
        if pt is None or gap:
            self._invalid_samples += 1
            if self._pending_onset_ns is not None and not self._latched:
                self._unconfirmed_candidates += 1
            self._vector_velocity = None
            self._clear_candidate()
            self._quiet_start_ns = None
            self._pending_offset_ns = None
            self._prev_point_m = None
            self._prev_point_t_ns = None
            self._pending_onset_ns = None
            self._current_state = MotionState.STILL
            self._smoothed_velocity_m_s = 0.0
            self._history.clear()
            if pt is None:
                self._last_sample_t_ns = t_ns
                return MotionSampleResult(
                    state=self._current_state, raw_velocity_m_s=0, smoothed_velocity_m_s=0,
                    dt_s=0, t_host_mono_ns=t_ns, latched=self._latched,
                    input_status="missing_or_invalid", evidence_state=self.evidence_state,
                )

        if self._last_sample_t_ns is not None and t_ns > self._last_sample_t_ns:
            sample_dt_s = (t_ns - self._last_sample_t_ns) / 1_000_000_000.0
        else:
            sample_dt_s = 0.0
        self._last_sample_t_ns = t_ns

        if self._first_valid_host_ns is None:
            self._first_valid_host_ns = t_ns
        raw_velocity_m_s = 0.0
        velocity = None
        effective_dt_s = sample_dt_s
        if pt is not None:
            if self._prev_point_m is not None and self._prev_point_t_ns is not None:
                point_dt_ns = t_ns - self._prev_point_t_ns
                if point_dt_ns > 1_000:  # > 1 microsecond
                    point_dt_s = point_dt_ns / 1_000_000_000.0
                    effective_dt_s = point_dt_s
                    velocity = (self._prev_point_m, point_dt_s)
                    self._valid_observation_ns += point_dt_ns

        # Filter signed components before taking the norm: alternating tracking jitter
        # must not accumulate as a positive movement score.
        alpha_dt = self.compute_alpha_for_dt(effective_dt_s)
        if self._vector_velocity is None:
            self._vector_velocity = np.zeros_like(pt, dtype=np.float64)
        weight = self._image_z_weight if self.motion_mode == "whole_hand" else self._z_weight
        if ((velocity is not None and velocity[0].shape != pt.shape)
                or self._vector_velocity.shape != pt.shape):
            # Preserve the generic update API's NumPy broadcasting on unusual shape changes.
            delta = pt - velocity[0] if velocity is not None else np.zeros_like(pt)
            raw_velocity_m_s = (
                self._feature_norm(delta) / velocity[1] if velocity is not None else 0.0
            )
            speeds = delta / velocity[1] if velocity is not None else delta
            self._vector_velocity = alpha_dt * speeds + (1 - alpha_dt) * self._vector_velocity
            self._smoothed_velocity_m_s = self._feature_norm(self._vector_velocity)
        else:
            raw_squared = smooth_squared = 0.0
            for i in range(len(pt)):
                dx = dy = dz = 0.0
                if velocity is not None:
                    prev, dt_s = velocity
                    dx = float(pt[i, 0]) - float(prev[i, 0])
                    dy = float(pt[i, 1]) - float(prev[i, 1])
                    dz = float(pt[i, 2]) - float(prev[i, 2])
                    raw_squared += dx * dx + dy * dy + weight * dz * dz
                    dx, dy, dz = dx / dt_s, dy / dt_s, dz / dt_s
                vx = alpha_dt * dx + (1 - alpha_dt) * float(self._vector_velocity[i, 0])
                vy = alpha_dt * dy + (1 - alpha_dt) * float(self._vector_velocity[i, 1])
                vz = alpha_dt * dz + (1 - alpha_dt) * float(self._vector_velocity[i, 2])
                self._vector_velocity[i] = vx, vy, vz
                smooth_squared += vx * vx + vy * vy + weight * vz * vz
            if velocity is not None:
                raw_velocity_m_s = math.sqrt(raw_squared / len(pt)) / velocity[1]
            self._smoothed_velocity_m_s = math.sqrt(smooth_squared / len(pt))
        self._prev_point_m = pt
        self._prev_point_t_ns = t_ns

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

        # A threshold crossing is a candidate, never an exported onset. Confirm only
        # after continuous support AND net displacement over the same observed interval.
        if not self._latched:
            if self._current_state == MotionState.STILL:
                if self._smoothed_velocity_m_s >= self._threshold_on_m_s:
                    if self._candidate_start_ns is None:
                        self._candidate_start_ns = t_ns
                        self._candidate_point = pt.copy()
                        self._candidate_onset_ns = self._interpolate_boundary_ns(
                            self._threshold_on_m_s, rising=True,
                        )
                    elapsed = t_ns - self._candidate_start_ns
                    self._candidate_duration_ms = elapsed / 1e6
                    self._net_velocity_m_s = (
                        self._feature_distance(pt, self._candidate_point) / (elapsed / 1e9)
                        if elapsed > 0 else 0.0
                    )
                    if (elapsed >= self._min_motion_duration_ns
                            and self._net_velocity_m_s >= self._threshold_on_m_s):
                        self._current_state = MotionState.MOVING
                        self._pending_onset_ns = self._candidate_onset_ns
                        onset_ns = self._pending_onset_ns
                        self._clear_candidate()
                else:
                    if self._candidate_start_ns is not None:
                        self._unconfirmed_candidates += 1
                        if self._candidate_duration_ms < self._min_motion_duration_ns / 1e6:
                            # A normally ended candidate below the duration requirement is
                            # resolved by that rule, not a missing/contradictory observation.
                            self._rejected_transients += 1
                        else:
                            self._ambiguous_candidates += 1
                    self._clear_candidate()
            elif self._current_state == MotionState.MOVING:
                # Signed EMA crosses zero during reversals; raw speed must also be low.
                quiet = (self._smoothed_velocity_m_s <= self._threshold_off_m_s
                         and raw_velocity_m_s <= self._threshold_off_m_s)
                if quiet:
                    if self._quiet_start_ns is None:
                        self._quiet_start_ns = t_ns
                        self._pending_offset_ns = max(
                            self._interpolate_boundary_ns(self._threshold_off_m_s, rising=False),
                            self._interpolate_boundary_ns(
                                self._threshold_off_m_s, rising=False, raw=True,
                            ),
                        )
                    if t_ns - self._quiet_start_ns >= self._min_still_duration_ns:
                        offset_ns = self._pending_offset_ns
                        self._window_onset_ns = self._pending_onset_ns
                        self._window_offset_ns = offset_ns
                        self._latched = True
                        self._pending_onset_ns = None
                        self._current_state = MotionState.STILL
                else:
                    self._quiet_start_ns = None
                    self._pending_offset_ns = None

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
            evidence_state=self.evidence_state,
            candidate_duration_ms=self._candidate_duration_ms,
            net_velocity_m_s=self._net_velocity_m_s,
        )

    def _feature_norm(self, values: np.ndarray) -> float:
        weight = self._image_z_weight if self.motion_mode == "whole_hand" else self._z_weight
        return float(np.sqrt(np.mean(
            values[:, 0]**2 + values[:, 1]**2 + weight * values[:, 2]**2
        )))

    def _feature_distance(self, point: np.ndarray, origin: np.ndarray) -> float:
        if point.shape != origin.shape:
            return self._feature_norm(point - origin)
        weight = self._image_z_weight if self.motion_mode == "whole_hand" else self._z_weight
        squared = 0.0
        for i in range(len(point)):
            dx = float(point[i, 0]) - float(origin[i, 0])
            dy = float(point[i, 1]) - float(origin[i, 1])
            dz = float(point[i, 2]) - float(origin[i, 2])
            squared += dx * dx + dy * dy + weight * dz * dz
        return math.sqrt(squared / len(point))

    def _clear_candidate(self) -> None:
        self._candidate_start_ns = None
        self._candidate_onset_ns = None
        self._candidate_point = None
        self._candidate_duration_ms = 0.0
        self._net_velocity_m_s = 0.0

    @property
    def evidence_state(self) -> str:
        if self._latched:
            return "latched"
        if self._pending_onset_ns is not None:
            return "settling" if self._quiet_start_ns is not None else "confirmed"
        if self._candidate_start_ns is not None:
            return "candidate"
        return "idle"

    def _interpolate_boundary_ns(
        self, threshold: float, *, rising: bool, raw: bool = False,
    ) -> int:
        if len(self._history) < 2:
            return self._history[-1].t_host_mono_ns if self._history else 0

        entries = list(self._history)
        for idx in range(len(entries) - 1, 0, -1):
            curr = entries[idx]
            prev = entries[idx - 1]
            curr_score = curr.raw_velocity_m_s if raw else curr.smoothed_velocity_m_s
            prev_score = prev.raw_velocity_m_s if raw else prev.smoothed_velocity_m_s
            crossed = (
                (
                    curr_score >= threshold
                    and prev_score < threshold
                )
                if rising
                else (
                    curr_score <= threshold
                    and prev_score > threshold
                )
            )
            if not crossed:
                continue

            delta_v = curr_score - prev_score
            if abs(delta_v) <= 1e-12:
                return curr.t_host_mono_ns

            ratio = min(1.0, max(0.0, (threshold - prev_score) / delta_v))
            dt_ns = curr.t_host_mono_ns - prev.t_host_mono_ns
            return prev.t_host_mono_ns + int(round(dt_ns * ratio))

        return entries[-1].t_host_mono_ns

    def get_window_result(
        self, now_host_mono_ns: int | None = None, *, window_start_ns: int | None = None,
    ) -> MotionWindowResult:
        """Return observed evidence; an unobserved tail cannot extend a motion interval."""
        stale_tail = now_host_mono_ns is not None and (
            self._prev_point_t_ns is None
            or now_host_mono_ns - self._prev_point_t_ns > self._max_tracking_gap_ns
        )
        missing_prefix = window_start_ns is not None and (
            self._first_valid_host_ns is None
            or self._first_valid_host_ns - window_start_ns > self._max_tracking_gap_ns
        )
        insufficient = (
            missing_prefix or
            self._candidate_start_ns is not None or self._ambiguous_candidates > 0
            or self._invalid_samples > 0
            or self._valid_observation_ns < (
                self._min_motion_duration_ns + self._min_still_duration_ns
            )
        )
        uncertain = not self._latched and (
            stale_tail or (self._pending_onset_ns is None and insufficient)
        )
        return MotionWindowResult(
            onset_host_mono_ns=self._window_onset_ns,
            offset_host_mono_ns=self._window_offset_ns,
            latched=self._latched,
            active_onset_host_mono_ns=(self._pending_onset_ns
                                      if not self._latched and not stale_tail else None),
            peak_velocity_m_s=self._peak_velocity_m_s,
            sample_count=self._sample_count,
            uncertain=uncertain,
            unconfirmed_candidates=self._unconfirmed_candidates,
            rejected_transients=self._rejected_transients,
            ambiguous_candidates=self._ambiguous_candidates,
            invalid_samples=self._invalid_samples,
            valid_observation_ms=self._valid_observation_ns / 1e6,
        )

    def reset_window(self) -> None:
        """Reset per-window onset/offset latch while preserving landmark continuity."""
        self._current_state = MotionState.STILL
        self._smoothed_velocity_m_s = 0.0
        self._history.clear()
        self._pending_onset_ns = None
        self._window_onset_ns = None
        self._window_offset_ns = None
        self._latched = False
        self._peak_velocity_m_s = 0.0
        self._sample_count = 0
        self._vector_velocity = None
        self._clear_candidate()
        self._quiet_start_ns = None
        self._pending_offset_ns = None
        self._unconfirmed_candidates = 0
        self._rejected_transients = 0
        self._ambiguous_candidates = 0
        self._invalid_samples = 0
        self._valid_observation_ns = 0
        self._first_valid_host_ns = None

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
