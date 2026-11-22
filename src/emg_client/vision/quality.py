"""Capture quality three-state evaluation aligned with Android CaptureQuality.kt."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

TOTAL_LANDMARKS = 21
WEAK_SCORE_THRESHOLD = 0.60
LOW_FPS_THRESHOLD = 15.0
EDGE_MARGIN = 0.04

# Thumb-first finger landmark index groups (Android D10: thumb wins ties)
FINGER_GROUPS: tuple[tuple[str, range], ...] = (
    ("拇指", range(1, 5)),
    ("食指", range(5, 9)),
    ("中指", range(9, 13)),
    ("无名指", range(13, 17)),
    ("小指", range(17, 21)),
)


class CaptureQualityState(StrEnum):
    """Primary 3-state capture quality status."""

    TRACKED = "TRACKED"
    WEAK = "WEAK"
    NO_HAND = "NO_HAND"


def is_edge_point(x: float, y: float, margin: float = EDGE_MARGIN) -> bool:
    """Return True if a normalized landmark (x, y) is near or outside the frame border."""
    return x < margin or x > (1.0 - margin) or y < margin or y > (1.0 - margin)


@dataclass(frozen=True, slots=True)
class CaptureQuality:
    """Single-frame MediaPipe hand tracking quality snapshot (aligned with CaptureQuality.kt)."""

    state: CaptureQualityState
    handedness: str | None
    handedness_score: float | None
    visible_points: int
    total_points: int = TOTAL_LANDMARKS
    near_edge: bool = False
    weakest_group: str | None = None
    fps: float = 0.0

    @classmethod
    def no_hand(cls, fps: float = 0.0) -> CaptureQuality:
        """Construct a NO_HAND quality snapshot."""
        return cls(
            state=CaptureQualityState.NO_HAND,
            handedness=None,
            handedness_score=None,
            visible_points=0,
            total_points=TOTAL_LANDMARKS,
            near_edge=False,
            weakest_group=None,
            fps=float(fps),
        )

    @classmethod
    def evaluate(
        cls,
        handedness: str | None,
        handedness_score: float | None,
        points_xy: Sequence[tuple[float, float]] | np.ndarray | None,
        fps: float = 0.0,
    ) -> CaptureQuality:
        """Evaluate capture quality from 21 normalized (x, y) landmarks and handedness."""
        if points_xy is None:
            return cls.no_hand(fps=fps)

        if isinstance(points_xy, np.ndarray):
            if (
                points_xy.ndim != 2
                or points_xy.shape[0] < TOTAL_LANDMARKS
                or points_xy.shape[1] < 2
            ):
                return cls.no_hand(fps=fps)
            coords: list[tuple[float, float]] = [
                (float(points_xy[i, 0]), float(points_xy[i, 1]))
                for i in range(TOTAL_LANDMARKS)
            ]
        else:
            if len(points_xy) < TOTAL_LANDMARKS:
                return cls.no_hand(fps=fps)
            coords = [(float(pt[0]), float(pt[1])) for pt in points_xy[:TOTAL_LANDMARKS]]

        visible = 0
        near_edge = False
        for x, y in coords:
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                visible += 1
            if is_edge_point(x, y):
                near_edge = True

        weakest_group: str | None = None
        worst_count = 0
        for group_name, index_range in FINGER_GROUPS:
            count = sum(1 for idx in index_range if is_edge_point(coords[idx][0], coords[idx][1]))
            # Strict '>' preserves thumb priority on ties (Android CaptureQuality.kt:102)
            if count > worst_count:
                worst_count = count
                weakest_group = group_name

        norm_handedness = handedness.strip().lower() if handedness else None
        score_val = float(handedness_score) if handedness_score is not None else None
        fps_val = float(fps)

        low_score = score_val is not None and score_val < WEAK_SCORE_THRESHOLD
        low_fps = fps_val > 0.0 and fps_val < LOW_FPS_THRESHOLD
        incomplete = visible < TOTAL_LANDMARKS
        weak = low_score or low_fps or incomplete or near_edge

        return cls(
            state=CaptureQualityState.WEAK if weak else CaptureQualityState.TRACKED,
            handedness=norm_handedness,
            handedness_score=score_val,
            visible_points=visible,
            total_points=TOTAL_LANDMARKS,
            near_edge=near_edge,
            weakest_group=weakest_group,
            fps=fps_val,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "handedness": self.handedness,
            "handedness_score": self.handedness_score,
            "visible_points": self.visible_points,
            "total_points": self.total_points,
            "near_edge": self.near_edge,
            "weakest_group": self.weakest_group,
            "fps": self.fps,
        }


__all__ = [
    "EDGE_MARGIN",
    "FINGER_GROUPS",
    "LOW_FPS_THRESHOLD",
    "TOTAL_LANDMARKS",
    "WEAK_SCORE_THRESHOLD",
    "CaptureQuality",
    "CaptureQualityState",
    "is_edge_point",
]
