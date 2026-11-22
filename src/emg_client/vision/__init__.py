"""Vision domain package (30-120Hz camera capture, MediaPipe tasks, discrete gesture FSM)."""

from __future__ import annotations

from typing import Protocol


class DataAugmentationHook(Protocol):
    """Zero-overhead reserved post-processing augmentation plugin hook (DEC-002)."""

    def is_enabled(self) -> bool:
        """Return whether post-processing augmentation is enabled."""
        ...
