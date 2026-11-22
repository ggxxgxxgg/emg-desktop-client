"""Zero-overhead reserved data augmentation plugin hook for vision and discrete flows (DEC-002)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from emg_client.vision.contracts import HandLandmarkFrame


class DataAugmentationHook(Protocol):
    """Reserved post-processing data augmentation plugin interface (DEC-002)."""

    def is_enabled(self) -> bool:
        """Return True if augmentation hook should execute on output frames/events."""
        ...

    def apply_continuous(self, frame: HandLandmarkFrame) -> HandLandmarkFrame:
        """Transform or pass through a continuous HandLandmarkFrame."""
        ...

    def apply_discrete_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Transform or pass through a discrete gesture event payload."""
        ...


class NoOpAugmentationHook:
    """Default zero-copy, zero-overhead augmentation hook when disabled (DEC-002)."""

    __slots__ = ("_enabled",)

    def __init__(self, enabled: bool = False) -> None:
        self._enabled = bool(enabled)

    def is_enabled(self) -> bool:
        return self._enabled

    def apply_continuous(self, frame: HandLandmarkFrame) -> HandLandmarkFrame:
        return frame

    def apply_discrete_event(self, event: dict[str, Any]) -> dict[str, Any]:
        return event


class CallableAugmentationHook:
    """Pluggable callback-backed augmentation hook for custom post-processing extensions."""

    __slots__ = ("_continuous_fn", "_discrete_fn", "_enabled")

    def __init__(
        self,
        *,
        enabled: bool = True,
        continuous_fn: Callable[[HandLandmarkFrame], HandLandmarkFrame] | None = None,
        discrete_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._continuous_fn = continuous_fn
        self._discrete_fn = discrete_fn

    def is_enabled(self) -> bool:
        return self._enabled

    def apply_continuous(self, frame: HandLandmarkFrame) -> HandLandmarkFrame:
        if not self._enabled or self._continuous_fn is None:
            return frame
        return self._continuous_fn(frame)

    def apply_discrete_event(self, event: dict[str, Any]) -> dict[str, Any]:
        if not self._enabled or self._discrete_fn is None:
            return event
        return self._discrete_fn(event)


def apply_continuous_hook_if_enabled(
    frame: HandLandmarkFrame,
    hook: DataAugmentationHook | None,
) -> HandLandmarkFrame:
    """Fast-path dispatch: zero copy and zero invocation when hook is None or disabled."""
    if hook is None or not hook.is_enabled():
        return frame
    return hook.apply_continuous(frame)


def apply_discrete_hook_if_enabled(
    event: dict[str, Any],
    hook: DataAugmentationHook | None,
) -> dict[str, Any]:
    """Fast-path dispatch for discrete events: zero copy when hook is None or disabled."""
    if hook is None or not hook.is_enabled():
        return event
    return hook.apply_discrete_event(event)


__all__ = [
    "CallableAugmentationHook",
    "DataAugmentationHook",
    "NoOpAugmentationHook",
    "apply_continuous_hook_if_enabled",
    "apply_discrete_hook_if_enabled",
]
