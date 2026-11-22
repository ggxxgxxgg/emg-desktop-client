"""EMG domain package (FAD3 parser, device sources, and real-time preprocessing pipeline)."""

from __future__ import annotations

EMG_CHANNEL_COUNT = 16
EMG_RAW_MIDPOINT = 32768
EMG_UV_SCALE = 0.195

__all__ = ["EMG_CHANNEL_COUNT", "EMG_RAW_MIDPOINT", "EMG_UV_SCALE"]
