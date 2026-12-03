"""Shared local-time presentation and persisted experiment names, independent of Qt."""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo


def _local_datetime(value: str | None, tz: tzinfo | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.strip())
        # Legacy timestamps without an offset still describe the UTC storage clock.
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        return stamp.astimezone(tz)
    except (ValueError, OverflowError, OSError):
        return None


def default_experiment_name(
    created_utc: str | None, finalized_utc: str | None, mode: str,
    *, tz: tzinfo | None = None,
) -> str:
    stamp = _local_datetime(created_utc, tz) or _local_datetime(finalized_utc, tz)
    time_text = stamp.strftime("%Y-%m-%d %H:%M:%S") if stamp else "未记录时间"
    mode_text = "离散手势" if mode == "discrete" else "连续采集"
    return f"{time_text} {mode_text}"


def normalize_experiment_name(
    name: str | None, created_utc: str | None, finalized_utc: str | None, mode: str,
) -> str:
    cleaned = name.strip()[:200].strip() if isinstance(name, str) else ""
    return cleaned or default_experiment_name(created_utc, finalized_utc, mode)


def format_local_datetime_minute(iso_str: str | None, *, tz: tzinfo | None = None) -> str:
    stamp = _local_datetime(iso_str, tz)
    return stamp.strftime("%Y-%m-%d %H:%M") if stamp else "未知"


def format_local_datetime_tooltip(iso_str: str | None, *, tz: tzinfo | None = None) -> str:
    stamp = _local_datetime(iso_str, tz)
    if stamp is None:
        return "未知"
    offset = stamp.strftime("%z")
    return f"{stamp:%Y-%m-%d %H:%M:%S} (UTC{offset[:3]}:{offset[3:5]})"
