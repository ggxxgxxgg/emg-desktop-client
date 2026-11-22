"""Storage domain package (P4 streaming bundle writer, dual EMG CSVs, SQLite ledger, GC engine)."""

from __future__ import annotations

BUNDLE_SCHEMA_VERSION = "emg_session_bundle_v1"
PRIMARY_FILTERED_EMG_FILENAME = "emg.csv"
SIDECAR_RAW_EMG_FILENAME = "emg_raw.csv"

__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "PRIMARY_FILTERED_EMG_FILENAME",
    "SIDECAR_RAW_EMG_FILENAME",
]
