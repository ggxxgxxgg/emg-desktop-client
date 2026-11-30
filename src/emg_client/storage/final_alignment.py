"""Disk-backed session alignment; never freeze a live extrapolation into the archive."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import struct
from collections import Counter
from collections.abc import Iterable
from itertools import batched, chain
from pathlib import Path

import numpy as np

from emg_client.vision.contracts import HAND_LANDMARK_CSV_COLUMNS
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer

ANCHOR_COLUMNS = ("host_mono_ns", "stream_seconds", "sample_seq")
VISION_COLUMNS = ("row", "arrival", "seq", "host_mono_ns", "source_seconds", "timestamp", "mapping")
EVENT_COLUMNS = (
    "row",
    "arrival",
    "trial_no",
    "detection_status",
    "onset_host_mono_ns",
    "offset_host_mono_ns",
    "source_start",
    "source_end",
    "start",
    "end",
    "start_mapping",
    "end_mapping",
    "source_event",
)
TIMING_COLUMNS = {
    "alignment_anchors.csv": ANCHOR_COLUMNS,
    "vision_timing.csv": VISION_COLUMNS,
    "events_timing.csv": EVENT_COLUMNS,
}
_DOUBLE = struct.Struct("<d")
_LANDMARK_FRAME = struct.Struct(f"<{len(HAND_LANDMARK_CSV_COLUMNS)}d")
_LANDMARK_COORDINATES = struct.Struct(f"<{len(HAND_LANDMARK_CSV_COLUMNS) - 1}d")
_LANDMARK_HEADER = ",".join(HAND_LANDMARK_CSV_COLUMNS) + "\n"
_LANDMARK_ROW = ",".join(["%.6f"] * len(HAND_LANDMARK_CSV_COLUMNS)) + "\n"
_ANCHORS_BY_HOST = "SELECT host, seconds, seq FROM anchors ORDER BY host"
_OFFSET_BATCH_ROWS = 256

Anchor = tuple[int, float, int | None]
StagedFrame = tuple[int, int, float, bytes, bool]


class _OrderedAnchorMapping:
    """Map a nondecreasing sequence of host timestamps with two lookahead boundaries."""

    def __init__(self, anchors: Iterable[Anchor]):
        self._anchors = iter(anchors)
        self._previous = None
        self._left = next(self._anchors, None)
        self._right = next(self._anchors, None)

    def map(self, host: int | None, fallback: float, align: bool) -> tuple[float, str]:
        if not align:
            return fallback, "disabled"
        if host is None or host <= 0:
            return fallback, "missing_host"
        left, right = self._left, self._right
        if left is None:
            return fallback, "no_anchors"
        if host < left[0]:
            if right is None:
                return left[1] + (host - left[0]) * 1e-9, "single_anchor"
            slope = EmgTimeAnchorBuffer._compute_safe_slope(left[0], left[1], right[0], right[1])
            return left[1] + (host - left[0]) * slope, "before_first"

        while right is not None and right[0] <= host:
            self._previous = left
            left, right = right, next(self._anchors, None)
        self._left, self._right = left, right
        if host == left[0]:
            return left[1], "exact"
        if right is not None:
            ratio = (host - left[0]) / (right[0] - left[0])
            return left[1] + ratio * (right[1] - left[1]), "bracket"
        previous = self._previous
        if previous is None:
            return left[1] + (host - left[0]) * 1e-9, "single_anchor"
        slope = EmgTimeAnchorBuffer._compute_safe_slope(previous[0], previous[1], left[0], left[1])
        return left[1] + (host - left[0]) * slope, "after_last"


class FinalAlignmentSpool:
    """One writer, bounded SQLite cache, indexed timestamps and streamed final output.

    A shared notification host time represents its first sample (lowest sequence).
    Seed anchors have NULL sequence and are superseded by observed session samples.
    """

    def __init__(self, directory: Path):
        self.path = directory / "alignment.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-2048;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE anchors(host INTEGER PRIMARY KEY, seconds REAL NOT NULL, seq INTEGER);
            CREATE TABLE frames(id INTEGER PRIMARY KEY, host INTEGER, seq INTEGER,
                                seconds REAL, payload BLOB, align INTEGER);
            CREATE INDEX frames_capture ON frames(host, seq, id);
            CREATE TABLE events(id INTEGER PRIMARY KEY, host INTEGER, offset_host INTEGER,
                                payload TEXT, included INTEGER, align INTEGER);
            CREATE INDEX events_capture ON events(host, id);
            CREATE INDEX events_offset ON events(offset_host, id) WHERE align AND offset_host > 0;
            CREATE TABLE event_offsets(id INTEGER PRIMARY KEY, stamp BLOB, mapping TEXT);
        """)

    def anchors(self, rows: Iterable[Anchor]) -> None:
        def validated_rows():
            for host, seconds, seq in rows:
                if host < 0 or not math.isfinite(seconds):
                    raise ValueError("Invalid EMG alignment anchor")
                yield host, seconds, seq

        self.db.executemany(
            """
            INSERT INTO anchors VALUES (?, ?, ?)
            ON CONFLICT(host) DO UPDATE SET seconds=excluded.seconds, seq=excluded.seq
            WHERE anchors.seq IS NULL OR excluded.seq < anchors.seq
        """,
            validated_rows(),
        )

    @staticmethod
    def pack_frame(
        host: int, seq: int, source: float, provisional: float, landmarks: np.ndarray, align: bool,
    ) -> StagedFrame:
        # Recovery needs the provisional timestamp bit for bit, including -0.0 and NaN.
        payload = _DOUBLE.pack(provisional) + np.asarray(landmarks, dtype="<f8").tobytes()
        return host, seq, source, payload, align

    def frames(self, rows: Iterable[StagedFrame]) -> None:
        # Keep a retry from appending the successful prefix of a failed batch again.
        self.db.execute("SAVEPOINT frame_batch")
        try:
            self.db.executemany("INSERT INTO frames VALUES (NULL, ?, ?, ?, ?, ?)", rows)
            self.db.execute("RELEASE frame_batch")
        except Exception:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK TO frame_batch")
                self.db.execute("RELEASE frame_batch")
            raise

    def event(self, event: dict, included: bool, align: bool) -> None:
        host = event["onset_host_mono_ns"]
        if host is None:
            host = event["window_start_host_mono_ns"]
        payload = json.dumps(event, ensure_ascii=False)
        self.db.execute(
            "INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?)",
            (host, event["offset_host_mono_ns"], payload, included, align),
        )

    def clear_frames(self) -> None:
        self.db.execute("DELETE FROM frames")

    def flush(self) -> None:
        self.db.commit()

    def close(self, *, remove: bool = False) -> None:
        self.db.close()
        if remove:
            self.path.unlink(missing_ok=True)

    def write_recovery_frames(self, directory: Path) -> None:
        """Materialize accepted frames in arrival order with their provisional timestamps."""
        path = directory / "hand_landmarks.csv"
        pending = path.with_suffix(".csv.partial")
        with pending.open("w", encoding="utf-8") as out:
            out.write(_LANDMARK_HEADER)
            for (payload,) in self.db.execute("SELECT payload FROM frames ORDER BY id"):
                out.write(_LANDMARK_ROW % _LANDMARK_FRAME.unpack(payload))
        pending.replace(path)

    def _stage_event_offsets(self) -> None:
        # Offsets are independent of onset order. Sort by each endpoint's own index and
        # join the results by arrival ID, keeping the intermediate in the disk-backed spool.
        self.db.execute("DELETE FROM event_offsets")
        mapper = _OrderedAnchorMapping(self.db.execute(_ANCHORS_BY_HOST))
        offsets = self.db.execute("""
            SELECT id, offset_host FROM events
            WHERE align AND offset_host > 0 ORDER BY offset_host, id
        """)

        def mapped_offsets():
            for arrival, host in offsets:
                stamp, mapping = mapper.map(host, 0.0, True)
                # SQLite REAL would turn a computed NaN into NULL and discard signed zero.
                yield arrival, _DOUBLE.pack(stamp), mapping

        for rows in batched(mapped_offsets(), _OFFSET_BATCH_ROWS):
            values = ", ".join(["(?, ?, ?)"] * len(rows))
            self.db.execute(
                "INSERT INTO event_offsets VALUES " + values,
                tuple(chain.from_iterable(rows)),
            )

    def finalize(self, directory: Path, mode: str) -> dict:
        """Materialize final CSVs without loading a session into Python memory.

        Invalid time axes are retained and flagged, never clamped to fabricate validity.
        """
        self.flush()
        counts = Counter(
            {
                "alignment_anchors.csv": 0,
                "vision_timing.csv" if mode == "continuous" else "events_timing.csv": 0,
            }
        )
        mappings = Counter()
        anchor_regressions = 0
        previous = None
        with (directory / "alignment_anchors.csv").open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(ANCHOR_COLUMNS)
            for host, seconds, seq in self.db.execute(_ANCHORS_BY_HOST):
                if previous is not None and seconds < previous:
                    anchor_regressions += 1
                previous = seconds
                writer.writerow((host, format(seconds, ".17g"), seq))
                counts["alignment_anchors.csv"] += 1
        timestamp_regressions = nonfinite = reordered = invalid_intervals = 0
        previous = None
        mapper = _OrderedAnchorMapping(self.db.execute(_ANCHORS_BY_HOST))
        if mode == "continuous":
            with (
                (directory / "hand_landmarks.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "vision_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                out.write(_LANDMARK_HEADER)
                provenance = csv.writer(side)
                provenance.writerow(VISION_COLUMNS)
                for row, (arrival, host, seq, source, payload, align) in enumerate(
                    self.db.execute("SELECT * FROM frames ORDER BY host, seq, id"), 1
                ):
                    # SQLite represents a NaN source timestamp as NULL.
                    stamp, mapping = mapper.map(host, math.nan if source is None else source, align)
                    timestamp_regressions += int(previous is not None and stamp < previous)
                    nonfinite += int(not math.isfinite(stamp))
                    previous = stamp
                    reordered += int(arrival != row)
                    coordinates = _LANDMARK_COORDINATES.unpack_from(payload, _DOUBLE.size)
                    out.write(_LANDMARK_ROW % ((stamp,) + coordinates))
                    provenance.writerow((row, arrival, seq, host, source, stamp, mapping))
                    mappings[mapping] += 1
                    counts["vision_timing.csv"] += 1
        else:
            self._stage_event_offsets()
            with (
                (directory / "events.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "events_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                writer, provenance = csv.writer(out), csv.writer(side)
                writer.writerow(("start", "end", "name", "kind"))
                provenance.writerow(EVENT_COLUMNS)
                row = 0
                for arrival, payload, included, align, end_stamp, end_map in self.db.execute("""
                    SELECT e.id, e.payload, e.included, e.align, o.stamp, o.mapping
                    FROM events e LEFT JOIN event_offsets o ON o.id = e.id ORDER BY e.host, e.id
                """):
                    event = json.loads(payload)
                    start, start_map = mapper.map(
                        event["onset_host_mono_ns"], event["start"], align,
                    )
                    if end_map is None:
                        end_map = "missing_host" if align else "disabled"
                    end = (
                        _DOUBLE.unpack(end_stamp)[0]
                        if end_stamp is not None and end_map != "no_anchors"
                        else event["end"]
                    )
                    if included:
                        row += 1
                        timestamp_regressions += int(previous is not None and start < previous)
                        invalid_intervals += int(end < start)
                        nonfinite += int(not (math.isfinite(start) and math.isfinite(end)))
                        previous = start
                        writer.writerow(
                            (f"{start:.6f}", f"{end:.6f}", event["name"], event["kind"])
                        )
                        mappings[start_map] += 1
                        mappings[end_map] += 1
                    provenance.writerow(
                        (
                            row if included else "",
                            arrival,
                            event["trial_no"],
                            event["detection_status"],
                            event["onset_host_mono_ns"],
                            event["offset_host_mono_ns"],
                            event["start"],
                            event["end"],
                            start,
                            end,
                            start_map,
                            end_map,
                            payload,
                        )
                    )
                    counts["events_timing.csv"] += 1
        return {
            "method": "finalized_emg_brackets",
            "anchor_policy": "first_sample_per_host_lowest_sequence",
            "anchors": counts["alignment_anchors.csv"],
            "anchor_regressions": anchor_regressions,
            "timestamp_regressions": timestamp_regressions,
            "nonfinite_timestamps": nonfinite,
            "invalid_intervals": invalid_intervals,
            "reordered_frames": reordered,
            "mapping_counts": dict(mappings),
            "sidecar_rows": dict(counts),
            "valid": not (
                anchor_regressions or timestamp_regressions or nonfinite or invalid_intervals
            ),
        }
