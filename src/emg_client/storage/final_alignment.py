"""Disk-backed session alignment; never freeze a live extrapolation into the archive."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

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


class FinalAlignmentSpool:
    """One writer, bounded SQLite cache, indexed timestamps and streamed final output.

    A shared notification host time represents its first sample (lowest sequence).
    Seed anchors have NULL sequence and are superseded by observed session samples.
    """

    def __init__(self, directory: Path):
        self.path = directory / "alignment.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            PRAGMA cache_size=-2048;
            PRAGMA temp_store=FILE;
            CREATE TABLE anchors(host INTEGER PRIMARY KEY, seconds REAL NOT NULL, seq INTEGER);
            CREATE TABLE frames(id INTEGER PRIMARY KEY, host INTEGER, seq INTEGER,
                                seconds REAL, payload TEXT, align INTEGER);
            CREATE INDEX frames_capture ON frames(host, seq, id);
            CREATE TABLE events(id INTEGER PRIMARY KEY, host INTEGER, payload TEXT,
                                included INTEGER, align INTEGER);
            CREATE INDEX events_capture ON events(host, id);
        """)

    def anchor(self, host: int, seconds: float, seq: int | None = None) -> None:
        if host < 0 or not math.isfinite(seconds):
            raise ValueError("Invalid EMG alignment anchor")
        self.db.execute(
            """
            INSERT INTO anchors VALUES (?, ?, ?)
            ON CONFLICT(host) DO UPDATE SET seconds=excluded.seconds, seq=excluded.seq
            WHERE anchors.seq IS NULL OR excluded.seq < anchors.seq
        """,
            (host, seconds, seq),
        )

    def frame(self, host: int, seq: int, seconds: float, payload: str, align: bool) -> None:
        self.db.execute(
            "INSERT INTO frames VALUES (NULL, ?, ?, ?, ?, ?)", (host, seq, seconds, payload, align)
        )

    def event(self, event: dict, included: bool, align: bool) -> None:
        host = event["onset_host_mono_ns"]
        if host is None:
            host = event["window_start_host_mono_ns"]
        self.db.execute(
            "INSERT INTO events VALUES (NULL, ?, ?, ?, ?)",
            (host, json.dumps(event, ensure_ascii=False), included, align),
        )

    def clear_frames(self) -> None:
        self.db.execute("DELETE FROM frames")

    def flush(self) -> None:
        self.db.commit()

    def close(self, *, remove: bool = False) -> None:
        self.db.close()
        if remove:
            self.path.unlink(missing_ok=True)

    def _map(self, host: int | None, fallback: float, align: bool) -> tuple[float, str]:
        if not align:
            return fallback, "disabled"
        if host is None or host <= 0:
            return fallback, "missing_host"
        left = self.db.execute(
            "SELECT host, seconds FROM anchors WHERE host <= ? ORDER BY host DESC LIMIT 1",
            (host,),
        ).fetchone()
        right = self.db.execute(
            "SELECT host, seconds FROM anchors WHERE host >= ? ORDER BY host LIMIT 1",
            (host,),
        ).fetchone()
        if left is None and right is None:
            return fallback, "no_anchors"
        if left is not None and right is not None:
            if left[0] == right[0]:
                return left[1], "exact"
            ratio = (host - left[0]) / (right[0] - left[0])
            return left[1] + ratio * (right[1] - left[1]), "bracket"
        descending = left is not None
        pair = self.db.execute(
            "SELECT host, seconds FROM anchors ORDER BY host "
            + ("DESC" if descending else "ASC")
            + " LIMIT 2"
        ).fetchall()  # at most two anchors, including for arbitrarily long sessions
        nearest = pair[0]
        if len(pair) == 1:
            slope, mapping = 1e-9, "single_anchor"
        else:
            a, b = (pair[1], pair[0]) if descending else pair
            slope = EmgTimeAnchorBuffer._compute_safe_slope(*a, *b)
            mapping = "after_last" if descending else "before_first"
        return nearest[1] + (host - nearest[0]) * slope, mapping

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
            for host, seconds, seq in self.db.execute("SELECT * FROM anchors ORDER BY host"):
                if previous is not None and seconds < previous:
                    anchor_regressions += 1
                previous = seconds
                writer.writerow((host, format(seconds, ".17g"), seq))
                counts["alignment_anchors.csv"] += 1
        timestamp_regressions = nonfinite = reordered = invalid_intervals = 0
        previous = None
        if mode == "continuous":
            with (
                (directory / "hand_landmarks.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "vision_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                out.write(
                    "timestamp,"
                    + ",".join(f"lm{i}_{axis}" for i in range(21) for axis in "xyz")
                    + "\n"
                )
                provenance = csv.writer(side)
                provenance.writerow(VISION_COLUMNS)
                for row, (arrival, host, seq, source, payload, align) in enumerate(
                    self.db.execute("SELECT * FROM frames ORDER BY host, seq, id"), 1
                ):
                    stamp, mapping = self._map(host, source, align)
                    timestamp_regressions += int(previous is not None and stamp < previous)
                    nonfinite += int(not math.isfinite(stamp))
                    previous = stamp
                    reordered += int(arrival != row)
                    out.write(f"{stamp:.6f},{payload}\n")
                    provenance.writerow((row, arrival, seq, host, source, stamp, mapping))
                    mappings[mapping] += 1
                    counts["vision_timing.csv"] += 1
        else:
            with (
                (directory / "events.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "events_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                writer, provenance = csv.writer(out), csv.writer(side)
                writer.writerow(("start", "end", "name", "kind"))
                provenance.writerow(EVENT_COLUMNS)
                row = 0
                for arrival, _, payload, included, align in self.db.execute(
                    "SELECT * FROM events ORDER BY host, id"
                ):
                    event = json.loads(payload)
                    start, start_map = self._map(event["onset_host_mono_ns"], event["start"], align)
                    end, end_map = self._map(event["offset_host_mono_ns"], event["end"], align)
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
