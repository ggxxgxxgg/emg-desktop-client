"""EMG sample provenance, lossless status sidecars, and objective quality counts."""

from __future__ import annotations

import csv
import math
import operator
from collections.abc import Iterator
from typing import Any, TextIO

import numpy as np

STATUS_NATIVE = np.uint8(0x00)
BIT_DIRECT_INTERPOLATED = np.uint8(0x01)
BIT_FIR_INTERP_INFLUENCED = np.uint8(0x02)
BIT_IIR_INTERP_INFLUENCED = np.uint8(0x04)
BIT_DROPOUT_FILL = np.uint8(0x08)
BIT_FILTER_WARMUP = np.uint8(0x10)
BIT_RATE_DEGRADED = np.uint8(0x20)
BIT_AFTER_EPOCH_BREAK = np.uint8(0x40)
BIT_RESERVED = np.uint8(0x80)

STATUS_RLE_COLUMNS = ("start_row", "count", "status_mask", "clock_epoch")
_STATUS_BITS = {
    "direct_interpolated": BIT_DIRECT_INTERPOLATED,
    "fir_interp_influenced": BIT_FIR_INTERP_INFLUENCED,
    "iir_interp_influenced": BIT_IIR_INTERP_INFLUENCED,
    "dropout_fill": BIT_DROPOUT_FILL,
    "filter_warmup": BIT_FILTER_WARMUP,
    "rate_degraded": BIT_RATE_DEGRADED,
    "after_epoch_break": BIT_AFTER_EPOCH_BREAK,
}


class RleStatusWriter:
    """Write decimal (mask, epoch) runs to a caller-owned text stream."""

    def __init__(self, stream: TextIO) -> None:
        self._writer = csv.writer(stream, lineterminator="\n")
        self._writer.writerow(STATUS_RLE_COLUMNS)
        self._run: tuple[int, int] | None = None
        self._run_count = 0
        self._closed = False
        self.sample_count = 0
        self.run_count = 0

    def append(self, status_mask: np.ndarray, clock_epoch: int) -> None:
        if self._closed:
            raise ValueError("EMG status writer has already finished")
        epoch = operator.index(clock_epoch)
        if epoch < 0 or status_mask.ndim != 1 or status_mask.dtype.kind not in "iu":
            raise ValueError("EMG status requires a nonnegative epoch and one-dimensional integers")
        if status_mask.size and (
            int(status_mask.min()) < 0 or int(status_mask.max()) >= BIT_RESERVED
        ):
            raise ValueError("EMG status masks must be in [0, 127]")

        for mask in status_mask:
            run = (int(mask), epoch)
            if run != self._run:
                self._write_run()
                self._run = run
            self._run_count += 1
            self.sample_count += 1

    def _write_run(self) -> None:
        if self._run is not None:
            start = self.sample_count - self._run_count
            self._writer.writerow((start, self._run_count, *self._run))
            self._run_count = 0
            self.run_count += 1

    def finish(self) -> None:
        """Emit the remaining run without closing the caller's stream."""
        if not self._closed:
            self._write_run()
            self._closed = True


def iter_rle_status(stream: TextIO, expected_rows: int) -> Iterator[tuple[int, int, int, int]]:
    """Validate and yield contiguous runs without materializing the output stream."""
    expected_rows = operator.index(expected_rows)
    if expected_rows < 0:
        raise ValueError("Expected EMG row count must be nonnegative")
    reader = csv.reader(stream, strict=True)
    try:
        if tuple(next(reader, ())) != STATUS_RLE_COLUMNS:
            raise ValueError("Invalid EMG status RLE header")

        offset = 0
        for line, row in enumerate(reader, start=2):
            try:
                start, count, mask, epoch = map(int, row)
            except ValueError as exc:
                raise ValueError(f"Invalid EMG status RLE row at line {line}") from exc
            end = start + count
            if (
                start != offset or count <= 0 or end > expected_rows
                or not 0 <= mask < BIT_RESERVED or epoch < 0
            ):
                raise ValueError(f"Invalid EMG status RLE run at line {line}")
            yield start, count, mask, epoch
            offset = end
    except csv.Error as exc:
        raise ValueError(f"Malformed EMG status RLE CSV at line {reader.line_num}") from exc

    if offset != expected_rows:
        raise ValueError(f"EMG status RLE covers {offset} samples, expected {expected_rows}")


def decode_rle_status(stream: TextIO, expected_rows: int) -> np.ndarray:
    """Decode a status sidecar and enforce its exact alignment with emg.csv."""
    status = np.empty(expected_rows, dtype=np.uint8)
    for start, count, mask, _epoch in iter_rle_status(stream, expected_rows):
        status[start:start + count] = mask
    return status


class ResamplingQualityAccumulator:
    """Keep scalar counts for raw gaps and the statuses of one output stream."""

    def __init__(self) -> None:
        self.raw_samples_received = 0
        self.standardized_samples_written = 0
        self.clock_epoch_breaks = 0
        self.dropout_interval_count = 0
        self.dropout_total_duration_s = 0.0
        self.max_single_gap_ms = 0.0
        self._gap_buckets = dict.fromkeys(("(0,5]", "(5,20]", "(20,100]", ">100"), 0)
        self._status_counts = dict.fromkeys(("native_clean", *_STATUS_BITS), 0)

    def observe_gap(self, missing_ms: float, *, dropout: bool = False) -> None:
        """Observe one within-epoch gap by missing duration, excluding one hardware period."""
        if not math.isfinite(missing_ms) or missing_ms <= 0.0:
            raise ValueError("Missing duration must be finite and positive")
        self.max_single_gap_ms = max(self.max_single_gap_ms, missing_ms)
        if dropout:
            self.dropout_interval_count += 1
            self.dropout_total_duration_s += missing_ms / 1000
        # Round off subtraction noise at exact hardware-grid bucket boundaries.
        missing_ms = round(missing_ms, 8)
        if missing_ms <= 5:
            bucket = "(0,5]"
        elif missing_ms <= 20:
            bucket = "(5,20]"
        elif missing_ms <= 100:
            bucket = "(20,100]"
        else:
            bucket = ">100"
        self._gap_buckets[bucket] += 1

    def observe_status(self, status_mask: np.ndarray) -> None:
        self.standardized_samples_written += len(status_mask)
        self._status_counts["native_clean"] += int(np.count_nonzero(status_mask == STATUS_NATIVE))
        for name, bit in _STATUS_BITS.items():
            self._status_counts[name] += int(np.count_nonzero(status_mask & bit))

    def observe_run(self, mask: int, count: int) -> None:
        """Count a validated RLE run without expanding it."""
        self.standardized_samples_written += count
        self._status_counts["native_clean"] += count if mask == 0 else 0
        for name, bit in _STATUS_BITS.items():
            if mask & int(bit):
                self._status_counts[name] += count

    def snapshot(self) -> dict[str, Any]:
        total = self.standardized_samples_written
        return {
            "raw_samples_received": self.raw_samples_received,
            "standardized_samples_written": total,
            "clock_epoch_breaks": self.clock_epoch_breaks,
            "dropout_interval_count": self.dropout_interval_count,
            "dropout_total_duration_s": self.dropout_total_duration_s,
            "max_single_gap_ms": self.max_single_gap_ms,
            "raw_gap_buckets_ms": self._gap_buckets.copy(),
            "sample_status_counts": self._status_counts.copy(),
            "sample_status_ratios": {
                name: count / total if total else 0.0
                for name, count in self._status_counts.items()
            },
        }
