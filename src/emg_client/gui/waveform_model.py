"""Single-writer GUI history and shared, bounded peak envelopes.

Logical ranges count from the oldest retained sample. Cache results own their
memory and are read-only; no consumer can hold a view into a subsequently
overwritten ring. View settings and frozen offsets belong to each monitor.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from emg_client.emg.contracts import BleConstants, EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import BIT_FILTER_WARMUP

Envelope = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class EmgRingBufferModel(QObject):
    """One history shared by any number of GUI-thread waveform observers."""

    appended = Signal(object, int)
    cleared = Signal()
    sample_rate_changed = Signal(int)

    def __init__(
        self, *, channels: int = BleConstants.EMG_CHANNEL_COUNT,
        sample_rate_hz: int = BleConstants.MAX_SAMPLE_RATE_HZ,
        history_seconds: float = 6.0,
    ) -> None:
        super().__init__()  # Lifetime follows Python owners, not one particular view.
        if channels <= 0 or sample_rate_hz <= 0 or history_seconds <= 0:
            raise ValueError("channels, sample rate, and history duration must be positive")
        self.channels = int(channels)
        self.sample_rate_hz = int(sample_rate_hz)
        self.history_seconds = float(history_seconds)
        self.head = self.count = 0
        self.next_seq: int | None = None
        self.generation = 0
        self.write_batches = 0
        self._allocate(max(1, round(self.sample_rate_hz * self.history_seconds)))
        self.decimator = WaveformDecimator(self)

    def _allocate(self, capacity: int) -> None:
        self.capacity = capacity
        self.raw = np.full((capacity, self.channels), np.nan, dtype=np.float64)
        self.filtered = np.full_like(self.raw, np.nan)
        self.seq = np.full(capacity, -1, dtype=np.int64)
        self.break_before = np.zeros(capacity, dtype=bool)
        self.sample_status = np.zeros(capacity, dtype=np.uint8)
        self.warmup = np.zeros(capacity, dtype=bool)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (
            self.raw, self.filtered, self.seq, self.break_before, self.warmup, self.sample_status,
        ))

    def _require_writer(self) -> None:
        if QThread.currentThread() != self.thread():
            raise RuntimeError("waveform history must be written on its owning GUI thread")

    def _changed(self) -> None:
        self.generation += 1
        self.decimator.invalidate()

    def spans(self, start: int, stop: int) -> Iterator[tuple[slice, int]]:
        """Yield at most two basic slices and their offsets in the requested range."""
        if not 0 <= start <= stop <= self.count:
            raise ValueError("waveform range must be within retained history")
        size = stop - start
        if not size:
            return
        first = (self.head - self.count + start) % self.capacity
        take = min(size, self.capacity - first)
        yield slice(first, first + take), 0
        if take < size:
            yield slice(0, size - take), take

    def ordered_indices(self) -> np.ndarray:
        """Compatibility/inspection helper; the renderer uses spans instead."""
        return (self.head - self.count + np.arange(self.count)) % self.capacity

    def append_batch(
        self, batch: EmgBatch | EmgStandardizedBatch, *, warmup_samples: int = 0,
    ) -> None:
        self._require_writer()
        if isinstance(batch, EmgStandardizedBatch):
            values = batch.resampled_uv
            if self.sample_rate_hz != batch.sample_rate_hz:
                self.set_sample_rate(batch.sample_rate_hz)
        elif isinstance(batch, EmgBatch):
            values = batch.raw_uv
        else:
            raise TypeError("batch must be an EmgBatch or EmgStandardizedBatch")
        if values.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {values.shape[1]}")
        original_size = batch.sample_count
        if not original_size:
            return
        trim = max(0, original_size - self.capacity)
        size = original_size - trim
        first_seq = int(batch.seq_start) + trim
        gap = not trim and self.next_seq is not None and int(batch.seq_start) != self.next_seq
        self.next_seq = int(batch.seq_start) + original_size
        warm_count = min(size, max(0, int(warmup_samples) - trim))
        split = min(size, self.capacity - self.head)
        # Contiguous slice assignments avoid scatter indices and large temporary matrices.
        for dest, offset, length in (
            (self.head, 0, split), (0, split, size - split),
        ):
            if not length:
                continue
            target = slice(dest, dest + length)
            source = slice(trim + offset, trim + offset + length)
            self.raw[target] = values[source]
            self.filtered[target] = (
                np.nan if batch.filtered_uv is None else batch.filtered_uv[source]
            )
            self.seq[target] = np.arange(first_seq + offset, first_seq + offset + length)
            self.break_before[target] = False
            if isinstance(batch, EmgStandardizedBatch):
                self.sample_status[target] = batch.sample_status[source]
            else:
                self.sample_status[target] = 0
                warm_length = min(length, max(0, warm_count - offset))
                self.sample_status[dest:dest + warm_length] = BIT_FILTER_WARMUP
            self.warmup[target] = self.sample_status[target] & BIT_FILTER_WARMUP
        self.break_before[self.head] = gap
        self.head = (self.head + size) % self.capacity
        self.count = min(self.capacity, self.count + size)
        self.write_batches += 1
        self._changed()
        self.appended.emit(batch, int(warmup_samples))

    def clear(self) -> None:
        self._require_writer()
        self.head = self.count = 0
        self.next_seq = None
        self._changed()
        self.cleared.emit()

    def set_sample_rate(self, sample_rate_hz: int) -> None:
        self._require_writer()
        if sample_rate_hz <= 0:
            raise ValueError("sample rate must be positive")
        self.sample_rate_hz = int(sample_rate_hz)
        capacity = max(1, round(self.sample_rate_hz * self.history_seconds))
        if capacity != self.capacity:
            keep = min(self.count, capacity)
            old_arrays = (
                self.raw, self.filtered, self.seq, self.break_before, self.warmup,
                self.sample_status,
            )
            spans = list(self.spans(self.count - keep, self.count))
            self._allocate(capacity)
            for old, new in zip(old_arrays, (
                self.raw, self.filtered, self.seq, self.break_before, self.warmup,
                self.sample_status,
            ), strict=True):
                for source, offset in spans:
                    new[offset:offset + source.stop - source.start] = old[source]
            self.count = keep
            self.head = keep % capacity
        self._changed()
        self.sample_rate_changed.emit(self.sample_rate_hz)


class WaveformDecimator:
    """Exact legacy min/max and marker semantics without expanding the sample ring."""

    def __init__(self, model: EmgRingBufferModel) -> None:
        # Model owns this object; keep no second strong reference to its QObject wrapper.
        import weakref

        self._model = weakref.ref(model)
        self._cache: OrderedDict[tuple, Envelope] = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit_bytes = 4 * 1024 * 1024
        self.computations = self.hits = 0
        self.sample_values_read = 0

    def invalidate(self) -> None:
        self._cache.clear()
        self.cache_bytes = 0

    def envelope(
        self, start: int, stop: int, width: int, mode: str,
        channels: Sequence[int] | None = None,
    ) -> Envelope:
        model = self._model()
        if model is None:
            raise RuntimeError("waveform history has been released")
        if mode not in {"raw", "filtered"}:
            raise ValueError("display mode must be 'raw' or 'filtered'")
        if not 0 <= start <= stop <= model.count:
            raise ValueError("waveform range must be within retained history")
        selected = tuple(range(model.channels)) if channels is None else tuple(channels)
        if any(not 0 <= ch < model.channels for ch in selected):
            raise ValueError("channel is out of range")
        count = stop - start
        bins = min(max(0, int(width)), count)
        key = (model.generation, start, stop, bins, mode, selected)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.computations += 1
        # Preserve the public full-channel axes; unrequested channels are NaN.
        minima = np.full((bins, model.channels), np.nan)
        maxima = np.full_like(minima, np.nan)
        gaps = np.zeros(bins, dtype=bool)
        warmup_bins = np.zeros(bins, dtype=bool)
        if bins:
            starts = np.arange(bins + 1, dtype=np.int64) * count // bins
            source = model.raw if mode == "raw" else model.filtered
            channel_spans: list[slice] = []
            for ch in selected:
                if channel_spans and channel_spans[-1].stop == ch:
                    channel_spans[-1] = slice(channel_spans[-1].start, ch + 1)
                else:
                    channel_spans.append(slice(ch, ch + 1))
            for span, offset in model.spans(start, stop):
                length = span.stop - span.start
                gap_samples = np.flatnonzero(model.break_before[span]) + offset
                gap_bins = gap_samples * bins // count
                gaps[gap_bins[gap_bins > 0]] = True
                warm = model.warmup[span]
                if mode == "filtered" and warm.any():
                    warmup_bins[(np.flatnonzero(warm) + offset) * bins // count] = True
                    # Reduce basic slices of valid runs, never a full masked sample copy.
                    edges = np.flatnonzero(np.diff(np.r_[False, ~warm, False]))
                    runs = zip(edges[::2], edges[1::2], strict=True)
                else:
                    runs = ((0, length),)
                for lo, hi in runs:
                    first = int(np.searchsorted(starts[1:], offset + lo, side="right"))
                    last = int(np.searchsorted(starts[:-1], offset + hi, side="left"))
                    local_starts = np.maximum(starts[first:last], offset + lo) - offset - lo
                    for ch in channel_spans:
                        values = source[span.start + lo:span.start + hi, ch]
                        minima[first:last, ch] = np.fmin(
                            minima[first:last, ch],
                            np.fmin.reduceat(values, local_starts, axis=0),
                        )
                        maxima[first:last, ch] = np.fmax(
                            maxima[first:last, ch],
                            np.fmax.reduceat(values, local_starts, axis=0),
                        )
                        self.sample_values_read += values.size
            minima[~np.isfinite(minima)] = np.nan
            maxima[~np.isfinite(maxima)] = np.nan
        result = (minima, maxima, gaps, warmup_bins)
        for a in result:
            a.setflags(write=False)
        nbytes = sum(a.nbytes for a in result)
        if nbytes <= self.cache_limit_bytes:
            while self._cache and (
                len(self._cache) >= 8 or self.cache_bytes + nbytes > self.cache_limit_bytes
            ):
                _, evicted = self._cache.popitem(last=False)
                self.cache_bytes -= sum(a.nbytes for a in evicted)
            self._cache[key] = result
            self.cache_bytes += nbytes
        return result
