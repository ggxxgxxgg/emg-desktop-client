"""Bounded 16-channel EMG history and min/max-preserving Qt waveform monitor."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from emg_client.emg.contracts import BleConstants, EmgBatch


class EmgWaveformMonitor(QWidget):
    """Display a rolling raw or filtered waveform without dropping narrow peaks."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        channels: int = BleConstants.EMG_CHANNEL_COUNT,
        sample_rate_hz: int = BleConstants.MAX_SAMPLE_RATE_HZ,
        history_seconds: float = 6.0,
        refresh_hz: int = 60,
    ) -> None:
        super().__init__(parent)
        if channels <= 0 or sample_rate_hz <= 0 or history_seconds <= 0:
            raise ValueError("channels, sample rate, and history duration must be positive")
        if not 1 <= refresh_hz <= 240:
            raise ValueError("refresh_hz must be between 1 and 240")

        self.channels = int(channels)
        self.sample_rate_hz = int(sample_rate_hz)
        self.history_seconds = float(history_seconds)
        self.refresh_hz = int(refresh_hz)
        self.capacity = max(1, round(self.sample_rate_hz * self.history_seconds))
        self._raw = np.full((self.capacity, self.channels), np.nan, dtype=np.float64)
        self._filtered = np.full_like(self._raw, np.nan)
        self._seq = np.full(self.capacity, -1, dtype=np.int64)
        self._break_before = np.zeros(self.capacity, dtype=bool)
        self._warmup = np.zeros(self.capacity, dtype=bool)
        self._head = 0
        self._count = 0
        self._next_seq: int | None = None
        self._display_mode = "filtered"
        self.painted_frames = 0
        self.last_paint_duration_ms = 0.0
        self.last_paint_sample_count = 0
        self._dirty = True

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("滤波波形", userData="filtered")
        self.mode_combo.addItem("原始波形", userData="raw")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.sample_label = QLabel("等待 EMG 数据", self)
        self.sample_label.setProperty("role", "muted")
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 4)
        controls.addWidget(QLabel("显示", self))
        controls.addWidget(self.mode_combo)
        controls.addStretch(1)
        controls.addWidget(self.sample_label)
        self.canvas = _WaveformCanvas(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(1, round(1000 / self.refresh_hz)))
        self._timer.timeout.connect(self._paint_if_needed)
        self._timer.start()

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @property
    def sample_count(self) -> int:
        return self._count

    def start(self) -> None:
        """Start the paint timer after a host pauses or hides the monitor."""
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        """Stop the GUI timer without affecting sample acquisition."""
        self._timer.stop()

    def set_sample_rate(self, sample_rate_hz: int) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample rate must be positive")
        self.sample_rate_hz = int(sample_rate_hz)
        new_capacity = max(1, round(self.sample_rate_hz * self.history_seconds))
        if new_capacity != self.capacity:
            old = self._ordered_indices()
            raw = self._raw[old].copy()
            filtered = self._filtered[old].copy()
            seq = self._seq[old].copy()
            breaks = self._break_before[old].copy()
            warmup = self._warmup[old].copy()
            keep = min(raw.shape[0], new_capacity)
            self.capacity = new_capacity
            self._raw = np.full((new_capacity, self.channels), np.nan, dtype=np.float64)
            self._filtered = np.full_like(self._raw, np.nan)
            self._seq = np.full(new_capacity, -1, dtype=np.int64)
            self._break_before = np.zeros(new_capacity, dtype=bool)
            self._warmup = np.zeros(new_capacity, dtype=bool)
            self._count = keep
            self._head = keep % new_capacity
            if keep:
                self._raw[:keep] = raw[-keep:]
                self._filtered[:keep] = filtered[-keep:]
                self._seq[:keep] = seq[-keep:]
                self._break_before[:keep] = breaks[-keep:]
                self._warmup[:keep] = warmup[-keep:]
        self._dirty = True

    def set_display_mode(self, mode: str) -> None:
        if mode not in {"raw", "filtered"}:
            raise ValueError("display mode must be 'raw' or 'filtered'")
        self._display_mode = mode
        index = self.mode_combo.findData(mode)
        if index >= 0 and self.mode_combo.currentIndex() != index:
            self.mode_combo.setCurrentIndex(index)
        self._dirty = True

    def _mode_changed(self, index: int) -> None:
        self._display_mode = str(self.mode_combo.itemData(index))
        self._dirty = True

    def append_batch(self, batch: EmgBatch, *, warmup_samples: int = 0) -> None:
        """Copy a complete EMG batch into a fixed-capacity sample ring."""
        if not isinstance(batch, EmgBatch):
            raise TypeError("batch must be an EmgBatch")
        if batch.raw_uv.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {batch.raw_uv.shape[1]}")
        size = batch.sample_count
        if size == 0:
            return
        raw = np.asarray(batch.raw_uv, dtype=np.float64)
        filtered = (
            np.full_like(raw, np.nan)
            if batch.filtered_uv is None
            else np.asarray(batch.filtered_uv, dtype=np.float64)
        )
        warmup = np.zeros(size, dtype=bool)
        warmup[:min(size, max(0, int(warmup_samples)))] = True

        first_seq = int(batch.seq_start)
        is_gap = self._next_seq is not None and first_seq != self._next_seq
        self._next_seq = first_seq + size
        if size > self.capacity:
            trim = size - self.capacity
            raw = raw[trim:]
            filtered = filtered[trim:]
            warmup = warmup[trim:]
            first_seq += trim
            size = self.capacity
            is_gap = False

        positions = (self._head + np.arange(size)) % self.capacity
        self._raw[positions] = raw
        self._filtered[positions] = filtered
        self._seq[positions] = np.arange(first_seq, first_seq + size, dtype=np.int64)
        self._break_before[positions] = False
        self._break_before[positions[0]] = is_gap
        self._warmup[positions] = warmup
        self._head = (self._head + size) % self.capacity
        self._count = min(self.capacity, self._count + size)
        self.sample_label.setText(f"{self._count:,} samples")
        self._dirty = True

    def clear(self) -> None:
        self._head = 0
        self._count = 0
        self._next_seq = None
        self._dirty = True
        self.sample_label.setText("等待 EMG 数据")
        self.canvas.update()

    def _ordered_indices(self) -> np.ndarray:
        start = (self._head - self._count) % self.capacity
        return (start + np.arange(self._count)) % self.capacity

    def envelope(self, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return per-pixel channel minima, maxima, discontinuities, and warmup marks."""
        bins = min(max(0, int(width)), self._count)
        if bins == 0:
            shape = (0, self.channels)
            return (
                np.empty(shape), np.empty(shape), np.empty(0, dtype=bool),
                np.empty(0, dtype=bool),
            )
        indices = self._ordered_indices()
        values = (self._raw if self._display_mode == "raw" else self._filtered)[indices]
        if self._display_mode == "filtered":
            values = values.copy()
            values[self._warmup[indices]] = np.nan
        starts = (np.arange(bins + 1, dtype=np.int64) * self._count) // bins
        minima = np.fmin.reduceat(values, starts[:-1], axis=0)
        maxima = np.fmax.reduceat(values, starts[:-1], axis=0)
        minima[~np.isfinite(minima)] = np.nan
        maxima[~np.isfinite(maxima)] = np.nan
        gaps = np.zeros(bins, dtype=bool)
        warmup_bins = np.zeros(bins, dtype=bool)
        gap_indices = np.flatnonzero(self._break_before[indices])
        if gap_indices.size:
            gap_bins = (gap_indices * bins) // self._count
            gap_bins = gap_bins[gap_bins > 0]
            gaps[gap_bins] = True
        sample_to_bin = (np.arange(self._count, dtype=np.int64) * bins) // self._count
        if self._display_mode == "filtered":
            np.logical_or.at(warmup_bins, sample_to_bin, self._warmup[indices])
        return minima, maxima, gaps, warmup_bins

    def _paint_if_needed(self) -> None:
        if self._dirty:
            self._dirty = False
            self.canvas.update()

    def _draw(self, painter: QPainter, width: int, height: int) -> None:
        painter.fillRect(0, 0, width, height, self.palette().base())
        if not self._count:
            painter.setPen(self.palette().color(self.palette().ColorRole.Mid))
            painter.drawText(12, 24, "等待 EMG 数据")
            return
        filtered_samples = self._filtered[self._ordered_indices()]
        if self._display_mode == "filtered" and not np.isfinite(filtered_samples).any():
            painter.setPen(self.palette().color(self.palette().ColorRole.Mid))
            painter.drawText(12, 24, "等待滤波数据")
            return

        minima, maxima, gaps, warmup_bins = self.envelope(width)
        bins = minima.shape[0]
        if not np.isfinite(minima).any() and not np.isfinite(maxima).any():
            painter.setPen(self.palette().color(self.palette().ColorRole.Mid))
            painter.drawText(12, 24, "滤波预热中")
            return
        row_height = max(1.0, height / self.channels)
        extent = np.concatenate((minima, maxima), axis=0)
        max_abs = max(1e-9, float(np.nanmax(np.abs(extent))))
        palette = self.palette()
        grid_color = palette.color(palette.ColorRole.Midlight)
        text_color = palette.color(palette.ColorRole.Mid)
        wave = QColor("#397A96")
        if palette.color(palette.ColorRole.Base).lightness() < 128:
            wave = QColor("#78BCD6")
        for channel in range(self.channels):
            top = channel * row_height
            bottom = (channel + 1) * row_height
            center = (top + bottom) / 2
            half_height = max(1.0, row_height * 0.40)
            painter.setPen(QPen(grid_color, 1))
            painter.drawLine(0, round(bottom - 1), width, round(bottom - 1))
            if self._display_mode == "filtered" and warmup_bins.any():
                marker = QColor(wave)
                marker.setAlpha(95)
                painter.setPen(QPen(marker, 2))
                for bin_index in np.flatnonzero(warmup_bins):
                    x0 = int(bin_index * width / bins)
                    x1 = int((bin_index + 1) * width / bins)
                    painter.drawLine(x0, round(top + 3), max(x0 + 1, x1), round(top + 3))
            valid = (
                np.isfinite(minima[:, channel])
                & np.isfinite(maxima[:, channel])
            )
            valid_indices = np.flatnonzero(valid)
            if valid_indices.size:
                split_points = np.flatnonzero(
                    (np.diff(valid_indices) != 1) | gaps[valid_indices[1:]]
                ) + 1
                for segment in np.split(valid_indices, split_points):
                    if not segment.size:
                        continue
                    x_coords = (segment + 0.5) * width / bins
                    y_max = center - maxima[segment, channel] / max_abs * half_height
                    y_min = center - minima[segment, channel] / max_abs * half_height
                    path = QPainterPath()
                    path.moveTo(QPointF(float(x_coords[0]), float(y_max[0])))
                    for x, y in zip(x_coords[1:], y_max[1:], strict=True):
                        path.lineTo(QPointF(float(x), float(y)))
                    for x, y in zip(x_coords[::-1], y_min[::-1], strict=True):
                        path.lineTo(QPointF(float(x), float(y)))
                    path.closeSubpath()
                    painter.setPen(QPen(wave, 1.1))
                    fill = QColor(wave)
                    fill.setAlpha(48)
                    painter.setBrush(fill)
                    painter.drawPath(path)
            painter.setPen(text_color)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawText(4, int(top + 13), f"{channel + 1:02d}")


class _WaveformCanvas(QWidget):
    def __init__(self, monitor: EmgWaveformMonitor) -> None:
        super().__init__(monitor)
        self.monitor = monitor
        self.setMinimumHeight(220)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        start_ns = time.perf_counter_ns()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.monitor._draw(painter, self.width(), self.height())
        painter.end()
        self.monitor.last_paint_duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
        self.monitor.last_paint_sample_count = self.monitor.sample_count
        self.monitor.painted_frames += 1


__all__ = ["EmgWaveformMonitor"]
