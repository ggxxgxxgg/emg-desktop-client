"""Bounded 16-channel EMG history and min/max-preserving Qt waveform monitor."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from emg_client.emg.contracts import BleConstants, EmgBatch
from emg_client.gui.theme import get_theme_tokens

_LEFT_GUTTER_PX = 56
_RIGHT_PAD_PX = 12
_TOP_PAD_PX = 8
_BOTTOM_AXIS_PX = 24
_UV_SCALE_STEPS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0)
_NORM_SCALE_STEPS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
_VIEW_WINDOW_STEPS = (6.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.025)


def _format_duration_label(seconds: float) -> str:
    if seconds >= 1.0 - 1e-6:
        return f"{seconds:g} 秒"
    ms = seconds * 1000.0
    if abs(ms - round(ms)) < 1e-3:
        return f"{round(ms):d} ms"
    return f"{ms:.1f} ms"


def _format_duration_compact(seconds: float) -> str:
    if seconds >= 1.0 - 1e-6:
        return f"{seconds:.1f} s"
    ms = seconds * 1000.0
    if abs(ms - round(ms)) < 0.05:
        return f"{round(ms):d} ms"
    return f"{ms:.1f} ms"


def _nice_scale(raw_max: float) -> float:
    if not math.isfinite(raw_max) or raw_max <= 1e-9:
        return 1.0
    exponent = math.floor(math.log10(raw_max))
    base = 10.0**exponent
    fraction = raw_max / base
    for step in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 7.5, 10.0):
        if fraction <= step + 1e-9:
            return step * base
    return 10.0 * base


def _format_scale(value: float, unit: str) -> str:
    if unit == "µV":
        if value >= 10:
            return f"±{value:.0f} µV"
        return f"±{value:.2g} µV"
    return f"±{value:.2f} {unit}"


class EmgWaveformMonitor(QWidget):
    """Display a rolling raw or filtered waveform without dropping narrow peaks."""

    channel_focus_changed = Signal(object)
    view_seconds_changed = Signal(object)
    batch_appended = Signal(object, int)
    cleared = Signal()
    sample_rate_changed = Signal(int)
    processing_changed = Signal(str, bool)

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
        self._theme = "light"
        self._display_mode = "filtered"
        self._view_seconds: float | None = None
        self._fixed_scale: float | None = None
        self._focused_channel: int | None = None
        self._hovered_channel: int | None = None
        self._signal_normalized = False
        self._rectify_mode = "none"
        self._acquisition_active = False
        self._has_received_data = False
        self._last_scale_value = 0.0
        self.painted_frames = 0
        self.last_paint_duration_ms = 0.0
        self.last_paint_sample_count = 0
        self._dirty = True

        self.mode_combo = QComboBox(self)
        self.mode_combo.setAccessibleName("波形信号类型")
        self.mode_combo.addItem("滤波波形", userData="filtered")
        self.mode_combo.addItem("原始波形", userData="raw")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)

        self.window_combo = QComboBox(self)
        self.window_combo.setAccessibleName("波形时间窗")
        self.window_combo.setToolTip("选择最近显示的时间范围（也可在波形区直接滚动鼠标滚轮缩放）")
        for seconds in self._view_steps():
            label = _format_duration_label(seconds)
            data = None if seconds >= self.history_seconds - 1e-6 else seconds
            self.window_combo.addItem(label, userData=data)
        self.window_combo.currentIndexChanged.connect(self._window_changed)

        self.scale_combo = QComboBox(self)
        self.scale_combo.setAccessibleName("波形幅度刻度")
        for label, value in (
            ("自动幅度", None),
            ("±10 µV", 10.0),
            ("±25 µV", 25.0),
            ("±50 µV", 50.0),
            ("±100 µV", 100.0),
            ("±250 µV", 250.0),
            ("±500 µV", 500.0),
            ("±1000 µV", 1000.0),
            ("±2000 µV", 2000.0),
            ("±0.25 (归一化)", 0.25),
            ("±0.5 (归一化)", 0.5),
            ("±1.0 (归一化)", 1.0),
            ("±2.0 (归一化)", 2.0),
        ):
            self.scale_combo.addItem(label, userData=value)
        self.scale_combo.currentIndexChanged.connect(self._scale_changed)

        self.zoom_out_button = QPushButton("－", self)
        self.zoom_out_button.setProperty("role", "compactGhost")
        self.zoom_out_button.setFixedWidth(28)
        self.zoom_out_button.setAccessibleName("缩小波形幅度")
        self.zoom_out_button.setToolTip("缩小波幅（增大显示量程，支持全通道与单通道；Ctrl+滚轮下）")
        self.zoom_out_button.clicked.connect(self.zoom_scale_out)

        self.zoom_in_button = QPushButton("＋", self)
        self.zoom_in_button.setProperty("role", "compactGhost")
        self.zoom_in_button.setFixedWidth(28)
        self.zoom_in_button.setAccessibleName("放大波形幅度")
        self.zoom_in_button.setToolTip("放大波幅（提高显示灵敏度，支持全通道与单通道；Ctrl+滚轮上）")
        self.zoom_in_button.clicked.connect(self.zoom_scale_in)

        self.auto_scale_button = QPushButton("自动", self)
        self.auto_scale_button.setProperty("role", "compactGhost")
        self.auto_scale_button.setEnabled(False)
        self.auto_scale_button.setToolTip("恢复自适应幅度刻度")
        self.auto_scale_button.clicked.connect(lambda: self.set_fixed_scale(None))

        self.channel_combo = QComboBox(self)
        self.channel_combo.setAccessibleName("波形通道聚焦")
        self.channel_combo.addItem("全部通道", userData=None)
        for ch in range(self.channels):
            self.channel_combo.addItem(f"CH{ch + 1:02d}", userData=ch)
        self.channel_combo.currentIndexChanged.connect(self._channel_changed)

        self.prev_channel_button = QPushButton("◀", self)
        self.prev_channel_button.setProperty("role", "compactGhost")
        self.prev_channel_button.setFixedWidth(28)
        self.prev_channel_button.setAccessibleName("上一通道")
        self.prev_channel_button.setToolTip("查看上一通道")
        self.prev_channel_button.hide()
        self.prev_channel_button.clicked.connect(lambda: self.step_focused_channel(-1))

        self.next_channel_button = QPushButton("▶", self)
        self.next_channel_button.setProperty("role", "compactGhost")
        self.next_channel_button.setFixedWidth(28)
        self.next_channel_button.setAccessibleName("下一通道")
        self.next_channel_button.setToolTip("查看下一通道")
        self.next_channel_button.hide()
        self.next_channel_button.clicked.connect(lambda: self.step_focused_channel(1))

        self.all_channels_button = QPushButton("返回 16 通道", self)
        self.all_channels_button.setProperty("role", "ghost")
        self.all_channels_button.hide()
        self.all_channels_button.clicked.connect(lambda: self.set_focused_channel(None))

        self.hint_label = QLabel("点 CHxx 或双击放大单道 · 滚轮缩放时间 · Ctrl+滚轮调幅", self)
        self.hint_label.setProperty("role", "caption")
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        self.scale_label = QLabel("单位 µV", self)
        self.scale_label.setProperty("role", "muted")
        self.sample_label = QLabel("等待 EMG 数据", self)
        self.sample_label.setProperty("role", "muted")
        self.processing_label = QLabel(self)
        self.processing_label.setProperty("role", "caption")
        self.processing_label.setWordWrap(True)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 4)
        controls.setSpacing(6)
        display_lbl = QLabel("显示", self)
        display_lbl.setProperty("role", "caption")
        controls.addWidget(display_lbl)
        controls.addWidget(self.mode_combo)
        controls.addWidget(self.window_combo)
        scale_lbl = QLabel("幅度", self)
        scale_lbl.setProperty("role", "caption")
        controls.addWidget(scale_lbl)
        controls.addWidget(self.scale_combo)
        controls.addWidget(self.zoom_out_button)
        controls.addWidget(self.zoom_in_button)
        controls.addWidget(self.auto_scale_button)
        controls.addStretch(1)

        channel_row = QHBoxLayout()
        channel_row.setContentsMargins(0, 0, 0, 4)
        channel_row.setSpacing(6)
        ch_lbl = QLabel("通道", self)
        ch_lbl.setProperty("role", "caption")
        channel_row.addWidget(ch_lbl)
        channel_row.addWidget(self.channel_combo)
        channel_row.addWidget(self.prev_channel_button)
        channel_row.addWidget(self.next_channel_button)
        channel_row.addWidget(self.all_channels_button)
        channel_row.addWidget(self.hint_label)
        channel_row.addStretch(1)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 4)
        meta_row.setSpacing(8)
        meta_row.addWidget(self.scale_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.sample_label)

        self.canvas = _WaveformCanvas(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(controls)
        layout.addLayout(channel_row)
        layout.addWidget(self.processing_label)
        layout.addLayout(meta_row)
        layout.addWidget(self.canvas, 1)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(1, round(1000 / self.refresh_hz)))
        self._timer.timeout.connect(self._paint_if_needed)
        self._timer.start()
        self._refresh_processing_label()

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @property
    def sample_count(self) -> int:
        return self._count

    @property
    def focused_channel(self) -> int | None:
        return self._focused_channel

    @property
    def current_unit(self) -> str:
        if self._display_mode == "filtered" and self._signal_normalized:
            return "归一化"
        return "µV"

    def set_signal_normalized(self, normalized: bool) -> None:
        normalized = bool(normalized)
        if normalized != self._signal_normalized:
            self._signal_normalized = normalized
            self._dirty = True
            self._refresh_meta_labels()
            self._refresh_processing_label()
            self.processing_changed.emit(self._rectify_mode, self._signal_normalized)

    def set_rectify_mode(self, mode: str) -> None:
        if mode == self._rectify_mode:
            return
        self._rectify_mode = mode
        self._refresh_processing_label()
        self.processing_changed.emit(self._rectify_mode, self._signal_normalized)

    def _refresh_processing_label(self) -> None:
        name = {"none": "滤波波形", "full_wave": "全波整流", "rms": "RMS 波形"}[
            self._rectify_mode
        ]
        self.mode_combo.setItemText(self.mode_combo.findData("filtered"), name)
        if self._display_mode == "raw":
            text = "原始波形：未滤波、未整流。"
        else:
            text = {
                "none": "滤波波形：未整流，保留正负值。",
                "full_wave": "全波整流：取绝对值，负半波翻至零线上方。",
                "rms": "RMS：显示窗口均方根，为非负幅值。",
            }[self._rectify_mode]
            if self._signal_normalized:
                text += " 后续已归一化，最终正负与尺度取决于归一化方式。"
        self.processing_label.setText(text)
        self.mode_combo.setToolTip(text)

    def set_acquisition_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._acquisition_active:
            self._acquisition_active = active
            self._refresh_meta_labels()
            self._dirty = True

    def start(self) -> None:
        """Start the paint timer after a host pauses or hides the monitor."""
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        """Stop the GUI timer without affecting sample acquisition."""
        self._timer.stop()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh_hint_visibility()

    def _refresh_hint_visibility(self) -> None:
        self.hint_label.setVisible(self._focused_channel is None and self.width() >= 520)

    def _view_steps(self) -> tuple[float, ...]:
        steps = [self.history_seconds]
        steps.extend(s for s in _VIEW_WINDOW_STEPS if s < self.history_seconds - 1e-6)
        return tuple(steps)

    def zoom_time_in(self) -> float:
        """Zoom into a shorter recent time window anchored at 0.0 s."""
        steps = self._view_steps()
        current = self._view_seconds if self._view_seconds is not None else self.history_seconds
        if self._view_seconds is None and self._count > 0:
            buffered_s = self._count / max(1, self.sample_rate_hz)
            current = min(current, buffered_s)
        smaller = [s for s in steps if s < current * 0.99]
        target = smaller[0] if smaller else steps[-1]
        self.set_view_seconds(target)
        return target

    def zoom_time_out(self) -> float | None:
        """Expand the displayed recent time window back toward full history."""
        if self._view_seconds is None:
            return None
        steps = self._view_steps()
        current = self._view_seconds
        larger = [s for s in steps if s > current * 1.01]
        buffered_s = self._count / max(1, self.sample_rate_hz) if self._count > 0 else None
        if not larger or larger[-1] >= self.history_seconds - 1e-6:
            self.set_view_seconds(None)
            return None
        target = larger[-1]
        if buffered_s is not None and target >= buffered_s - 1e-6:
            self.set_view_seconds(None)
            return None
        self.set_view_seconds(target)
        return target

    def _scale_steps(self) -> tuple[float, ...]:
        return _NORM_SCALE_STEPS if self.current_unit == "归一化" else _UV_SCALE_STEPS

    def _effective_scale(self) -> float:
        if self._fixed_scale is not None:
            return self._fixed_scale
        if self._last_scale_value > 0:
            return self._last_scale_value
        return 1.0 if self.current_unit == "归一化" else 250.0

    def zoom_scale_in(self) -> float:
        """Halve/tighten amplitude range (magnify signal peaks)."""
        current = self._effective_scale()
        steps = self._scale_steps()
        smaller = [s for s in steps if s < current * 0.99]
        target = smaller[-1] if smaller else steps[0]
        self.set_fixed_scale(target)
        return target

    def zoom_scale_out(self) -> float:
        """Expand amplitude range (shrink tall peaks to fit)."""
        current = self._effective_scale()
        steps = self._scale_steps()
        larger = [s for s in steps if s > current * 1.01]
        target = larger[0] if larger else steps[-1]
        self.set_fixed_scale(target)
        return target

    def step_focused_channel(self, delta: int) -> None:
        """Cycle through channels in single-channel magnified view."""
        if self._focused_channel is None:
            self.set_focused_channel(0 if delta >= 0 else self.channels - 1)
            return
        self.set_focused_channel((self._focused_channel + delta) % self.channels)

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
        self._refresh_meta_labels()
        self._dirty = True
        self.sample_rate_changed.emit(self.sample_rate_hz)

    def set_display_mode(self, mode: str) -> None:
        if mode not in {"raw", "filtered"}:
            raise ValueError("display mode must be 'raw' or 'filtered'")
        self._display_mode = mode
        index = self.mode_combo.findData(mode)
        if index >= 0 and self.mode_combo.currentIndex() != index:
            with QSignalBlocker(self.mode_combo):
                self.mode_combo.setCurrentIndex(index)
        self._refresh_meta_labels()
        self._dirty = True

    def set_view_seconds(self, seconds: float | None) -> None:
        if seconds is None or float(seconds) >= self.history_seconds - 1e-6:
            self._view_seconds = None
        else:
            self._view_seconds = max(0.01, float(seconds))
        target = self._view_seconds
        idx = -1
        for i in range(self.window_combo.count()):
            data = self.window_combo.itemData(i)
            if target is None and data is None:
                idx = i
                break
            if target is not None and data is not None and abs(float(data) - target) < 1e-4:
                idx = i
                break
        if idx >= 0 and self.window_combo.currentIndex() != idx:
            with QSignalBlocker(self.window_combo):
                self.window_combo.setCurrentIndex(idx)
        self._refresh_meta_labels()
        self._dirty = True
        self.view_seconds_changed.emit(self._view_seconds)
        self.canvas.update()

    def set_fixed_scale(self, scale: float | None) -> None:
        self._fixed_scale = None if scale is None else max(1e-6, float(scale))
        self.auto_scale_button.setEnabled(self._fixed_scale is not None)
        with QSignalBlocker(self.scale_combo):
            if self._fixed_scale is None:
                self.scale_combo.setCurrentIndex(0)
            else:
                idx = self.scale_combo.findData(self._fixed_scale)
                if idx >= 0:
                    self.scale_combo.setCurrentIndex(idx)
        self._refresh_meta_labels()
        self._dirty = True

    def set_focused_channel(self, channel: int | None) -> None:
        if channel is not None and not (0 <= channel < self.channels):
            raise ValueError(f"channel must be in 0..{self.channels - 1}")
        self._focused_channel = channel
        idx = self.channel_combo.findData(channel)
        if idx >= 0 and self.channel_combo.currentIndex() != idx:
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(idx)
        focused = channel is not None
        self.prev_channel_button.setVisible(focused)
        self.next_channel_button.setVisible(focused)
        self.all_channels_button.setVisible(focused)
        self._refresh_hint_visibility()
        self._refresh_meta_labels()
        self.channel_focus_changed.emit(channel)
        self._dirty = True

    def sync_from(self, source: EmgWaveformMonitor) -> None:
        """Copy buffer history and current display settings from another monitor."""
        if source is self:
            return
        self.set_sample_rate(source.sample_rate_hz)
        ordered = source._ordered_indices()
        keep = min(ordered.size, self.capacity)
        self.clear()
        if keep:
            tail = ordered[-keep:]
            self._raw[:keep] = source._raw[tail]
            self._filtered[:keep] = source._filtered[tail]
            self._seq[:keep] = source._seq[tail]
            self._break_before[:keep] = source._break_before[tail]
            self._warmup[:keep] = source._warmup[tail]
            self._count = keep
            self._head = keep % self.capacity
            self._next_seq = source._next_seq
            self._has_received_data = source._has_received_data
        self.set_theme(source._theme)
        self.set_signal_normalized(source._signal_normalized)
        self.set_rectify_mode(source._rectify_mode)
        self.set_acquisition_active(source._acquisition_active)
        self.set_display_mode(source._display_mode)
        self.set_view_seconds(source._view_seconds)
        self.set_fixed_scale(source._fixed_scale)
        self.set_focused_channel(source._focused_channel)
        self._refresh_meta_labels()
        self._dirty = True
        self.canvas.update()

    def _mode_changed(self, index: int) -> None:
        self._display_mode = str(self.mode_combo.itemData(index))
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._dirty = True

    def _window_changed(self, index: int) -> None:
        self.set_view_seconds(self.window_combo.itemData(index))

    def _scale_changed(self, index: int) -> None:
        self.set_fixed_scale(self.scale_combo.itemData(index))

    def _channel_changed(self, index: int) -> None:
        self.set_focused_channel(self.channel_combo.itemData(index))

    def append_batch(self, batch: EmgBatch, *, warmup_samples: int = 0) -> None:
        """Copy a complete EMG batch into a fixed-capacity sample ring."""
        if not isinstance(batch, EmgBatch):
            raise TypeError("batch must be an EmgBatch")
        if batch.raw_uv.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {batch.raw_uv.shape[1]}")
        size = batch.sample_count
        if size == 0:
            return
        self._has_received_data = True
        raw = np.asarray(batch.raw_uv, dtype=np.float64)
        filtered = (
            np.full_like(raw, np.nan)
            if batch.filtered_uv is None
            else np.asarray(batch.filtered_uv, dtype=np.float64)
        )
        warmup = np.zeros(size, dtype=bool)
        warmup[: min(size, max(0, int(warmup_samples)))] = True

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
        self._refresh_meta_labels()
        self._dirty = True
        self.batch_appended.emit(batch, int(warmup_samples))

    def clear(self) -> None:
        self._head = 0
        self._count = 0
        self._next_seq = None
        self._has_received_data = False
        self._last_scale_value = 0.0
        self._dirty = True
        self._refresh_meta_labels()
        self.canvas.update()
        self.cleared.emit()

    def _refresh_meta_labels(self) -> None:
        if not self._count:
            self.sample_label.setText("等待 EMG 数据")
            self.scale_label.setText(f"单位 {self.current_unit}")
            return
        visible = self._visible_count()
        duration_s = visible / max(1, self.sample_rate_hz)
        dur_text = _format_duration_compact(duration_s)
        state = "实时" if self._acquisition_active else "末段"
        if visible < self._count:
            self.sample_label.setText(
                f"{state} · {self.sample_rate_hz} Hz · 最近 {dur_text} "
                f"({visible:,} / {self._count:,} 样本)"
            )
        else:
            self.sample_label.setText(
                f"{state} · {self.sample_rate_hz} Hz · {dur_text} ({self._count:,} 样本)"
            )
        view_tag = (
            f"CH{self._focused_channel + 1:02d} · "
            if self._focused_channel is not None
            else f"{self.channels} 通道 · "
        )
        if self._fixed_scale is not None:
            self.scale_label.setText(
                f"{view_tag}固定 {_format_scale(self._fixed_scale, self.current_unit)}"
            )
        elif self._last_scale_value > 0:
            self.scale_label.setText(
                f"{view_tag}自动 {_format_scale(self._last_scale_value, self.current_unit)}"
            )
        else:
            self.scale_label.setText(f"{view_tag}自动 · {self.current_unit}")

    def _ordered_indices(self) -> np.ndarray:
        start = (self._head - self._count) % self.capacity
        return (start + np.arange(self._count)) % self.capacity

    def _visible_count(self) -> int:
        if self._view_seconds is None:
            return self._count
        return min(self._count, max(1, round(self.sample_rate_hz * self._view_seconds)))

    def _visible_indices(self) -> np.ndarray:
        ordered = self._ordered_indices()
        keep = self._visible_count()
        return ordered[-keep:] if keep < ordered.size else ordered

    def envelope(self, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return per-pixel channel minima, maxima, discontinuities, and warmup marks."""
        indices = self._visible_indices()
        count = indices.size
        bins = min(max(0, int(width)), count)
        if bins == 0:
            shape = (0, self.channels)
            return (
                np.empty(shape),
                np.empty(shape),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=bool),
            )
        values = (self._raw if self._display_mode == "raw" else self._filtered)[indices]
        if self._display_mode == "filtered":
            values = values.copy()
            values[self._warmup[indices]] = np.nan
        starts = (np.arange(bins + 1, dtype=np.int64) * count) // bins
        minima = np.fmin.reduceat(values, starts[:-1], axis=0)
        maxima = np.fmax.reduceat(values, starts[:-1], axis=0)
        minima[~np.isfinite(minima)] = np.nan
        maxima[~np.isfinite(maxima)] = np.nan
        gaps = np.zeros(bins, dtype=bool)
        warmup_bins = np.zeros(bins, dtype=bool)
        gap_indices = np.flatnonzero(self._break_before[indices])
        if gap_indices.size:
            gap_bins = (gap_indices * bins) // count
            gap_bins = gap_bins[gap_bins > 0]
            gaps[gap_bins] = True
        sample_to_bin = (np.arange(count, dtype=np.int64) * bins) // count
        if self._display_mode == "filtered":
            np.logical_or.at(warmup_bins, sample_to_bin, self._warmup[indices])
        return minima, maxima, gaps, warmup_bins

    def _paint_if_needed(self) -> None:
        if self._dirty:
            self._dirty = False
            self.canvas.update()

    def set_theme(self, theme: str) -> None:
        self._theme = "dark" if theme == "dark" else "light"
        self._dirty = True
        self.canvas.update()

    def _theme_tokens(self) -> dict[str, str]:
        return get_theme_tokens(self._theme)

    def _draw(self, painter: QPainter, width: int, height: int) -> None:
        tokens = self._theme_tokens()
        bg = QColor(tokens["surface_subtle"])
        surface = QColor(tokens["surface"])
        border = QColor(tokens["border"])
        grid_color = QColor(tokens["border_subtle"])
        text_color = QColor(tokens["text"])
        muted_color = QColor(tokens["muted"])
        wave = QColor(tokens["signal"])
        warning_color = QColor(tokens["warning"])
        accent_color = QColor(tokens["accent"])
        accent_soft = QColor(tokens["accent_soft"])

        painter.fillRect(0, 0, width, height, surface)

        if not self._count:
            self._draw_message(
                painter,
                width,
                height,
                border,
                bg,
                text_color,
                muted_color,
                "等待 EMG 波形数据",
                "连接 Mock 或蓝牙腕带并点击“开始采集”后，在此展示 16 通道实时信号。",
            )
            return

        indices = self._visible_indices()
        filtered_samples = self._filtered[indices]
        if self._display_mode == "filtered" and not np.isfinite(filtered_samples).any():
            self._draw_message(
                painter,
                width,
                height,
                border,
                bg,
                text_color,
                muted_color,
                "滤波数据等待中",
                "当前仅收到原始通道样本；可切换上方“显示 -> 原始波形”查看。",
            )
            return

        plot_x0 = min(_LEFT_GUTTER_PX, max(36, width // 7))
        plot_w = max(20, width - plot_x0 - _RIGHT_PAD_PX)
        plot_y0 = _TOP_PAD_PX
        plot_h = max(32, height - _TOP_PAD_PX - _BOTTOM_AXIS_PX)

        minima, maxima, gaps, warmup_bins = self.envelope(plot_w)
        bins = minima.shape[0]
        if not np.isfinite(minima).any() and not np.isfinite(maxima).any():
            self._draw_message(
                painter,
                width,
                height,
                border,
                bg,
                warning_color,
                muted_color,
                "滤波预热中（暂不绘制伪平线）",
                "可切换“原始波形”核对未滤波信号，预热完成后自动恢复滤波曲线。",
            )
            return

        channels_to_draw = (
            [self._focused_channel]
            if self._focused_channel is not None
            else list(range(self.channels))
        )
        selected_extent = np.concatenate(
            (minima[:, channels_to_draw], maxima[:, channels_to_draw]), axis=0
        )
        observed_max = float(np.nanmax(np.abs(selected_extent)))
        max_abs = (
            self._fixed_scale
            if self._fixed_scale is not None
            else _nice_scale(observed_max)
        )
        if abs(max_abs - self._last_scale_value) > 1e-6:
            self._last_scale_value = max_abs
            self._refresh_meta_labels()

        # Draw dedicated gutter and rounded plot container so channel labels stay legible.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(grid_color, 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(plot_x0, plot_y0, plot_w, plot_h), 10, 10)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        row_count = len(channels_to_draw)
        inner_y0 = plot_y0 + 3.0
        inner_h = max(24.0, plot_h - 6.0)
        row_height = max(12.0, inner_h / row_count)
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)

        for idx, channel in enumerate(channels_to_draw):
            top = inner_y0 + idx * row_height
            bottom = top + row_height
            center = (top + bottom) / 2.0
            half_height = max(2.0, row_height * (0.42 if row_count == 1 else 0.39))
            hovered = row_count > 1 and self._hovered_channel == channel

            if hovered:
                hover_bg = QColor(accent_soft)
                hover_bg.setAlpha(145)
                painter.fillRect(
                    QRectF(plot_x0 + 2, top, max(1.0, plot_w - 4), row_height), hover_bg
                )
            elif idx % 2 == 1 and row_count > 1:
                painter.fillRect(
                    QRectF(plot_x0 + 2, top, max(1.0, plot_w - 4), row_height), surface
                )

            # Zero baseline
            baseline_pen = QPen(grid_color, 1, Qt.PenStyle.DotLine)
            painter.setPen(baseline_pen)
            painter.drawLine(
                QPointF(plot_x0 + 2, center), QPointF(plot_x0 + plot_w - 2, center)
            )

            if row_count == 1:
                for factor in (-0.5, 0.5):
                    y_ref = center - factor * half_height
                    painter.drawLine(
                        QPointF(plot_x0 + 2, y_ref), QPointF(plot_x0 + plot_w - 2, y_ref)
                    )

            # Row divider
            if idx < row_count - 1:
                painter.setPen(QPen(grid_color, 1))
                painter.drawLine(QPointF(4, bottom), QPointF(plot_x0 + plot_w - 2, bottom))

            # Warmup zone marker (never masquerading as flat line)
            if self._display_mode == "filtered" and warmup_bins.any():
                marker = QColor(warning_color)
                marker.setAlpha(150)
                painter.setPen(QPen(marker, 2.5))
                for bin_index in np.flatnonzero(warmup_bins):
                    x0 = plot_x0 + bin_index * plot_w / bins
                    x1 = plot_x0 + (bin_index + 1) * plot_w / bins
                    painter.drawLine(QPointF(x0, top + 3), QPointF(max(x0 + 1.0, x1), top + 3))

            # Gap break markers
            if gaps.any():
                gap_pen = QPen(warning_color, 1.0, Qt.PenStyle.DashLine)
                painter.setPen(gap_pen)
                for bin_index in np.flatnonzero(gaps):
                    gx = plot_x0 + bin_index * plot_w / bins
                    painter.drawLine(QPointF(gx, top + 1), QPointF(gx, bottom - 1))

            valid = np.isfinite(minima[:, channel]) & np.isfinite(maxima[:, channel])
            valid_indices = np.flatnonzero(valid)
            if valid_indices.size:
                split_points = (
                    np.flatnonzero((np.diff(valid_indices) != 1) | gaps[valid_indices[1:]]) + 1
                )
                for segment in np.split(valid_indices, split_points):
                    if not segment.size:
                        continue
                    x_coords = plot_x0 + (segment + 0.5) * plot_w / bins
                    max_norm = np.clip(maxima[segment, channel] / max_abs, -1.0, 1.0)
                    min_norm = np.clip(minima[segment, channel] / max_abs, -1.0, 1.0)
                    y_max = center - max_norm * half_height
                    y_min = center - min_norm * half_height
                    if row_count == 1:
                        px_per_bin = plot_w / max(1, bins)
                        is_single_sample_bins = bool(np.allclose(y_max, y_min, atol=1e-6))
                        top_pts = [
                            QPointF(float(x), float(y))
                            for x, y in zip(x_coords, y_max, strict=True)
                        ]
                        if not is_single_sample_bins:
                            bot_pts = [
                                QPointF(float(x), float(y))
                                for x, y in zip(x_coords, y_min, strict=True)
                            ]
                            fill = QColor(wave)
                            fill.setAlpha(46)
                            painter.setPen(Qt.PenStyle.NoPen)
                            painter.setBrush(fill)
                            painter.drawPolygon(QPolygonF(top_pts + bot_pts[::-1]))
                        if px_per_bin >= 2.0:
                            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                        painter.setPen(QPen(wave, 1.35 if px_per_bin >= 2.0 else 1.0))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        if len(top_pts) == 1:
                            if is_single_sample_bins:
                                painter.drawEllipse(top_pts[0], 2.0, 2.0)
                            else:
                                painter.drawLine(top_pts[0], bot_pts[0])
                        else:
                            painter.drawPolyline(QPolygonF(top_pts))
                            if not is_single_sample_bins:
                                painter.drawPolyline(QPolygonF(bot_pts))
                        if is_single_sample_bins and px_per_bin >= 6.0:
                            painter.setPen(Qt.PenStyle.NoPen)
                            painter.setBrush(wave)
                            for pt in top_pts:
                                painter.drawEllipse(pt, 2.2, 2.2)
                        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                    else:
                        hi = y_max.copy()
                        lo = y_min.copy()
                        if hi.size > 1:
                            hi[1:] = np.minimum(hi[1:], y_min[:-1])
                            lo[1:] = np.maximum(lo[1:], y_max[:-1])
                        lo = np.maximum(lo, hi + 0.6)
                        painter.setPen(QPen(wave, 1))
                        painter.drawLines(
                            [
                                QLineF(float(x), float(ya), float(x), float(yb))
                                for x, ya, yb in zip(x_coords, hi, lo, strict=True)
                            ]
                        )

            # Clickable channel pill in dedicated left gutter
            chip_w = max(24.0, plot_x0 - 8.0)
            chip_h = 22.0 if row_count == 1 else min(max(13.0, row_height - 3.0), 20.0)
            chip_y = (
                center - chip_h / 2.0
                if row_count > 1
                else max(top + 22.0, min(bottom - 24.0 - chip_h, center - chip_h / 2.0))
            )
            chip_rect = QRectF(3.0, chip_y, chip_w, chip_h)
            is_active = row_count == 1 or hovered
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(accent_color if is_active else grid_color, 1))
            painter.setBrush(accent_soft if is_active else surface)
            painter.drawRoundedRect(chip_rect, 5, 5)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(accent_color if is_active else text_color)
            painter.drawText(
                chip_rect,
                Qt.AlignmentFlag.AlignCenter,
                f"CH{channel + 1:02d}",
            )
            if row_count == 1:
                painter.setPen(muted_color)
                unit = self.current_unit
                painter.drawText(
                    QRectF(4, top + 4, plot_x0 - 10, 18),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                    f"+{max_abs:g}",
                )
                painter.drawText(
                    QRectF(4, bottom - 22, plot_x0 - 10, 18),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                    f"-{max_abs:g} {unit}",
                )

        # Bottom time axis
        self._draw_time_axis(
            painter, plot_x0, plot_y0 + plot_h, plot_w, indices.size, muted_color, text_color
        )

    def _draw_time_axis(
        self,
        painter: QPainter,
        x0: float,
        axis_y: float,
        plot_w: float,
        visible_samples: int,
        muted_color: QColor,
        text_color: QColor,
    ) -> None:
        span_s = max(0.005, visible_samples / max(1, self.sample_rate_hz))
        sub_second = span_s < 1.0 - 1e-6
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        ticks = 4 if plot_w >= 260 else 2
        for i in range(ticks + 1):
            frac = i / ticks
            tx = x0 + frac * plot_w
            painter.setPen(QPen(muted_color, 1))
            painter.drawLine(QPointF(tx, axis_y), QPointF(tx, axis_y + 4))
            rel_s = -(1.0 - frac) * span_s
            if sub_second:
                rel_ms = rel_s * 1000.0
                if i == ticks:
                    lbl = "0 ms"
                elif abs(rel_ms - round(rel_ms)) < 0.05:
                    lbl = f"{round(rel_ms):d} ms"
                else:
                    lbl = f"{rel_ms:.1f} ms"
            else:
                lbl = "0.0 s" if i == ticks else f"{rel_s:.1f} s"
            align = (
                Qt.AlignmentFlag.AlignLeft
                if i == 0
                else (Qt.AlignmentFlag.AlignRight if i == ticks else Qt.AlignmentFlag.AlignHCenter)
            )
            rect = QRectF(
                tx + 4 if i == 0 else (tx - 70 if i == ticks else tx - 35),
                axis_y + 4,
                70,
                18,
            )
            painter.setPen(text_color if i == ticks else muted_color)
            painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, lbl)

        painter.setPen(muted_color)
        painter.drawText(
            QRectF(2, axis_y + 4, x0 - 10, 18),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self.current_unit,
        )

    def _draw_message(
        self,
        painter: QPainter,
        width: int,
        height: int,
        border_color: QColor,
        card_bg: QColor,
        title_color: QColor,
        muted_color: QColor,
        title: str,
        subtitle: str,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(card_bg)
        painter.drawRoundedRect(QRectF(4, 4, max(20, width - 8), max(20, height - 8)), 12, 12)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        title_font = QFont(self.font())
        title_font.setPointSize(11)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(title_color)
        painter.drawText(
            QRectF(24, height / 2 - 26, width - 48, 24),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )
        sub_font = QFont(self.font())
        sub_font.setPointSize(9)
        painter.setFont(sub_font)
        painter.setPen(muted_color)
        painter.drawText(
            QRectF(24, height / 2 + 2, width - 48, 24),
            Qt.AlignmentFlag.AlignCenter,
            subtitle,
        )


class _WaveformCanvas(QWidget):
    def __init__(self, monitor: EmgWaveformMonitor) -> None:
        super().__init__(monitor)
        self.monitor = monitor
        self._wheel_accum = 0
        self.setMinimumHeight(200)
        self.setMouseTracking(True)
        self.setToolTip(
            "点左侧 CHxx 或双击行放大单通道（再点恢复）；滚轮放大最近波形；Ctrl+滚轮缩放波幅"
        )

    def _hit_test(self, x: float, y: float) -> tuple[bool, int | None]:
        plot_x0 = min(_LEFT_GUTTER_PX, max(36, self.width() // 7))
        inner_y0 = _TOP_PAD_PX + 3.0
        inner_h = max(24.0, self.height() - _TOP_PAD_PX - _BOTTOM_AXIS_PX - 6.0)
        if not (inner_y0 <= y <= inner_y0 + inner_h):
            return False, None
        in_gutter = x <= plot_x0
        if self.monitor.focused_channel is not None:
            return in_gutter, self.monitor.focused_channel
        row = int((y - inner_y0) / max(1.0, inner_h / self.monitor.channels))
        if 0 <= row < self.monitor.channels:
            return in_gutter, row
        return False, None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.monitor.sample_count > 0:
            in_gutter, row = self._hit_test(event.position().x(), event.position().y())
            new_hover = row if (row is not None and self.monitor.focused_channel is None) else None
            if new_hover != self.monitor._hovered_channel:
                self.monitor._hovered_channel = new_hover
                self.update()
            if in_gutter or (self.monitor.focused_channel is None and row is not None):
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.monitor._hovered_channel is not None:
            self.monitor._hovered_channel = None
            self.update()
        self.unsetCursor()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            in_gutter, row = self._hit_test(event.position().x(), event.position().y())
            if in_gutter and row is not None:
                if self.monitor.focused_channel is not None:
                    self.monitor.set_focused_channel(None)
                else:
                    self.monitor.set_focused_channel(row)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            _in_gutter, row = self._hit_test(event.position().x(), event.position().y())
            if row is not None:
                if self.monitor.focused_channel is not None:
                    self.monitor.set_focused_channel(None)
                else:
                    self.monitor.set_focused_channel(row)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if delta > 0:
                self.monitor.zoom_scale_in()
            else:
                self.monitor.zoom_scale_out()
            event.accept()
            return
        # Accumulate high-resolution trackpad deltas; discrete mouse notches (120) step immediately.
        if (delta > 0 > self._wheel_accum) or (delta < 0 < self._wheel_accum):
            self._wheel_accum = 0
        self._wheel_accum += delta
        step_unit = 120
        if abs(self._wheel_accum) >= step_unit:
            while self._wheel_accum >= step_unit:
                self.monitor.zoom_time_in()
                self._wheel_accum -= step_unit
            while self._wheel_accum <= -step_unit:
                self.monitor.zoom_time_out()
                self._wheel_accum += step_unit
        event.accept()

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
