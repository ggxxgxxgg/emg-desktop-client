"""Bounded 16-channel EMG history and min/max-preserving Qt waveform monitor."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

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

_LEFT_GUTTER_PX = 86
_RIGHT_PAD_PX = 12
_TOP_PAD_PX = 20
_BOTTOM_AXIS_PX = 24
_UV_SCALE_STEPS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0)
_NORM_SCALE_STEPS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_VIEW_WINDOW_STEPS = (6.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.025)
_COMPARE_COLORS_LIGHT = (
    "#1E6B7B",
    "#5746B2",
    "#B45309",
    "#15803D",
    "#B91C1C",
    "#0369A1",
    "#7E22CE",
    "#0F766E",
    "#9A3412",
    "#4338CA",
    "#3F6212",
    "#9D174D",
    "#0284C7",
    "#6D28D9",
    "#CA8A04",
    "#047857",
)
_COMPARE_COLORS_DARK = (
    "#4EB8CC",
    "#8E80F5",
    "#F59E0B",
    "#34D399",
    "#F87171",
    "#38BDF8",
    "#C084FC",
    "#2DD4BF",
    "#FB923C",
    "#818CF8",
    "#A3E635",
    "#F472B6",
    "#60A5FA",
    "#A78BFA",
    "#FACC15",
    "#4ADE80",
)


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
    for step in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.0, 9.0, 10.0):
        if fraction <= step + 1e-9:
            return step * base
    return 10.0 * base


def _format_axis_value(value: float, unit: str) -> str:
    if not math.isfinite(value) or abs(value) < 1e-6:
        return "0"
    sign = "+" if value > 0 else "-"
    mag = abs(value)
    if unit == "µV":
        if mag >= 100:
            return f"{sign}{mag:.0f}"
        if mag >= 10:
            text = f"{mag:.1f}".rstrip("0").rstrip(".")
            return f"{sign}{text}"
        text = f"{mag:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{text}"
    if mag >= 100:
        return f"{sign}{mag:.0f}"
    if mag >= 10:
        text = f"{mag:.1f}".rstrip("0").rstrip(".")
        return f"{sign}{text}"
    text = f"{mag:.2f}".rstrip("0").rstrip(".")
    return f"{sign}{text}"


def _format_scale(value: float, unit: str) -> str:
    if unit == "µV":
        if value >= 10:
            return f"±{value:.0f} µV"
        return f"±{value:.2g} µV"
    return f"±{value:.2f} {unit}"


class EmgWaveformMonitor(QWidget):
    """Display a rolling raw or filtered waveform without dropping narrow peaks."""

    channel_focus_changed = Signal(object)
    visible_channels_changed = Signal(object)
    compare_layout_changed = Signal(str)
    per_channel_scale_changed = Signal(bool)
    scrub_state_changed = Signal(bool)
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
        self._visible_channels: tuple[int, ...] | None = None
        self._compare_layout: str = "stacked"
        self._per_channel_scale: bool = False
        self._hovered_channel: int | None = None
        self._signal_normalized = False
        self._rectify_mode = "none"
        self._acquisition_active = False
        self._has_received_data = False
        self._last_scale_value = 0.0
        self._last_y_bounds: dict[int, tuple[float, float]] = {}
        self._last_bounds_symmetric: bool = True
        self._scrub_active = False
        self._pan_offset_samples = 0
        self._scrub_window_samples: int | None = None
        self._scrub_cursor_frac: float | None = None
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
            ("±4.0 (归一化)", 4.0),
            ("±8.0 (归一化)", 8.0),
            ("±16.0 (归一化)", 16.0),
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

        self.hint_label = QLabel(
            "点 CHxx 放大 · 按住左键拖动看历史并滚轮缩放（松开回最新）", self
        )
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
        self.scale_label.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
        )
        meta_row.addWidget(self.scale_label, 1)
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
    def view_seconds(self) -> float | None:
        return self._view_seconds

    @property
    def visible_channels(self) -> tuple[int, ...] | None:
        return self._visible_channels

    @property
    def compare_layout(self) -> str:
        return self._compare_layout

    @property
    def per_channel_scale(self) -> bool:
        return self._per_channel_scale

    @property
    def is_scrubbing(self) -> bool:
        return self._scrub_active

    @property
    def pan_offset_samples(self) -> int:
        return self._clamped_pan_offset()

    @property
    def current_unit(self) -> str:
        if self._display_mode == "filtered" and self._signal_normalized:
            return "归一化"
        return "µV"

    def set_signal_normalized(self, normalized: bool) -> None:
        normalized = bool(normalized)
        if normalized != self._signal_normalized:
            self._signal_normalized = normalized
            self._last_y_bounds.clear()
            self._dirty = True
            self._refresh_meta_labels()
            self._refresh_processing_label()
            self.processing_changed.emit(self._rectify_mode, self._signal_normalized)

    def set_rectify_mode(self, mode: str) -> None:
        if mode == self._rectify_mode:
            return
        self._rectify_mode = mode
        self._last_y_bounds.clear()
        self._refresh_processing_label()
        self._refresh_meta_labels()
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
        """Zoom into a shorter recent time window."""
        self._scrub_window_samples = None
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
        """Expand the displayed time window back toward full history."""
        self._scrub_window_samples = None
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

    def zoom_time_at_cursor(self, zoom_in: bool, cursor_frac: float = 1.0) -> float | None:
        """Zoom horizontally, keeping the hovered moment anchored during left-button scrub."""
        if not self._scrub_active or self._count <= 0:
            return self.zoom_time_in() if zoom_in else self.zoom_time_out()
        old_vis = max(1, int(self._visible_indices().size))
        old_off = self._clamped_pan_offset()
        frac = min(1.0, max(0.0, float(cursor_frac)))
        anchor_from_end = old_off + (1.0 - frac) * old_vis
        result = self.zoom_time_in() if zoom_in else self.zoom_time_out()
        new_vis = self._visible_count()
        new_off = round(anchor_from_end - (1.0 - frac) * new_vis)
        self.set_pan_offset(new_off)
        return result

    def _max_pan_offset(self, visible_count: int | None = None) -> int:
        vis = self._visible_count() if visible_count is None else visible_count
        if self._scrub_active and self._view_seconds is None and self._count > 1:
            min_keep = min(self._count, max(16, self._count // 4))
            return max(0, self._count - min_keep)
        return max(0, self._count - vis)

    def _clamped_pan_offset(self, visible_count: int | None = None) -> int:
        return min(max(0, self._pan_offset_samples), self._max_pan_offset(visible_count))

    def begin_scrub(self, cursor_frac: float | None = None) -> None:
        """Freeze the inspected moment while the left mouse button is held down."""
        if self._count <= 0:
            return
        if self._view_seconds is None and self._count < self.capacity:
            self._scrub_window_samples = self._visible_count()
        if cursor_frac is not None:
            self._scrub_cursor_frac = min(1.0, max(0.0, float(cursor_frac)))
        was_active = self._scrub_active
        self._scrub_active = True
        self._refresh_meta_labels()
        self._dirty = True
        self.canvas.update()
        if not was_active:
            self.scrub_state_changed.emit(True)

    def set_scrub_cursor_frac(self, cursor_frac: float | None) -> None:
        new_val = None if cursor_frac is None else min(1.0, max(0.0, float(cursor_frac)))
        if new_val != self._scrub_cursor_frac:
            self._scrub_cursor_frac = new_val
            self._dirty = True
            self.canvas.update()

    def set_pan_offset(self, offset_samples: int) -> int:
        """Shift the displayed history window backward by `offset_samples` from latest."""
        clamped = min(max(0, int(offset_samples)), self._max_pan_offset())
        if clamped != self._pan_offset_samples:
            self._pan_offset_samples = clamped
            self._refresh_meta_labels()
            self._dirty = True
            self.canvas.update()
        return self._pan_offset_samples

    def end_scrub(self, *, emit_signal: bool = True) -> None:
        """Release scrub freeze and immediately snap back to live trailing data."""
        was_active = self._scrub_active
        changed = (
            was_active
            or self._pan_offset_samples != 0
            or self._scrub_window_samples is not None
        )
        self._scrub_active = False
        self._pan_offset_samples = 0
        self._scrub_window_samples = None
        self._scrub_cursor_frac = None
        if changed:
            self._refresh_meta_labels()
            self._dirty = True
            self.canvas.update()
        if emit_signal and was_active:
            self.scrub_state_changed.emit(False)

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
        self._last_y_bounds.clear()
        if self._count > 0:
            self.display_y_bounds()
        self._refresh_meta_labels()
        self._dirty = True
        self.canvas.update()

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
        if channel is not None and self._visible_channels is not None:
            self._visible_channels = None
            self.visible_channels_changed.emit(None)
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
        self.canvas.update()

    def set_visible_channels(self, channels: Sequence[int] | None) -> None:
        """Display a custom channel subset (for comparison) or None for default view."""
        normalized: tuple[int, ...] | None
        if channels is None:
            normalized = None
        else:
            unique = sorted({int(ch) for ch in channels})
            for ch in unique:
                if not (0 <= ch < self.channels):
                    raise ValueError(f"channel must be in 0..{self.channels - 1}, got {ch}")
            normalized = tuple(unique) if unique else None
        self._visible_channels = normalized
        if normalized is not None and self._focused_channel is not None:
            self._focused_channel = None
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(0)
            self.prev_channel_button.setVisible(False)
            self.next_channel_button.setVisible(False)
            self.all_channels_button.setVisible(False)
            self.channel_focus_changed.emit(None)
        self._refresh_hint_visibility()
        self._refresh_meta_labels()
        self.visible_channels_changed.emit(self._visible_channels)
        self._dirty = True
        self.canvas.update()

    def set_compare_layout(self, layout: str) -> None:
        """Switch multi-channel comparison layout between 'stacked' and 'overlay'."""
        if layout not in {"stacked", "overlay"}:
            raise ValueError("compare_layout must be 'stacked' or 'overlay'")
        if layout != self._compare_layout:
            self._compare_layout = layout
            self._refresh_meta_labels()
            self.compare_layout_changed.emit(layout)
            self._dirty = True
            self.canvas.update()

    def set_per_channel_scale(self, enabled: bool) -> None:
        """Toggle independent per-lane vertical scaling in stacked comparison mode."""
        enabled = bool(enabled)
        if enabled != self._per_channel_scale:
            self._per_channel_scale = enabled
            self._refresh_meta_labels()
            self.per_channel_scale_changed.emit(enabled)
            self._dirty = True
            self.canvas.update()

    def _channels_to_draw(self) -> list[int]:
        if self._focused_channel is not None:
            return [self._focused_channel]
        if self._visible_channels:
            return list(self._visible_channels)
        return list(range(self.channels))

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
        self.set_compare_layout(source._compare_layout)
        self.set_per_channel_scale(source._per_channel_scale)
        self.set_visible_channels(source._visible_channels)
        self.set_focused_channel(source._focused_channel)
        self._refresh_meta_labels()
        self._dirty = True
        self.canvas.update()

    def _mode_changed(self, index: int) -> None:
        self._display_mode = str(self.mode_combo.itemData(index))
        self._last_y_bounds.clear()
        if self._count > 0:
            self.display_y_bounds()
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._dirty = True
        self.canvas.update()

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
        if self._scrub_active:
            self._pan_offset_samples = min(
                self._max_pan_offset(), self._pan_offset_samples + size
            )
        self._refresh_meta_labels()
        self._dirty = True
        self.batch_appended.emit(batch, int(warmup_samples))

    def clear(self) -> None:
        self._head = 0
        self._count = 0
        self._next_seq = None
        self._has_received_data = False
        self._last_scale_value = 0.0
        self._last_y_bounds.clear()
        self._last_bounds_symmetric = True
        was_scrubbing = self._scrub_active
        self._scrub_active = False
        self._pan_offset_samples = 0
        self._scrub_window_samples = None
        self._scrub_cursor_frac = None
        self._dirty = True
        self._refresh_meta_labels()
        self.canvas.update()
        if was_scrubbing:
            self.scrub_state_changed.emit(False)
        self.cleared.emit()

    def _refresh_meta_labels(self) -> None:
        if not self._count:
            self.sample_label.setText("等待 EMG 数据")
            self.scale_label.setText(f"单位 {self.current_unit}")
            return
        visible = self._visible_count()
        offset = self._clamped_pan_offset(visible)
        duration_s = visible / max(1, self.sample_rate_hz)
        dur_text = _format_duration_compact(duration_s)
        if self._scrub_active or offset > 0:
            right_s = offset / max(1, self.sample_rate_hz)
            left_s = (offset + visible) / max(1, self.sample_rate_hz)
            self.sample_label.setText(
                f"冻结回看 · {self.sample_rate_hz} Hz · "
                f"-{left_s:.2f}~-{right_s:.2f} s ({visible:,} / {self._count:,} 样本)"
                " · 松开恢复最新"
            )
        else:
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
        channels = self._channels_to_draw()
        if self._focused_channel is not None:
            view_tag = f"CH{self._focused_channel + 1:02d} · "
        elif self._visible_channels:
            mode_txt = "同轴" if self._compare_layout == "overlay" else (
                "分行·独立刻度" if self._per_channel_scale else "分行·同刻度"
            )
            view_tag = f"对比 {len(channels)} 道 ({mode_txt}) · "
        else:
            view_tag = f"{self.channels} 通道 · "
        if self._fixed_scale is not None:
            self.scale_label.setText(
                f"{view_tag}固定 {_format_scale(self._fixed_scale, self.current_unit)}"
            )
        elif (
            len(channels) == 1
            and channels[0] in self._last_y_bounds
            and not self._last_bounds_symmetric
        ):
            y_low, y_high = self._last_y_bounds[channels[0]]
            lo_txt = _format_axis_value(y_low, self.current_unit)
            hi_txt = _format_axis_value(y_high, self.current_unit)
            self.scale_label.setText(f"{view_tag}自动 {lo_txt}~{hi_txt} {self.current_unit}")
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
            if self._scrub_active and self._scrub_window_samples is not None:
                return min(self._count, max(1, self._scrub_window_samples))
            return self._count
        return min(self._count, max(1, round(self.sample_rate_hz * self._view_seconds)))

    def _visible_indices(self) -> np.ndarray:
        ordered = self._ordered_indices()
        total = ordered.size
        if total == 0:
            return ordered
        keep = self._visible_count()
        offset = self._clamped_pan_offset(keep)
        end = max(0, total - offset)
        start = max(0, end - keep)
        return ordered[start:end]

    def _plot_geometry(self, width: int, height: int) -> tuple[float, float, float, float]:
        plot_x0 = float(min(_LEFT_GUTTER_PX, max(54, width // 5)))
        plot_w = float(max(20, width - plot_x0 - _RIGHT_PAD_PX))
        plot_y0 = float(_TOP_PAD_PX)
        plot_h = float(max(32, height - _TOP_PAD_PX - _BOTTOM_AXIS_PX))
        return plot_x0, plot_y0, plot_w, plot_h

    def _channel_y_bounds(
        self,
        minima_slice: np.ndarray,
        maxima_slice: np.ndarray,
        *,
        allow_auto_center: bool,
    ) -> tuple[float, float, float, bool]:
        finite_min = minima_slice[np.isfinite(minima_slice)]
        finite_max = maxima_slice[np.isfinite(maxima_slice)]
        if not finite_min.size or not finite_max.size:
            scale = self._fixed_scale if self._fixed_scale is not None else 1.0
            return (-scale, scale, 0.0, True)
        v_min = float(np.min(finite_min))
        v_max = float(np.max(finite_max))
        v_mid = 0.5 * (v_min + v_max)
        v_span = max(0.0, v_max - v_min)
        v_half = 0.5 * v_span
        abs_peak = max(abs(v_min), abs(v_max))
        is_zero_centered = abs_peak <= 1e-9 or (
            (v_min < 0.0 < v_max) and abs(v_mid) <= 0.25 * max(abs_peak, 1e-9)
        )
        if not allow_auto_center or is_zero_centered:
            max_abs = (
                self._fixed_scale
                if self._fixed_scale is not None
                else _nice_scale(abs_peak)
            )
            return (-max_abs, max_abs, 0.0, True)

        # For unipolar / low-offset signals (e.g. RMS & full_wave), keep an explicit zero axis
        # near the bottom (~12% headroom below 0) while letting peaks span upward cleanly.
        if v_min >= -1e-9 and v_min <= 1.5 * max(v_span, 1e-6):
            if self._fixed_scale is not None:
                scale = float(self._fixed_scale)
                y_high = max(1e-6, round(scale * 1.85, 6))
                y_low = -max(1e-6, round(scale * 0.15, 6))
            else:
                y_high = max(1e-6, _nice_scale(max(v_max * 1.12, 1e-6)))
                y_low = -max(1e-6, _nice_scale(y_high * 0.14))
            return (y_low, y_high, 0.5 * (y_low + y_high), False)

        # Pure high DC-offset signals center vertically around their midpoint.
        if self._fixed_scale is not None:
            half_span = float(self._fixed_scale)
        else:
            effective_half = (
                max(1e-6, v_half * 1.15)
                if v_half > 1e-6 * max(1.0, abs_peak)
                else max(1e-6, 0.1 * abs_peak)
            )
            half_span = _nice_scale(effective_half)
        y_low = v_mid - half_span
        y_high = v_mid + half_span
        return (y_low, y_high, 0.5 * (y_low + y_high), False)

    def _compute_layout_bounds(
        self, minima: np.ndarray, maxima: np.ndarray, channels_to_draw: list[int]
    ) -> tuple[dict[int, tuple[float, float, float, bool]], float]:
        row_count = len(channels_to_draw)
        allow_center = (
            row_count == 1
            or self._visible_channels is not None
            or self._compare_layout == "overlay"
        )
        if row_count > 1 and self._compare_layout == "stacked" and self._per_channel_scale:
            bounds = {
                ch: self._channel_y_bounds(minima[:, ch], maxima[:, ch], allow_auto_center=True)
                for ch in channels_to_draw
            }
            rep_scale = max(
                max(abs(lo), abs(hi)) for lo, hi, _mid, _sym in bounds.values()
            )
            return bounds, rep_scale
        shared = self._channel_y_bounds(
            minima[:, channels_to_draw],
            maxima[:, channels_to_draw],
            allow_auto_center=allow_center,
        )
        rep_scale = 0.5 * (shared[1] - shared[0]) if not shared[3] else shared[1]
        return {ch: shared for ch in channels_to_draw}, rep_scale

    def display_y_bounds(self, channel: int | None = None) -> tuple[float, float]:
        """Return currently active vertical bounds `(y_low, y_high)` for a channel."""
        channels_to_draw = self._channels_to_draw()
        ch = channels_to_draw[0] if channel is None else int(channel)
        if not self._count:
            scale = self._fixed_scale if self._fixed_scale is not None else 1.0
            return (-scale, scale)
        _x0, _y0, plot_w, _h = self._plot_geometry(
            max(160, self.canvas.width()), max(160, self.canvas.height())
        )
        minima, maxima, _gaps, _warmup = self.envelope(int(plot_w))
        if not minima.size:
            scale = self._fixed_scale if self._fixed_scale is not None else 1.0
            return (-scale, scale)
        bounds_map, rep_scale = self._compute_layout_bounds(minima, maxima, channels_to_draw)
        self._last_y_bounds = {k: (v[0], v[1]) for k, v in bounds_map.items()}
        self._last_bounds_symmetric = all(v[3] for v in bounds_map.values())
        self._last_scale_value = rep_scale
        if ch in bounds_map:
            lo, hi, _mid, _sym = bounds_map[ch]
            return (lo, hi)
        single = self._channel_y_bounds(minima[:, ch], maxima[:, ch], allow_auto_center=True)
        return (single[0], single[1])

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

        plot_x0, plot_y0, plot_w, plot_h = self._plot_geometry(width, height)

        minima, maxima, gaps, warmup_bins = self.envelope(int(plot_w))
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

        channels_to_draw = self._channels_to_draw()
        is_compare_multi = len(channels_to_draw) > 1 and (
            self._visible_channels is not None or self._compare_layout == "overlay"
        )
        bounds_map, rep_scale = self._compute_layout_bounds(minima, maxima, channels_to_draw)
        self._last_y_bounds = {k: (v[0], v[1]) for k, v in bounds_map.items()}
        self._last_bounds_symmetric = all(v[3] for v in bounds_map.values())
        if abs(rep_scale - self._last_scale_value) > 1e-6 or not self._scrub_active:
            self._last_scale_value = rep_scale
            self._refresh_meta_labels()

        # Draw dedicated gutter and rounded plot container so channel labels stay legible.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(grid_color, 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(plot_x0, plot_y0, plot_w, plot_h), 10, 10)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        inner_y0 = plot_y0 + 3.0
        inner_h = max(24.0, plot_h - 6.0)
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        self._draw_y_axis_header(painter, plot_x0, plot_y0, text_color, muted_color)

        if is_compare_multi and self._compare_layout == "overlay":
            self._draw_overlay_compare(
                painter,
                plot_x0,
                plot_w,
                inner_y0,
                inner_h,
                minima,
                maxima,
                gaps,
                warmup_bins,
                channels_to_draw,
                bounds_map,
                grid_color,
                surface,
                text_color,
                muted_color,
                warning_color,
                accent_color,
                accent_soft,
            )
        else:
            row_count = len(channels_to_draw)
            row_height = max(12.0, inner_h / row_count)
            for idx, channel in enumerate(channels_to_draw):
                top = inner_y0 + idx * row_height
                bottom = top + row_height
                center = (top + bottom) / 2.0
                half_height = max(2.0, row_height * (0.42 if row_count == 1 else 0.39))
                y_low, y_high, y_mid_val, is_sym = bounds_map[channel]
                hovered = row_count > 1 and self._hovered_channel == channel
                trace_color = self._channel_trace_color(channel, is_compare_multi, wave)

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

                self._draw_guides(
                    painter,
                    plot_x0,
                    plot_w,
                    center,
                    half_height,
                    y_low,
                    y_high,
                    y_mid_val,
                    is_sym,
                    show_quarters=(row_count == 1 or (is_compare_multi and row_height >= 54)),
                    show_mid_badge=(row_count == 1),
                    strong_zero=(row_count == 1 or is_compare_multi),
                    grid_color=grid_color,
                    surface_color=surface,
                    text_color=text_color,
                    muted_color=muted_color,
                )

                if idx < row_count - 1:
                    painter.setPen(QPen(grid_color, 1))
                    painter.drawLine(QPointF(4, bottom), QPointF(plot_x0 + plot_w - 2, bottom))

                self._draw_markers(
                    painter, plot_x0, plot_w, top, bottom, bins, gaps, warmup_bins, warning_color
                )

                smooth = row_count == 1 or (is_compare_multi and row_height >= 40)
                self._draw_channel_trace(
                    painter,
                    plot_x0,
                    plot_w,
                    bins,
                    minima[:, channel],
                    maxima[:, channel],
                    gaps,
                    center,
                    half_height,
                    y_low,
                    y_high,
                    trace_color,
                    smooth=smooth,
                    fill_alpha=46 if row_count == 1 else 36,
                )

                self._draw_gutter_labels(
                    painter,
                    plot_x0,
                    top,
                    bottom,
                    center,
                    row_count,
                    row_height,
                    channel,
                    hovered,
                    is_compare_multi,
                    y_low,
                    y_high,
                    trace_color,
                    accent_color,
                    accent_soft,
                    grid_color,
                    surface,
                    text_color,
                    muted_color,
                )

        if self._scrub_active:
            self._draw_scrub_hud(
                painter,
                plot_x0,
                plot_y0,
                plot_w,
                plot_h,
                indices.size,
                accent_color,
                surface,
                text_color,
            )

        # Bottom time axis
        self._draw_time_axis(
            painter, plot_x0, plot_y0 + plot_h, plot_w, indices.size, muted_color, text_color
        )

    def _channel_trace_color(
        self, channel: int, is_compare_multi: bool, default_wave: QColor
    ) -> QColor:
        if not is_compare_multi:
            return default_wave
        palette = _COMPARE_COLORS_DARK if self._theme == "dark" else _COMPARE_COLORS_LIGHT
        return QColor(palette[channel % len(palette)])

    def _draw_y_axis_header(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        unit_text = f"单位: {self.current_unit}" if plot_x0 >= 74 else self.current_unit
        painter.setPen(text_color if self.current_unit == "µV" else muted_color)
        painter.drawText(
            QRectF(2, 2, max(20.0, plot_x0 - 6), max(14.0, plot_y0 - 3)),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            unit_text,
        )

    def _draw_guides(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        y_mid_val: float,
        is_sym: bool,
        *,
        show_quarters: bool,
        show_mid_badge: bool,
        strong_zero: bool,
        grid_color: QColor,
        surface_color: QColor,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        painter.setPen(QPen(grid_color, 1, Qt.PenStyle.DotLine))
        painter.drawLine(QPointF(plot_x0 + 2, center), QPointF(plot_x0 + plot_w - 2, center))
        if show_quarters:
            for factor in (-0.5, 0.5):
                y_ref = center - factor * half_height
                painter.drawLine(
                    QPointF(plot_x0 + 2, y_ref), QPointF(plot_x0 + plot_w - 2, y_ref)
                )

        # Draw explicit 0 baseline whenever 0 lies within the displayed amplitude range.
        if y_low <= 0.0 <= y_high:
            y_half_val = max(1e-9, 0.5 * (y_high - y_low))
            zero_norm = (0.0 - y_mid_val) / y_half_val
            y_zero = center - zero_norm * half_height
            zero_color = QColor(text_color if strong_zero else muted_color)
            zero_color.setAlpha(140 if strong_zero else 105)
            painter.setPen(QPen(zero_color, 1.15 if strong_zero else 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(
                QPointF(plot_x0 + 2, y_zero), QPointF(plot_x0 + plot_w - 2, y_zero)
            )
        elif not is_sym and show_quarters and show_mid_badge and plot_w >= 200:
            mid_label = f"偏置 {_format_axis_value(y_mid_val, self.current_unit)}"
            badge_rect = QRectF(plot_x0 + plot_w - 88, center - 19, 80, 16)
            badge_bg = QColor(surface_color)
            badge_bg.setAlpha(224)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(grid_color, 1))
            painter.setBrush(badge_bg)
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(muted_color)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, mid_label)

    def _draw_markers(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        top: float,
        bottom: float,
        bins: int,
        gaps: np.ndarray,
        warmup_bins: np.ndarray,
        warning_color: QColor,
    ) -> None:
        if self._display_mode == "filtered" and warmup_bins.any():
            marker = QColor(warning_color)
            marker.setAlpha(150)
            painter.setPen(QPen(marker, 2.5))
            for bin_index in np.flatnonzero(warmup_bins):
                x0 = plot_x0 + bin_index * plot_w / bins
                x1 = plot_x0 + (bin_index + 1) * plot_w / bins
                painter.drawLine(QPointF(x0, top + 3), QPointF(max(x0 + 1.0, x1), top + 3))
        if gaps.any():
            painter.setPen(QPen(warning_color, 1.0, Qt.PenStyle.DashLine))
            for bin_index in np.flatnonzero(gaps):
                gx = plot_x0 + bin_index * plot_w / bins
                painter.drawLine(QPointF(gx, top + 1), QPointF(gx, bottom - 1))

    def _draw_channel_trace(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        bins: int,
        ch_min: np.ndarray,
        ch_max: np.ndarray,
        gaps: np.ndarray,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        wave: QColor,
        *,
        smooth: bool,
        fill_alpha: int,
    ) -> None:
        valid = np.isfinite(ch_min) & np.isfinite(ch_max)
        valid_indices = np.flatnonzero(valid)
        if not valid_indices.size:
            return
        y_mid_val = 0.5 * (y_low + y_high)
        y_half_val = max(1e-9, 0.5 * (y_high - y_low))
        split_points = np.flatnonzero((np.diff(valid_indices) != 1) | gaps[valid_indices[1:]]) + 1
        for segment in np.split(valid_indices, split_points):
            if not segment.size:
                continue
            x_coords = plot_x0 + (segment + 0.5) * plot_w / bins
            max_norm = np.clip((ch_max[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            min_norm = np.clip((ch_min[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            y_max = center - max_norm * half_height
            y_min = center - min_norm * half_height
            if smooth:
                px_per_bin = plot_w / max(1, bins)
                is_single_sample_bins = bool(np.allclose(y_max, y_min, atol=1e-6))
                top_pts = [
                    QPointF(float(x), float(y)) for x, y in zip(x_coords, y_max, strict=True)
                ]
                bot_pts = [
                    QPointF(float(x), float(y)) for x, y in zip(x_coords, y_min, strict=True)
                ]
                if not is_single_sample_bins and fill_alpha > 0:
                    fill = QColor(wave)
                    fill.setAlpha(fill_alpha)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(fill)
                    painter.drawPolygon(QPolygonF(top_pts + bot_pts[::-1]))
                if px_per_bin >= 2.0:
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(QPen(wave, 1.45 if px_per_bin >= 2.0 else 1.15))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                if len(top_pts) == 1:
                    if is_single_sample_bins:
                        painter.drawEllipse(top_pts[0], 2.0, 2.0)
                    else:
                        painter.drawLine(top_pts[0], bot_pts[0])
                elif is_single_sample_bins:
                    painter.drawPolyline(QPolygonF(top_pts))
                else:
                    # Also draw midline when filling envelope so overlays stay super crisp.
                    painter.drawPolyline(QPolygonF(top_pts))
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

    def _draw_y_ticks(
        self,
        painter: QPainter,
        plot_x0: float,
        top: float,
        bottom: float,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        unit = self.current_unit
        tick_x0 = 42.0 if plot_x0 >= 76.0 else 3.0
        tick_w = max(20.0, plot_x0 - tick_x0 - 6.0)
        y_top_tick = center - half_height
        y_bot_tick = center + half_height
        y_zero: float | None = None
        if y_low <= 0.0 <= y_high:
            y_mid_val = 0.5 * (y_low + y_high)
            y_half_val = max(1e-9, 0.5 * (y_high - y_low))
            y_zero = center - ((0.0 - y_mid_val) / y_half_val) * half_height

        painter.setPen(QPen(muted_color, 1))
        painter.drawLine(QPointF(plot_x0 - 4, y_top_tick), QPointF(plot_x0, y_top_tick))
        painter.setPen(muted_color)
        painter.drawText(
            QRectF(tick_x0, max(top, y_top_tick - 8), tick_w, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            _format_axis_value(y_high, unit),
        )
        show_bot_label = y_zero is None or abs(y_zero - y_bot_tick) >= 13.0
        if show_bot_label:
            painter.setPen(QPen(muted_color, 1))
            painter.drawLine(QPointF(plot_x0 - 4, y_bot_tick), QPointF(plot_x0, y_bot_tick))
            painter.drawText(
                QRectF(tick_x0, min(bottom - 16, y_bot_tick - 8), tick_w, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                _format_axis_value(y_low, unit),
            )
        if y_zero is not None and abs(y_zero - y_top_tick) >= 13.0:
            painter.setPen(QPen(text_color, 1))
            painter.drawLine(QPointF(plot_x0 - 4, y_zero), QPointF(plot_x0, y_zero))
            painter.drawText(
                QRectF(tick_x0, min(bottom - 16, y_zero - 8), tick_w, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "0",
            )

    def _draw_gutter_labels(
        self,
        painter: QPainter,
        plot_x0: float,
        top: float,
        bottom: float,
        center: float,
        row_count: int,
        row_height: float,
        channel: int,
        hovered: bool,
        is_compare_multi: bool,
        y_low: float,
        y_high: float,
        trace_color: QColor,
        accent_color: QColor,
        accent_soft: QColor,
        grid_color: QColor,
        surface: QColor,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        show_bounds = row_count == 1 or (is_compare_multi and row_height >= 56)
        half_height = max(2.0, row_height * (0.42 if row_count == 1 else 0.39))
        chip_w = min(38.0, max(26.0, plot_x0 - 46.0)) if (show_bounds and plot_x0 >= 76.0) else (
            max(24.0, plot_x0 - 8.0)
        )
        chip_h = 22.0 if row_count == 1 else min(max(13.0, row_height - 3.0), 20.0)
        chip_y = (
            center - chip_h / 2.0
            if (not show_bounds or plot_x0 >= 76.0)
            else max(top + 20.0, min(bottom - 20.0 - chip_h, center - chip_h / 2.0))
        )
        chip_rect = QRectF(3.0, chip_y, chip_w, chip_h)
        is_active = row_count == 1 or hovered
        chip_border = (
            trace_color if is_compare_multi else (accent_color if is_active else grid_color)
        )
        chip_fill = (
            QColor(trace_color)
            if is_compare_multi
            else QColor(accent_soft if is_active else surface)
        )
        if is_compare_multi:
            chip_fill.setAlpha(32)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(chip_border, 1))
        painter.setBrush(chip_fill)
        painter.drawRoundedRect(chip_rect, 5, 5)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        chip_pen = trace_color if is_compare_multi else (accent_color if is_active else text_color)
        painter.setPen(chip_pen)
        painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, f"CH{channel + 1:02d}")
        if show_bounds:
            self._draw_y_ticks(
                painter,
                plot_x0,
                top,
                bottom,
                center,
                half_height,
                y_low,
                y_high,
                text_color,
                muted_color,
            )

    def _draw_overlay_compare(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        inner_y0: float,
        inner_h: float,
        minima: np.ndarray,
        maxima: np.ndarray,
        gaps: np.ndarray,
        warmup_bins: np.ndarray,
        channels_to_draw: list[int],
        bounds_map: dict[int, tuple[float, float, float, bool]],
        grid_color: QColor,
        surface: QColor,
        text_color: QColor,
        muted_color: QColor,
        warning_color: QColor,
        accent_color: QColor,
        accent_soft: QColor,
    ) -> None:
        top = inner_y0
        bottom = top + inner_h
        center = (top + bottom) / 2.0
        half_height = max(2.0, inner_h * 0.42)
        y_low, y_high, y_mid_val, is_sym = bounds_map[channels_to_draw[0]]

        self._draw_guides(
            painter,
            plot_x0,
            plot_w,
            center,
            half_height,
            y_low,
            y_high,
            y_mid_val,
            is_sym,
            show_quarters=True,
            show_mid_badge=False,
            strong_zero=True,
            grid_color=grid_color,
            surface_color=surface,
            text_color=text_color,
            muted_color=muted_color,
        )
        self._draw_markers(
            painter,
            plot_x0,
            plot_w,
            top,
            bottom,
            minima.shape[0],
            gaps,
            warmup_bins,
            warning_color,
        )

        for ch in channels_to_draw:
            trace_color = self._channel_trace_color(ch, True, text_color)
            self._draw_channel_trace(
                painter,
                plot_x0,
                plot_w,
                minima.shape[0],
                minima[:, ch],
                maxima[:, ch],
                gaps,
                center,
                half_height,
                y_low,
                y_high,
                trace_color,
                smooth=True,
                fill_alpha=24,
            )

        # Gutter summary pill + shared numeric bounds & zero tick
        chip_w = min(40.0, max(28.0, plot_x0 - 46.0)) if plot_x0 >= 76.0 else (
            max(28.0, plot_x0 - 8.0)
        )
        chip_rect = QRectF(3.0, center - 12.0, chip_w, 24.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(accent_color, 1))
        painter.setBrush(accent_soft)
        painter.drawRoundedRect(chip_rect, 5, 5)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(accent_color)
        painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, f"同轴{len(channels_to_draw)}")
        self._draw_y_ticks(
            painter,
            plot_x0,
            top,
            bottom,
            center,
            half_height,
            y_low,
            y_high,
            text_color,
            muted_color,
        )

        # Compact legend pills at top-left inside plot
        lx = plot_x0 + 10.0
        ly = top + 6.0
        for ch in channels_to_draw:
            label = f"CH{ch + 1:02d}"
            item_w = 54.0
            if lx + item_w > plot_x0 + plot_w - 8:
                lx = plot_x0 + 10.0
                ly += 20.0
            if ly + 18 > bottom - 8:
                break
            trace_color = self._channel_trace_color(ch, True, text_color)
            pill = QRectF(lx, ly, item_w - 4, 17)
            pill_bg = QColor(surface)
            pill_bg.setAlpha(220)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(trace_color, 1))
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(pill, 4, 4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(trace_color)
            painter.drawEllipse(QPointF(lx + 8.0, ly + 8.5), 3.2, 3.2)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(text_color)
            painter.drawText(
                QRectF(lx + 14, ly, item_w - 20, 17),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            lx += item_w

    def _draw_scrub_hud(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        plot_w: float,
        plot_h: float,
        visible_samples: int,
        accent_color: QColor,
        surface: QColor,
        text_color: QColor,
    ) -> None:
        if self._scrub_cursor_frac is not None:
            cx = plot_x0 + self._scrub_cursor_frac * plot_w
            guide = QColor(accent_color)
            guide.setAlpha(155)
            painter.setPen(QPen(guide, 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(cx, plot_y0 + 3), QPointF(cx, plot_y0 + plot_h - 3))

        offset = self._clamped_pan_offset(visible_samples)
        offset_s = offset / max(1, self.sample_rate_hz)
        hud_text = (
            f"冻结回看 ({-offset_s:.2f} s) · 拖动/滚轮缩放 · 松开恢复最新"
            if offset > 0
            else "已冻结当前时刻 · 左右拖动/滚轮缩放 · 松开恢复最新"
        )
        hud_w = min(plot_w - 16.0, 326.0)
        if hud_w < 110.0:
            return
        hud_rect = QRectF(plot_x0 + plot_w - hud_w - 8.0, plot_y0 + 6.0, hud_w, 20.0)
        bg = QColor(surface)
        bg.setAlpha(232)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(accent_color, 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(hud_rect, 6, 6)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(text_color)
        painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, hud_text)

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
        offset_samples = self._clamped_pan_offset(visible_samples)
        offset_s = offset_samples / max(1, self.sample_rate_hz)
        sub_second = span_s < 1.0 - 1e-6 and offset_s < 1.0 - 1e-6
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        ticks = 4 if plot_w >= 260 else 2
        for i in range(ticks + 1):
            frac = i / ticks
            tx = x0 + frac * plot_w
            painter.setPen(QPen(muted_color, 1))
            painter.drawLine(QPointF(tx, axis_y), QPointF(tx, axis_y + 4))
            rel_s = -(1.0 - frac) * span_s - offset_s
            if sub_second:
                rel_ms = rel_s * 1000.0
                if abs(rel_ms) < 0.05:
                    lbl = "0 ms"
                elif abs(rel_ms - round(rel_ms)) < 0.05:
                    lbl = f"{round(rel_ms):d} ms"
                else:
                    lbl = f"{rel_ms:.1f} ms"
            else:
                if abs(rel_s) < 1e-4:
                    lbl = "0.0 s"
                elif span_s < 0.5:
                    lbl = f"{rel_s:.2f} s"
                else:
                    lbl = f"{rel_s:.1f} s"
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
            painter.setPen(text_color if (i == ticks and offset_samples == 0) else muted_color)
            painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, lbl)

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
        self._scrub_drag_active = False
        self._drag_start_x = 0.0
        self._drag_start_offset = 0
        self.setMinimumHeight(200)
        self.setMouseTracking(True)
        self.setToolTip(
            "点左侧 CHxx 或双击放大单道 · 按住左键拖动回顾历史，滚轮缩放，松开回最新"
            " · Ctrl+滚轮调幅"
        )

    def _hit_test(self, x: float, y: float) -> tuple[bool, int | None]:
        plot_x0, plot_y0, _plot_w, plot_h = self.monitor._plot_geometry(
            self.width(), self.height()
        )
        inner_y0 = plot_y0 + 3.0
        inner_h = max(24.0, plot_h - 6.0)
        if not (inner_y0 <= y <= inner_y0 + inner_h):
            return False, None
        in_gutter = x <= plot_x0
        channels = self.monitor._channels_to_draw()
        if len(channels) == 1:
            return in_gutter, channels[0]
        if self.monitor.compare_layout == "overlay" and len(channels) > 1:
            return in_gutter, None
        row = int((y - inner_y0) / max(1.0, inner_h / len(channels)))
        if 0 <= row < len(channels):
            return in_gutter, channels[row]
        return False, None

    def _cursor_frac(self, x: float) -> float:
        plot_x0, _plot_y0, plot_w, _plot_h = self.monitor._plot_geometry(
            self.width(), self.height()
        )
        return min(1.0, max(0.0, (x - plot_x0) / max(1.0, plot_w)))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        y = event.position().y()
        if self._scrub_drag_active:
            _plot_x0, _plot_y0, plot_w, _plot_h = self.monitor._plot_geometry(
                self.width(), self.height()
            )
            self.monitor.set_scrub_cursor_frac(self._cursor_frac(x))
            dx = x - self._drag_start_x
            vis = max(1, self.monitor._visible_count())
            delta_samples = round((dx / max(1.0, plot_w)) * vis)
            self.monitor.set_pan_offset(self._drag_start_offset + delta_samples)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self.monitor.sample_count > 0:
            in_gutter, row = self._hit_test(x, y)
            channels = self.monitor._channels_to_draw()
            can_row_hover = (
                len(channels) > 1
                and self.monitor.focused_channel is None
                and self.monitor.compare_layout != "overlay"
            )
            new_hover = row if (row is not None and can_row_hover) else None
            if new_hover != self.monitor._hovered_channel:
                self.monitor._hovered_channel = new_hover
                self.update()
            if in_gutter and row is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif not in_gutter and y >= _TOP_PAD_PX and y <= self.height() - _BOTTOM_AXIS_PX:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.monitor._hovered_channel is not None:
            self.monitor._hovered_channel = None
            self.update()
        if not self._scrub_drag_active:
            self.unsetCursor()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            x = event.position().x()
            y = event.position().y()
            in_gutter, row = self._hit_test(x, y)
            if in_gutter:
                if row is not None:
                    if self.monitor.focused_channel is not None:
                        self.monitor.set_focused_channel(None)
                    elif self.monitor.visible_channels is None:
                        self.monitor.set_focused_channel(row)
                    event.accept()
                    return
            plot_x0, plot_y0, _plot_w, plot_h = self.monitor._plot_geometry(
                self.width(), self.height()
            )
            if x > plot_x0 and plot_y0 <= y <= plot_y0 + plot_h:
                self._scrub_drag_active = True
                self._drag_start_x = x
                self._drag_start_offset = self.monitor.pan_offset_samples
                self.monitor.begin_scrub(self._cursor_frac(x))
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._scrub_drag_active:
            self._scrub_drag_active = False
            self.monitor.end_scrub()
            x = event.position().x()
            y = event.position().y()
            in_gutter, row = self._hit_test(x, y)
            if in_gutter and row is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif not in_gutter and _TOP_PAD_PX <= y <= self.height() - _BOTTOM_AXIS_PX:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._scrub_drag_active:
            self._scrub_drag_active = False
            self.monitor.end_scrub()
            self.unsetCursor()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._scrub_drag_active:
            self._scrub_drag_active = False
            self.monitor.end_scrub(emit_signal=False)
            self.unsetCursor()
        super().hideEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            self._scrub_drag_active = False
            self.monitor.end_scrub()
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
            frac = self._cursor_frac(event.position().x())
            while self._wheel_accum >= step_unit:
                self.monitor.zoom_time_at_cursor(True, frac)
                self._wheel_accum -= step_unit
            while self._wheel_accum <= -step_unit:
                self.monitor.zoom_time_at_cursor(False, frac)
                self._wheel_accum += step_unit
            if self._scrub_drag_active:
                self._drag_start_x = event.position().x()
                self._drag_start_offset = self.monitor.pan_offset_samples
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
