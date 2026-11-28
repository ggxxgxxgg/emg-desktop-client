"""Latest-frame camera preview with hand tracking and discrete collection cues."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QImageReader,
    QMovie,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QWidget

from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.vision.contracts import HAND_LANDMARK_COUNT, HandLandmarkFrame
from emg_client.vision.gesture_state_machine import DiscretePhase, DiscreteUiSnapshot
from emg_client.vision.quality import CaptureQualityState

_LANDMARK_MAX_AGE_NS = 150_000_000
_SKELETON = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)
_DIRECTIONS = {"左": (-1, 0), "右": (1, 0), "前": (0, -1), "后": (0, 1)}
_SCRIM = QColor(16, 29, 38, 229)
_TEXT = QColor("#F4F8FB")
_MUTED = QColor("#C9D6DF")
_POSITIVE = QColor("#82E2B0")
_WARNING = QColor("#FFCD82")
_ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
_ALIGN_LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


def _aspect_fit(size: QSize, bounds: QRectF) -> QRectF:
    scaled = size.scaled(bounds.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
    result = QRectF(0, 0, scaled.width(), scaled.height())
    result.moveCenter(bounds.center())
    return result


class CameraMonitor(QWidget):
    """Display one frame at a time and drive trial countdowns from P3's monotonic clock."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(228, 220)
        self.setAccessibleName("摄像头实时监视")
        self.setObjectName("cameraMonitor")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

        self._pixels: np.ndarray | None = None
        self._image = QImage()
        self._header: SharedMemoryPreviewHeader | None = None
        self._landmarks: HandLandmarkFrame | None = None
        self._mode = "continuous"
        self._session_started_mono_ns = 0
        self._snapshot: dict | None = None
        self._asset_key: tuple | None = None
        self._asset = QImage()
        self._movie: QMovie | None = None
        self._clock = QTimer(self)
        self._clock.setInterval(33)
        self._clock.timeout.connect(self.update)
        self._landmark_expiry = QTimer(self)
        self._landmark_expiry.setSingleShot(True)
        self._landmark_expiry.timeout.connect(self.update)

        self.last_painted_seq = 0
        self.last_paint_latency_ms: float | None = None
        self.painted_frames = 0

    def set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self._mode = mode
            self._refresh_cue()
            self.update()

    def set_session_started(self, timestamp_mono_ns: int) -> None:
        self._session_started_mono_ns = int(timestamp_mono_ns)
        self._landmarks = None
        self.update()

    def set_preview_frame(
        self, frame_rgb: np.ndarray, header: SharedMemoryPreviewHeader
    ) -> None:
        """Retain the RGB buffer returned by the preview reader until Qt finishes with it."""
        pixels = np.ascontiguousarray(frame_rgb)
        self._image = QImage(
            pixels.data, header.width, header.height, pixels.strides[0],
            QImage.Format.Format_RGB888,
        )
        self._pixels = pixels
        self._header = header
        self.update()

    def set_landmarks(self, frame: HandLandmarkFrame | None) -> None:
        self._landmarks = frame
        self._landmark_expiry.stop()
        if frame is not None:
            expires_ns = frame.t_host_mono_ns + _LANDMARK_MAX_AGE_NS
            remaining_ns = expires_ns - time.monotonic_ns()
            if remaining_ns > 0:
                self._landmark_expiry.start(1 + remaining_ns // 1_000_000)
        self.update()

    def set_discrete_snapshot(self, snapshot: dict | DiscreteUiSnapshot | None) -> None:
        if isinstance(snapshot, DiscreteUiSnapshot):
            self._snapshot = snapshot.to_dict()
        else:
            self._snapshot = snapshot
        self._refresh_cue()
        self.update()

    def clear_preview(self) -> None:
        self._image = QImage()
        self._pixels = None
        self._header = None
        self._landmarks = None
        self._session_started_mono_ns = 0
        self._landmark_expiry.stop()
        self.last_painted_seq = 0
        self.last_paint_latency_ms = None
        self.update()

    def close_monitor(self) -> None:
        self.set_discrete_snapshot(None)
        self.clear_preview()

    def _refresh_cue(self) -> None:
        active = self._mode == "discrete" and self._snapshot and self._snapshot["phase"] in {
            DiscretePhase.START_PAUSE, DiscretePhase.PREPARE, DiscretePhase.ACTION_WINDOW,
            DiscretePhase.FAST_TRANSITION_HOLD,
        }
        if active:
            if not self._clock.isActive():
                self._clock.start()
        else:
            self._clock.stop()
        snapshot = self._snapshot if active else None
        path = snapshot["asset_path"] if snapshot else None
        show_asset = (
            path and snapshot["phase"] != DiscretePhase.START_PAUSE
            and not snapshot["action_completed_check"]
        )
        key = (snapshot["current_trial_index"], path) if show_asset else None
        if key != self._asset_key:
            self._asset_key = key
            self._load_asset(path if show_asset else None)

    def _load_asset(self, path: str | None) -> None:
        if self._movie is not None:
            self._movie.stop()
            self._movie.deleteLater()
            self._movie = None
        self._asset = QImage()
        if not path:
            return
        reader = QImageReader(str(Path(path).expanduser()))
        size = reader.size()
        if not size.isValid():
            return
        size.scale(QSize(144, 96), Qt.AspectRatioMode.KeepAspectRatio)
        if reader.format() == b"gif":
            movie = QMovie(reader.fileName(), parent=self)
            if movie.isValid():
                movie.setScaledSize(size)
                movie.frameChanged.connect(self.update)
                self._movie = movie
                movie.start()
                return
            movie.deleteLater()
        reader.setScaledSize(size)
        self._asset = reader.read()

    def _fresh_landmarks(self, now_ns: int) -> HandLandmarkFrame | None:
        frame, header = self._landmarks, self._header
        if (
            frame is None or header is None
            or frame.t_host_mono_ns < self._session_started_mono_ns
            or frame.seq_num > header.seq_num
            or not 0 <= header.timestamp_mono_ns - frame.t_host_mono_ns <= _LANDMARK_MAX_AGE_NS
            or now_ns - frame.t_host_mono_ns >= _LANDMARK_MAX_AGE_NS
        ):
            return None
        return frame

    def paintEvent(self, event: QPaintEvent) -> None:
        now_ns = time.monotonic_ns()
        with QPainter(self) as painter:
            bounds = QRectF(self.rect())
            painter.fillRect(bounds, self.palette().base())
            if self._image.isNull():
                painter.setPen(self.palette().text().color())
                painter.drawText(bounds, _ALIGN_CENTER, "等待摄像头画面")
            else:
                image_rect = _aspect_fit(self._image.size(), bounds)
                painter.drawImage(image_rect, self._image)
                if self._mode == "continuous":
                    frame = self._fresh_landmarks(now_ns)
                    self._draw_tracking(painter, image_rect, frame)
                self._draw_frame_metrics(painter, now_ns)
            if self._mode == "discrete" and self._snapshot is not None:
                self._draw_guidance(painter, bounds, self._snapshot, now_ns)

        if self._header is not None and self._header.seq_num != self.last_painted_seq:
            self.last_painted_seq = self._header.seq_num
            self.last_paint_latency_ms = max(
                0.0, (time.monotonic_ns() - self._header.timestamp_mono_ns) / 1_000_000
            )
            self.painted_frames += 1

    def _draw_frame_metrics(self, painter: QPainter, now_ns: int) -> None:
        header = self._header
        if header is None:
            return
        latency = max(0, (now_ns - header.timestamp_mono_ns) / 1_000_000)
        if self.last_painted_seq == header.seq_num and self.last_paint_latency_ms is not None:
            latency = self.last_paint_latency_ms
        if self._mode == "discrete" and self._snapshot is not None:
            return
        bounds = QRectF(self.width() - 123, 8, 115, 24)
        self._badge(painter, bounds, f"#{header.seq_num}  {latency:.0f} ms", _MUTED)

    def _draw_tracking(
        self, painter: QPainter, image_rect: QRectF, frame: HandLandmarkFrame | None
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(8, 8, 95, 24)
        if frame is None:
            return
        if frame.quality.state == CaptureQualityState.NO_HAND or not frame.hand_detected:
            self._badge(painter, bounds, "未检测到手部", _MUTED)
            return

        tracked = frame.quality.state == CaptureQualityState.TRACKED
        status = "已追踪" if tracked else "追踪较弱"
        color = _POSITIVE if tracked else _WARNING
        self._badge(
            painter, bounds, f"{status} {frame.quality.visible_points}/{HAND_LANDMARK_COUNT}", color
        )
        coordinates = frame.norm_landmarks_xy
        if coordinates is None or coordinates.shape != (HAND_LANDMARK_COUNT, 2):
            return
        if not np.isfinite(coordinates).all():
            return
        points = [
            QPointF(image_rect.left() + x * image_rect.width(),
                    image_rect.top() + y * image_rect.height())
            for x, y in coordinates
        ]
        painter.save()
        painter.setClipRect(image_rect)
        painter.setPen(QPen(color, 1.8))
        for chain in _SKELETON:
            painter.drawPolyline([points[index] for index in chain])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_TEXT)
        for point in points:
            painter.drawEllipse(point, 2.3, 2.3)
        painter.restore()

    def _badge(self, painter: QPainter, bounds: QRectF, text: str, color: QColor) -> None:
        self._card(painter, bounds, _SCRIM, 4)
        painter.setPen(color)
        painter.setFont(self._font(9))
        painter.drawText(bounds, _ALIGN_CENTER, text)

    def _draw_guidance(
        self, painter: QPainter, bounds: QRectF, snapshot: dict, now_ns: int
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        phase = snapshot["phase"]
        if phase in {DiscretePhase.IDLE, DiscretePhase.COMPLETED}:
            if snapshot["session_completed"]:
                done = QRectF(0, 0, min(214, bounds.width() - 24), 30)
                done.moveCenter(bounds.center())
                self._badge(painter, done, snapshot["prompt_title"], _TEXT)
            return

        remaining, progress = self._countdown(snapshot, now_ns)
        trial = snapshot["current_trial"] or {}
        gesture = trial.get("gesture_name", "")
        success = snapshot["action_completed_check"]
        title = snapshot["prompt_title"]
        card = QRectF(0, 0, min(326.0, bounds.width() - 24), min(172.0, bounds.height() - 58))
        card.moveCenter(bounds.center() - QPointF(0, 12))
        self._card(painter, card, _SCRIM, 8)

        label = QRectF(card.left() + 14, card.top() + 7, card.width() - 62, 20)
        painter.setFont(self._font(9))
        painter.setPen(_MUTED)
        painter.drawText(label, _ALIGN_LEFT, "界面提示")
        ring = QRectF(card.right() - 45, card.top() + 9, 33, 33)
        self._draw_countdown_ring(painter, ring, remaining, progress)

        title_area = QRectF(card.left() + 13, card.bottom() - 45, card.width() - 26, 26)
        painter.setFont(self._font(14, bold=True))
        painter.setPen(_POSITIVE if success else _TEXT)
        painter.drawText(title_area, _ALIGN_CENTER, self._elide(painter, title, title_area))
        if trial and phase != DiscretePhase.START_PAUSE:
            trial_number = trial.get("trial_no", snapshot["current_trial_index"] + 1)
            detail = f"第 {trial_number}/{snapshot['total_trials']} 个手势"
            if success:
                detail += f"  {gesture}"
            area = QRectF(card.left() + 13, card.bottom() - 20, card.width() - 26, 17)
            painter.setFont(self._font(9))
            painter.setPen(_MUTED)
            painter.drawText(area, _ALIGN_CENTER, self._elide(painter, detail, area))

        if phase != DiscretePhase.START_PAUSE and not success:
            cue = QRectF(card.left() + 12, card.top() + 31, card.width() - 24, card.height() - 80)
            self._draw_cue(painter, cue, gesture, now_ns)
        self._draw_motion_bar(painter, bounds, snapshot)

    @staticmethod
    def _countdown(snapshot: dict, now_ns: int) -> tuple[float, float]:
        remaining_ms = snapshot["countdown_remaining_ms"]
        initial_progress = _fraction(snapshot["phase_progress_ratio"])
        elapsed_ms = max(0, now_ns - snapshot["t_host_mono_ns"]) / 1_000_000
        remaining = max(0.0, remaining_ms - elapsed_ms)
        duration_ms = snapshot.get("phase_duration_ms")
        if duration_ms:
            progress = 1.0 - remaining / duration_ms
        elif remaining_ms > 0:
            progress = 1.0 - remaining / remaining_ms * (1.0 - initial_progress)
        else:
            progress = 1.0
        return remaining / 1000.0, _fraction(progress)

    def _draw_countdown_ring(
        self, painter: QPainter, bounds: QRectF, remaining: float, progress: float
    ) -> None:
        painter.setPen(QPen(QColor(201, 221, 230, 85), 2.4))
        painter.drawArc(bounds, 0, 360 * 16)
        painter.setPen(QPen(_POSITIVE, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(bounds, 90 * 16, -int(360 * 16 * (1 - progress)))
        painter.setPen(_TEXT)
        painter.setFont(self._font(9, bold=True))
        painter.drawText(bounds, _ALIGN_CENTER, f"{remaining:.1f}")

    def _draw_cue(self, painter: QPainter, bounds: QRectF, gesture: str, now_ns: int) -> None:
        image = self._movie.currentImage() if self._movie is not None else self._asset
        if not image.isNull():
            painter.drawImage(_aspect_fit(image.size(), bounds), image)
            return

        direction = _DIRECTIONS.get(gesture.strip().removeprefix("向"))
        if direction is None:
            return
        dx, dy = direction
        # Move the arrow along its indicated axis to show the gesture direction.
        animation = (now_ns % 800_000_000) / 800_000_000
        axis = QPointF(dx, dy)
        side = QPointF(-dy, dx)
        center = bounds.center() + axis * (16 * animation - 8)
        tip = center + axis * 16
        elbow = tip - axis * 12
        painter.setPen(QPen(_POSITIVE, 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(center - axis * 17, tip)
        painter.drawLine(tip, elbow + side * 9)
        painter.drawLine(tip, elbow - side * 9)

    def _draw_motion_bar(self, painter: QPainter, bounds: QRectF, snapshot: dict) -> None:
        bar = QRectF(12, bounds.bottom() - 37, bounds.width() - 24, 25)
        self._card(painter, bar, QColor(13, 49, 35, 234), 5)
        fill = QRectF(bar)
        fill.setWidth(bar.width() * _fraction(snapshot["motion_progress_ratio"]))
        if fill.width() > 0:
            self._card(painter, fill, QColor(33, 131, 77, 235), 5)
        painter.setPen(_TEXT)
        painter.setFont(self._font(9, bold=True))
        evidence = snapshot.get("motion_evidence_state", "idle")
        label = {"candidate": "确认动作中", "confirmed": "已确认运动", "settling": "确认停稳中",
                 "latched": "动作完成"}.get(evidence, "运动检测")
        painter.drawText(bar.adjusted(9, 0, -9, 0), _ALIGN_LEFT, label)
        unit = "图像/s" if snapshot.get("motion_metric_unit") == "image/s" else "m/s"
        text = f"{snapshot['motion_velocity_m_s']:.3f} {unit}"
        painter.drawText(
            bar.adjusted(9, 0, -9, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text,
        )

    def _font(self, point_size: int, *, bold: bool = False) -> QFont:
        font = self.font()
        font.setPointSize(point_size)
        font.setBold(bold)
        return font

    @staticmethod
    def _elide(painter: QPainter, text: str, bounds: QRectF) -> str:
        width = int(bounds.width())
        return painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)

    @staticmethod
    def _card(painter: QPainter, bounds: QRectF, color: QColor, radius: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(bounds, radius, radius)
