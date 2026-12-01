"""Bounded, DPR-aware waveform raster layers; no history ownership or Qt callbacks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QRegion,
    QTextLayout,
    QTextOption,
)

if TYPE_CHECKING:
    from emg_client.gui.waveform import EmgWaveformMonitor


class WaveformRenderer:
    """One frame per view. Hover reuses layers beneath the trace, preserving colors."""

    cache_limit_bytes = 64 * 1024 * 1024

    def __init__(self, monitor: EmgWaveformMonitor) -> None:
        self.monitor = monitor
        self._frame_key = None
        self._static_key = None
        self._layers: dict[str, QPixmap | QImage] = {}
        self._bounds = {}
        self._style_key = None
        self.colors: dict[str, QColor] = {}
        self._fonts: dict[tuple[int, bool | None], QFont] = {}
        self.font = QFont()
        self.frame_builds = self.static_builds = self.trace_builds = 0
        self.cache_hits = 0
        self._hud_text_key = None
        self._hud_text_layout = None
        self._hud_key = None
        self._hover_key = None

    def clear(self) -> None:
        self._layers.clear()
        self._frame_key = self._static_key = None
        self._hud_text_key = self._hud_text_layout = None
        self._hud_key = None
        self._hover_key = None

    def draw_hud_text(self, painter: QPainter, rect: QRectF, text: str) -> None:
        """Reuse one shaped line with drawText's exact centering and clipping."""
        device = painter.device()
        key = (text, painter.font(), painter.layoutDirection(),
               device.logicalDpiX(), device.logicalDpiY())
        if key != self._hud_text_key:
            layout = QTextLayout(text, painter.font())
            option = QTextOption(Qt.AlignmentFlag.AlignLeft)
            option.setTextDirection(painter.layoutDirection())
            layout.setTextOption(option)
            layout.setCacheEnabled(True)
            layout.beginLayout()
            line = layout.createLine()
            line.setLineWidth(0x01000000)
            line.setPosition(QPointF(0., 0.))
            layout.endLayout()
            self._hud_text_layout = layout
            self._hud_text_key = key
        line = self._hud_text_layout.lineAt(0)
        # QTextLine.height() rounds up; drawText centers the unrounded ascent/descent.
        height = line.ascent() + line.descent()
        y = rect.y() + (rect.height() - height) / 2
        width = line.naturalTextWidth()
        bounds = QRectF(rect.x() + (rect.width() - width) / 2, y, width, height)
        clipped = not rect.contains(bounds)
        if clipped:
            painter.save()
            painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
        line.draw(painter, QPointF(rect.x() + (rect.width() - line.horizontalAdvance()) / 2, y))
        if clipped:
            painter.restore()

    def stats(self) -> dict[str, int]:
        return dict(frame_builds=self.frame_builds, static_builds=self.static_builds,
                    trace_builds=self.trace_builds, cache_hits=self.cache_hits,
                    cache_bytes=sum(p.width() * p.height() * p.depth() // 8
                                    for p in self._layers.values()))

    def _style(self) -> None:
        m = self.monitor
        # QFont.toString omits hinting preferences; retain the full value snapshot.
        key = (m._theme, m.font())
        if key != self._style_key:
            self.colors = {k: QColor(v) for k, v in m._theme_tokens().items()}
            self.font = QFont(m.font())
            self.font.setPointSize(9)
            self._fonts.clear()
            self._style_key = key

    def text_font(self, points: int, bold: bool | None = None) -> QFont:
        self._style()
        key = (points, bold)
        if key not in self._fonts:
            font = QFont(self.monitor.font())
            font.setPointSize(points)
            if bold is not None:
                font.setBold(bold)
            self._fonts[key] = font
        return self._fonts[key]

    def _new_layer(self, width: int, height: int, dpr: float, *, opaque=False) -> QPixmap:
        result = QPixmap(math.ceil(width * dpr), math.ceil(height * dpr))
        result.setDevicePixelRatio(dpr)
        # A transparent initial fill permanently adds an alpha channel to a raster
        # pixmap. Background/frame cover every pixel: keep Qt's opaque copy path.
        result.fill(self.colors["surface"] if opaque else Qt.GlobalColor.transparent)
        return result

    def _painter(self, layer: QPixmap) -> QPainter:
        p = QPainter(layer)
        p.setFont(self.font)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        return p

    def draw(self, painter: QPainter, width: int, height: int) -> None:
        m = self.monitor
        self._style()
        painter.setFont(self.font)
        dpr = painter.device().devicePixelRatioF()
        view = (width, height, dpr, self._style_key, m.current_unit,
                m.sample_rate_hz, m._display_mode, m._rectify_mode, m._fixed_scale,
                tuple(m._channels_to_draw()), m._visible_channels, m._compare_layout,
                m._per_channel_scale, m._visible_count(), m.pan_offset_samples)
        key = (id(m.model), m.model.generation, view)
        # Keep the original frame admission threshold; hover uses only spare bytes.
        pixels = math.ceil(width*dpr) * math.ceil(height*dpr) * 5
        pixels += (math.ceil(330*dpr)+1) * (math.ceil(24*dpr)+1)
        fits = pixels * 4 <= self.cache_limit_bytes
        if not fits:
            self.clear()
            self._render(painter, width, height, view, None)
            self._interaction(painter, width, height, layered=False)
            return
        if key != self._frame_key:
            self._render(painter, width, height, view, dpr)
            self._frame_key = key
        else:
            self.cache_hits += 1
        painter.drawPixmap(0, 0, self._layers["frame"])
        self._interaction(painter, width, height, layered=True)

    def _render(self, target, width, height, view, dpr) -> None:
        m, c = self.monitor, self.colors
        x, y, w, h = m._plot_geometry(width, height)
        channels = m._channels_to_draw()
        minima, maxima, gaps, warmup = m.envelope(int(w), channels=channels)
        finite = np.isfinite(minima).any() or np.isfinite(maxima).any()
        bounds, scale = m._compute_layout_bounds(minima, maxima, channels) if finite else ({}, 0)
        self._bounds = bounds
        m._last_y_bounds = {ch: (b[0], b[1]) for ch, b in bounds.items()}
        m._last_bounds_symmetric = all(b[3] for b in bounds.values())
        m._last_scale_value = scale
        message = self._message_state() if not finite else None
        static_key = (view, tuple(bounds.items()), finite, message)
        cached = dpr is not None
        static_dirty = not cached or static_key != self._static_key
        self.frame_builds += 1
        if cached:
            # Drop old-size surfaces before allocation so resizing cannot accumulate caches.
            if static_dirty:
                self.clear()
                for name in ("background", "guides", "labels"):
                    self._layers[name] = self._new_layer(
                        width, height, dpr, opaque=name == "background",
                    )
            for name in ("trace", "frame"):
                if name not in self._layers:
                    self._layers[name] = self._new_layer(
                        width, height, dpr, opaque=name == "frame",
                    )
                elif name == "trace":
                    self._layers[name].fill(Qt.GlobalColor.transparent)
            bg = self._painter(self._layers["background"]) if static_dirty else None
            guides = self._painter(self._layers["guides"]) if static_dirty else None
            labels = self._painter(self._layers["labels"]) if static_dirty else None
            trace = self._painter(self._layers["trace"])
        else:
            bg = guides = labels = trace = target
        try:
            if static_dirty:
                self.static_builds += 1
                bg.fillRect(0, 0, width, height, c["surface"])
            if not finite:
                if static_dirty:
                    self._message(bg, width, height, message)
            else:
                self.trace_builds += 1
                compare = len(channels) > 1 and (
                    m._visible_channels is not None or m._compare_layout == "overlay")
                if static_dirty:
                    bg.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    bg.setPen(QPen(c["border_subtle"], 1))
                    bg.setBrush(c["surface_subtle"])
                    bg.drawRoundedRect(QRectF(x, y, w, h), 10, 10)
                    bg.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                    m._draw_y_axis_header(labels, x, y, c["text"], c["muted"])
                inner_y, inner_h = y + 3, max(24., h - 6)
                if compare and m._compare_layout == "overlay":
                    self._overlay(guides, trace, labels, x, w, inner_y, inner_h,
                                  minima, maxima, gaps, warmup, channels, bounds, static_dirty)
                else:
                    row_h = max(12., inner_h / len(channels))
                    for i, ch in enumerate(channels):
                        top = inner_y + i * row_h
                        bottom, center = top + row_h, top + row_h/2
                        half = max(2., row_h * (.42 if len(channels) == 1 else .39))
                        lo, hi, mid, sym = bounds[ch]
                        color = m._channel_trace_color(ch, compare, c["signal"])
                        if static_dirty:
                            if not cached and m._hovered_channel == ch and len(channels) > 1:
                                hover = QColor(c["accent_soft"])
                                hover.setAlpha(145)
                                bg.fillRect(QRectF(x+2, top, max(1., w-4), row_h), hover)
                            elif not cached and i % 2 == 1 and len(channels) > 1:
                                bg.fillRect(QRectF(x+2, top, max(1., w-4), row_h), c["surface"])
                            self._guides(guides, x, w, center, half, lo, hi, mid, sym,
                                         len(channels) == 1 or (compare and row_h >= 54),
                                         len(channels) == 1, len(channels) == 1 or compare)
                            if i < len(channels)-1:
                                # The next alternating fill may cover this fractional edge,
                                # as in the original per-row painter order.
                                bg.setPen(QPen(c["border_subtle"], 1))
                                bg.drawLine(QPointF(4, bottom), QPointF(x+w-2, bottom))
                            if cached:
                                self._gutter(labels, x, top, bottom, center, len(channels),
                                             row_h, ch, False, compare, lo, hi, color)
                        m._draw_markers(trace, x, w, top, bottom, len(minima), gaps,
                                        warmup, c["warning"])
                        m._draw_channel_trace(trace, x, w, len(minima), minima[:, ch],
                            maxima[:, ch], gaps, center, half, lo, hi, color,
                            smooth=len(channels) == 1 or (compare and row_h >= 40),
                            fill_alpha=46 if len(channels) == 1 else 36)
                        if not cached:
                            self._gutter(labels, x, top, bottom, center, len(channels),
                                         row_h, ch, m._hovered_channel == ch,
                                         compare, lo, hi, color)
                if static_dirty:
                    m._draw_time_axis(labels, x, y+h, w, m._visible_count(),
                                      c["muted"], c["text"])
        finally:
            if cached:
                for p in (bg, guides, labels, trace):
                    if p is not None:
                        p.end()
        if cached:
            p = self._painter(self._layers["frame"])
            p.drawPixmap(0, 0, self._layers["background"])
            if len(channels) > 1 and m._compare_layout != "overlay" and finite:
                row_h = max(12., max(24., h-6) / len(channels))
                for i in range(1, len(channels), 2):
                    p.fillRect(QRectF(x+2, y+3+i*row_h, max(1., w-4), row_h), c["surface"])
                    if i < len(channels)-1:
                        p.setPen(QPen(c["border_subtle"], 1))
                        bottom = y+3+(i+1)*row_h
                        p.drawLine(QPointF(4, bottom), QPointF(x+w-2, bottom))
            for name in ("guides", "trace", "labels"):
                p.drawPixmap(0, 0, self._layers[name])
            p.end()
            self._static_key = static_key

    def _guides(self, p, x, w, center, half, lo, hi, mid, sym, quarters, badge, strong):
        c = self.colors
        self.monitor._draw_guides(p, x, w, center, half, lo, hi, mid, sym,
            show_quarters=quarters, show_mid_badge=badge, strong_zero=strong,
            grid_color=c["border_subtle"], surface_color=c["surface"],
            text_color=c["text"], muted_color=c["muted"])

    def _gutter(self, p, x, top, bottom, center, rows, row_h, ch, hover, compare, lo, hi, color):
        c = self.colors
        self.monitor._draw_gutter_labels(p, x, top, bottom, center, rows, row_h,
            ch, hover, compare, lo, hi, color, c["accent"], c["accent_soft"],
            c["border_subtle"], c["surface"], c["text"], c["muted"])

    def _overlay(self, guides, trace, labels, x, w, y, h, minima, maxima, gaps,
                 warmup, channels, bounds, static_dirty):
        m, c = self.monitor, self.colors
        lo, hi, mid, sym = bounds[channels[0]]
        center, half = y + h/2, max(2., h*.42)
        if static_dirty:
            self._guides(guides, x, w, center, half, lo, hi, mid, sym, True, False, True)
        m._draw_markers(trace, x, w, y, y+h, len(minima), gaps, warmup, c["warning"])
        for ch in channels:
            m._draw_channel_trace(trace, x, w, len(minima), minima[:, ch], maxima[:, ch],
                gaps, center, half, lo, hi, m._channel_trace_color(ch, True, c["text"]),
                smooth=True, fill_alpha=24)
        if static_dirty:
            m._draw_overlay_labels(labels, x, w, y, h, channels,
                lo, hi, c["surface"], c["text"], c["muted"], c["accent"], c["accent_soft"])

    def _message_state(self):
        m = self.monitor
        if not m.sample_count:
            return "empty"
        end = m.sample_count - m.pan_offset_samples
        start = max(0, end - m._visible_count())
        missing = m.display_mode == "filtered" and not any(
            np.isfinite(m._filtered[span]).any() for span, _ in m.model.spans(start, end))
        return "missing" if missing else "warmup"

    def _message(self, p, width, height, state):
        m, c = self.monitor, self.colors
        if state == "empty":
            title, subtitle, color = ("等待 EMG 波形数据",
                "连接 Mock 或蓝牙腕带并点击“开始采集”后，在此展示 16 通道实时信号。", c["text"])
        else:
            missing = state == "missing"
            title = "滤波数据等待中" if missing else "滤波预热中（暂不绘制伪平线）"
            subtitle = ("当前仅收到原始通道样本；可切换上方“显示 -> 原始波形”查看。" if missing else
                        "可切换“原始波形”核对未滤波信号，预热完成后自动恢复滤波曲线。")
            color = c["text"] if missing else c["warning"]
        m._draw_message(p, width, height, c["border"], c["surface_subtle"], color,
                        c["muted"], title, subtitle)

    def _interaction(self, p, width, height, *, layered):
        m, c = self.monitor, self.colors
        if not self._bounds:
            return
        p.setFont(self.font)
        x, y, w, h = m._plot_geometry(width, height)
        if layered:
            self._hover(p, width, height)
        if m.is_scrubbing:
            if layered:
                self._scrub(p, width, height, x, y, w, h)
            else:
                m._draw_scrub_hud(p, x, y, w, h, m._visible_count(),
                                  c["accent"], c["surface"], c["text"])

    def _hover(self, p, width, height):
        m = self.monitor
        channels = m._channels_to_draw()
        ch = m._hovered_channel
        if ch not in channels or len(channels) == 1 or m._compare_layout == "overlay":
            return
        device, engine = p.device(), p.paintEngine()
        raster = engine.paintDevice()
        transform = p.deviceTransform()
        dpr = device.devicePixelRatioF()
        # Read back the actual target after its first draw. QWidget text may use
        # LCD glyphs that cannot be reproduced by drawing into a fresh QImage.
        if (not isinstance(raster, QImage)
                or raster.format() not in (QImage.Format.Format_RGB32,
                    QImage.Format.Format_ARGB32, QImage.Format.Format_ARGB32_Premultiplied)
                or not transform.isAffine() or p.hasClipping() or p.opacity() != 1.
                or p.compositionMode() != QPainter.CompositionMode.CompositionMode_SourceOver
                or transform.m11() != dpr or transform.m22() != dpr
                or transform.m12() != 0. or transform.m21() != 0.
                or not transform.dx().is_integer() or not transform.dy().is_integer()):
            self._draw_hover(p, width, height)
            return
        key = (self._frame_key, raster.format(), device.devType(),
               device.logicalDpiX(), device.logicalDpiY(), p.font(),
               p.layoutDirection(), p.renderHints())
        if self._hover_key != key:
            for name in tuple(self._layers):
                if name.startswith("hover-"):
                    del self._layers[name]
            self._hover_key = key
        _, y, _, h = m._plot_geometry(width, height)
        row_h = max(12., max(24., h-6) / len(channels))
        top = y + 3 + channels.index(ch)*row_h
        first, last = math.floor(top*dpr), math.ceil((top+row_h)*dpr)
        if not 0 <= first < last <= self._layers["frame"].height():
            self._draw_hover(p, width, height)
            return
        name = f"hover-{ch}"
        if name in self._layers:
            p.drawImage(QPointF(0, first/dpr), self._layers[name])
            return
        self._draw_hover(p, width, height)
        source = QRect(int(transform.dx()), int(transform.dy())+first,
                       math.ceil(width*dpr), last-first)
        # System clips can contain just the dirty portion of a QWidget. Cache
        # only a fully rendered row; contains(rect) tests overlap, not coverage.
        system_clip = engine.systemClip()
        if (not raster.rect().contains(source)
                or (not system_clip.isEmpty()
                    and not QRegion(source).subtracted(system_clip).isEmpty())):
            return
        reserve_hud = (math.ceil(330*dpr)+1) * (math.ceil(24*dpr)+1) * 4
        required = self.stats()["cache_bytes"] + source.width()*source.height()*4 + reserve_hud
        if required > self.cache_limit_bytes:
            return
        # Keep the owned readback image itself: a QPixmap conversion would need
        # another temporary row allocation and reduce useful high-DPI cache space.
        tile = raster.copy(source)
        tile.setDevicePixelRatio(dpr)
        self._layers[name] = tile

    def _draw_hover(self, p, width, height):
        m, c = self.monitor, self.colors
        x, y, w, h = m._plot_geometry(width, height)
        channels = m._channels_to_draw()
        ch = m._hovered_channel
        p.setFont(self.font)
        if ch in channels and len(channels) > 1 and m._compare_layout != "overlay":
            row_h = max(12., max(24., h-6) / len(channels))
            top = y + 3 + channels.index(ch)*row_h
            p.save()
            p.setClipRect(QRectF(0, top, width, row_h))
            p.drawPixmap(0, 0, self._layers["background"])
            color = QColor(c["accent_soft"])
            color.setAlpha(145)
            p.fillRect(QRectF(x+2, top, max(1., w-4), row_h), color)
            if channels.index(ch) < len(channels)-1:
                p.setPen(QPen(c["border_subtle"], 1))
                p.drawLine(QPointF(4, top+row_h), QPointF(x+w-2, top+row_h))
            for name in ("guides", "trace"):
                p.drawPixmap(0, 0, self._layers[name])
            compare = m._visible_channels is not None
            lo, hi, _, _ = self._bounds[ch]
            self._gutter(p, x, top, top+row_h, top+row_h/2, len(channels), row_h,
                         ch, True, compare, lo, hi,
                         m._channel_trace_color(ch, compare, c["signal"]))
            p.restore()

    def _scrub(self, p, width, height, x, y, w, h):
        m, c = self.monitor, self.colors
        m._draw_scrub_cursor(p, x, y, w, h, c["accent"])
        rect = m._scrub_hud_rect(x, y, w)
        if rect is None:
            return
        cursor = m._scrub_cursor_frac
        frame = self._layers["frame"]
        device = p.device()
        different_dpi = (device.logicalDpiX(), device.logicalDpiY()) != (
            frame.logicalDpiX(), frame.logicalDpiY(),
        )
        if different_dpi or (cursor is not None and rect.left()-3 <= x+cursor*w <= rect.right()+3):
            # The cursor shows through the translucent HUD. Preserve the original
            # full raster operation here: narrow clips change Qt's alpha rounding.
            m._draw_scrub_label(p, rect, m._visible_count(), c["accent"], c["surface"], c["text"])
            return
        dpr = p.device().devicePixelRatioF()
        # Align the tile's origin to physical pixels so fractional DPR does not
        # move glyphs, rounded edges, or underlying trace pixels when copying.
        left, top = math.floor((rect.x()-2)*dpr), math.floor((rect.y()-2)*dpr)
        right, bottom = math.ceil((rect.right()+2)*dpr), math.ceil((rect.bottom()+2)*dpr)
        origin = QPointF(left/dpr, top/dpr)
        key = (self._frame_key, m._hovered_channel)
        if key != self._hud_key:
            self._layers.pop("hud", None)
            tile = frame.copy(QRect(left, top, right-left, bottom-top))
            q = self._painter(tile)
            q.translate(-origin)
            self._draw_hover(q, width, height)
            m._draw_scrub_label(q, rect, m._visible_count(), c["accent"], c["surface"], c["text"])
            q.end()
            self._layers["hud"] = tile
            self._hud_key = key
        p.drawPixmap(origin, self._layers["hud"])
