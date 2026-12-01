"""Exact bulk Qt geometry, including fractional raster coordinates and gaps."""

import math

import numpy as np
import pytest
from PySide6.QtCore import QLineF, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

from emg_client.gui.waveform import _point_polygon
from tests import test_s055_waveform as fixtures

app = fixtures.app


def test_bulk_polygon_preserves_float64_coordinates_and_input():
    x = np.array([0., -0., 1 / 3, -1e9, 1e-100, np.pi], dtype=np.float64)
    y = x[::-1].copy()
    before = (x.tobytes(), y.tobytes())
    polygon = _point_polygon(x, y)
    actual = np.array([(p.x(), p.y()) for p in polygon], dtype=np.float64)
    assert actual.tobytes() == np.column_stack((x, y)).tobytes()
    assert before == (x.tobytes(), y.tobytes())
    assert _point_polygon(x[:0], y[:0]).isEmpty()


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
@pytest.mark.parametrize("kind", ["lines", "polyline", "polygon"])
def test_bulk_geometry_matches_qt_object_list_pixels(app, dpr, kind):
    x = np.linspace(-2.3, 315.7, 302)
    y = 60 + np.sin(x / 2.7) * 42
    images = []
    for bulk in (False, True):
        im = QImage(math.ceil(317*dpr), math.ceil(127*dpr), QImage.Format.Format_ARGB32)
        im.setDevicePixelRatio(dpr)
        im.fill(Qt.GlobalColor.white)
        p = QPainter(im)
        p.setPen(QPen(QColor("#1e6b7b"), 1.15))
        p.setBrush(QColor(30, 107, 123, 46))
        polygon = _point_polygon(x, y) if bulk else QPolygonF([
            QPointF(float(a), float(b)) for a, b in zip(x, y, strict=True)
        ])
        if kind == "lines":
            if bulk:
                p.drawLines(polygon.data(), len(polygon) // 2)
            else:
                p.drawLines([QLineF(polygon[i], polygon[i+1]) for i in range(0, len(x), 2)])
        elif kind == "polyline":
            p.drawPolyline(polygon)
        else:
            p.drawPolygon(polygon)
        p.end()
        images.append(im)
    assert images[0] == images[1]


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
@pytest.mark.parametrize("dpi", [None, 120, 144])
@pytest.mark.parametrize("channels", [None, (0, 3, 8, 15), tuple(range(16))])
def test_hover_tiles_match_original_composition_for_every_row(app, monkeypatch, dpr, dpi,
                                                             channels):
    from emg_client.gui.waveform import EmgWaveformMonitor
    from tests.test_s041_waveform_render import batch
    from tests.test_s055_waveform import render

    m = EmgWaveformMonitor()
    m.stop()
    try:
        m.append_batch(batch(0, 8000))
        m.set_visible_channels(channels)
        for theme in ("light", "dark"):
            m.set_theme(theme)
            for width, height in ((761, 439), (399, 269)):
                for ch in [*(channels or tuple(range(16))), None]:
                    m._hovered_channel = ch
                    first = render(m, dpr, width, height, dpi=dpi)
                    actual = render(m, dpr, width, height, dpi=dpi)
                    assert first == actual
                    with monkeypatch.context() as patch:
                        patch.setattr(m._renderer, "_hover", m._renderer._draw_hover)
                        expected = render(m, dpr, width, height, dpi=dpi)
                    assert actual == expected
                assert m._renderer.stats()["cache_bytes"] <= m._renderer.cache_limit_bytes
    finally:
        m.close()


@pytest.mark.parametrize("channels", [None, (0, 3, 8, 15)])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_widget_hover_readback_preserves_lcd_text_and_partial_paints(app, monkeypatch,
                                                                  channels, theme):
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtGui import QRegion

    from emg_client.gui.waveform import EmgWaveformMonitor
    from tests.test_s041_waveform_render import batch

    m = EmgWaveformMonitor()
    m.resize(761, 539)
    m.stop()
    m.append_batch(batch(0, 8000))
    m.set_theme(theme)
    m.set_visible_channels(channels)
    m.show()
    app.processEvents()
    try:
        for ch in channels or tuple(range(16)):
            m._hovered_channel = ch
            m._renderer.clear()
            dpr = m.canvas.devicePixelRatioF()
            target = QImage(math.ceil((m.canvas.width()+40)*dpr),
                            math.ceil((m.canvas.height()+40)*dpr), QImage.Format.Format_RGB32)
            target.setDevicePixelRatio(dpr)
            target.fill(Qt.GlobalColor.white)
            painter = QPainter(target)
            try:
                m.canvas.render(painter, QPoint(17, 23), QRegion(QRect(0, 0, 120, 180)))
            finally:
                painter.end()
            assert not any(n.startswith("hover-") for n in m._renderer._layers)
            painter = QPainter(target)
            try:
                m.canvas.render(painter, QPoint(17, 23))
            finally:
                painter.end()
            assert f"hover-{ch}" in m._renderer._layers
            # A hit must reproduce actual widget glyphs, including LCD edge colors.
            hit = m.canvas.grab().toImage()
            with monkeypatch.context() as patch:
                patch.setattr(m._renderer, "_hover", m._renderer._draw_hover)
                expected = m.canvas.grab().toImage()
            assert hit == expected
        m.release_history()
        assert m._renderer.stats()["cache_bytes"] == 0
    finally:
        m.close()


def test_hover_readback_falls_back_for_fractional_transform_and_clip(app, monkeypatch):
    from PySide6.QtCore import QRectF

    from emg_client.gui.waveform import EmgWaveformMonitor
    from tests.test_s041_waveform_render import batch

    m = EmgWaveformMonitor()
    m.stop()
    m.append_batch(batch(0, 8000))
    m._hovered_channel = 3
    try:
        for transform, clipped in ((0.25, False), (0., True)):
            images = []
            for cached in (True, False):
                image = QImage(800, 500, QImage.Format.Format_ARGB32)
                image.fill(Qt.GlobalColor.white)
                p = QPainter(image)
                p.translate(transform, transform)
                if clipped:
                    p.setClipRect(QRectF(0, 0, 400, 300))
                try:
                    with monkeypatch.context() as patch:
                        if not cached:
                            patch.setattr(m._renderer, "_hover", m._renderer._draw_hover)
                        m._draw(p, 761, 439)
                finally:
                    p.end()
                images.append(image)
            assert images[0] == images[1]
    finally:
        m.close()


def test_natural_cache_budget_keeps_frame_and_limits_hover_rows(app):
    from emg_client.gui.waveform import EmgWaveformMonitor
    from tests.test_s041_waveform_render import batch
    from tests.test_s055_waveform import render

    m = EmgWaveformMonitor()
    m.stop()
    m.append_batch(batch(0, 8000))
    try:
        for ch in range(16):
            m._hovered_channel = ch
            render(m, 1.5, 1600, 900)
            assert m._renderer.stats()["cache_bytes"] <= 64 * 1024 * 1024
            assert "frame" in m._renderer._layers
        # Spare memory admits some rows; exhaustion keeps the original frame
        # fast path and draws subsequent hovered rows directly.
        assert 0 < sum(n.startswith("hover-") for n in m._renderer._layers) < 16
        m._hovered_channel = None
        render(m, 1.5, 1600, 900)
        assert m._renderer.stats()["cache_hits"] > 0
    finally:
        m.release_history()
        m.close()
