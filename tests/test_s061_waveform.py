"""Exact real-target scrub composition and cache admission."""

import math

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QFont, QImage, QPainter, QRegion

from tests import test_s041_waveform_render as fixtures

app, monitor = fixtures.app, fixtures.monitor


@pytest.mark.parametrize("dpr,dpi,width,height", [
    (1., None, 761, 439), (1.5, 120, 761, 439), (2., 144, 761, 439),
    (8., None, 243, 141),
])
@pytest.mark.parametrize("format_", [
    QImage.Format.Format_RGB32,
    QImage.Format.Format_ARGB32,
    QImage.Format.Format_ARGB32_Premultiplied,
])
def test_arbitrary_cursor_matches_direct_hud_after_cache_build(monitor, monkeypatch, dpr,
                                                              dpi, width, height, format_):
    m = monitor
    m.stop()
    m.set_theme("dark")
    m.set_visible_channels((0, 3, 8, 15))
    font = QFont(m.font())
    font.setUnderline(True)
    font.setStrikeOut(True)
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    m.setFont(font)
    m.set_pan_offset(100)
    m.begin_scrub(.75)
    renderer = m._renderer
    x, y, w, _ = m._plot_geometry(width, height)
    rect = m._scrub_hud_rect(x, y, w)

    def render():
        image = QImage(math.ceil(width*dpr), math.ceil(height*dpr), format_)
        image.setDevicePixelRatio(dpr)
        if dpi is not None:
            image.setDotsPerMeterX(round(dpi/.0254))
            image.setDotsPerMeterY(round(dpi/.0254))
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        try:
            m._draw(painter, width, height)
        finally:
            painter.end()
        return image

    for hovered in (None, 0):
        m._hovered_channel = hovered
        positions = [rect.center().x(), rect.center().x()+.4/dpr]
        positions += [rect.left()+rect.width()*i/37 for i in range(38)]
        positions += [edge + shift/dpr for edge in (rect.left(), rect.right())
                      for shift in (-3, -1, -.25, .25, 1, 3)]
        for position in positions:
            m.set_scrub_cursor_frac((position-x)/w)
            actual = render()
            with monkeypatch.context() as patch:
                patch.setattr(renderer, "_draw_cross_hud", lambda *args: False)
                assert render() == actual
        assert "hud-mixed" in renderer._layers
        assert renderer.stats()["cache_bytes"] <= renderer.cache_limit_bytes
    m.release_history()
    assert renderer.stats()["cache_bytes"] == 0


def test_actual_widget_hud_keeps_text_at_partial_clip_and_integer_offset(monitor, monkeypatch):
    m = monitor
    m.stop()
    m.set_visible_channels(tuple(range(16)))
    m._hovered_channel = 0
    m.begin_scrub(.81)
    dpr = m.canvas.devicePixelRatioF()
    width, height = m.canvas.width(), m.canvas.height()
    offset = QPoint(16, 24)
    clip = QRegion(QRect(width//2, 26, max(1, width//3), 25))
    renderer = m._renderer

    def render(region=None):
        image = QImage(math.ceil((width+32)*dpr), math.ceil((height+48)*dpr),
                       QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.magenta)
        painter = QPainter(image)
        try:
            m.canvas.render(painter, offset, QRegion() if region is None else region)
        finally:
            painter.end()
        return image

    render()
    render()
    assert "hud-mixed" in renderer._layers
    for fraction in (.97, .8, .76, .43, .58):
        m.set_scrub_cursor_frac(fraction)
        image, partial = render(), render(clip)
        with monkeypatch.context() as patch:
            patch.setattr(renderer, "_draw_cross_hud", lambda *args: False)
            assert render() == image
            assert render(clip) == partial


def test_hud_scratch_uses_only_spare_bytes_near_natural_limit(monitor):
    m = monitor
    m.stop()
    m.set_visible_channels((3,))
    m.begin_scrub(.94)
    renderer = m._renderer
    dpr, height = 1.5, 876

    def render(width):
        image = QImage(math.ceil(width*dpr), math.ceil(height*dpr), QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(dpr)
        painter = QPainter(image)
        try:
            m._draw(painter, width, height)
        finally:
            painter.end()

    for width, expected in ((1690, True), (1700, False)):
        render(width)
        render(width)
        assert "frame" in renderer._layers
        assert ("hud-mixed" in renderer._layers) == expected
        assert renderer.stats()["cache_bytes"] <= 64 * 1024 * 1024
