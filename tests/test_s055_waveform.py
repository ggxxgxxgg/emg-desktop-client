"""Exact HUD pixels and stale-surface protection at fractional device ratios."""

import math

import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QImage, QPainter

from tests import test_s041_waveform_render as fixtures

app, batch, monitor = fixtures.app, fixtures.batch, fixtures.monitor


def render(m, dpr, width=761, height=439, dpi=None):
    image = QImage(math.ceil(width * dpr), math.ceil(height * dpr), QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    if dpi is not None:
        image.setDotsPerMeterX(round(dpi / .0254))
        image.setDotsPerMeterY(round(dpi / .0254))
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    m._draw(painter, width, height)
    painter.end()
    return image


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
@pytest.mark.parametrize("hinting", list(QFont.HintingPreference))
def test_cached_hud_layout_matches_drawtext_including_clipping(monitor, dpr, hinting):
    m = monitor
    font = QFont(m.font())
    font.setPointSize(9)
    font.setHintingPreference(hinting)
    for direction in (Qt.LayoutDirection.LeftToRight, Qt.LayoutDirection.RightToLeft):
        for width in (110, 213, 326):
            for text in ("已冻结当前时刻 · 左右拖动/滚轮缩放 · 松开恢复最新",
                         "冻结回看 (-0.05 s) · 拖动/滚轮缩放 · 松开恢复最新"):
                images = []
                for cached in (False, True, True):
                    image = QImage(math.ceil(400*dpr), math.ceil(40*dpr),
                                   QImage.Format.Format_ARGB32)
                    image.setDevicePixelRatio(dpr)
                    image.fill(Qt.GlobalColor.white)
                    p = QPainter(image)
                    p.setFont(font)
                    p.setLayoutDirection(direction)
                    p.setPen(Qt.GlobalColor.black)
                    # Keep an existing clip; the HUD must intersect it, then restore it.
                    p.setClipRect(QRectF(2, 2, 390, 32))
                    clip = p.clipRegion()
                    rect = QRectF(4, 6, width, 20)
                    if cached:
                        m._renderer.draw_hud_text(p, rect, text)
                    else:
                        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                    assert p.clipRegion() == clip
                    p.end()
                    images.append(image)
                assert images[0] == images[1] == images[2]


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("channels,layout", [
    ((3,), "stacked"), ((0, 3, 8, 15), "stacked"),
    ((0, 3, 8, 15), "overlay"), (tuple(range(16)), "stacked"),
])
def test_reused_surfaces_match_fresh_render_after_data_and_interaction(monitor, dpr, theme,
                                                                    channels, layout):
    m = monitor
    m.stop()
    m.set_theme(theme)
    m.set_fixed_scale(250)
    m.set_visible_channels(channels)
    m.set_compare_layout(layout)
    render(m, dpr)
    m.append_batch(batch(12008, 40), warmup_samples=10)
    m.begin_scrub(.8)
    m._hovered_channel = channels[-1]
    reused = render(m, dpr)
    m._renderer.clear()
    assert render(m, dpr) == reused
    m.set_pan_offset(100)
    m.set_scrub_cursor_frac(.2)
    m._hovered_channel = channels[0]
    panned = render(m, dpr)
    m._renderer.clear()
    assert render(m, dpr) == panned
    assert m._renderer.stats()["cache_bytes"] <= m._renderer.cache_limit_bytes
    m.end_scrub()
    m.clear()
    empty = render(m, dpr)
    m._renderer.clear()
    assert render(m, dpr) == empty


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("dpi", [None, 120, 144])
def test_hud_tile_preserves_translucent_cursor_and_hover_pixels(monitor, monkeypatch, dpr,
                                                              theme, dpi):
    m = monitor
    m.stop()
    m.set_theme(theme)
    m.set_visible_channels((0, 3, 8, 15))
    m.begin_scrub(.2)
    for hovered in (None, 0, 3):
        m._hovered_channel = hovered
        for fraction in (0., .2, .49, .494, .496, .50, .51, .8, .99, 1.):
            m.set_scrub_cursor_frac(fraction)
            actual = render(m, dpr, dpi=dpi)
            def direct(p, width, height, x, y, w, h):
                colors = m._renderer.colors
                m._draw_scrub_hud(p, x, y, w, h, m._visible_count(),
                                  colors["accent"], colors["surface"], colors["text"])
            with monkeypatch.context() as patch:
                patch.setattr(m._renderer, "_scrub", direct)
                assert render(m, dpr, dpi=dpi) == actual
