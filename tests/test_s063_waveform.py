"""Frozen cursor updates against the native QWidget backing store."""

import pytest
from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from tests import test_s041_waveform_render as fixtures

app, monitor = fixtures.app, fixtures.monitor


class PaintRegions(QObject):
    def __init__(self, canvas):
        super().__init__(canvas)
        self.regions = []
        canvas.installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.Paint:
            self.regions.append(event.region())
        return False


@pytest.mark.parametrize("cached", [True, False])
def test_frozen_cursor_partial_backing_store_matches_full_repaint(
    app, monitor, monkeypatch, cached,
):
    m, canvas = monitor, monitor.canvas
    m.resize(761, 539)
    m.set_visible_channels((0, 3, 8, 15))
    m.set_theme("dark")
    m.set_view_seconds(1.)
    m._hovered_channel = 0
    if not cached:
        m._renderer.cache_limit_bytes = 1
    m.begin_scrub(.2)
    m._paint_if_needed()
    app.processEvents()
    changes = PaintRegions(canvas)
    rendered = []
    draw = m._draw

    def capture(painter, width, height):
        draw(painter, width, height)
        device = painter.paintEngine().paintDevice()
        assert isinstance(device, QImage)
        rendered.append(device.copy())

    monkeypatch.setattr(m, "_draw", capture)

    for fractions in ((.26, .32), (.87,), (.79, .68), (.12,), (None,), (.999,)):
        changes.regions.clear()
        for fraction in fractions:
            m.set_scrub_cursor_frac(fraction)
        m._paint_if_needed()
        app.processEvents()
        assert len(changes.regions) == 1
        if cached:
            assert changes.regions[0].boundingRect().height() < canvas.height()
        else:
            assert changes.regions[0].boundingRect() == canvas.rect()
        partial = rendered.pop()
        canvas.update()
        app.processEvents()
        assert changes.regions[-1].boundingRect() == canvas.rect()
        assert rendered.pop() == partial

    # Any queued cursor damage must yield to a pan or a new shared history frame.
    for fraction, mutate in ((.51, lambda: m.set_pan_offset(100)),
                             (.58, lambda: m.append_batch(fixtures.batch(12000, 48)))):
        changes.regions.clear()
        m.set_scrub_cursor_frac(fraction)
        mutate()
        m._paint_if_needed()
        app.processEvents()
        assert changes.regions[-1].boundingRect() == canvas.rect()


def test_frozen_cursor_damage_is_repainted_by_the_live_timer(app, monitor):
    m, canvas = monitor, monitor.canvas
    m.begin_scrub(.13)
    QTest.qWait(45)
    changes = PaintRegions(canvas)
    m.set_scrub_cursor_frac(.27)
    QTest.qWait(45)
    assert changes.regions
    assert changes.regions[-1].rectCount() == 2
    assert changes.regions[-1].boundingRect().height() < canvas.height()


def test_pointer_drag_keeps_clamped_cursor_local_and_panning_full(app, monitor):
    m, canvas = monitor, monitor.canvas
    m.set_view_seconds(.5)
    center = QPoint(canvas.width() // 2, canvas.height() // 2)
    changes = PaintRegions(canvas)

    def paint():
        changes.regions.clear()
        m._paint_if_needed()
        app.processEvents()
        assert len(changes.regions) == 1
        return changes.regions[0].boundingRect()

    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert m.is_scrubbing
    assert paint() == canvas.rect()

    QTest.mouseMove(canvas, center - QPoint(60, 0))
    assert m.pan_offset_samples == 0
    assert paint().height() < canvas.height()

    QTest.mouseMove(canvas, center + QPoint(60, 0))
    assert m.pan_offset_samples > 0
    assert paint() == canvas.rect()

    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert not m.is_scrubbing
    assert m.pan_offset_samples == 0
    assert paint() == canvas.rect()
