"""Dense high-frequency zoom traces keep their pixels with bounded raster paths."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QWidget

from emg_client.gui.waveform import EmgWaveformMonitor


class RecordingPainter(QPainter):
    def __init__(self, image):
        super().__init__(image)
        self.path_sizes = []

    def drawPolygon(self, polygon):  # noqa: N802
        self.path_sizes.append(len(polygon))
        return super().drawPolygon(polygon)

    def drawPolyline(self, polygon):  # noqa: N802
        self.path_sizes.append(len(polygon))
        return super().drawPolyline(polygon)


def draw_trace(monitor, p):
    x = np.arange(900)
    low = np.sin(x*2.7)*50-45
    high = low+30+20*np.sin(x*.6)**2
    gaps = np.zeros(900, dtype=bool)
    gaps[256] = True
    low[600:604] = high[600:604] = np.nan
    monitor._draw_channel_trace(p, 80., 900., 900, low, high, gaps,
                               250., 210., -110., 110., QColor("#1e6b7b"),
                               smooth=True, fill_alpha=46)


def dense_trace(monitor, dpr=1.0):
    image = QImage(round(1000*dpr), round(500*dpr), QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.white)
    p = RecordingPainter(image)
    try:
        draw_trace(monitor, p)
    finally:
        p.end()
    return image, p.path_sizes


def test_dense_zoom_limits_raster_path_complexity(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monitor = EmgWaveformMonitor()
    try:
        _, sizes = dense_trace(monitor)
        assert max(sizes) <= 136  # 64 bins plus two context vertices at each end.
    finally:
        monitor.close()
        app.processEvents()


def test_direct_widget_painter_preserves_full_dense_trace(monkeypatch):
    """Exercise the uncached QWidget paint device, also run with QT_SCALE_FACTOR=2."""
    from emg_client.gui import waveform

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monitor = EmgWaveformMonitor()

    class Canvas(QWidget):
        def paintEvent(self, event):  # noqa: N802
            p = QPainter(self)
            try:
                p.fillRect(self.rect(), Qt.GlobalColor.white)
                draw_trace(monitor, p)
            finally:
                p.end()

    canvas = Canvas()
    canvas.resize(1000, 500)
    canvas.show()
    try:
        app.processEvents()
        actual = canvas.grab().toImage()
        monkeypatch.setattr(waveform, "_TRACE_RASTER_CHUNK_BINS", 10000)
        expected = canvas.grab().toImage()
        assert bytes(actual.constBits()) == bytes(expected.constBits())
        pixels = np.frombuffer(actual.constBits(), dtype=np.uint8).reshape(
            actual.height(), actual.width(), 4,
        )
        assert np.any(pixels[actual.height()//2:, actual.width()//2:, :3] != 255)
    finally:
        canvas.close()
        monitor.close()
        app.processEvents()


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_dense_zoom_matches_unsplit_pixels_with_gaps(monkeypatch, dpr):
    from emg_client.gui import waveform

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monitor = EmgWaveformMonitor()
    try:
        actual, _ = dense_trace(monitor, dpr)
        monkeypatch.setattr(waveform, "_TRACE_RASTER_CHUNK_BINS", 10000)
        expected, _ = dense_trace(monitor, dpr)
        assert bytes(actual.constBits()) == bytes(expected.constBits())
    finally:
        monitor.close()
        app.processEvents()
