"""S068 preview readiness without backpressure on the capture process."""

from __future__ import annotations

import multiprocessing as mp
import time
import uuid
from collections.abc import Callable

import numpy as np
from PySide6.QtWidgets import QApplication

from emg_client.gui.preview_bridge import CameraPreviewBridge
from emg_client.vision.preview_signal import PreviewFrameSignal
from emg_client.vision.shm_preview import SharedMemoryPreviewWriter


def _publish_notifications(signal: PreviewFrameSignal) -> None:
    for _ in range(100):
        signal.set()


def test_spawn_producer_coalesces_notifications_without_a_consumer() -> None:
    ctx = mp.get_context("spawn")
    signal = PreviewFrameSignal(ctx)
    producer = ctx.Process(target=_publish_notifications, args=(signal,))
    producer.start()
    try:
        producer.join(timeout=10)
        assert producer.exitcode == 0, "Producer must finish before the first wait"
        assert signal.wait(timeout=1)
        assert not signal.wait(timeout=0)

        signal.set()
        assert signal.wait(timeout=1)
        assert not signal.wait(timeout=0)
    finally:
        if producer.is_alive():
            producer.terminate()
            producer.join(timeout=5)
        producer.close()


def _wait_until(app: QApplication, predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 3
    while not predicate():
        app.processEvents()
        assert time.monotonic() < deadline, "Preview bridge did not advance"
        time.sleep(0.005)


def test_bridge_recovers_latest_frame_after_being_hidden(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    signal = PreviewFrameSignal(mp.get_context("spawn"))
    bridge = CameraPreviewBridge()
    received: list[tuple[int, int]] = []

    def receive_latest() -> None:
        latest = bridge.take_latest()
        if latest is not None:
            header, pixels = latest
            received.append((header.seq_num, int(pixels[0, 0, 0])))

    bridge.frame_ready.connect(receive_latest)
    name = f"emg_s068_{uuid.uuid4().hex}"
    with SharedMemoryPreviewWriter(name=name, width=8, height=8, channels=3) as writer:
        try:
            bridge.attach(name, ready_event=signal)
            bridge.set_preview_visible(False)
            _wait_until(app, lambda: bridge.reads_skipped_hidden > 0)

            for seq in range(1, 101):
                pixels = np.full((8, 8, 3), seq, dtype=np.uint8)
                writer.publish_frame(pixels, seq_num=seq)
                signal.set()
            assert bridge.frames_copied == 0

            bridge.set_preview_visible(True)
            _wait_until(app, lambda: bool(received))
            assert received == [(100, 100)]

            writer.publish_frame(np.full((8, 8, 3), 101, dtype=np.uint8), seq_num=101)
            signal.set()
            _wait_until(app, lambda: len(received) >= 2)
            assert received == [(100, 100), (101, 101)]
        finally:
            bridge.close()
            app.processEvents()
