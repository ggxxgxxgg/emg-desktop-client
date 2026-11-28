"""S010 latest-only shared-memory preview bridge tests."""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from emg_client.gui.preview_bridge import CameraPreviewBridge
from emg_client.vision.shm_preview import SharedMemoryPreviewReader, SharedMemoryPreviewWriter


def _process_events_until(app: QApplication, condition: object, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if callable(condition) and condition():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(callable(condition) and condition())


def test_bridge_coalesces_to_latest_frame_without_queue_replay() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    name = f"emg_s010_bridge_{os.getpid()}"
    event = threading.Event()
    received: list[int] = []
    bridge = CameraPreviewBridge()
    try:
        with SharedMemoryPreviewWriter(name=name, width=16, height=12, channels=3) as writer:
            bridge.frame_ready.connect(
                lambda: received.append(bridge.take_latest()[0].seq_num)
            )
            bridge.attach(name, ready_event=event)
            for seq in range(1, 21):
                writer.publish_frame(np.full((12, 16, 3), seq, dtype=np.uint8), seq_num=seq)
            event.set()
            # The reader is asynchronous. Establish that all frames were copied while
            # Qt was blocked before checking that notifications coalesce to one frame.
            deadline = time.monotonic() + 2.0
            while True:
                with bridge._latest_lock:
                    copied = bridge._latest_frame
                    if copied is not None and copied[0].seq_num == 20:
                        break
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert _process_events_until(app, lambda: bool(received))
            assert received[-1] == 20
            assert received == [20]
    finally:
        bridge.close()
        app.processEvents()


def test_bridge_attach_before_segment_creation_retries_on_trigger() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    name = f"emg_s010_bridge_late_{os.getpid()}"
    bridge = CameraPreviewBridge()
    received: list[int] = []
    bridge.frame_ready.connect(lambda: received.append(bridge.take_latest()[0].seq_num))
    event = threading.Event()
    bridge.attach(name, ready_event=event)
    try:
        with SharedMemoryPreviewWriter(name=name, width=4, height=4, channels=3) as writer:
            writer.publish_frame(np.ones((4, 4, 3), dtype=np.uint8), seq_num=7)
            event.set()
            assert _process_events_until(app, lambda: received == [7])
    finally:
        bridge.close()


def test_shared_memory_reader_rejects_torn_slots_during_overwrite() -> None:
    name = f"emg_s010_torn_{os.getpid()}"
    width, height = 640, 480
    frame_count = 100
    finished = threading.Event()
    frame = np.empty((height, width, 3), dtype=np.uint8)

    with SharedMemoryPreviewWriter(name=name, width=width, height=height) as writer:
        reader = SharedMemoryPreviewReader(name=name)

        def publish() -> None:
            for sequence in range(1, frame_count + 1):
                frame.fill(sequence)
                writer.publish_frame(frame, seq_num=sequence)
            finished.set()

        producer = threading.Thread(target=publish)
        producer.start()
        verified = 0
        while not finished.is_set() or reader.last_seq_num < frame_count:
            latest = reader.read_latest()
            if latest is None:
                continue
            header, copied = latest
            assert np.all(copied == (header.seq_num & 0xFF))
            verified += 1
        producer.join(timeout=2.0)
        reader.close()
        assert not producer.is_alive()
        assert verified > 0


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_bridge_keeps_latest_at_camera_rates(fps: int) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    name = f"emg_s010_bridge_{fps}_{os.getpid()}"
    ready = threading.Event()
    received: list[int] = []
    bridge = CameraPreviewBridge()
    bridge.frame_ready.connect(lambda: received.append(bridge.take_latest()[0].seq_num))
    duration_s = 0.3
    frame_count = round(fps * duration_s)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    try:
        with SharedMemoryPreviewWriter(name=name, width=8, height=8, channels=3) as writer:
            bridge.attach(name, ready_event=ready)

            def publish_frames() -> None:
                for sequence in range(1, frame_count + 1):
                    writer.publish_frame(frame, seq_num=sequence)
                    ready.set()
                    time.sleep(1 / fps)
                    ready.set()

            producer = threading.Thread(target=publish_frames)
            producer.start()
            deadline = time.monotonic() + duration_s
            while producer.is_alive() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.025)
            producer.join(timeout=1.0)
            ready.set()
            app.processEvents()
            assert received
            assert received[-1] == frame_count
            assert all(
                later > earlier
                for earlier, later in zip(received, received[1:], strict=False)
            )
    finally:
        bridge.close()
