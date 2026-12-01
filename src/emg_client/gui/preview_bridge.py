"""Latest-only shared-memory camera preview reader running outside the Qt thread."""

from __future__ import annotations

import threading
from multiprocessing.synchronize import Event as MultiprocessingEvent
from typing import Any

from PySide6.QtCore import QObject, Signal

from emg_client.vision.preview_signal import PreviewFrameSignal
from emg_client.vision.shm_preview import (
    SharedMemoryPreviewHeader,
    SharedMemoryPreviewReader,
)


class CameraPreviewBridge(QObject):
    """Read and publish only the newest available shared-memory frame."""

    frame_ready = Signal()
    read_failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._reader: SharedMemoryPreviewReader | None = None
        self._ready_event: PreviewFrameSignal | MultiprocessingEvent | threading.Event | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._read_lock = threading.Lock()
        self._attached_name: str | None = None
        self._minimum_timestamp_mono_ns = 0
        self._latest_lock = threading.Lock()
        self._latest_frame: tuple[SharedMemoryPreviewHeader, Any] | None = None
        self._notify_pending = False
        self._notify_requested = threading.Event()
        self._preview_visible = True
        self.frames_copied = 0
        self.reads_skipped_pending = 0
        self.reads_skipped_hidden = 0

    @property
    def attached_name(self) -> str | None:
        return self._attached_name

    def attach(
        self,
        name: str,
        *,
        ready_event: PreviewFrameSignal | MultiprocessingEvent | threading.Event | None = None,
        started_mono_ns: int = 0,
    ) -> None:
        """Attach to a segment and optionally wait on P3's publish event."""
        self.detach()
        self._stop.clear()
        self._attached_name = name
        self._ready_event = ready_event
        self._minimum_timestamp_mono_ns = int(started_mono_ns)
        self._preview_visible = True
        self._notify_requested.set()
        self._thread = threading.Thread(
            target=self._wait_for_publications,
            name="emg-preview-bridge",
            daemon=True,
        )
        self._thread.start()

    def detach(self) -> None:
        self._stop.set()
        self._notify_requested.set()
        event = self._ready_event
        if event is not None:
            event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._thread = None
        with self._lock:
            reader = self._reader
            self._reader = None
            self._ready_event = None
            self._attached_name = None
            self._minimum_timestamp_mono_ns = 0
        with self._latest_lock:
            self._latest_frame = None
            self._notify_pending = False
        if reader is not None:
            reader.close()

    def close(self) -> None:
        self.detach()

    def trigger(self) -> None:
        """Wake the reader to look for a new frame."""
        event = self._ready_event
        if event is not None:
            event.set()
        self._notify_requested.set()

    @property
    def preview_visible(self) -> bool:
        return self._preview_visible

    def set_preview_visible(self, visible: bool) -> None:
        """Enable or pause GUI frame copies without stopping the camera producer."""
        visible = bool(visible)
        changed = visible != self._preview_visible
        self._preview_visible = visible
        if not visible:
            # A queued frame is no longer useful after the pane is hidden. The
            # producer remains untouched; the next visible read obtains its
            # current latest slot instead of replaying an old frame.
            with self._latest_lock:
                self._latest_frame = None
                self._notify_pending = False
            self._notify_requested.clear()
        elif changed:
            self.trigger()

    def _wait_for_publications(self) -> None:
        while not self._stop.is_set():
            if not self._preview_visible:
                self.reads_skipped_hidden += 1
                self._notify_requested.wait(0.25)
                self._notify_requested.clear()
                continue
            event = self._ready_event
            self._read_and_queue()
            if self._stop.is_set():
                break
            if event is None:
                self._notify_requested.wait(0.016)
                self._notify_requested.clear()
                continue
            event.wait(0.25)
            if not isinstance(event, PreviewFrameSignal):
                event.clear()

    def _ensure_reader(self) -> SharedMemoryPreviewReader | None:
        name = self._attached_name
        if name is None:
            return None
        with self._lock:
            if self._reader is not None:
                return self._reader
            try:
                self._reader = SharedMemoryPreviewReader(name=name)
            except FileNotFoundError:
                return None
            return self._reader

    def _read_and_queue(self) -> None:
        if self._stop.is_set():
            return
        if not self._preview_visible:
            self.reads_skipped_hidden += 1
            return
        reader = self._ensure_reader()
        if reader is None:
            # P3 creates the segment when a session starts. Keep retrying when
            # the next publish event arrives, without blocking the GUI thread.
            return
        with self._latest_lock:
            pending = self._notify_pending
            latest_seq = self._latest_frame[0].seq_num if self._latest_frame is not None else 0
        if pending:
            # Header inspection is cheap. Only copy while pending when a newer
            # publication exists; repeated readiness wakeups for the same slot
            # do not duplicate a pixel copy.
            try:
                published = reader.read_header()
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                self.read_failed.emit(str(exc))
                return
            if published.seq_num & (1 << 63) or published.seq_num <= latest_seq:
                self.reads_skipped_pending += 1
                return
        try:
            with self._read_lock:
                latest = reader.read_latest(only_if_new=True)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            self.read_failed.emit(str(exc))
            with self._lock:
                reader = self._reader
                self._reader = None
            if reader is not None:
                reader.close()
            return
        if latest is not None:
            header, frame = latest
            if header.timestamp_mono_ns >= self._minimum_timestamp_mono_ns:
                with self._latest_lock:
                    self._latest_frame = (header, frame)
                    if self._notify_pending:
                        return
                    self._notify_pending = True
                    self.frames_copied += 1
                self.frame_ready.emit()

    def take_latest(self) -> tuple[SharedMemoryPreviewHeader, Any] | None:
        """Return the freshest copied frame after its Qt-thread notification."""
        with self._latest_lock:
            self._notify_pending = False
            latest = self._latest_frame
            self._latest_frame = None
        return latest

    def latest(self) -> tuple[SharedMemoryPreviewHeader, Any] | None:
        """Synchronously retrieve the latest frame for tests or one-shot views."""
        if not self._preview_visible:
            return None
        reader = self._ensure_reader()
        if reader is None:
            return None
        with self._read_lock:
            return reader.read_latest(only_if_new=True)


__all__ = ["CameraPreviewBridge"]
