"""Zero-lag shared_memory double-buffered camera preview writer and reader (DEC-007)."""

from __future__ import annotations

import struct
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np

from emg_client.contracts.ipc import (
    SHM_HEADER_SIZE,
    SHM_PREVIEW_MAGIC,
    SHM_PREVIEW_VERSION,
    SharedMemoryPreviewHeader,
)

_HEADER_STRUCT = struct.Struct("<4sHHQQIIII")
_OWNED_SHM_INTERNAL_NAMES: set[str] = set()

DEFAULT_SHM_PREVIEW_NAME = "emg_vision_preview_v1"


def _pack_header_into(buf: memoryview, header: SharedMemoryPreviewHeader) -> None:
    if header.active_slot not in (0, 1):
        raise ValueError(f"active_slot must be 0 or 1, got {header.active_slot}")
    _HEADER_STRUCT.pack_into(
        buf,
        0,
        SHM_PREVIEW_MAGIC,
        header.version,
        header.active_slot,
        header.seq_num,
        header.timestamp_mono_ns,
        header.width,
        header.height,
        header.channels,
        header.slot_stride_bytes,
    )


def _unpack_header_from(buf: memoryview) -> SharedMemoryPreviewHeader:
    (
        magic,
        version,
        active_slot,
        seq_num,
        timestamp_mono_ns,
        width,
        height,
        channels,
        slot_stride_bytes,
    ) = _HEADER_STRUCT.unpack_from(buf, 0)
    if magic != SHM_PREVIEW_MAGIC:
        raise ValueError(f"Invalid shared memory preview magic {magic!r}")
    return SharedMemoryPreviewHeader(
        active_slot=active_slot,
        seq_num=seq_num,
        timestamp_mono_ns=timestamp_mono_ns,
        width=width,
        height=height,
        channels=channels,
        slot_stride_bytes=slot_stride_bytes,
        version=version,
    )


class SharedMemoryPreviewWriter:
    """Double-buffered shared_memory writer that publishes latest RGB frame with zero queue lag."""

    def __init__(
        self,
        name: str = DEFAULT_SHM_PREVIEW_NAME,
        width: int = 1920,
        height: int = 1080,
        channels: int = 3,
        *,
        unlink_existing: bool = True,
    ) -> None:
        if width <= 0 or height <= 0 or channels <= 0:
            raise ValueError(f"Invalid preview dimensions: {width}x{height}x{channels}")
        self._name = name
        self._width = int(width)
        self._height = int(height)
        self._channels = int(channels)
        self._slot_bytes = self._width * self._height * self._channels
        self._total_size = SharedMemoryPreviewHeader.total_buffer_size(
            self._width, self._height, self._channels
        )

        if unlink_existing:
            self._cleanup_stale_segment(name)

        self._shm = shared_memory.SharedMemory(
            name=name,
            create=True,
            size=self._total_size,
        )
        internal_name = getattr(self._shm, "_name", self._shm.name)
        _OWNED_SHM_INTERNAL_NAMES.add(internal_name)

        self._active_slot = 0
        self._seq_num = 0
        self._published_count = 0
        self._closed = False
        self._unlinked = False

        initial_header = SharedMemoryPreviewHeader(
            active_slot=0,
            seq_num=0,
            timestamp_mono_ns=0,
            width=self._width,
            height=self._height,
            channels=self._channels,
            slot_stride_bytes=self._slot_bytes,
            version=SHM_PREVIEW_VERSION,
        )
        _pack_header_into(self._shm.buf, initial_header)

    @staticmethod
    def _cleanup_stale_segment(name: str) -> None:
        try:
            stale = shared_memory.SharedMemory(name=name, create=False)
        except FileNotFoundError:
            return
        internal_name = getattr(stale, "_name", stale.name)
        try:
            stale.close()
        finally:
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
            _OWNED_SHM_INTERNAL_NAMES.discard(internal_name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def active_slot(self) -> int:
        return self._active_slot

    @property
    def seq_num(self) -> int:
        return self._seq_num

    @property
    def published_count(self) -> int:
        return self._published_count

    @property
    def is_closed(self) -> bool:
        return self._closed

    def publish_frame(
        self,
        frame: np.ndarray,
        *,
        seq_num: int | None = None,
        timestamp_mono_ns: int | None = None,
    ) -> SharedMemoryPreviewHeader:
        """Write frame into the inactive slot and atomically flip active_slot."""
        if self._closed:
            raise RuntimeError("SharedMemoryPreviewWriter is closed")
        if frame.ndim != 3 or frame.shape[2] != self._channels:
            raise ValueError(
                f"Expected frame with shape (H, W, {self._channels}), got {frame.shape}"
            )

        src = frame
        if src.shape[0] != self._height or src.shape[1] != self._width:
            src = cv2.resize(
                src,
                (self._width, self._height),
                interpolation=cv2.INTER_NEAREST,
            )
        if src.dtype != np.uint8 or not src.flags["C_CONTIGUOUS"]:
            src = np.ascontiguousarray(src, dtype=np.uint8)

        next_slot = 0 if self._published_count == 0 else (1 - self._active_slot)
        slot_offset = SHM_HEADER_SIZE + next_slot * self._slot_bytes

        slot_view = np.ndarray(
            shape=(self._height, self._width, self._channels),
            dtype=np.uint8,
            buffer=self._shm.buf,
            offset=slot_offset,
        )
        np.copyto(slot_view, src)
        del slot_view

        next_seq = (self._seq_num + 1) if seq_num is None else int(seq_num)
        ts_ns = time.monotonic_ns() if timestamp_mono_ns is None else int(timestamp_mono_ns)

        header = SharedMemoryPreviewHeader(
            active_slot=next_slot,
            seq_num=next_seq,
            timestamp_mono_ns=ts_ns,
            width=self._width,
            height=self._height,
            channels=self._channels,
            slot_stride_bytes=self._slot_bytes,
            version=SHM_PREVIEW_VERSION,
        )
        _pack_header_into(self._shm.buf, header)

        self._active_slot = next_slot
        self._seq_num = next_seq
        self._published_count += 1
        return header

    def read_header(self) -> SharedMemoryPreviewHeader:
        if self._closed:
            raise RuntimeError("SharedMemoryPreviewWriter is closed")
        return _unpack_header_from(self._shm.buf)

    def unlink(self) -> None:
        if self._unlinked:
            return
        internal_name = getattr(self._shm, "_name", self._shm.name)
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass
        finally:
            _OWNED_SHM_INTERNAL_NAMES.discard(internal_name)
            self._unlinked = True

    def close(self, *, unlink: bool = True) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
        if unlink:
            self.unlink()

    def __enter__(self) -> SharedMemoryPreviewWriter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close(unlink=True)


class SharedMemoryPreviewReader:
    """Zero-blocking reader that directly fetches the latest active_slot frame (DEC-007)."""

    def __init__(self, name: str = DEFAULT_SHM_PREVIEW_NAME) -> None:
        self._name = name
        self._shm = shared_memory.SharedMemory(name=name, create=False)
        internal_name = getattr(self._shm, "_name", self._shm.name)
        if internal_name not in _OWNED_SHM_INTERNAL_NAMES:
            try:
                resource_tracker.unregister(internal_name, "shared_memory")
            except Exception:
                pass
        self._last_seq_num = 0
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def last_seq_num(self) -> int:
        return self._last_seq_num

    @property
    def is_closed(self) -> bool:
        return self._closed

    def read_header(self) -> SharedMemoryPreviewHeader:
        if self._closed:
            raise RuntimeError("SharedMemoryPreviewReader is closed")
        return _unpack_header_from(self._shm.buf)

    def _copy_slot_frame(self, header: SharedMemoryPreviewHeader) -> np.ndarray:
        slot_offset = SHM_HEADER_SIZE + header.active_slot * header.slot_stride_bytes
        slot_view = np.ndarray(
            shape=(header.height, header.width, header.channels),
            dtype=np.uint8,
            buffer=self._shm.buf,
            offset=slot_offset,
        )
        frame_copy = slot_view.copy()
        del slot_view
        return frame_copy

    def read_latest(
        self,
        *,
        only_if_new: bool = False,
    ) -> tuple[SharedMemoryPreviewHeader, np.ndarray] | None:
        """Read the latest published frame from active_slot without blocking or queuing."""
        if self._closed:
            raise RuntimeError("SharedMemoryPreviewReader is closed")

        header1 = self.read_header()
        if header1.seq_num == 0:
            return None
        if only_if_new and header1.seq_num <= self._last_seq_num:
            return None

        frame = self._copy_slot_frame(header1)
        header2 = self.read_header()
        if header2.active_slot != header1.active_slot and header2.seq_num > header1.seq_num:
            # Writer flipped active_slot while we copied; read the newer slot
            frame = self._copy_slot_frame(header2)
            header1 = header2

        self._last_seq_num = header1.seq_num
        return header1, frame

    def close(self) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True

    def __enter__(self) -> SharedMemoryPreviewReader:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_SHM_PREVIEW_NAME",
    "SharedMemoryPreviewReader",
    "SharedMemoryPreviewWriter",
]
