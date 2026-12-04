"""Zero-lag shared_memory double-buffered camera preview writer and reader (DEC-007)."""

from __future__ import annotations

import hashlib
import mmap
import os
import struct
import sys
import time
from multiprocessing import shared_memory

import numpy as np

from emg_client.contracts.ipc import (
    SHM_HEADER_SIZE,
    SHM_PREVIEW_MAGIC,
    SHM_PREVIEW_VERSION,
    SharedMemoryPreviewHeader,
)
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import detect_host_platform

_HEADER_STRUCT = struct.Struct("<4sHHQQIIII")
DEFAULT_SHM_PREVIEW_NAME = "emg_vision_preview_v1"
_PREVIEW_WRITE_IN_PROGRESS = 1 << 63
_PREVIEW_SEQUENCE_MASK = _PREVIEW_WRITE_IN_PROGRESS - 1


def _native_shared_memory_name(name: str) -> str:
    # Darwin's PSHMNAMLEN is 31 bytes, including the leading slash. Camera
    # switches append a UUID, so preserve identity through a bounded digest.
    actual_name = name if name.startswith("/") else f"/{name}"
    if detect_host_platform() == HostPlatform.MACOS and len(os.fsencode(actual_name)) > 31:
        return "emg_" + hashlib.sha256(os.fsencode(name)).hexdigest()[:24]
    return name


class _UntrackedPosixReader:
    """Attach without changing the writer's shared resource-tracker entry."""

    def __init__(self, name: str) -> None:
        import _posixshmem

        actual_name = name if name.startswith("/") else f"/{name}"
        fd = _posixshmem.shm_open(actual_name, os.O_RDONLY, mode=0o600)
        try:
            self._mmap = mmap.mmap(fd, os.fstat(fd).st_size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        self.buf = memoryview(self._mmap)

    def close(self) -> None:
        self.buf.release()
        self._mmap.close()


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
        name = _native_shared_memory_name(name)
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
        self._slot_views = [
            np.ndarray((self._height, self._width, self._channels), dtype=np.uint8,
                       buffer=self._shm.buf, offset=SHM_HEADER_SIZE + i * self._slot_bytes)
            for i in range(2)
        ]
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
        if os.name != "nt":
            import _posixshmem

            actual_name = name if name.startswith("/") else f"/{name}"
            try:
                _posixshmem.shm_unlink(actual_name)
            except FileNotFoundError:
                pass
            return
        try:
            stale = shared_memory.SharedMemory(name=name, create=False)
        except FileNotFoundError:
            return
        try:
            stale.close()
        finally:
            try:
                stale.unlink()
            except FileNotFoundError:
                pass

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
            import cv2

            src = cv2.resize(
                src,
                (self._width, self._height),
                interpolation=cv2.INTER_NEAREST,
            )
        if src.dtype != np.uint8 or not src.flags["C_CONTIGUOUS"]:
            src = np.ascontiguousarray(src, dtype=np.uint8)

        next_slot = 0 if self._published_count == 0 else (1 - self._active_slot)

        next_seq = (self._seq_num + 1) if seq_num is None else int(seq_num)
        if not 0 < next_seq <= _PREVIEW_SEQUENCE_MASK:
            raise ValueError("preview sequence number is outside the supported range")
        ts_ns = host_monotonic_ns() if timestamp_mono_ns is None else int(timestamp_mono_ns)

        # Mark the segment before writing the inactive slot. A reader copying that
        # slot after its next reuse can then reject the torn snapshot.
        struct.pack_into("<Q", self._shm.buf, 8, next_seq | _PREVIEW_WRITE_IN_PROGRESS)

        np.copyto(self._slot_views[next_slot], src)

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
        struct.pack_into("<H", self._shm.buf, 6, next_slot)
        struct.pack_into("<Q", self._shm.buf, 16, ts_ns)
        struct.pack_into("<Q", self._shm.buf, 8, next_seq)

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
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass
        finally:
            self._unlinked = True

    def close(self, *, unlink: bool = True) -> None:
        if not self._closed:
            self._slot_views.clear()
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
        name = _native_shared_memory_name(name)
        self._name = name
        if os.name == "nt":
            self._shm = shared_memory.SharedMemory(name=name, create=False)
        elif sys.version_info >= (3, 13):
            self._shm = shared_memory.SharedMemory(name=name, create=False, track=False)
        else:
            self._shm = _UntrackedPosixReader(name)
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

    def _copy_slot_frame(
        self, header: SharedMemoryPreviewHeader, out: np.ndarray | None = None,
    ) -> np.ndarray:
        slot_offset = SHM_HEADER_SIZE + header.active_slot * header.slot_stride_bytes
        slot_view = np.ndarray(
            shape=(header.height, header.width, header.channels),
            dtype=np.uint8,
            buffer=self._shm.buf,
            offset=slot_offset,
        )
        if out is None:
            frame_copy = slot_view.copy()
        else:
            if out.shape != slot_view.shape or out.dtype != np.uint8:
                raise ValueError("Preview output must match uint8 slot dimensions")
            np.copyto(out, slot_view)
            frame_copy = out
        del slot_view
        return frame_copy

    def read_latest(
        self,
        *,
        only_if_new: bool = False,
        out: np.ndarray | None = None,
    ) -> tuple[SharedMemoryPreviewHeader, np.ndarray] | None:
        """Copy the latest slot; optional caller-owned output may be reused after consumption.

        A failed consistency check can leave out partially overwritten; only use it
        when a snapshot is returned. Readers never unlink the producer's segment.
        """
        if self._closed:
            raise RuntimeError("SharedMemoryPreviewReader is closed")

        # A double buffer can wrap to the same active slot while a large frame is
        # being copied. Compare the full publication sequence, not just the slot,
        # so a 60/120Hz writer cannot expose a torn frame to a slower reader.
        for _ in range(3):
            header = self.read_header()
            if header.seq_num & _PREVIEW_WRITE_IN_PROGRESS:
                time.sleep(0.0002)
                continue
            if header.seq_num == 0:
                return None
            if only_if_new and header.seq_num <= self._last_seq_num:
                return None

            frame = self._copy_slot_frame(header, out)
            confirmed = self.read_header()
            if (
                confirmed.seq_num == header.seq_num
                and confirmed.active_slot == header.active_slot
            ):
                self._last_seq_num = header.seq_num
                return header, frame
            time.sleep(0.0002)

        # The producer kept replacing frames throughout each copy. The next
        # readiness notification will retry directly against its latest slot.
        return None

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
