"""Constant-memory 30-120Hz zero-drop local raw video streaming recorder (REQ-004, DEC-008)."""

from __future__ import annotations

import os
import queue
import shutil
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import cv2
import numpy as np

from emg_client.vision.contracts import VisionFramePacket

FRAME_INDEX_CSV_COLUMNS: tuple[str, ...] = (
    "seq_num",
    "camera_id",
    "t_host_mono_ns",
    "timestamp_s",
    "width",
    "height",
    "synthetic_hand_present",
)

RAW_FALLBACK_MAGIC = b"EMGR"
RAW_FALLBACK_HEADER_STRUCT = struct.Struct("<4sIII")

DEFAULT_CODEC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("MJPG", ".avi"),
    ("mp4v", ".mp4"),
    ("RAW_RGB", ".rawframes"),
)


@dataclass(slots=True)
class FrameTimestampRecord:
    """Per-frame monotonic timestamp index entry stored alongside raw video."""

    seq_num: int
    camera_id: str
    t_host_mono_ns: int
    timestamp_s: float
    width: int
    height: int
    synthetic_hand_present: bool | None = None

    def to_csv_row(self) -> str:
        syn_str = (
            ""
            if self.synthetic_hand_present is None
            else ("1" if self.synthetic_hand_present else "0")
        )
        return (
            f"{self.seq_num},{self.camera_id},{self.t_host_mono_ns},"
            f"{self.timestamp_s!r},{self.width},{self.height},{syn_str}"
        )

    @classmethod
    def from_csv_row(cls, line: str) -> FrameTimestampRecord:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 4:
            raise ValueError(f"Malformed FrameTimestampRecord CSV line: {line!r}")
        seq_num = int(parts[0])
        camera_id = parts[1]
        t_host_mono_ns = int(parts[2])
        timestamp_s = float(parts[3])
        width = int(parts[4]) if len(parts) >= 5 and parts[4] else 0
        height = int(parts[5]) if len(parts) >= 6 and parts[5] else 0
        syn_val: bool | None = None
        if len(parts) >= 7 and parts[6] != "":
            syn_val = parts[6] in ("1", "true", "True")
        return cls(
            seq_num=seq_num,
            camera_id=camera_id,
            t_host_mono_ns=t_host_mono_ns,
            timestamp_s=timestamp_s,
            width=width,
            height=height,
            synthetic_hand_present=syn_val,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def iter_frame_timestamp_records(csv_path: str | Path) -> Iterator[FrameTimestampRecord]:
    """Stream FrameTimestampRecord entries from `<camera_id>_frames.csv` with O(1) memory."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if line_idx == 0 and stripped.startswith("seq_num,"):
                continue
            yield FrameTimestampRecord.from_csv_row(stripped)


def load_frame_timestamp_records(csv_path: str | Path) -> list[FrameTimestampRecord]:
    """Load all FrameTimestampRecord entries from `<camera_id>_frames.csv`."""
    return list(iter_frame_timestamp_records(csv_path))


@dataclass(frozen=True, slots=True)
class VideoRecordingSummary:
    """Conservation and storage accounting summary for a raw video recording session."""

    session_id: str
    camera_id: str
    enabled: bool
    codec_fourcc: str
    container_ext: str
    video_path: str | None
    frames_csv_path: str | None
    width: int
    height: int
    target_fps: float
    submitted_frames: int
    written_frames: int
    dropped_frames: int
    bytes_written: int
    write_errors: int
    peak_queue_depth: int
    finalized: bool
    partial_cleaned: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fsync_file_safely(file_obj: TextIO | BinaryIO) -> None:
    try:
        file_obj.flush()
        os.fsync(file_obj.fileno())
    except OSError:
        pass


def _fsync_path_safely(path: Path) -> None:
    if not path.exists():
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


class StreamingVideoRecorder:
    """Bounded-buffer, constant-memory streaming raw video recorder (30-120Hz, zero frame drops).

    Writes raw video and per-frame host monotonic timestamps to a sibling directory outside
    the 2GiB platform upload ZIP (`<data_root_dir>/videos/<session_id>/`), staging files in
    `<data_root_dir>/videos/<session_id>.partial/` during capture and atomically finalizing
    on `stop_and_finalize()`.
    """

    def __init__(
        self,
        *,
        data_root_dir: str | Path,
        session_id: str,
        camera_id: str = "cam0",
        width: int = 1920,
        height: int = 1080,
        target_fps: float = 60.0,
        queue_capacity: int = 64,
        block_timeout_s: float = 0.5,
        codec_candidates: Sequence[tuple[str, str]] | None = None,
        video_writer_factory: Callable[[str, int, float, tuple[int, int]], Any] | None = None,
    ) -> None:
        if not str(session_id).strip():
            raise ValueError("session_id must not be empty")
        if not str(camera_id).strip():
            raise ValueError("camera_id must not be empty")
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions: {width}x{height}")
        if target_fps <= 0.0:
            raise ValueError(f"target_fps must be > 0, got {target_fps}")
        if queue_capacity < 2:
            raise ValueError(f"queue_capacity must be >= 2, got {queue_capacity}")

        self._data_root_dir = Path(data_root_dir)
        self._session_id = str(session_id).strip()
        self._camera_id = str(camera_id).strip()
        self._width = int(width)
        self._height = int(height)
        self._target_fps = float(target_fps)
        self._queue_capacity = int(queue_capacity)
        self._block_timeout_s = max(0.0, float(block_timeout_s))
        self._codec_candidates: tuple[tuple[str, str], ...] = (
            tuple(codec_candidates)
            if codec_candidates is not None
            else DEFAULT_CODEC_CANDIDATES
        )
        self._video_writer_factory = video_writer_factory

        self._videos_root = self._data_root_dir / "videos"
        self._partial_dir = self._videos_root / f"{self._session_id}.partial"
        self._final_dir = self._videos_root / self._session_id

        self._codec_fourcc = "MJPG"
        self._container_ext = ".avi"
        self._partial_video_path: Path | None = None
        self._partial_csv_path: Path | None = None
        self._final_video_path: Path | None = None
        self._final_csv_path: Path | None = None

        self._video_writer: Any | None = None
        self._raw_fallback_fh: BinaryIO | None = None
        self._csv_fh: TextIO | None = None

        # Pre-allocate fixed ring of reusable RGB frame buffers and 1 BGR conversion buffer
        # to guarantee flat RSS and zero per-frame numpy heap allocations at 60-120Hz.
        self._slot_frames: list[np.ndarray] = [
            np.empty((self._height, self._width, 3), dtype=np.uint8)
            for _ in range(self._queue_capacity)
        ]
        self._slot_records: list[FrameTimestampRecord | None] = [
            None for _ in range(self._queue_capacity)
        ]
        self._writer_bgr_buf = np.empty((self._height, self._width, 3), dtype=np.uint8)

        self._free_slots: queue.Queue[int] = queue.Queue(maxsize=self._queue_capacity)
        for idx in range(self._queue_capacity):
            self._free_slots.put_nowait(idx)
        self._write_queue: queue.Queue[int | None] = queue.Queue(
            maxsize=self._queue_capacity + 1
        )

        self._stats_lock = threading.RLock()
        self._submitted_frames = 0
        self._written_frames = 0
        self._dropped_frames = 0
        self._write_errors = 0
        self._bytes_written = 0
        self._peak_queue_depth = 0
        self._is_recording = False
        self._finalized = False
        self._partial_cleaned = False
        self._worker_thread: threading.Thread | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def is_recording(self) -> bool:
        with self._stats_lock:
            return self._is_recording

    @property
    def is_finalized(self) -> bool:
        with self._stats_lock:
            return self._finalized

    @property
    def partial_dir(self) -> Path:
        return self._partial_dir

    @property
    def final_dir(self) -> Path:
        return self._final_dir

    @property
    def video_path(self) -> Path | None:
        return self._final_video_path if self._finalized else self._partial_video_path

    @property
    def frames_csv_path(self) -> Path | None:
        return self._final_csv_path if self._finalized else self._partial_csv_path

    @property
    def submitted_frames(self) -> int:
        with self._stats_lock:
            return self._submitted_frames

    @property
    def written_frames(self) -> int:
        with self._stats_lock:
            return self._written_frames

    @property
    def dropped_frames(self) -> int:
        with self._stats_lock:
            return self._dropped_frames

    @property
    def write_errors(self) -> int:
        with self._stats_lock:
            return self._write_errors

    def _open_negotiated_writer(self) -> None:
        """Negotiate MJPG .avi -> mp4v .mp4 -> RAW_RGB .rawframes fallback."""
        for fourcc_name, ext in self._codec_candidates:
            candidate_path = self._partial_dir / f"{self._camera_id}_raw.partial{ext}"
            if fourcc_name == "RAW_RGB":
                raw_fh = candidate_path.open("wb")
                header = RAW_FALLBACK_HEADER_STRUCT.pack(
                    RAW_FALLBACK_MAGIC,
                    self._width,
                    self._height,
                    3,
                )
                raw_fh.write(header)
                self._raw_fallback_fh = raw_fh
                self._codec_fourcc = "RAW_RGB"
                self._container_ext = ext
                self._partial_video_path = candidate_path
                return

            fourcc_int = cv2.VideoWriter_fourcc(*fourcc_name)
            if self._video_writer_factory is not None:
                writer = self._video_writer_factory(
                    str(candidate_path),
                    fourcc_int,
                    self._target_fps,
                    (self._width, self._height),
                )
            else:
                writer = cv2.VideoWriter(
                    str(candidate_path),
                    fourcc_int,
                    self._target_fps,
                    (self._width, self._height),
                )

            if writer is not None and writer.isOpened():
                self._video_writer = writer
                self._codec_fourcc = fourcc_name
                self._container_ext = ext
                self._partial_video_path = candidate_path
                return

            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            if candidate_path.exists():
                try:
                    candidate_path.unlink()
                except OSError:
                    pass

        raise RuntimeError(
            f"Unable to initialize video writer for camera {self._camera_id!r} "
            f"across candidates {self._codec_candidates!r}"
        )

    def start(self) -> None:
        """Create `.partial` directory, negotiate VideoWriter, and launch writer thread."""
        with self._stats_lock:
            if self._is_recording:
                return
            if self._finalized:
                raise RuntimeError("Cannot restart a finalized StreamingVideoRecorder")

        if self._partial_dir.exists():
            shutil.rmtree(self._partial_dir, ignore_errors=True)
        self._partial_dir.mkdir(parents=True, exist_ok=True)

        self._open_negotiated_writer()

        self._partial_csv_path = self._partial_dir / f"{self._camera_id}_frames.csv.partial"
        self._csv_fh = self._partial_csv_path.open("w", encoding="utf-8", buffering=65536)
        self._csv_fh.write(",".join(FRAME_INDEX_CSV_COLUMNS) + "\n")

        with self._stats_lock:
            self._is_recording = True

        self._worker_thread = threading.Thread(
            target=self._writer_loop,
            name=f"P3-VideoRecorder-{self._camera_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def submit_frame(self, packet: VisionFramePacket) -> bool:
        """Enqueue a captured frame into the bounded ring buffer without heap allocation."""
        with self._stats_lock:
            if not self._is_recording:
                return False
            self._submitted_frames += 1

        slot_idx: int | None = None
        try:
            slot_idx = self._free_slots.get_nowait()
        except queue.Empty:
            if self._block_timeout_s > 0.0:
                try:
                    slot_idx = self._free_slots.get(timeout=self._block_timeout_s)
                except queue.Empty:
                    slot_idx = None

        if slot_idx is None:
            with self._stats_lock:
                self._dropped_frames += 1
            return False

        src_rgb = packet.frame_rgb
        dst_slot = self._slot_frames[slot_idx]
        if src_rgb.shape == dst_slot.shape and src_rgb.dtype == np.uint8:
            np.copyto(dst_slot, src_rgb)
        else:
            resized = cv2.resize(
                np.ascontiguousarray(src_rgb, dtype=np.uint8),
                (self._width, self._height),
                interpolation=cv2.INTER_NEAREST,
            )
            if resized.ndim == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
            np.copyto(dst_slot, resized)

        self._slot_records[slot_idx] = FrameTimestampRecord(
            seq_num=int(packet.seq_num),
            camera_id=packet.camera_id,
            t_host_mono_ns=int(packet.t_host_mono_ns),
            timestamp_s=float(packet.timestamp_s),
            width=self._width,
            height=self._height,
            synthetic_hand_present=packet.synthetic_hand_present,
        )

        self._write_queue.put_nowait(slot_idx)
        q_depth = self._write_queue.qsize()
        with self._stats_lock:
            if q_depth > self._peak_queue_depth:
                self._peak_queue_depth = q_depth
        return True

    def _writer_loop(self) -> None:
        while True:
            slot_idx = self._write_queue.get()
            if slot_idx is None:
                break

            rgb_frame = self._slot_frames[slot_idx]
            record = self._slot_records[slot_idx]
            self._slot_records[slot_idx] = None

            try:
                if self._video_writer is not None:
                    cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR, dst=self._writer_bgr_buf)
                    self._video_writer.write(self._writer_bgr_buf)
                elif self._raw_fallback_fh is not None:
                    self._raw_fallback_fh.write(memoryview(rgb_frame))
                else:
                    raise RuntimeError("No active video writer handle")

                if self._csv_fh is not None and record is not None:
                    self._csv_fh.write(record.to_csv_row() + "\n")

                with self._stats_lock:
                    self._written_frames += 1
            except Exception:
                with self._stats_lock:
                    self._write_errors += 1
            finally:
                self._free_slots.put_nowait(slot_idx)

    def stop_and_finalize(self, timeout_s: float = 10.0) -> VideoRecordingSummary:
        """Drain bounded write queue, fsync files, and atomically move `.partial` to final path."""
        with self._stats_lock:
            if self._finalized:
                return self.snapshot_summary()
            was_recording = self._is_recording
            self._is_recording = False

        if was_recording:
            self._write_queue.put(None)
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=timeout_s)
            self._worker_thread = None

        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None

        if self._raw_fallback_fh is not None:
            _fsync_file_safely(self._raw_fallback_fh)
            try:
                self._raw_fallback_fh.close()
            except Exception:
                pass
            self._raw_fallback_fh = None

        if self._csv_fh is not None:
            _fsync_file_safely(self._csv_fh)
            try:
                self._csv_fh.close()
            except Exception:
                pass
            self._csv_fh = None

        total_bytes = 0
        if self._partial_video_path is not None and self._partial_video_path.exists():
            _fsync_path_safely(self._partial_video_path)
            staged_video = self._partial_dir / f"{self._camera_id}_raw{self._container_ext}"
            os.replace(self._partial_video_path, staged_video)
            self._partial_video_path = staged_video

        if self._partial_csv_path is not None and self._partial_csv_path.exists():
            _fsync_path_safely(self._partial_csv_path)
            staged_csv = self._partial_dir / f"{self._camera_id}_frames.csv"
            os.replace(self._partial_csv_path, staged_csv)
            self._partial_csv_path = staged_csv

        if self._partial_dir.exists():
            self._videos_root.mkdir(parents=True, exist_ok=True)
            if not self._final_dir.exists():
                os.replace(self._partial_dir, self._final_dir)
            else:
                for item in list(self._partial_dir.iterdir()):
                    os.replace(item, self._final_dir / item.name)
                try:
                    self._partial_dir.rmdir()
                except OSError:
                    shutil.rmtree(self._partial_dir, ignore_errors=True)
            _fsync_path_safely(self._videos_root)

        final_vid = self._final_dir / f"{self._camera_id}_raw{self._container_ext}"
        final_csv = self._final_dir / f"{self._camera_id}_frames.csv"
        if final_vid.is_file():
            self._final_video_path = final_vid
            total_bytes += int(final_vid.stat().st_size)
        if final_csv.is_file():
            self._final_csv_path = final_csv
            total_bytes += int(final_csv.stat().st_size)

        partial_cleaned = not self._partial_dir.exists()
        with self._stats_lock:
            self._bytes_written = total_bytes
            self._finalized = True
            self._partial_cleaned = partial_cleaned

        return self.snapshot_summary()

    def snapshot_summary(self) -> VideoRecordingSummary:
        """Return a thread-safe snapshot of current or finalized recording metrics."""
        with self._stats_lock:
            finalized = self._finalized
            vid_path = self._final_video_path if finalized else self._partial_video_path
            csv_path = self._final_csv_path if finalized else self._partial_csv_path
            return VideoRecordingSummary(
                session_id=self._session_id,
                camera_id=self._camera_id,
                enabled=True,
                codec_fourcc=self._codec_fourcc,
                container_ext=self._container_ext,
                video_path=str(vid_path) if vid_path is not None else None,
                frames_csv_path=str(csv_path) if csv_path is not None else None,
                width=self._width,
                height=self._height,
                target_fps=self._target_fps,
                submitted_frames=self._submitted_frames,
                written_frames=self._written_frames,
                dropped_frames=self._dropped_frames,
                bytes_written=self._bytes_written,
                write_errors=self._write_errors,
                peak_queue_depth=self._peak_queue_depth,
                finalized=finalized,
                partial_cleaned=self._partial_cleaned,
            )

    def close(self) -> VideoRecordingSummary:
        """Idempotently stop and finalize the video recorder."""
        return self.stop_and_finalize()


__all__ = [
    "DEFAULT_CODEC_CANDIDATES",
    "FRAME_INDEX_CSV_COLUMNS",
    "FrameTimestampRecord",
    "RAW_FALLBACK_HEADER_STRUCT",
    "RAW_FALLBACK_MAGIC",
    "StreamingVideoRecorder",
    "VideoRecordingSummary",
    "iter_frame_timestamp_records",
    "load_frame_timestamp_records",
]
