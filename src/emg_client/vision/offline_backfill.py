"""Post-capture offline full-frame MediaPipe HandLandmarker backfiller (REQ-004, DEC-008)."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from emg_client.vision.augmentation_hook import DataAugmentationHook
from emg_client.vision.contracts import (
    HAND_LANDMARK_CSV_COLUMNS,
    HandLandmarkFrame,
    OfflineBackfillSummary,
    VisionFramePacket,
)
from emg_client.vision.mediapipe_runner import (
    LandmarkDetectorBackend,
    MediaPipeHandRunner,
)
from emg_client.vision.video_recorder import (
    RAW_BGR_MAGIC,
    RAW_FALLBACK_HEADER_STRUCT,
    RAW_FALLBACK_MAGIC,
    FrameTimestampRecord,
    VideoRecordingSummary,
    iter_frame_timestamp_records,
)


def validate_frame_index(
    path: str | Path, *, camera_id: str | None = None,
) -> int:
    """Validate the complete index before emitting results; gaps in capture seq are legal."""
    previous_seq = previous_host = -1
    previous_time = -math.inf
    count = 0
    for rec in iter_frame_timestamp_records(path):
        if camera_id is None:
            camera_id = rec.camera_id
        if (
            not rec.camera_id or rec.camera_id != camera_id
            or rec.seq_num <= previous_seq or rec.t_host_mono_ns <= previous_host
            or not math.isfinite(rec.timestamp_s) or rec.timestamp_s < previous_time
            or rec.width < 0 or rec.height < 0
        ):
            raise ValueError(f"Invalid frame index at record {count}: {path}")
        previous_seq, previous_host = rec.seq_num, rec.t_host_mono_ns
        previous_time = rec.timestamp_s
        count += 1
    return count


_SEEK_THRESHOLD_FRAMES = 16


def iter_recorded_video_frames(
    video_path: str | Path,
    frames_csv_path: str | Path,
    *,
    start_index: int = 0,
    stop_index: int | None = None,
    on_progress: Callable[[], None] | None = None,
    buffer_count: int = 1,
) -> Iterator[VisionFramePacket]:
    """Borrow consecutive decoded frames, failing closed on index/decode mismatches.

    Ranges use original index ordinals (not capture seq). Compressed prefixes seek
    directly only for verified frame-accurate MJPG AVI streams; otherwise prefixes are
    grabbed sequentially rather than relying on codec-dependent approximate seeks.
    The last range checks EOF, including extra frames absent from the index.
    """
    if type(buffer_count) is not int or buffer_count < 1:
        raise ValueError("buffer_count must be a positive integer")
    v_path = Path(video_path)
    c_path = Path(frames_csv_path)
    if not v_path.is_file():
        raise FileNotFoundError(f"Recorded video file not found: {v_path}")
    if not c_path.is_file():
        raise FileNotFoundError(f"Recorded frame timestamp index CSV not found: {c_path}")

    count = validate_frame_index(c_path)
    end = count if stop_index is None else stop_index
    if not 0 <= start_index <= end <= count:
        raise ValueError(f"Invalid frame range [{start_index}, {end}) for {count} frames")
    record_iter = iter_frame_timestamp_records(c_path)

    if v_path.suffix == ".rawframes":
        with v_path.open("rb") as raw_fh:
            header_bytes = raw_fh.read(RAW_FALLBACK_HEADER_STRUCT.size)
            if len(header_bytes) != RAW_FALLBACK_HEADER_STRUCT.size:
                raise ValueError(f"Truncated rawframes header in {v_path}")
            magic, width, height, channels = RAW_FALLBACK_HEADER_STRUCT.unpack(header_bytes)
            if (
                magic not in (RAW_FALLBACK_MAGIC, RAW_BGR_MAGIC)
                or channels != 3 or width <= 0 or height <= 0
            ):
                raise ValueError(f"Invalid rawframes header in {v_path}: {magic!r}, ch={channels}")
            frame_nbytes = int(width) * int(height) * 3
            expected_size = RAW_FALLBACK_HEADER_STRUCT.size + frame_nbytes * count
            if v_path.stat().st_size != expected_size:
                raise ValueError(f"Raw video/index frame count mismatch: {v_path}")
            raw_fh.seek(RAW_FALLBACK_HEADER_STRUCT.size + start_index * frame_nbytes)
            rgb_ring = [
                np.empty((int(height), int(width), 3), dtype=np.uint8)
                for _ in range(buffer_count)
            ]
            ring_idx = 0
            for ordinal, rec in enumerate(record_iter):
                if ordinal < start_index:
                    continue
                if ordinal >= end:
                    break
                if (rec.width not in (0, width)) or (rec.height not in (0, height)):
                    raise ValueError(f"Raw video/index dimensions mismatch at {ordinal}")
                chunk = raw_fh.read(frame_nbytes)
                if len(chunk) != frame_nbytes:
                    raise ValueError(f"Truncated raw video at frame {ordinal}: {v_path}")
                flat_src = np.frombuffer(chunk, dtype=np.uint8).reshape(
                    (int(height), int(width), 3)
                )
                target = rgb_ring[ring_idx]
                ring_idx = (ring_idx + 1) % buffer_count
                np.copyto(target, flat_src)
                if on_progress is not None:
                    on_progress()
                yield VisionFramePacket(
                    camera_id=rec.camera_id,
                    seq_num=rec.seq_num,
                    t_host_mono_ns=rec.t_host_mono_ns,
                    timestamp_s=rec.timestamp_s,
                    pixels=target,
                    pixel_format="BGR" if magic == RAW_BGR_MAGIC else "RGB",
                    width=int(width),
                    height=int(height),
                    synthetic_hand_present=rec.synthetic_hand_present,
                )
        return

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open recorded video for offline backfill: {v_path}")

    rgb_ring: list[np.ndarray | None] = [None] * buffer_count
    ring_idx = 0
    try:
        seeked = False
        if (
            start_index > _SEEK_THRESHOLD_FRAMES
            and hasattr(cap, "get")
            and hasattr(cap, "set")
        ):
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            if fourcc == cv2.VideoWriter_fourcc(*"MJPG") and (
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_index)
                and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == start_index
            ):
                seeked = True
                if on_progress is not None:
                    on_progress()

        for ordinal, rec in enumerate(record_iter):
            if ordinal >= end:
                break
            if ordinal < start_index:
                if seeked:
                    continue
                if not cap.grab():
                    raise ValueError(f"Truncated video before frame {ordinal}: {v_path}")
                if on_progress is not None:
                    on_progress()
                continue
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise ValueError(f"Truncated video at frame {ordinal}: {v_path}")
            h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            if (rec.width not in (0, w)) or (rec.height not in (0, h)):
                raise ValueError(f"Video/index dimensions mismatch at frame {ordinal}")
            target = rgb_ring[ring_idx]
            if target is None or target.shape[0] != h or target.shape[1] != w:
                target = np.empty((h, w, 3), dtype=np.uint8)
                rgb_ring[ring_idx] = target
            ring_idx = (ring_idx + 1) % buffer_count
            if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=target)
            else:
                gray_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
                np.copyto(target, gray_rgb)
            if on_progress is not None:
                on_progress()

            yield VisionFramePacket(
                camera_id=rec.camera_id,
                seq_num=rec.seq_num,
                t_host_mono_ns=rec.t_host_mono_ns,
                timestamp_s=rec.timestamp_s,
                pixels=target,
                width=w,
                height=h,
                synthetic_hand_present=rec.synthetic_hand_present,
            )
        if end == count and cap.grab():
            raise ValueError(f"Video contains unindexed extra frames: {v_path}")
    finally:
        cap.release()


class OfflineLandmarkBackfiller:
    """Sequential full-frame MediaPipe HandLandmarker backfiller for 30-120Hz recorded videos.

    Restores original host monotonic capture timestamps `(t_host_mono_ns, timestamp_s)` from
    `<camera_id>_frames.csv` so that frames skipped by real-time in-flight gating during
    capture are 100% recovered post-session with exact capture-time alignment.
    """

    def __init__(
        self,
        *,
        runner: MediaPipeHandRunner | None = None,
        detector_backend: LandmarkDetectorBackend | None = None,
        augmentation_hook: DataAugmentationHook | None = None,
        reset_backend_before_run: bool = True,
    ) -> None:
        if runner is None and detector_backend is None:
            raise ValueError("Either runner or detector_backend must be provided")

        if runner is not None:
            self._runner = runner
        else:
            assert detector_backend is not None
            self._runner = MediaPipeHandRunner(
                backend=detector_backend,
                augmentation_hook=augmentation_hook,
            )
        self._reset_backend_before_run = bool(reset_backend_before_run)

    @property
    def runner(self) -> MediaPipeHandRunner:
        return self._runner

    def backfill_session(
        self,
        *,
        video_path: str | Path,
        frames_csv_path: str | Path,
        session_id: str = "default",
        camera_id: str = "cam0",
        output_csv_path: str | Path | None = None,
        collect_frames: bool = True,
        on_frame: Callable[[HandLandmarkFrame], None] | None = None,
    ) -> tuple[OfflineBackfillSummary, list[HandLandmarkFrame]]:
        """Run full-frame MediaPipe inference over all recorded video frames in sequence."""
        t0 = time.perf_counter()
        v_path = Path(video_path)
        c_path = Path(frames_csv_path)

        if self._reset_backend_before_run:
            self._runner.backend.reset_temporal_state()

        out_path: Path | None = Path(output_csv_path) if output_csv_path is not None else None
        partial_csv_path: Path | None = None
        csv_fh = None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            partial_csv_path = out_path.parent / f"{out_path.name}.partial"
            csv_fh = partial_csv_path.open("w", encoding="utf-8", buffering=65536)
            csv_fh.write(",".join(HAND_LANDMARK_CSV_COLUMNS) + "\n")

        total_video_frames = 0
        inferred_frames = 0
        tracked_hand_frames = 0
        no_hand_frames = 0
        csv_rows_written = 0
        collected: list[HandLandmarkFrame] = []

        try:
            for packet in iter_recorded_video_frames(v_path, c_path):
                total_video_frames += 1
                lm_frame = self._runner.infer_frame(packet, notify_listener=False)
                inferred_frames += 1
                if lm_frame.hand_detected:
                    tracked_hand_frames += 1
                else:
                    no_hand_frames += 1

                if csv_fh is not None:
                    row = lm_frame.to_csv_row()
                    if row is not None:
                        csv_fh.write(row + "\n")
                        csv_rows_written += 1

                if collect_frames:
                    collected.append(lm_frame)

                if on_frame is not None:
                    on_frame(lm_frame)
            if csv_fh is not None:
                csv_fh.flush()
                os.fsync(csv_fh.fileno())
        except BaseException:
            if csv_fh is not None:
                csv_fh.close()
                csv_fh = None
            if partial_csv_path is not None:
                partial_csv_path.unlink(missing_ok=True)
            raise
        finally:
            if csv_fh is not None:
                csv_fh.close()

        if out_path is not None and partial_csv_path is not None and partial_csv_path.exists():
            try:
                os.replace(partial_csv_path, out_path)
            except BaseException:
                partial_csv_path.unlink(missing_ok=True)
                raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = OfflineBackfillSummary(
            session_id=session_id,
            camera_id=camera_id,
            video_path=str(v_path),
            frames_csv_path=str(c_path),
            output_csv_path=str(out_path) if out_path is not None else None,
            total_video_frames=total_video_frames,
            inferred_frames=inferred_frames,
            tracked_hand_frames=tracked_hand_frames,
            no_hand_frames=no_hand_frames,
            csv_rows_written=csv_rows_written,
            elapsed_ms=elapsed_ms,
            active_delegate=self._runner.backend.active_delegate,
            completed=True,
        )
        return summary, collected

    def backfill_from_recording_summary(
        self,
        recording_summary: VideoRecordingSummary,
        *,
        output_csv_path: str | Path | None = None,
        collect_frames: bool = True,
        on_frame: Callable[[HandLandmarkFrame], None] | None = None,
    ) -> tuple[OfflineBackfillSummary, list[HandLandmarkFrame]]:
        """Convenience entrypoint accepting a finalized VideoRecordingSummary directly."""
        if not recording_summary.video_path or not recording_summary.frames_csv_path:
            raise ValueError("VideoRecordingSummary is missing video_path or frames_csv_path")

        resolved_out: str | Path | None = output_csv_path
        if resolved_out is None:
            vid_dir = Path(recording_summary.video_path).parent
            resolved_out = vid_dir / f"{recording_summary.camera_id}_hand_landmarks.csv"

        return self.backfill_session(
            video_path=recording_summary.video_path,
            frames_csv_path=recording_summary.frames_csv_path,
            session_id=recording_summary.session_id,
            camera_id=recording_summary.camera_id,
            output_csv_path=resolved_out,
            collect_frames=collect_frames,
            on_frame=on_frame,
        )


__all__ = [
    "FrameTimestampRecord",
    "OfflineBackfillSummary",
    "OfflineLandmarkBackfiller",
    "iter_recorded_video_frames",
]
