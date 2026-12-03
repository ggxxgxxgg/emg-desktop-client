"""S067: MJPG seek equivalence, non-barrier pipelined replay, cascade and real MediaPipe close."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.vision.backfill_pool import BackfillCancelled, OfflineBackfillPool
from emg_client.vision.backfill_results import file_sha256, iter_backfill_results
from emg_client.vision.offline_backfill import iter_recorded_video_frames
from tests.test_s038_parallel_backfill import AmbiguousHandBackend, recording


def _make_mjpg_avi(tmp_path: Path, actual_frames: int, index_frames: int) -> tuple[Path, Path]:
    video = tmp_path / "cam0_raw.avi"
    index = tmp_path / "cam0_frames.csv"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 120, (64, 48))
    assert writer.isOpened()
    try:
        for i in range(actual_frames):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 7) % 256
            frame[:, :, 1] = (i * 13 + 30) % 256
            frame[:, :, 2] = (i * 19 + 60) % 256
            frame[0:8, 0:8] = (i * 11) % 256
            writer.write(frame)
    finally:
        writer.release()
    rows = ["seq_num,camera_id,t_host_mono_ns,timestamp_s,width,height,synthetic_hand_present"]
    rows.extend(
        f"{1 + i * 2},cam0,{1_000_000_000 + i * 8_333_333},{i / 120.0!r},64,48,1"
        for i in range(index_frames)
    )
    index.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return video, index


def test_mjpg_seek_matches_sequential_decode_and_rejects_bad_length(tmp_path: Path) -> None:
    video, index = _make_mjpg_avi(tmp_path, actual_frames=40, index_frames=40)
    full = [
        (f.seq_num, f.t_host_mono_ns, f.timestamp_s, f.pixels.copy())
        for f in iter_recorded_video_frames(video, index)
    ]
    for start_idx in (17, 24, 35):
        sliced = [
            (f.seq_num, f.t_host_mono_ns, f.timestamp_s, f.pixels.copy())
            for f in iter_recorded_video_frames(video, index, start_index=start_idx)
        ]
        assert len(sliced) == 40 - start_idx
        for actual, expected in zip(sliced, full[start_idx:], strict=True):
            assert actual[:3] == expected[:3]
            np.testing.assert_array_equal(actual[3], expected[3])

    ring_pixels = [
        f.pixels.copy()
        for f in iter_recorded_video_frames(video, index, start_index=20, buffer_count=2)
    ]
    assert len(ring_pixels) == 20
    for actual_px, expected in zip(ring_pixels, full[20:], strict=True):
        np.testing.assert_array_equal(actual_px, expected[3])

    short_dir = tmp_path / "short"
    short_dir.mkdir()
    short_video, short_index = _make_mjpg_avi(short_dir, actual_frames=25, index_frames=40)
    for start_idx in (20, 30):
        with pytest.raises(ValueError, match="Truncated video"):
            list(iter_recorded_video_frames(short_video, short_index, start_index=start_idx))

    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    extra_video, extra_index = _make_mjpg_avi(extra_dir, actual_frames=41, index_frames=40)
    with pytest.raises(ValueError, match="unindexed extra frames"):
        list(iter_recorded_video_frames(extra_video, extra_index, start_index=24))


def test_upstream_replay_alters_adjacent_boundary_and_cascades_downstream(tmp_path: Path) -> None:
    video, index = recording(tmp_path, 36)
    with OfflineBackfillPool(
        workers=3, warmup_frames=3, backend_factory=AmbiguousHandBackend
    ) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "cascaded",
            session_id="cascaded",
        )
        assert result["worker_stats"][1]["quality_replays"] == 1
        assert result["worker_stats"][2]["quality_replays"] == 1
        assert result["worker_stats"][1]["overlap_checked_frames"] == 12
        assert result["worker_stats"][2]["overlap_checked_frames"] == 12
        frames = list(
            iter_backfill_results(tmp_path / "cascaded", session_id="cascaded", camera_id="cam0")
        )
        assert len(frames) == 36
        assert all(f.handedness in (None, "right") for f in frames)
        assert len({f.seq_num for f in frames}) == 36
    assert not list(tmp_path.glob(".*.partial"))


class SlowTailAmbiguousBackend(AmbiguousHandBackend):
    """Downstream tail stalls while segment 1 fails and must start replay immediately."""

    def __init__(self, marker_dir: str) -> None:
        super().__init__()
        self._marker_dir = Path(marker_dir)
        self._seen_start = False

    def detect(self, frame, timestamp_ms):
        if frame.camera_id != "__tracking_reset__":
            if frame.seq_num == 10:
                if self._seen_start:
                    (self._marker_dir / "replay_started").write_text(str(host_monotonic_ns()))
                self._seen_start = True
            if frame.seq_num == 70:
                time.sleep(0.5)
                (self._marker_dir / "tail_finished").write_text(str(host_monotonic_ns()))
        return super().detect(frame, timestamp_ms)


def test_non_barrier_replay_dispatches_before_slow_downstream_segment_finishes(
    tmp_path: Path,
) -> None:
    from functools import partial

    markers = tmp_path / "markers"
    markers.mkdir()
    video, index = recording(tmp_path, 36)
    with OfflineBackfillPool(
        workers=3,
        warmup_frames=3,
        backend_factory=partial(SlowTailAmbiguousBackend, str(markers)),
    ) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "pipelined",
            session_id="pipelined",
        )
        assert result["worker_stats"][1]["quality_replays"] == 1
        replay_ns = int((markers / "replay_started").read_text())
        tail_ns = int((markers / "tail_finished").read_text())
        assert replay_ns < tail_ns
        frames = list(
            iter_backfill_results(tmp_path / "pipelined", session_id="pipelined", camera_id="cam0")
        )
        assert len(frames) == 36 and all(f.handedness in (None, "right") for f in frames)


class ReplayHangBackend(AmbiguousHandBackend):
    def __init__(self, marker: str) -> None:
        super().__init__()
        self._marker = Path(marker)
        self._runs = 0

    def detect(self, frame, timestamp_ms):
        if frame.camera_id != "__tracking_reset__" and frame.seq_num == 10:
            self._runs += 1
            if self._runs >= 2:
                self._marker.touch()
                time.sleep(30)
        return super().detect(frame, timestamp_ms)


def test_cancel_during_pipelined_replay_reaps_workers_and_preserves_sources(
    tmp_path: Path,
) -> None:
    from functools import partial

    video, index = recording(tmp_path, 24)
    before = {p: file_sha256(p) for p in (video, index)}
    marker = tmp_path / "entered-replay"
    pool = OfflineBackfillPool(
        workers=2, warmup_frames=3, backend_factory=partial(ReplayHangBackend, str(marker))
    )
    errors: list[Exception] = []

    def run() -> None:
        try:
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "cancelled",
                session_id="cancelled",
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while not marker.exists():
            assert thread.is_alive(), errors
            assert time.monotonic() < deadline
            time.sleep(0.01)
        pids = pool.worker_pids
        t0 = time.monotonic()
        pool.cancel()
        thread.join(5.0)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], BackfillCancelled)
        assert time.monotonic() - t0 < 4.0
        assert not pool.worker_pids
        assert not (set(pids) & {p.pid for p in mp.active_children()})
        assert not (tmp_path / "cancelled").exists()
        assert not list(tmp_path.glob(".*.partial"))
        assert before == {p: file_sha256(p) for p in (video, index)}
    finally:
        pool.close()
        thread.join(5.0)


@pytest.mark.parametrize("count", [1, 2, 24, 80, 449, 518, 35000])
@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("warmup", [0, 3, 60])
def test_partition_invariants(tmp_path: Path, count: int, workers: int, warmup: int) -> None:
    effective = min(workers, max(1, count))
    pool = OfflineBackfillPool(workers=workers, warmup_frames=warmup)
    tasks = pool._partition_tasks(count, effective, tmp_path / "v.avi", tmp_path / "c.csv")
    assert list(tasks) == list(range(effective))
    assert tasks[0]["warm_start"] == 0
    cursor = 0
    for slot in range(effective):
        task = tasks[slot]
        assert task["start"] == cursor
        assert task["stop"] > task["start"]
        assert 0 <= task["warm_start"] <= task["start"]
        cursor = task["stop"]
    assert cursor == count


def test_real_mediapipe_p3_stop_p4_handoff_and_clean_pool_close(tmp_path: Path) -> None:
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.width = 320
    cfg.vision.height = 240
    cfg.vision.target_fps = 120
    cfg.vision.record_raw_video = True
    cfg.vision.offline_full_frame_backfill = True
    cfg.vision.mediapipe_workers = 2
    cfg.vision.accelerator_preference = "cpu"
    statuses: queue.Queue = queue.Queue()
    storage_statuses: queue.Queue = queue.Queue()
    runtime = P3VisionRuntime(
        cfg,
        queue.Queue(),
        statuses,
        enable_shm_preview=False,
        realtime_synthetic_pacing=False,
        use_real_mediapipe=True,
    )
    storage = P4StorageRuntime(cfg, queue.Queue(), storage_statuses, run_gc_on_startup=False)
    try:
        runtime.handle_command(
            ControlCommand(
                Command.START_SESSION,
                Role.P3_VISION,
                "s1",
                {"session_id": "mp-real"},
            )
        )
        storage.handle_command(
            ControlCommand(
                Command.START_SESSION,
                Role.P4_STORAGE,
                "st1",
                {"session_id": "mp-real", "require_stop_proof": True},
            )
        )
        for _ in range(36):
            runtime.capture_and_dispatch_once()
        t0 = time.monotonic()
        runtime.handle_command(
            ControlCommand(Command.STOP_SESSION, Role.P3_VISION, "stop", {"session_id": "mp-real"})
        )
        assert time.monotonic() - t0 < 0.2
        runtime.handle_command(ControlCommand(Command.PING, Role.P3_VISION, "ping"))

        deadline = time.monotonic() + 30.0
        saw_pong = False
        stop_payload = None
        while time.monotonic() < deadline:
            ev = statuses.get(timeout=max(0.05, deadline - time.monotonic()))
            if ev.event_type == Event.PONG and ev.correlation_id == "ping":
                saw_pong = True
            elif ev.event_type == Event.SESSION_STOPPED and ev.correlation_id == "stop":
                stop_payload = ev.payload
                break
        assert saw_pong
        assert stop_payload is not None and stop_payload["session_success"], stop_payload
        if runtime._stop_thread is not None:
            runtime._stop_thread.join(2.0)

        storage.handle_command(
            ControlCommand(
                Command.STOP_SESSION,
                Role.P4_STORAGE,
                "save",
                {**stop_payload, "producers_complete": True, "vision_stop_success": True},
            )
        )
        saved = None
        while not storage_statuses.empty():
            ev = storage_statuses.get_nowait()
            if ev.event_type == Event.SESSION_STOPPED:
                saved = ev.payload
        assert saved is not None
        with ZipFile(saved["bundle_summary"]["zip_path"]) as bundle:
            assert bundle.testzip() is None
            quality = json.loads(bundle.read("quality.json"))
            assert quality["offline_backfill"]["inferred_frames"] == 36
            assert quality["offline_backfill"]["worker_stats"][0]["delegate"] == "cpu"
        # Ensure graceful close of real MediaPipe workers exits cleanly (no -15).
        runtime.close_resources()
        assert runtime._closed
        assert not mp.active_children()
    finally:
        runtime.close_resources()
