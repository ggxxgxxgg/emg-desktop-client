"""S038: source integrity, binary handoff and owned spawn workers; no devices."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from emg_client.vision.backfill_pool import BackfillCancelled, OfflineBackfillPool
from emg_client.vision.backfill_results import (
    file_sha256,
    iter_backfill_results,
)
from emg_client.vision.mediapipe_runner import SimulatedDetectorBackend
from emg_client.vision.offline_backfill import OfflineLandmarkBackfiller, iter_recorded_video_frames
from emg_client.vision.video_recorder import RAW_BGR_MAGIC, RAW_FALLBACK_HEADER_STRUCT


def recording(tmp_path: Path, count: int = 12) -> tuple[Path, Path]:
    video = tmp_path / "cam0.rawframes"
    index = tmp_path / "cam0_frames.csv"
    with video.open("wb") as stream:
        stream.write(RAW_FALLBACK_HEADER_STRUCT.pack(RAW_BGR_MAGIC, 16, 12, 3))
        for i in range(count):
            stream.write(np.full((12, 16, 3), i, dtype=np.uint8).tobytes())
    rows = ["seq_num,camera_id,t_host_mono_ns,timestamp_s,width,height,synthetic_hand_present"]
    rows.extend(
        f"{10 + i * 2},cam0,{1000000000 + i * 8333333},{i / 120!r},16,12,{int(i % 3 != 0)}"
        for i in range(count)
    )
    index.write_text("\n".join(rows) + "\n")
    return video, index


@pytest.mark.parametrize("kind", ["short", "extra", "duplicate", "time", "camera", "nan"])
def test_incomplete_or_invalid_input_never_publishes_csv(tmp_path: Path, kind: str) -> None:
    video, index = recording(tmp_path)
    if kind == "short":
        video.write_bytes(video.read_bytes()[:-1])
    elif kind == "extra":
        with video.open("ab") as stream:
            stream.write(bytes(16 * 12 * 3))
    else:
        rows = index.read_text().splitlines()
        cells = rows[2].split(",")
        cells[{"duplicate": 0, "time": 2, "camera": 1, "nan": 3}[kind]] = {
            "duplicate": "10",
            "time": "1000000000",
            "camera": "other",
            "nan": "nan",
        }[kind]
        rows[2] = ",".join(cells)
        index.write_text("\n".join(rows) + "\n")
    output = tmp_path / "landmarks.csv"
    backend = SimulatedDetectorBackend()
    try:
        with pytest.raises(ValueError):
            OfflineLandmarkBackfiller(detector_backend=backend).backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_csv_path=output,
            )
        assert not output.exists()
        assert not list(tmp_path.glob("*.partial"))
    finally:
        backend.close()


def test_borrowed_frames_keep_original_metadata(tmp_path: Path) -> None:
    video, index = recording(tmp_path)
    frames = list(iter_recorded_video_frames(video, index))
    assert [f.seq_num for f in frames] == list(range(10, 34, 2))
    assert frames[1].t_host_mono_ns == 1008333333
    assert frames[1].timestamp_s == 1 / 120
    assert all(f.pixel_format == "BGR" for f in frames)


class ClockBackend(SimulatedDetectorBackend):
    def __init__(self) -> None:
        super().__init__()
        self.previous_ms = -1

    def reset_temporal_state(self) -> None:
        raise AssertionError("Pool must reuse its private VIDEO graph")

    def detect(self, frame, timestamp_ms):
        assert timestamp_ms > self.previous_ms
        self.previous_ms = timestamp_ms
        return super().detect(frame, timestamp_ms)


class CrashOnceBackend(ClockBackend):
    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker

    def detect(self, frame, timestamp_ms):
        try:
            fd = os.open(self.marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return super().detect(frame, timestamp_ms)
        os.close(fd)
        os._exit(17)


class BrokenBackend(ClockBackend):
    def detect(self, frame, timestamp_ms):
        raise RuntimeError("native inference failed")


class HangingBackend(ClockBackend):
    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker

    def detect(self, frame, timestamp_ms):
        Path(self.marker).touch()
        time.sleep(30)
        return super().detect(frame, timestamp_ms)


class HangingInitBackend(ClockBackend):
    def __init__(self, marker: str) -> None:
        super().__init__()
        Path(marker).touch()
        time.sleep(30)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_spawn_pool_roundtrip_sort_warmup_and_model_reuse(tmp_path: Path, workers: int) -> None:
    video, index = recording(tmp_path, 24)
    before = {p: file_sha256(p) for p in (video, index)}
    pool = OfflineBackfillPool(workers=workers, warmup_frames=3, backend_factory=ClockBackend)
    try:
        first = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "first",
            session_id="first",
        )
        pids = pool.worker_pids
        assert len(pids) == workers and len(set(pids)) == workers
        assert all(pid != os.getpid() for pid in pids)
        assert first["frame_count"] == first["inferred_frames"] == first["decoded_frames"] == 24
        assert first["tracked_hand_frames"] == 16
        assert [s["warmup_frames"] for s in first["worker_stats"]] == [0] + [3] * (workers - 1)
        second = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "second",
            session_id="second",
        )
        assert pool.worker_pids == pids
        assert all(
            b["clock_ms"] > a["clock_ms"]
            for a, b in zip(first["worker_stats"], second["worker_stats"], strict=True)
        )
        frames = list(
            iter_backfill_results(tmp_path / "second", session_id="second", camera_id="cam0")
        )
        assert [f.seq_num for f in frames] == list(range(10, 58, 2))
        assert [f.t_host_mono_ns for f in frames] == [1000000000 + i * 8333333 for i in range(24)]
        assert [f.timestamp_s for f in frames] == [i / 120 for i in range(24)]
        assert [f.hand_detected for f in frames] == [i % 3 != 0 for i in range(24)]
        assert all(f.motion_diagnostics is None for f in frames)
        assert frames[1].quality.fps == pytest.approx(120.0000048)
        assert set(p.name for p in (tmp_path / "second").iterdir()) == {
            "frames.npy",
            "manifest.json",
        }
        assert before == {p: file_sha256(p) for p in (video, index)}
        assert not list(tmp_path.glob(".*.partial"))
    finally:
        pool.close()
    assert not pool.worker_pids
    assert not (set(pids) & {p.pid for p in mp.active_children()})


def test_crashed_worker_is_reaped_and_retry_does_not_duplicate(tmp_path: Path) -> None:
    video, index = recording(tmp_path)
    with OfflineBackfillPool(
        workers=2,
        warmup_frames=2,
        backend_factory=partial(CrashOnceBackend, str(tmp_path / "crashed")),
    ) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "result",
            session_id="retry",
        )
        assert sum(s["retries"] for s in result["worker_stats"]) == 1
        frames = list(
            iter_backfill_results(tmp_path / "result", session_id="retry", camera_id="cam0")
        )
        assert len(frames) == len({f.seq_num for f in frames}) == 12
        pids = pool.worker_pids
    assert not (set(pids) & {p.pid for p in mp.active_children()})
    assert not list(tmp_path.glob(".*.partial"))


def test_exhausted_retries_preserve_source_and_existing_result(tmp_path: Path) -> None:
    video, index = recording(tmp_path)
    before = [file_sha256(p) for p in (video, index)]
    with OfflineBackfillPool(workers=2, backend_factory=BrokenBackend) as pool:
        with pytest.raises(RuntimeError, match="native inference failed"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "failed",
                session_id="failed",
            )
        assert not pool.worker_pids
        assert not (tmp_path / "failed").exists()
        assert not list(tmp_path.glob(".*.partial"))
    assert before == [file_sha256(p) for p in (video, index)]


@pytest.mark.parametrize("action", ["cancel", "close", "external"])
@pytest.mark.parametrize("phase", ["init", "detect"])
def test_cancellation_and_close_reap_native_hang(tmp_path: Path, action: str, phase: str) -> None:
    video, index = recording(tmp_path)
    marker = tmp_path / "entered-detect"
    cls = HangingInitBackend if phase == "init" else HangingBackend
    pool = OfflineBackfillPool(workers=2, backend_factory=partial(cls, str(marker)))
    external = threading.Event()
    errors = []

    def run():
        try:
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "cancelled",
                session_id="cancelled",
                cancel_event=external,
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not marker.exists():
            assert thread.is_alive(), errors
            assert time.monotonic() < deadline
            time.sleep(0.01)
        pids = pool.worker_pids
        start = time.monotonic()
        if action == "external":
            external.set()
        else:
            getattr(pool, action)()
        thread.join(5)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], BackfillCancelled)
        assert time.monotonic() - start < 4
        assert not pool.worker_pids
        assert not (set(pids) & {p.pid for p in mp.active_children()})
        assert not (tmp_path / "cancelled").exists()
        assert not list(tmp_path.glob(".*.partial"))
        assert video.is_file() and index.is_file()
    finally:
        pool.close()
        thread.join(5)


def test_stalled_worker_has_bounded_failure_and_cleanup(tmp_path: Path) -> None:
    video, index = recording(tmp_path)
    with OfflineBackfillPool(
        workers=1,
        max_retries=0,
        stall_timeout_s=2,
        backend_factory=partial(HangingBackend, str(tmp_path / "hang")),
    ) as pool:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="stalled"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "failed",
                session_id="hang",
            )
        assert time.monotonic() - start < 5
        assert not pool.worker_pids
        assert not list(tmp_path.glob(".*.partial"))


@pytest.mark.parametrize("corruption", ["digest", "session", "count", "header", "ordering"])
def test_binary_consumer_rejects_corruption_and_wrong_identity(tmp_path: Path, corruption: str):
    video, index = recording(tmp_path)
    output = tmp_path / "result"
    with OfflineBackfillPool(workers=1, backend_factory=ClockBackend) as pool:
        pool.backfill_session(
            video_path=video, frames_csv_path=index, output_dir=output, session_id="identity"
        )
    path = output / "frames.npy"
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "digest":
        path.write_bytes(path.read_bytes()[:-1])
    elif corruption == "session":
        manifest["session_id"] = "wrong"
    elif corruption == "count":
        manifest["decoded_frames"] -= 1
    else:
        rows = np.load(path, allow_pickle=False)
        if corruption == "ordering":
            rows[1]["seq"] = rows[0]["seq"]
        else:
            rows = rows["seq"]
        np.save(path, rows)
        manifest["frames_sha256"] = file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        list(iter_backfill_results(output, session_id="identity", camera_id="cam0"))


def test_destination_conflict_and_bad_input_create_no_workers_or_partials(tmp_path: Path):
    video, index = recording(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    (output / "user.txt").write_text("keep")
    with OfflineBackfillPool(workers=4, backend_factory=ClockBackend) as pool:
        with pytest.raises(FileExistsError):
            pool.backfill_session(
                video_path=video, frames_csv_path=index, output_dir=output, session_id="existing"
            )
        with pytest.raises(ValueError):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "bad",
                session_id="bad",
                camera_id="other",
            )
        assert not pool.worker_pids
    assert (output / "user.txt").read_text() == "keep"
    assert not list(tmp_path.glob(".*.partial"))


@pytest.mark.parametrize("count", [11, 13])
def test_compressed_video_rejects_missing_and_extra_frames(tmp_path: Path, count: int):
    import cv2

    _, index = recording(tmp_path, 12)
    video = tmp_path / "recording.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 120, (16, 12))
    assert writer.isOpened()
    try:
        for i in range(count):
            writer.write(np.full((12, 16, 3), i, dtype=np.uint8))
    finally:
        writer.release()
    with pytest.raises(ValueError):
        list(iter_recorded_video_frames(video, index))
    with OfflineBackfillPool(workers=2, backend_factory=ClockBackend) as pool:
        with pytest.raises(ValueError):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "result",
                session_id="truncated",
            )
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".*.partial"))


def test_serial_callback_failure_preserves_prior_output(tmp_path: Path):
    video, index = recording(tmp_path)
    output = tmp_path / "previous.csv"
    output.write_text("previous-success")

    def fail(_):
        raise RuntimeError("consumer failed")

    backend = SimulatedDetectorBackend()
    try:
        with pytest.raises(RuntimeError, match="consumer failed"):
            OfflineLandmarkBackfiller(detector_backend=backend).backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_csv_path=output,
                on_frame=fail,
            )
    finally:
        backend.close()
    assert output.read_text() == "previous-success"
    assert not list(tmp_path.glob("*.partial"))


def test_serial_fsync_failure_never_publishes_or_leaves_partial(tmp_path: Path, monkeypatch):
    video, index = recording(tmp_path)

    def fail(_):
        raise OSError("disk unavailable")

    monkeypatch.setattr("emg_client.vision.offline_backfill.os.fsync", fail)
    output = tmp_path / "failed.csv"
    backend = SimulatedDetectorBackend()
    try:
        with pytest.raises(OSError, match="disk unavailable"):
            OfflineLandmarkBackfiller(detector_backend=backend).backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_csv_path=output,
            )
    finally:
        backend.close()
    assert not output.exists()
    assert not list(tmp_path.glob("*.partial"))


class StickyBackend(ClockBackend):
    def detect(self, frame, timestamp_ms):
        frame.synthetic_hand_present = True
        return super().detect(frame, timestamp_ms)


def test_model_must_clear_old_tracking_before_new_job(tmp_path: Path):
    video, index = recording(tmp_path)
    with OfflineBackfillPool(workers=1, backend_factory=StickyBackend) as pool:
        with pytest.raises(ValueError, match="clear previous VIDEO tracking"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "uncleared",
                session_id="bad",
            )
        assert not pool.worker_pids
    assert not (tmp_path / "uncleared").exists()
    assert not list(tmp_path.glob(".*.partial"))


def test_changed_source_during_validation_never_publishes(tmp_path: Path, monkeypatch):
    import emg_client.vision.backfill_pool as module

    video, index = recording(tmp_path)
    original = module.iter_backfill_results

    def mutate(*args, **kwargs):
        yield from original(*args, **kwargs)
        with index.open("a") as stream:
            stream.write("\n")

    monkeypatch.setattr(module, "iter_backfill_results", mutate)
    with OfflineBackfillPool(workers=1, backend_factory=ClockBackend) as pool:
        with pytest.raises(ValueError, match="changed during result validation"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "changed",
                session_id="changed",
            )
        assert not pool.worker_pids
    assert not (tmp_path / "changed").exists()
    assert not list(tmp_path.glob(".*.partial"))


@pytest.mark.parametrize("count", [0, 1, 2])
def test_empty_or_short_recording_uses_no_empty_duplicate_segments(tmp_path: Path, count: int):
    video, index = recording(tmp_path, count)
    with OfflineBackfillPool(workers=4, backend_factory=ClockBackend) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "short",
            session_id="short",
        )
        assert result["frame_count"] == count
        assert (
            len(
                list(
                    iter_backfill_results(tmp_path / "short", session_id="short", camera_id="cam0")
                )
            )
            == count
        )
        assert len(pool.worker_pids) == min(4, max(1, count))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workers": 0},
        {"workers": True},
        {"warmup_frames": -1},
        {"warmup_frames": 0.5},
        {"max_retries": -1},
        {"stall_timeout_s": float("inf")},
        {"stall_timeout_s": float("nan")},
    ],
)
def test_pool_rejects_unbounded_or_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OfflineBackfillPool(**kwargs)


class AmbiguousHandBackend(ClockBackend):
    """A jump over source frames changes tracking identity until a full prefix replay."""

    def __init__(self):
        super().__init__()
        self.previous_seq = None
        self.wrong_hand = False

    def detect(self, frame, timestamp_ms):
        if frame.camera_id == "__tracking_reset__":
            self.previous_seq = None
            self.wrong_hand = False
        else:
            if self.previous_seq is not None and frame.seq_num - self.previous_seq > 2:
                self.wrong_hand = True
            self.previous_seq = frame.seq_num
        result = super().detect(frame, timestamp_ms)
        if self.wrong_hand and result.hand_detected:
            result.handedness = "left"
        return result


class InconsistentWorldBackend(ClockBackend):
    def detect(self, frame, timestamp_ms):
        result = super().detect(frame, timestamp_ms)
        if result.world_landmarks_m is not None:
            result.world_landmarks_m[:, 0] += os.getpid() * 0.1
        return result


def test_ambiguous_hand_overlap_replays_original_prefix_before_publish(tmp_path: Path):
    video, index = recording(tmp_path, 24)
    with OfflineBackfillPool(
        workers=2, warmup_frames=3, backend_factory=AmbiguousHandBackend
    ) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "verified",
            session_id="verified",
        )
        assert result["worker_stats"][1]["quality_replays"] == 1
        assert result["worker_stats"][1]["overlap_checked_frames"] == 12
        assert result["worker_stats"][1]["warmup_frames"] == 12
        frames = list(
            iter_backfill_results(tmp_path / "verified", session_id="verified", camera_id="cam0")
        )
        assert len(frames) == 24 and all(f.handedness in (None, "right") for f in frames)
        assert len({f.seq_num for f in frames}) == 24


def test_nonconvergent_overlap_never_publishes(tmp_path: Path):
    video, index = recording(tmp_path, 24)
    with OfflineBackfillPool(
        workers=2, warmup_frames=3, backend_factory=InconsistentWorldBackend
    ) as pool:
        with pytest.raises(ValueError, match="did not converge"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "invalid",
                session_id="invalid",
            )
        assert not pool.worker_pids
    assert not (tmp_path / "invalid").exists()
    assert not list(tmp_path.glob(".*.partial"))


class SettlingBackend(ClockBackend):
    def __init__(self):
        super().__init__()
        self.previous_seq = None
        self.transient = 0

    def detect(self, frame, timestamp_ms):
        if frame.camera_id == "__tracking_reset__":
            self.previous_seq = None
            self.transient = 0
        else:
            if self.previous_seq is not None and frame.seq_num - self.previous_seq > 2:
                self.transient = 5
            self.previous_seq = frame.seq_num
        result = super().detect(frame, timestamp_ms)
        if self.transient:
            if result.world_landmarks_m is not None:
                result.world_landmarks_m += 0.01
            self.transient -= 1
        return result


def test_convergence_checks_end_of_warmup_not_discarded_cold_frames(tmp_path: Path):
    video, index = recording(tmp_path, 80)
    with OfflineBackfillPool(workers=2, warmup_frames=20, backend_factory=SettlingBackend) as pool:
        result = pool.backfill_session(
            video_path=video,
            frames_csv_path=index,
            output_dir=tmp_path / "settled",
            session_id="settled",
        )
        assert result["worker_stats"][1]["quality_replays"] == 0
        assert result["worker_stats"][1]["overlap_checked_frames"] == 12
        frames = list(
            iter_backfill_results(tmp_path / "settled", session_id="settled", camera_id="cam0")
        )
        backend = SimulatedDetectorBackend()
        try:
            _, baseline = OfflineLandmarkBackfiller(detector_backend=backend).backfill_session(
                video_path=video,
                frames_csv_path=index,
            )
        finally:
            backend.close()
        for actual, expected in zip(frames, baseline, strict=True):
            assert actual.hand_detected == expected.hand_detected
            if actual.hand_detected:
                np.testing.assert_array_equal(actual.world_landmarks_m, expected.world_landmarks_m)


def init_failure_backend():
    raise RuntimeError("model initialization failed")


def test_initialization_failure_before_ready_is_retried_and_reaped(tmp_path: Path):
    video, index = recording(tmp_path)
    with OfflineBackfillPool(workers=2, backend_factory=init_failure_backend) as pool:
        with pytest.raises(RuntimeError, match="initialization failed|exited|pipe closed"):
            pool.backfill_session(
                video_path=video,
                frames_csv_path=index,
                output_dir=tmp_path / "failed",
                session_id="failed",
            )
        assert not pool.worker_pids
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".*.partial"))


def test_unconfirmed_worker_exit_keeps_owner_and_files_for_later_close(tmp_path: Path):
    from emg_client.vision.backfill_pool import _Worker

    class Process:
        alive = True
        closed = False
        pid = 0
        exitcode = 0

        def is_alive(self):
            return self.alive

        def terminate(self):
            pass

        def kill(self):
            pass

        def join(self, timeout):
            pass

        def close(self):
            self.closed = True

    class Pipe:
        closed = False

        def send(self, _):
            pass

        def close(self):
            self.closed = True

    pool = OfflineBackfillPool(backend_factory=ClockBackend)
    process, pipe = Process(), Pipe()
    pool._workers[0] = _Worker(process, pipe)
    owned = tmp_path / "owned.partial"
    owned.mkdir()
    (owned / "recovery").write_text("owned")
    pool._owned_dirs.add(owned)
    with pytest.raises(TimeoutError, match="still owns"):
        pool.close()
    assert owned.is_dir() and 0 in pool._workers
    assert not process.closed and not pipe.closed
    process.alive = False
    pool.close()
    assert not owned.exists() and not pool._workers
    assert process.closed and pipe.closed


class ClosingFailureBackend(ClockBackend):
    def close(self):
        raise RuntimeError("backend owner exit failed")


def test_native_owner_exit_failure_is_reported_after_reaping(tmp_path: Path):
    video, index = recording(tmp_path)
    pool = OfflineBackfillPool(workers=1, backend_factory=ClosingFailureBackend)
    pool.backfill_session(
        video_path=video, frames_csv_path=index, output_dir=tmp_path / "result", session_id="result"
    )
    with pytest.raises(RuntimeError, match="did not exit cleanly"):
        pool.close()
    assert not pool.worker_pids
    assert not list(tmp_path.glob(".*.partial"))
    assert (
        len(list(iter_backfill_results(tmp_path / "result", session_id="result", camera_id="cam0")))
        == 12
    )
    pool.close()
