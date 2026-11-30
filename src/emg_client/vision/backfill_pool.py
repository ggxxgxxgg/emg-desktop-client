"""Owned spawn pool for full-frame offline inference with bounded cancellation.

Only immutable recording paths and small completion messages cross process pipes.
Each worker decodes its own consecutive range and retains one VIDEO model between
jobs. Output uses unique attempt files and is published only after full validation.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

import numpy as np

from emg_client.vision.backfill_results import (
    SCHEMA,
    encode_result,
    file_sha256,
    iter_backfill_results,
    iter_result_rows,
    write_result_header,
)
from emg_client.vision.contracts import VisionFramePacket
from emg_client.vision.mediapipe_runner import (
    LandmarkDetectorBackend,
    MediaPipeHandRunner,
    MediaPipeTasksBackend,
)
from emg_client.vision.offline_backfill import iter_recorded_video_frames, validate_frame_index
from emg_client.vision.video_recorder import iter_frame_timestamp_records


class BackfillCancelled(RuntimeError):
    """No result was committed; original recording remains available for recovery."""


def _default_backend() -> LandmarkDetectorBackend:
    return MediaPipeTasksBackend(accelerator_preference="cpu", mediapipe_workers=1)


def _identity(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _worker_main(connection: Connection, factory: Callable[[], LandmarkDetectorBackend]) -> None:
    backend = None
    try:
        backend = factory()
        runner = MediaPipeHandRunner(backend=backend)
        clock_ms = 0
        empty = np.zeros((256, 256, 3), dtype=np.uint8)
        connection.send({"kind": "ready", "pid": os.getpid()})
        while True:
            job = connection.recv()
            if job is None:
                break
            try:
                start_time = time.monotonic()

                def report_progress() -> None:
                    nonlocal start_time
                    now = time.monotonic()
                    if now - start_time >= 0.5:
                        connection.send({"kind": "progress"})
                        start_time = now

                # VIDEO has no public in-place reset. Explicit no-hand inputs drop
                # previous ROIs without recreating the graph or exposing artificial
                # frames to consumers. Fail closed if the detector retains a hand.
                for _ in range(3):
                    clock_ms += 1
                    neutral = VisionFramePacket(
                        camera_id="__tracking_reset__",
                        seq_num=0,
                        t_host_mono_ns=0,
                        timestamp_s=0.0,
                        pixels=empty,
                        width=256,
                        height=256,
                        synthetic_hand_present=False,
                    )
                    cleared = backend.detect(neutral, clock_ms)
                if cleared.hand_detected:
                    raise ValueError("Worker could not clear previous VIDEO tracking state")
                base_ms = clock_ms + 1
                origin_ms = None
                if job["warm_start"] > 0:
                    # With two visible hands, detection at an arbitrary chunk start
                    # can select a different hand. Seed the original first ROI.
                    prefix = iter_recorded_video_frames(
                        job["video"], job["index"], start_index=0, stop_index=1,
                        on_progress=report_progress,
                    )
                    try:
                        anchor = next(prefix)
                        origin_ms = anchor.t_host_mono_ns // 1_000_000
                        clock_ms = base_ms
                        runner.infer_frame(
                            anchor, notify_listener=False, video_timestamp_ms=clock_ms
                        )
                    finally:
                        prefix.close()
                previous_host = None
                count = tracked = warmup = 0
                path = Path(job["output"])
                with path.open("xb", buffering=1 << 20) as stream:
                    write_result_header(stream, job["stop"] - job["warm_start"])
                    for ordinal, packet in enumerate(
                        iter_recorded_video_frames(
                            job["video"],
                            job["index"],
                            start_index=job["warm_start"],
                            stop_index=job["stop"],
                            on_progress=report_progress,
                        ),
                        start=job["warm_start"],
                    ):
                        source_ms = packet.t_host_mono_ns // 1_000_000
                        if origin_ms is None:
                            origin_ms = source_ms
                        clock_ms = max(clock_ms + 1, base_ms + source_ms - origin_ms)
                        frame = runner.infer_frame(
                            packet,
                            notify_listener=False,
                            video_timestamp_ms=clock_ms,
                        )
                        fps = (
                            1e9 / (packet.t_host_mono_ns - previous_host)
                            if previous_host is not None
                            else 0.0
                        )
                        previous_host = packet.t_host_mono_ns
                        # Retain overlap until the parent verifies tracking convergence.
                        # It is excluded from the canonical output and its counters.
                        stream.write(encode_result(frame, ordinal, fps))
                        if ordinal >= job["start"]:
                            count += 1
                            tracked += int(frame.hand_detected)
                        else:
                            warmup += 1
                        # At most two small messages/sec, never landmarks or pixels.
                        report_progress()
                    if count != job["stop"] - job["start"]:
                        raise ValueError("Incomplete backfill segment")
                    stream.flush()
                    os.fsync(stream.fileno())
                connection.send(
                    {
                        "kind": "done",
                        "pid": os.getpid(),
                        "count": count,
                        "tracked": tracked,
                        "warmup_frames": warmup,
                        "tracking_reset_frames": 3,
                        "anchor_frames": int(job["warm_start"] > 0),
                        "clock_ms": clock_ms,
                        "delegate": backend.active_delegate,
                    }
                )
            except Exception as exc:
                connection.send(
                    {
                        "kind": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "integrity": isinstance(exc, (ValueError, FileNotFoundError)),
                    }
                )
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send(
                {"kind": "error", "error": f"{type(exc).__name__}: {exc}", "integrity": False}
            )
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if backend is not None:
            backend.close()
        connection.close()


@dataclass
class _Worker:
    process: Any
    connection: Connection
    ready: bool = False


class OfflineBackfillPool:
    """Single active job; reusable models; explicit cancel/close and immutable result owner.

    backfill_session is synchronous for use by an owned background coordinator.
    cancel/close may be called from its control thread. No model is borrowed from
    live inference. A failed/cancelled run reaps workers before deleting its files.
    """

    def __init__(
        self,
        *,
        workers: int = 2,
        warmup_frames: int = 60,
        max_retries: int = 1,
        stall_timeout_s: float = 60.0,
        backend_factory: Callable[[], LandmarkDetectorBackend] = _default_backend,
    ) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if (
            type(warmup_frames) is not int
            or warmup_frames < 0
            or type(max_retries) is not int
            or max_retries < 0
            or not math.isfinite(stall_timeout_s)
            or stall_timeout_s <= 0
        ):
            raise ValueError("Invalid warmup/retry/timeout settings")
        self.workers = workers
        self.warmup_frames = int(warmup_frames)
        self.max_retries = int(max_retries)
        self.stall_timeout_s = float(stall_timeout_s)
        self._factory = backend_factory
        self._context = mp.get_context("spawn")
        self._workers: dict[int, _Worker] = {}
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = threading.Event()
        self._owned_dirs: set[Path] = set()

    def __enter__(self) -> OfflineBackfillPool:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def worker_pids(self) -> tuple[int, ...]:
        workers = list(self._workers.copy().values())
        pids = []
        for worker in workers:
            try:
                if worker.process.is_alive():
                    pids.append(worker.process.pid)
            except ValueError:
                # A control-thread snapshot can race the coordinator's confirmed reap.
                continue
        return tuple(pids)

    def cancel(self) -> None:
        self._cancel.set()

    def _check_cancelled(self, external: threading.Event | None) -> None:
        if self._cancel.is_set() or self._closed.is_set() or (external and external.is_set()):
            raise BackfillCancelled("Offline backfill cancelled; source files preserved")

    def _start_worker(self, slot: int) -> _Worker:
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(child, self._factory),
            name=f"P3-Offline-{slot}",
            daemon=False,
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            child.close()
            process.close()
            raise
        child.close()
        worker = _Worker(process, parent)
        self._workers[slot] = worker
        return worker

    def _reap(self, slots: list[int], *, graceful: bool) -> None:
        """Retain ownership if the OS cannot confirm a process has stopped."""
        workers = [self._workers[s] for s in slots]
        if graceful:
            for worker in workers:
                try:
                    worker.connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for action, timeout in (
            (None, 1.0 if graceful else 0.0),
            ("terminate", 0.75),
            ("kill", 0.75),
        ):
            if action is not None:
                for worker in workers:
                    if worker.process.is_alive():
                        getattr(worker.process, action)()
            deadline = time.monotonic() + timeout
            for worker in workers:
                worker.process.join(max(0.0, deadline - time.monotonic()))
            if not any(w.process.is_alive() for w in workers):
                break
        if any(w.process.is_alive() for w in workers):
            raise TimeoutError("Offline worker still owns its attempt files; cleanup deferred")
        failed_exits = [
            (w.process.pid, w.process.exitcode)
            for w in workers
            if graceful and w.process.exitcode != 0
        ]
        for slot, worker in zip(slots, workers, strict=True):
            worker.connection.close()
            worker.process.close()
            del self._workers[slot]
        if failed_exits:
            raise RuntimeError(f"Offline workers did not exit cleanly: {failed_exits}")

    def close(self, timeout_s: float = 5.0) -> None:
        self._closed.set()
        self.cancel()
        if not self._lock.acquire(timeout=timeout_s):
            raise TimeoutError("Backfill coordinator still running; ownership retained")
        try:
            try:
                self._reap(list(self._workers), graceful=True)
            finally:
                if not self._workers:
                    for directory in list(self._owned_dirs):
                        shutil.rmtree(directory)
                        self._owned_dirs.remove(directory)
        finally:
            self._lock.release()

    def backfill_session(
        self,
        *,
        video_path: str | Path,
        frames_csv_path: str | Path,
        output_dir: str | Path,
        session_id: str,
        camera_id: str = "cam0",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Publish manifest.json + frames.npy atomically, returning small telemetry."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("A backfill job already owns this pool")
        self._cancel.clear()
        staging = None
        started = time.monotonic()
        try:
            self._check_cancelled(cancel_event)
            video, index, output = (
                Path(p).resolve()
                for p in (
                    video_path,
                    frames_csv_path,
                    output_dir,
                )
            )
            if output.exists():
                raise FileExistsError(f"Backfill output already exists: {output}")
            if not session_id or not camera_id:
                raise ValueError("Session/camera identity is required")
            # Workers must only receive immutable, finalized recordings.
            if any(".partial" in part for p in (video, index) for part in p.parts):
                raise ValueError("Backfill requires finalized recording paths")
            identities = {p: _identity(p) for p in (video, index)}
            count = validate_frame_index(index, camera_id=camera_id)
            source_hashes = {p: file_sha256(p) for p in (video, index)}
            output.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(
                tempfile.mkdtemp(prefix=f".{output.name}-", suffix=".partial", dir=output.parent)
            )
            self._owned_dirs.add(staging)
            (staging / "owner.json").write_text(
                json.dumps(
                    {
                        "session_id": session_id,
                        "camera_id": camera_id,
                        "pid": os.getpid(),
                        "video": str(video),
                        "index": str(index),
                        "output": str(output),
                    }
                ),
                encoding="utf-8",
            )
            effective = min(self.workers, max(1, count))
            tasks = {}
            for slot in range(effective):
                first, stop = slot * count // effective, (slot + 1) * count // effective
                tasks[slot] = {
                    "video": str(video),
                    "index": str(index),
                    "start": first,
                    "stop": stop,
                    "warm_start": max(0, first - self.warmup_frames),
                }
            stats = self._run_tasks(tasks, staging, cancel_event)
            for slot in range(1, effective):
                self._check_cancelled(cancel_event)
                converged, checked = self._compare_overlap(tasks[slot - 1], tasks[slot])
                replayed = 0
                if not converged:
                    # Finite warmup cannot guarantee temporal/hand identity. Replay
                    # the full original prefix only for an unverified segment.
                    tasks[slot]["warm_start"] = 0
                    tasks[slot]["generation"] = 1
                    replacement = self._run_tasks({slot: tasks[slot]}, staging, cancel_event)[0]
                    stats[slot] = replacement
                    replayed = 1
                    converged, checked = self._compare_overlap(tasks[slot - 1], tasks[slot])
                if not converged:
                    raise ValueError(f"Tracking overlap did not converge for segment {slot}")
                stats[slot]["quality_replays"] = replayed
                stats[slot]["overlap_checked_frames"] = checked
            self._check_cancelled(cancel_event)
            if any(_identity(p) != identity for p, identity in identities.items()):
                raise ValueError("Source recording/index changed during backfill")
            frames = staging / "frames.npy"
            tracked = 0
            records = iter_frame_timestamp_records(index)
            with frames.open("xb", buffering=1 << 20) as stream:
                write_result_header(stream, count)
                ordinal = 0
                for task in tasks.values():
                    for row in iter_result_rows(
                        Path(task["output"]),
                        task["stop"] - task["warm_start"],
                    ):
                        if row["ordinal"] < task["start"]:
                            continue
                        self._check_cancelled(cancel_event)
                        rec = next(records)
                        if (
                            int(row["ordinal"]) != ordinal
                            or int(row["seq"]) != rec.seq_num
                            or int(row["host"]) != rec.t_host_mono_ns
                            or float(row["timestamp"]) != rec.timestamp_s
                        ):
                            raise ValueError("Backfill result differs from original index")
                        stream.write(row.tobytes())
                        tracked += int(row["detected"])
                        ordinal += 1
                if ordinal != count or next(records, None) is not None:
                    raise ValueError("Backfill result count mismatch")
                stream.flush()
                os.fsync(stream.fileno())
            # All worker outputs are closed. Only canonical files may be published.
            for path in staging.glob("attempt-*.npy"):
                path.unlink()
            result = {
                "schema": SCHEMA,
                "completed": True,
                "session_id": session_id,
                "camera_id": camera_id,
                "frame_count": count,
                "decoded_frames": count,
                "inferred_frames": count,
                "tracked_hand_frames": tracked,
                "no_hand_frames": count - tracked,
                "result_dir": str(output),
                "video_path": str(video),
                "frames_csv_path": str(index),
                "video_sha256": source_hashes[video],
                "index_sha256": source_hashes[index],
                "frames_sha256": file_sha256(frames),
                "workers_requested": self.workers,
                "worker_stats": stats,
                "warmup_frames": self.warmup_frames,
                "overlap_policy": {
                    "tail_frames": 12,
                    "detection_and_handedness": "exact",
                    "world_rms_m": 0.002,
                    "norm_rms": 0.002,
                    "on_nonconvergence": "replay_full_original_prefix_or_fail",
                },
                "elapsed_ms": (time.monotonic() - started) * 1000,
            }
            with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            # Validate the exact reader used by P4 before giving it ownership.
            for _ in iter_backfill_results(staging, session_id=session_id, camera_id=camera_id):
                self._check_cancelled(cancel_event)
            self._check_cancelled(cancel_event)
            if any(_identity(p) != identity for p, identity in identities.items()):
                raise ValueError("Source recording/index changed during result validation")
            if output.exists():
                raise FileExistsError(f"Backfill output appeared during run: {output}")
            (staging / "owner.json").unlink()
            os.rename(staging, output)
            self._owned_dirs.remove(staging)
            staging = None
            return result
        except BaseException:
            # Do not let a live writer outlast the directory owner.
            self._reap(list(self._workers), graceful=False)
            raise
        finally:
            if staging is not None and not self._workers:
                shutil.rmtree(staging)
                self._owned_dirs.remove(staging)
            self._lock.release()

    @staticmethod
    def _compare_overlap(left: dict[str, Any], right: dict[str, Any]) -> tuple[bool, int]:
        """Check convergence at the end of warmup, after discarded cold-start transients."""
        start = max(left["warm_start"], right["warm_start"], right["start"] - 12)
        stop = min(left["stop"], right["start"])
        if stop <= start:
            return False, 0
        a = iter_result_rows(Path(left["output"]), left["stop"] - left["warm_start"])
        b = iter_result_rows(Path(right["output"]), right["stop"] - right["warm_start"])
        try:
            pairs = zip(
                islice(a, start - left["warm_start"], stop - left["warm_start"]),
                islice(b, start - right["warm_start"], stop - right["warm_start"]),
                strict=True,
            )
            checked = 0
            for first, second in pairs:
                checked += 1
                if any(
                    first[key] != second[key]
                    for key in (
                        "ordinal",
                        "seq",
                        "host",
                        "timestamp",
                        "detected",
                        "hand",
                        "world_valid",
                        "norm_valid",
                    )
                ):
                    return False, checked
                if first["detected"]:
                    for key in ("world", "norm"):
                        rms = float(np.sqrt(np.mean((first[key] - second[key]) ** 2)))
                        if not math.isfinite(rms) or rms > 0.002:
                            return False, checked
            return checked == stop - start, checked
        finally:
            a.close()
            b.close()

    def _run_tasks(
        self,
        tasks: dict[int, dict[str, Any]],
        staging: Path,
        external: threading.Event | None,
    ) -> list[dict[str, Any]]:
        pending = set(tasks)
        attempts = dict.fromkeys(tasks, 0)
        last_seen = {}
        stats = []

        def dispatch(slot: int) -> None:
            worker = self._workers.get(slot)
            if worker is not None and not worker.process.is_alive():
                self._reap([slot], graceful=False)
                worker = None
            worker = worker or self._start_worker(slot)
            generation = tasks[slot].get("generation", 0)
            tasks[slot]["output"] = str(
                staging / f"attempt-{slot}-g{generation}-r{attempts[slot]}.npy",
            )
            # Wait for model initialization before sending, including on platforms
            # with small pipe buffers. Startup remains observable and cancellable.
            if worker.ready:
                worker.connection.send(tasks[slot])
            last_seen[slot] = time.monotonic()

        for slot in tasks:
            dispatch(slot)
        while pending:
            self._check_cancelled(external)
            objects = [
                obj
                for slot in pending
                for obj in (
                    self._workers[slot].connection,
                    self._workers[slot].process.sentinel,
                )
            ]
            ready = wait(objects, timeout=0.05)
            for slot in list(pending):
                worker = self._workers[slot]
                failure = None
                if worker.connection in ready:
                    try:
                        message = worker.connection.recv()
                    except (EOFError, OSError):
                        message = {"kind": "error", "error": "Worker pipe closed"}
                    last_seen[slot] = time.monotonic()
                    if message["kind"] == "ready":
                        worker.ready = True
                        worker.connection.send(tasks[slot])
                    if message["kind"] == "done":
                        if message["count"] != tasks[slot]["stop"] - tasks[slot]["start"]:
                            raise ValueError("Worker returned incomplete result count")
                        stats.append(
                            {
                                **message,
                                "slot": slot,
                                "retries": attempts[slot],
                                "start": tasks[slot]["start"],
                                "stop": tasks[slot]["stop"],
                            }
                        )
                        pending.remove(slot)
                        continue
                    if message["kind"] == "error":
                        if message.get("integrity"):
                            raise ValueError(message["error"])
                        failure = message["error"]
                if worker.process.sentinel in ready:
                    failure = f"Worker {worker.process.pid} exited before completion"
                if time.monotonic() - last_seen[slot] > self.stall_timeout_s:
                    failure = f"Worker {worker.process.pid} stalled"
                if failure is not None:
                    self._reap([slot], graceful=False)
                    if attempts[slot] >= self.max_retries:
                        raise RuntimeError(f"Offline segment {slot} failed: {failure}")
                    attempts[slot] += 1
                    dispatch(slot)
        return sorted(stats, key=lambda s: s["slot"])
