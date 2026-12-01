"""Owned spawn pool for full-frame offline inference with bounded cancellation.

Only immutable recording paths and small completion messages cross process pipes.
Each worker decodes its own consecutive range and retains one VIDEO model between
jobs. Output uses unique attempt files and is published only after full validation.
"""

from __future__ import annotations

import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import islice
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

import cv2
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


_PREFETCH_MIN_FRAMES = 16


def _iter_job_frames(
    video: str | Path,
    index: str | Path,
    *,
    warm_start: int,
    stop: int,
    report_progress: Callable[[], None],
) -> Iterator[VisionFramePacket]:
    """Stream frames directly for tiny/raw jobs or overlap decode+RGB via a 2-buffer queue."""
    frame_span = stop - warm_start
    if frame_span <= _PREFETCH_MIN_FRAMES or Path(video).suffix == ".rawframes":
        yield from iter_recorded_video_frames(
            video,
            index,
            start_index=warm_start,
            stop_index=stop,
            on_progress=report_progress,
        )
        return

    sig = inspect.signature(iter_recorded_video_frames)
    supports_ring = "buffer_count" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    frame_queue: queue.Queue[VisionFramePacket | None] = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    errors: list[BaseException] = []

    def _producer() -> None:
        kwargs: dict[str, Any] = {"start_index": warm_start, "stop_index": stop}
        if supports_ring:
            kwargs["buffer_count"] = 2
        iterator = iter_recorded_video_frames(video, index, **kwargs)
        try:
            for pkt in iterator:
                if stop_event.is_set():
                    break
                item = pkt if supports_ring else replace(pkt, pixels=pkt.pixels.copy())
                while not stop_event.is_set():
                    try:
                        frame_queue.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            errors.append(exc)
        finally:
            close_fn = getattr(iterator, "close", None)
            if callable(close_fn):
                close_fn()
            while True:
                try:
                    frame_queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        break
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        pass

    producer = threading.Thread(
        target=_producer,
        name="P3-OfflineDecodePrefetch",
        daemon=True,
    )
    producer.start()
    try:
        while True:
            try:
                item = frame_queue.get(timeout=0.25)
            except queue.Empty:
                report_progress()
                continue
            if item is None:
                if errors:
                    raise errors[0]
                break
            yield item
    finally:
        stop_event.set()
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass
        producer.join(timeout=2.0)


_WORKER_ENV_DEFAULTS = {
    "OPENCV_FFMPEG_CAPTURE_OPTIONS": "threads;1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _worker_main(connection: Connection, factory: Callable[[], LandmarkDetectorBackend]) -> None:
    cv2.setNumThreads(1)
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
                        _iter_job_frames(
                            job["video"],
                            job["index"],
                            warm_start=job["warm_start"],
                            stop=job["stop"],
                            report_progress=report_progress,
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
        previous_env = {key: os.environ.get(key) for key in _WORKER_ENV_DEFAULTS}
        for key, value in _WORKER_ENV_DEFAULTS.items():
            os.environ.setdefault(key, value)
        try:
            process.start()
        except BaseException:
            parent.close()
            child.close()
            process.close()
            raise
        finally:
            for key, prev in previous_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev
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
            (None, 5.0 if graceful else 0.0),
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
            tasks = self._partition_tasks(count, effective, video, index)
            stats = self._run_and_verify_tasks(tasks, effective, staging, cancel_event)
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

    def _partition_tasks(
        self, count: int, effective: int, video: Path, index: Path
    ) -> dict[int, dict[str, Any]]:
        """Equalize inferred work when large enough; preserve equal splits for short inputs."""
        warmup = self.warmup_frames
        if effective == 1 or warmup == 0 or count < effective * (warmup + 24):
            bounds = [
                (slot * count // effective, (slot + 1) * count // effective)
                for slot in range(effective)
            ]
        else:
            target = (count + (effective - 1) * warmup) / effective
            first_stop = min(count - (effective - 1), max(warmup, round(target)))
            remaining = count - first_stop
            bounds = [(0, first_stop)]
            pos = first_stop
            for idx in range(1, effective):
                part = remaining // (effective - idx)
                remaining -= part
                bounds.append((pos, pos + part))
                pos += part
        return {
            slot: {
                "video": str(video),
                "index": str(index),
                "start": first,
                "stop": stop,
                "warm_start": max(0, first - warmup),
            }
            for slot, (first, stop) in enumerate(bounds)
        }

    def _run_and_verify_tasks(
        self,
        tasks: dict[int, dict[str, Any]],
        effective: int,
        staging: Path,
        external: threading.Event | None,
    ) -> list[dict[str, Any]]:
        """Run initial segments, compare left-to-right incrementally, and pipeline replays."""
        queued_segs = list(range(effective))
        attempts = dict.fromkeys(range(effective), 0)
        replayed = dict.fromkeys(range(effective), False)
        completed_segs: set[int] = set()
        stats: dict[int, dict[str, Any]] = {}
        busy_seg: dict[int, int | None] = {}
        last_seen: dict[int, float] = {}
        accepted_up_to = -1

        for wslot in range(effective):
            worker = self._workers.get(wslot)
            if worker is not None and not worker.process.is_alive():
                self._reap([wslot], graceful=False)
                worker = None
            if worker is None:
                worker = self._start_worker(wslot)
            busy_seg[wslot] = None
            last_seen[wslot] = time.monotonic()

        def pick_worker(seg: int) -> int | None:
            if busy_seg.get(seg) is None and seg in self._workers:
                return seg
            generation = tasks[seg].get("generation", 0)
            forbidden_pid = (
                stats[seg - 1]["pid"]
                if generation > 0 and seg > 0 and (seg - 1) in stats and effective > 1
                else None
            )
            fallback = None
            for wslot in range(effective):
                if busy_seg.get(wslot) is None:
                    pid = self._workers[wslot].process.pid
                    if pid != forbidden_pid:
                        return wslot
                    fallback = wslot
            return fallback

        def dispatch_pending() -> None:
            while queued_segs:
                seg = queued_segs[0]
                wslot = pick_worker(seg)
                if wslot is None:
                    break
                queued_segs.pop(0)
                worker = self._workers[wslot]
                generation = tasks[seg].get("generation", 0)
                tasks[seg]["output"] = str(
                    staging / f"attempt-{seg}-g{generation}-r{attempts[seg]}.npy",
                )
                busy_seg[wslot] = seg
                # Wait for model initialization before sending, including on platforms
                # with small pipe buffers. Startup remains observable and cancellable.
                if worker.ready:
                    worker.connection.send(tasks[seg])
                last_seen[wslot] = time.monotonic()

        dispatch_pending()
        while accepted_up_to < effective - 1:
            self._check_cancelled(external)
            active_slots = [
                wslot
                for wslot in range(effective)
                if not self._workers[wslot].ready or busy_seg[wslot] is not None
            ]
            objects = [
                obj
                for wslot in active_slots
                for obj in (
                    self._workers[wslot].connection,
                    self._workers[wslot].process.sentinel,
                )
            ]
            ready = wait(objects, timeout=0.05) if objects else []
            for wslot in active_slots:
                worker = self._workers[wslot]
                failure = None
                if worker.connection in ready:
                    try:
                        message = worker.connection.recv()
                    except (EOFError, OSError):
                        message = {"kind": "error", "error": "Worker pipe closed"}
                    last_seen[wslot] = time.monotonic()
                    if message["kind"] == "ready":
                        worker.ready = True
                        if busy_seg[wslot] is not None:
                            worker.connection.send(tasks[busy_seg[wslot]])
                    if message["kind"] == "done":
                        seg = busy_seg[wslot]
                        expected = (
                            tasks[seg]["stop"] - tasks[seg]["start"]
                            if seg is not None
                            else -1
                        )
                        if seg is None or message["count"] != expected:
                            raise ValueError("Worker returned incomplete result count")
                        busy_seg[wslot] = None
                        stats[seg] = {
                            **message,
                            "slot": seg,
                            "retries": attempts[seg],
                            "start": tasks[seg]["start"],
                            "stop": tasks[seg]["stop"],
                        }
                        if seg > 0:
                            stats[seg]["quality_replays"] = int(replayed[seg])
                        completed_segs.add(seg)
                        continue
                    if message["kind"] == "error":
                        if message.get("integrity"):
                            raise ValueError(message["error"])
                        failure = message["error"]
                if worker.process.sentinel in ready:
                    failure = f"Worker {worker.process.pid} exited before completion"
                if time.monotonic() - last_seen[wslot] > self.stall_timeout_s:
                    failure = f"Worker {worker.process.pid} stalled"
                if failure is not None:
                    seg = busy_seg[wslot]
                    self._reap([wslot], graceful=False)
                    busy_seg[wslot] = None
                    if seg is None or attempts[seg] >= self.max_retries:
                        label = seg if seg is not None else wslot
                        raise RuntimeError(f"Offline segment {label} failed: {failure}")
                    attempts[seg] += 1
                    self._start_worker(wslot)
                    last_seen[wslot] = time.monotonic()
                    queued_segs.insert(0, seg)

            while (accepted_up_to + 1) in completed_segs:
                nxt = accepted_up_to + 1
                if nxt == 0:
                    accepted_up_to = 0
                    continue
                self._check_cancelled(external)
                converged, checked = self._compare_overlap(tasks[nxt - 1], tasks[nxt])
                stats[nxt]["overlap_checked_frames"] = checked
                stats[nxt]["quality_replays"] = int(replayed[nxt])
                if converged:
                    accepted_up_to = nxt
                    continue
                if replayed[nxt]:
                    raise ValueError(f"Tracking overlap did not converge for segment {nxt}")
                replayed[nxt] = True
                completed_segs.remove(nxt)
                tasks[nxt]["warm_start"] = 0
                tasks[nxt]["generation"] = 1
                attempts[nxt] = 0
                queued_segs.insert(0, nxt)
                break

            dispatch_pending()
        return [stats[slot] for slot in range(effective)]
