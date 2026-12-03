"""Serialized, resumable uploads for finalized EMG session bundles."""

from __future__ import annotations

import os
import re
import stat
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from emg_client.cloud.auth_client import ApiError, AuthClient
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger

DEFAULT_CHUNK_SIZE = 5 * 1024 * 1024
MAX_INGEST_POLL_INTERVAL = 10.0
TERMINAL_INGEST_STATES = {"succeeded", "completed", "failed", "error"}


class UploadFrozen(RuntimeError):
    """Raised when a caller requests an upload while collection is active."""


@dataclass(frozen=True, slots=True)
class UploadResult:
    session_id: str
    upload_id: str
    file_hash: str
    ingest_status: str | None
    experiment_id: int | None = None


class CollectionUploadGate:
    """Condition variable shared by the collector and the upload executor."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frozen = False

    @property
    def frozen(self) -> bool:
        with self._condition:
            return self._frozen

    def set_collection_active(self, active: bool) -> None:
        with self._condition:
            self._frozen = bool(active)
            if not self._frozen:
                self._condition.notify_all()

    def wait_until_open(self, timeout: float | None = None) -> bool:
        with self._condition:
            if timeout is None:
                while self._frozen:
                    self._condition.wait()
                return True
            deadline = time.monotonic() + timeout
            while self._frozen:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True


def _matches_record(record: LocalSessionRecord, path: Path, info: os.stat_result) -> bool:
    return (
        str(path) == record.bundle_path
        and info.st_size == record.size_bytes
        and info.st_mtime_ns == record.file_mtime_ns
        and bool(record.sha256)
    )


def _same_file(expected: os.stat_result, actual: os.stat_result) -> bool:
    return (
        os.path.samestat(expected, actual)
        and expected.st_size == actual.st_size
        and expected.st_mtime_ns == actual.st_mtime_ns
        and expected.st_ctime_ns == actual.st_ctime_ns
    )


def _platform_tags(tags: dict[str, str]) -> list[str]:
    """Map optional local key/value tags to the platform's flat tag contract.

    Source and session already have dedicated fields and are not duplicated as tags.
    Preserve local values; reject unsupported entries instead of silently stripping them.
    """
    values = list(dict.fromkeys(f"{key.strip()}.{value.strip()}" for key, value in tags.items()))
    if len(values) > 10:
        raise ValueError("平台标签最多10个，请减少本地标签后上传")
    for value in values:
        if len(value) > 50 or not re.fullmatch(r"[A-Za-z0-9_.\-\u3400-\u9fff]+", value):
            raise ValueError("平台标签需为50字以内的中文、字母、数字、下划线、短横线或点号")
    return values


class ResumableUploadWorker:
    """Perform one upload at a time and preserve progress in ``SessionLedger``."""

    def __init__(
        self,
        client: AuthClient,
        ledger: SessionLedger,
        *,
        gate: CollectionUploadGate | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        sleep: Callable[[float], None] | None = None,
        poll_interval: float = 1.0,
        max_polls: int = 300,
    ) -> None:
        self.client = client
        self.ledger = ledger
        self.gate = gate or CollectionUploadGate()
        self.chunk_size = max(64 * 1024, int(chunk_size))
        self._cancelled = threading.Event()
        self._sleep = sleep if sleep is not None else self._cancelled.wait
        self.poll_interval = max(0.0, poll_interval)
        self.max_polls = max(1, max_polls)

    def cancel(self) -> None:
        self._cancelled.set()

    def upload(self, requested: LocalSessionRecord) -> UploadResult:
        self._wait_until_open()
        path = Path(requested.bundle_path).resolve()
        record = self.ledger.sync_metadata(requested.session_id)
        if record is None or record.bundle_path != str(path):
            raise ValueError(f"Ledger bundle path changed before upload: {path}")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError(path)
        if not _matches_record(record, path, info):
            record = self.ledger.register_bundle(path, expected_session_id=requested.session_id)
            info = path.stat()
            if not _matches_record(record, path, info):
                raise RuntimeError(f"Bundle changed during upload preparation: {path}")
        size = info.st_size
        file_hash = record.sha256
        job = self.ledger.get_upload_job_for_session(record.session_id, file_hash=file_hash)
        job_id = (job or {}).get("job_id") or uuid.uuid4().hex
        upload_id = str(job.get("upload_id")) if job and job.get("upload_id") else None
        sent = int(job.get("bytes_sent", 0)) if upload_id else 0
        self.ledger.save_upload_job(
            job_id,
            record.session_id,
            status="uploading",
            upload_id=upload_id,
            file_hash=file_hash,
            bytes_sent=sent,
            total_bytes=size,
            error=None,
            matching_record=record,
        )
        try:
            progress = None
            if upload_id is not None:
                try:
                    progress = self._progress(upload_id)
                except ApiError as exc:
                    if exc.status_code != 404:
                        raise
                if (
                    progress is None
                    or progress.get("fileHash") not in (None, "", file_hash)
                    or progress.get("status") == "failed"
                ):
                    progress = None
                    upload_id = None
                    sent = 0
            if upload_id is None:
                upload_id, chunk_size, uploaded_chunks = self._init_upload(record, path)
                self.ledger.save_upload_job(
                    job_id,
                    record.session_id,
                    status="uploading",
                    upload_id=upload_id,
                    file_hash=file_hash,
                    bytes_sent=0,
                    total_bytes=size,
                    error=None,
                )
            else:
                chunk_size = int(progress.get("chunkSize") or self.chunk_size)
                uploaded_chunks = {int(item) for item in progress.get("uploadedChunks", [])}
            # Completion may clear the server's chunk indexes before ingest finishes.
            if progress is None or progress.get("status") != "completed":
                if chunk_size < 1:
                    raise ValueError(f"Invalid upload chunk size: {chunk_size}")
                total_chunks = (size + chunk_size - 1) // chunk_size
                sent = sum(
                    min(chunk_size, size - index * chunk_size)
                    for index in uploaded_chunks
                    if 0 <= index < total_chunks
                )
                with path.open("rb") as stream:
                    for index in range(total_chunks):
                        if index in uploaded_chunks:
                            continue
                        self._wait_until_open()
                        stream.seek(index * chunk_size)
                        expected_size = min(chunk_size, size - index * chunk_size)
                        body = stream.read(expected_size)
                        if len(body) != expected_size or not _same_file(
                            info, os.fstat(stream.fileno())
                        ):
                            raise RuntimeError(f"Bundle changed during upload: {path}")
                        self._put_chunk(upload_id, index, body)
                        sent += len(body)
                        self.ledger.save_upload_job(
                            job_id,
                            record.session_id,
                            status="uploading",
                            upload_id=upload_id,
                            file_hash=file_hash,
                            bytes_sent=sent,
                            total_bytes=size,
                            error=None,
                        )
                self._wait_until_open()
                if not _same_file(info, path.stat()):
                    raise RuntimeError(f"Bundle changed during upload: {path}")
                self._request_with_backoff(
                    "POST", f"/uploads/{upload_id}/complete", json={"expectedFileHash": file_hash}
                )
            sent = size
            if progress is None or self._ingest_status(progress) not in TERMINAL_INGEST_STATES:
                self.ledger.save_upload_job(
                    job_id, record.session_id, status="ingesting", upload_id=upload_id,
                    file_hash=file_hash, bytes_sent=size, total_bytes=size, error=None,
                )
                progress = self._wait_ingest(upload_id)
            status = self._ingest_status(progress)
            experiment_id = progress.get("experiment_id")
            succeeded = status in {"succeeded", "completed"}
            self.ledger.save_upload_job(
                job_id,
                record.session_id,
                status="completed" if succeeded else "failed",
                upload_id=upload_id,
                experiment_id=experiment_id,
                file_hash=file_hash,
                bytes_sent=size,
                total_bytes=size,
                error=progress.get("ingest_error_message"),
            )
            if succeeded:
                try:
                    unchanged = _same_file(info, path.stat())
                except OSError:
                    unchanged = False
                if unchanged and self.ledger.set_uploaded(
                    record.session_id, matching_record=record
                ) and experiment_id is not None:
                    self.ledger.upsert_cloud_mirror(
                        str(experiment_id),
                        0,
                        {
                            "session_id": record.session_id,
                            "experiment_id": experiment_id,
                            "upload_id": upload_id,
                            "source": "desktop",
                        },
                    )
            return UploadResult(record.session_id, upload_id, file_hash, status, experiment_id)
        except Exception as exc:
            paused = self._cancelled.is_set() or self.gate.frozen
            self.ledger.save_upload_job(
                job_id,
                record.session_id,
                status="paused" if paused else "failed",
                upload_id=(
                    None if isinstance(exc, ApiError) and exc.status_code == 422 else upload_id
                ),
                file_hash=file_hash,
                bytes_sent=sent,
                total_bytes=size,
                error=str(exc),
            )
            raise

    def _init_upload(self, record: LocalSessionRecord, path: Path) -> tuple[str, int, set[int]]:
        # The platform resumes by filename and byte size. Include the content hash so
        # same-sized replacements cannot pick up chunks from an older upload.
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", path.stem)[:186].replace("..", "_")
        payload = {
            "fileName": f"{stem}-{record.sha256}.zip",
            "fileSize": record.size_bytes,
            "mode": str(record.mode).upper(),
            "experimentName": record.display_name,
            "description": record.task,
            "tags": _platform_tags(record.tags),
            "source": "desktop",
            "fileFormat": "emg_session_bundle_v1",
            "bundleSchemaVersion": "1.0",
        }
        response = self._request_with_backoff("POST", "/uploads", json=payload)
        data = response.json()
        return (
            str(data["uploadId"]),
            int(data.get("chunkSize") or self.chunk_size),
            {int(item) for item in data.get("uploadedChunks", [])},
        )

    def _progress(self, upload_id: str) -> dict:
        return self._request_with_backoff("GET", f"/uploads/{upload_id}").json()

    def _put_chunk(self, upload_id: str, index: int, body: bytes) -> None:
        self._request_with_backoff(
            "PUT",
            f"/uploads/{upload_id}/chunks/{index}",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
        )

    @staticmethod
    def _ingest_status(progress: dict) -> str:
        return str(progress.get("ingest_status") or "").lower()

    def _wait_ingest(self, upload_id: str) -> dict:
        delay = max(self.poll_interval, 0.0)
        max_delay = max(delay, MAX_INGEST_POLL_INTERVAL)
        # Preserve the prior scheduled wait budget while issuing fewer requests.
        remaining = delay * (self.max_polls - 1)
        for attempt in range(self.max_polls):
            progress = self._progress(upload_id)
            if self._ingest_status(progress) in TERMINAL_INGEST_STATES:
                return progress
            if attempt + 1 == self.max_polls or (delay > 0 and remaining <= 0):
                break
            wait = min(delay, remaining)
            self._sleep(wait)
            remaining -= wait
            delay = min(delay * 2, max_delay)
        raise TimeoutError(f"Timed out waiting for ingest_status for upload {upload_id}")

    def _wait_until_open(self) -> None:
        self.gate.wait_until_open()
        if self._cancelled.is_set():
            raise CancelledError("Upload stopped during application shutdown")

    def _request_with_backoff(self, method: str, path: str, **kwargs):
        for attempt in range(5):
            self._wait_until_open()
            try:
                return self.client.request(method, path, **kwargs)
            except ApiError as exc:
                if exc.status_code != 429 or attempt == 4:
                    raise
                self._sleep(exc.retry_after if exc.retry_after is not None else min(2**attempt, 30))
        raise AssertionError("unreachable")


class CloudUploadManager:
    """GUI-facing single-worker coordinator with collection freeze semantics."""

    def __init__(
        self,
        client: AuthClient,
        ledger: SessionLedger,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.client = client
        self.ledger = ledger
        self.gate = CollectionUploadGate()
        self.worker = ResumableUploadWorker(client, ledger, gate=self.gate, chunk_size=chunk_size)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emg-upload")
        self._lock = threading.RLock()
        self._closed = False
        self._futures: set[Future[UploadResult]] = set()

    def set_collection_active(self, active: bool) -> None:
        with self._lock:
            if not self._closed:
                self.gate.set_collection_active(active)
        self.ledger.notify_changed(None)

    def submit_bundle(self, record: LocalSessionRecord) -> Future[UploadResult]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Upload manager is closed")
            if self.gate.frozen:
                raise UploadFrozen("Uploads are frozen while collection is active")
            future = self._executor.submit(self.worker.upload, record)
            self._futures.add(future)
            future.add_done_callback(self._upload_finished)
            return future

    def _upload_finished(self, future: Future[UploadResult]) -> None:
        with self._lock:
            self._futures.discard(future)
            if self._closed and not self._futures:
                self.ledger.close()

    def replay_url(self, experiment_id: int | str) -> str:
        origin = self.client.base_url.removesuffix("/api/v1").rstrip("/")
        return f"{origin}/replay/{experiment_id}"

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.worker.cancel()
            self.gate.set_collection_active(False)
            if not self._futures:
                self.ledger.close()
            self._executor.shutdown(wait=False, cancel_futures=True)
            self.client.close()


__all__ = [
    "CloudUploadManager",
    "CollectionUploadGate",
    "DEFAULT_CHUNK_SIZE",
    "ResumableUploadWorker",
    "TERMINAL_INGEST_STATES",
    "UploadFrozen",
    "UploadResult",
]
