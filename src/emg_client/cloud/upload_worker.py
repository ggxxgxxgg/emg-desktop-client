"""Serialized, resumable uploads for finalized EMG session bundles."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from emg_client.cloud.auth_client import ApiError, AuthClient
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger

DEFAULT_CHUNK_SIZE = 5 * 1024 * 1024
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


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 1.0,
        max_polls: int = 300,
    ) -> None:
        self.client = client
        self.ledger = ledger
        self.gate = gate or CollectionUploadGate()
        self.chunk_size = max(64 * 1024, int(chunk_size))
        self._sleep = sleep
        self.poll_interval = max(0.0, poll_interval)
        self.max_polls = max(1, max_polls)

    def upload(self, record: LocalSessionRecord) -> UploadResult:
        path = Path(record.bundle_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        file_hash = _file_hash(path)
        job = self.ledger.get_upload_job_for_session(record.session_id)
        if job and job.get("file_hash") and job["file_hash"] != file_hash:
            self.ledger.save_upload_job(
                job["job_id"],
                record.session_id,
                status="queued",
                upload_id=None,
                file_hash=file_hash,
                bytes_sent=0,
                total_bytes=path.stat().st_size,
                error=None,
            )
            job = None
        job_id = (job or {}).get("job_id") or uuid.uuid4().hex
        upload_id = str(job.get("upload_id")) if job and job.get("upload_id") else None
        self.ledger.save_upload_job(
            job_id,
            record.session_id,
            status="uploading",
            upload_id=upload_id,
            file_hash=file_hash,
            bytes_sent=int(job.get("bytes_sent", 0)) if job else 0,
            total_bytes=path.stat().st_size,
            error=None,
        )
        sent = int(job.get("bytes_sent", 0)) if job else 0
        try:
            if upload_id is None:
                upload_id, chunk_size, uploaded_chunks = self._init_upload(record, path)
                self.ledger.save_upload_job(
                    job_id,
                    record.session_id,
                    status="uploading",
                    upload_id=upload_id,
                    file_hash=file_hash,
                    bytes_sent=0,
                    total_bytes=path.stat().st_size,
                    error=None,
                )
            else:
                try:
                    progress = self._progress(upload_id)
                except ApiError as exc:
                    if exc.status_code != 404:
                        raise
                    upload_id, chunk_size, uploaded_chunks = self._init_upload(record, path)
                    self.ledger.save_upload_job(
                        job_id, record.session_id, status="uploading", upload_id=upload_id,
                        file_hash=file_hash, bytes_sent=0,
                        total_bytes=path.stat().st_size, error=None,
                    )
                else:
                    chunk_size = int(progress.get("chunkSize") or self.chunk_size)
                    uploaded_chunks = {int(item) for item in progress.get("uploadedChunks", [])}
            total_chunks = (path.stat().st_size + chunk_size - 1) // chunk_size
            sent = max(
                sent,
                sum(min(chunk_size, path.stat().st_size - i * chunk_size) for i in uploaded_chunks),
            )
            with path.open("rb") as stream:
                for index in range(total_chunks):
                    if index in uploaded_chunks:
                        continue
                    self.gate.wait_until_open()
                    stream.seek(index * chunk_size)
                    body = stream.read(chunk_size)
                    self._put_chunk(upload_id, index, body)
                    sent += len(body)
                    self.ledger.save_upload_job(
                        job_id,
                        record.session_id,
                        status="uploading",
                        upload_id=upload_id,
                        file_hash=file_hash,
                        bytes_sent=sent,
                        total_bytes=path.stat().st_size,
                        error=None,
                    )
            self.gate.wait_until_open()
            self.client.request(
                "POST", f"/uploads/{upload_id}/complete", json={"expectedFileHash": file_hash}
            )
            progress = self._wait_ingest(
                upload_id, job_id, record.session_id, file_hash, path.stat().st_size
            )
            status = str(progress.get("ingest_status") or progress.get("status") or "unknown")
            experiment_id = progress.get("experiment_id")
            self.ledger.save_upload_job(
                job_id,
                record.session_id,
                status="completed" if status not in {"failed", "error"} else "failed",
                upload_id=upload_id,
                experiment_id=experiment_id,
                file_hash=file_hash,
                bytes_sent=path.stat().st_size,
                total_bytes=path.stat().st_size,
                error=progress.get("ingest_error_message"),
            )
            if status not in {"failed", "error"}:
                self.ledger.set_uploaded(record.session_id, uploaded=True)
                if experiment_id is not None:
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
            self.ledger.save_upload_job(
                job_id,
                record.session_id,
                status="paused" if self.gate.frozen else "failed",
                upload_id=(
                    None if isinstance(exc, ApiError) and exc.status_code == 422 else upload_id
                ),
                file_hash=file_hash,
                bytes_sent=sent,
                total_bytes=path.stat().st_size,
                error=str(exc),
            )
            raise

    def _init_upload(self, record: LocalSessionRecord, path: Path) -> tuple[str, int, set[int]]:
        payload = {
            "fileName": path.name,
            "fileSize": path.stat().st_size,
            "mode": str(record.mode).upper(),
            "experimentName": record.session_id,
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

    def _wait_ingest(
        self,
        upload_id: str,
        job_id: str,
        session_id: str,
        file_hash: str,
        total_bytes: int,
    ) -> dict:
        progress: dict = {}
        for _ in range(self.max_polls):
            self.gate.wait_until_open()
            progress = self._progress(upload_id)
            status = str(progress.get("ingest_status") or "").lower()
            if status in TERMINAL_INGEST_STATES:
                return progress
            self.ledger.save_upload_job(
                job_id,
                session_id,
                status="ingesting",
                upload_id=upload_id,
                file_hash=file_hash,
                bytes_sent=total_bytes,
                total_bytes=total_bytes,
                error=None,
            )
            self._sleep(self.poll_interval)
        raise TimeoutError(f"Timed out waiting for ingest_status for upload {upload_id}")

    def _request_with_backoff(self, method: str, path: str, **kwargs):
        for attempt in range(5):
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

    def set_collection_active(self, active: bool) -> None:
        self.gate.set_collection_active(active)

    def submit_bundle(self, record: LocalSessionRecord) -> Future[UploadResult]:
        if self.gate.frozen:
            raise UploadFrozen("Uploads are frozen while collection is active")
        return self._executor.submit(self.worker.upload, record)

    def replay_url(self, experiment_id: int | str) -> str:
        origin = self.client.base_url.removesuffix("/api/v1").rstrip("/")
        return f"{origin}/replay/{experiment_id}"

    def shutdown(self) -> None:
        self.gate.set_collection_active(False)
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
