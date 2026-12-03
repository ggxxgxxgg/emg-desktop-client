"""Bundle identities, resumable progress and upload executor shutdown."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens
from emg_client.cloud.upload_worker import CloudUploadManager, ResumableUploadWorker
from emg_client.storage.sqlite_repo import SessionLedger
from tests.test_s013_cloud_integration import MemoryCredentials, _bundle


def _client(handler) -> AuthClient:
    client = AuthClient(
        "http://platform/api/v1",
        credentials=MemoryCredentials(),
        transport=httpx.MockTransport(handler),
    )
    client._tokens = AuthTokens("access", "refresh")
    return client


def _change_payload(path: Path) -> None:
    previous = path.stat()
    contents = {}
    with ZipFile(path) as old:
        for name in old.namelist():
            contents[name] = old.read(name)
    contents["payload.bin"] = b"y" * len(contents["payload.bin"])
    with ZipFile(path, "w") as updated:
        for name, body in contents.items():
            updated.writestr(name, body)
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + 2_000_000_000))
    assert path.stat().st_size == previous.st_size


@pytest.mark.parametrize("descriptor_ctime_offset", [0, 1_000_000_000])
def test_unchanged_bundle_reads_archive_once_and_bounds_ingest_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descriptor_ctime_offset: int,
) -> None:
    path = _bundle(tmp_path)
    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(path)
    fstat = os.fstat

    def descriptor_stat(fd):
        info = fstat(fd)
        if not os.path.samestat(info, path.stat()):
            return info
        fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
        fields["st_ctime_ns"] += descriptor_ctime_offset
        return SimpleNamespace(**fields)

    monkeypatch.setattr(os, "fstat", descriptor_stat)
    archive_opens = []
    original_open = Path.open

    def track_open(self, *args, **kwargs):
        if self == path:
            archive_opens.append(self)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    delays = []
    statuses = iter(["pending"] * 6 + ["succeeded"])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/uploads"):
            return httpx.Response(201, json={"uploadId": "one", "chunkSize": 65536})
        if request.url.path.endswith("/complete"):
            assert json.loads(request.content)["expectedFileHash"] == record.sha256
        if request.method == "GET":
            return httpx.Response(200, json={"ingest_status": next(statuses)})
        return httpx.Response(200, json={})

    client = _client(handler)
    try:
        outcome = ResumableUploadWorker(client, ledger, sleep=delays.append).upload(record)
        assert outcome.file_hash == record.sha256
        assert archive_opens == [path]
        assert delays == [1, 2, 4, 8, 10, 10]
    finally:
        client.close()
        ledger.close()


def test_changed_same_size_bundle_starts_new_server_job_and_resumes_only_its_chunks(
    tmp_path: Path,
) -> None:
    path = _bundle(tmp_path)
    ledger = SessionLedger(tmp_path)
    first_record = ledger.register_bundle(path)
    server_jobs = {}
    chunks = {}
    calls = []
    fail_first_put = {"remote-1", "remote-2"}

    def handler(request: httpx.Request) -> httpx.Response:
        segments = request.url.path.split("/")
        if request.url.path.endswith("/uploads"):
            payload = json.loads(request.content)
            key = payload["fileName"], payload["fileSize"]
            remote_id = server_jobs.setdefault(key, f"remote-{len(server_jobs) + 1}")
            uploaded = chunks.setdefault(remote_id, {})
            return httpx.Response(201, json={
                "uploadId": remote_id, "chunkSize": 65536, "uploadedChunks": list(uploaded),
            })
        remote_id = segments[4]
        uploaded = chunks[remote_id]
        if request.method == "PUT":
            index = int(segments[-1])
            calls.append((remote_id, index))
            if index == 1 and remote_id in fail_first_put:
                fail_first_put.remove(remote_id)
                return httpx.Response(500, json={})
            uploaded[index] = request.content
        elif request.url.path.endswith("/complete"):
            body = b"".join(uploaded[index] for index in sorted(uploaded))
            assert hashlib.sha256(body).hexdigest() == json.loads(
                request.content
            )["expectedFileHash"]
        elif request.method == "GET":
            if len(uploaded) == 3:
                return httpx.Response(200, json={"ingest_status": "succeeded"})
            return httpx.Response(200, json={"chunkSize": 65536, "uploadedChunks": list(uploaded)})
        return httpx.Response(200, json={})

    client = _client(handler)
    worker = ResumableUploadWorker(client, ledger, poll_interval=0)
    try:
        with pytest.raises(ApiError):
            worker.upload(first_record)
        first_job = ledger.get_upload_job_for_session(first_record.session_id)
        _change_payload(path)
        with pytest.raises(ApiError):
            worker.upload(first_record)
        result = worker.upload(first_record)
        assert result.upload_id == "remote-2"
        assert result.file_hash != first_record.sha256
        assert calls == [
            ("remote-1", 0), ("remote-1", 1), ("remote-2", 0), ("remote-2", 1),
            ("remote-2", 1), ("remote-2", 2),
        ]
        assert ledger.get_upload_job_for_session(
            first_record.session_id, file_hash=first_record.sha256,
        ) == first_job
        assert ledger.get_upload_job_for_session(first_record.session_id)["status"] == "completed"
        assert ledger.get_session(first_record.session_id).uploaded
    finally:
        client.close()
        ledger.close()


def test_ingest_completion_cannot_mark_a_replacement_bundle_uploaded(tmp_path: Path) -> None:
    path = _bundle(tmp_path)
    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/uploads"):
            return httpx.Response(201, json={"uploadId": "previous", "chunkSize": 65536})
        if request.method == "GET":
            _change_payload(path)
            ledger.register_bundle(path)
            return httpx.Response(200, json={"ingest_status": "succeeded", "experiment_id": 9})
        return httpx.Response(200, json={})

    client = _client(handler)
    try:
        result = ResumableUploadWorker(client, ledger).upload(record)
        assert result.experiment_id == 9
        updated = ledger.get_session(record.session_id)
        assert updated.sha256 != record.sha256
        assert not updated.uploaded
        assert not ledger.is_uploaded(path)
        # The historical job still carries the successful remote experiment mapping.
        assert ledger.get_cloud_mirror(record.session_id)["payload"] == {}
    finally:
        client.close()
        ledger.close()


def test_retry_after_ingest_timeout_skips_already_completed_transfer(tmp_path: Path) -> None:
    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(_bundle(tmp_path, size=24))
    calls = []
    states = iter(["pending", "succeeded"])

    def handler(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.removeprefix("/api/v1")
        calls.append((request.method, endpoint))
        if endpoint == "/uploads":
            return httpx.Response(201, json={"uploadId": "finished", "chunkSize": 65536})
        if request.method == "GET":
            return httpx.Response(200, json={
                "status": "completed", "fileHash": record.sha256, "uploadedChunks": [],
                "ingest_status": next(states),
            })
        return httpx.Response(200, json={})

    client = _client(handler)
    worker = ResumableUploadWorker(client, ledger, max_polls=1)
    try:
        with pytest.raises(TimeoutError):
            worker.upload(record)
        first_job = ledger.get_upload_job_for_session(record.session_id)
        assert first_job["bytes_sent"] == record.size_bytes
        assert first_job["upload_id"] == "finished"
        assert worker.upload(record).ingest_status == "succeeded"
        assert ledger.get_upload_job_for_session(record.session_id)["job_id"] == first_job["job_id"]
        assert calls == [
            ("POST", "/uploads"),
            ("PUT", "/uploads/finished/chunks/0"),
            ("POST", "/uploads/finished/complete"),
            ("GET", "/uploads/finished"),
            ("GET", "/uploads/finished"),
        ]
    finally:
        client.close()
        ledger.close()


def test_shutdown_closes_ledger_when_running_upload_exits(tmp_path: Path) -> None:
    ledger_closed = threading.Event()
    request_started = threading.Event()
    finish_request = threading.Event()

    class ObservedLedger(SessionLedger):
        def close(self):
            super().close()
            ledger_closed.set()

    ledger = ObservedLedger(tmp_path)
    record = ledger.register_bundle(_bundle(tmp_path))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        request_started.set()
        assert finish_request.wait(5)
        return httpx.Response(201, json={"uploadId": "running"})

    pending_path = tmp_path / "pending.zip"
    with ZipFile(pending_path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"session_id": "pending"}))
        archive.writestr("payload.bin", b"second")
    pending_record = ledger.register_bundle(pending_path)
    manager = CloudUploadManager(_client(handler), ledger, max_concurrent_uploads=1)
    active = manager.submit_bundle(record)
    pending = manager.submit_bundle(pending_record)
    try:
        assert request_started.wait(5)
        manager.shutdown()
        assert pending.cancelled()
        assert not ledger_closed.is_set()
        finish_request.set()
        with pytest.raises(CancelledError):
            active.result(timeout=5)
        assert ledger_closed.wait(5)
    finally:
        finish_request.set()
        manager.shutdown()
