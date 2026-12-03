"""S015: deterministic concurrent uploads, identity, freeze and shutdown contracts."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens
from emg_client.cloud.upload_worker import CloudUploadManager, ResumableUploadWorker, UploadFrozen
from emg_client.config.models import AppConfig, CloudPlatformConfig, ConfigValidationError
from emg_client.storage.sqlite_repo import SessionLedger
from tests.test_s013_cloud_integration import MemoryCredentials


def record(ledger, sid, size=140_000):
    path = ledger.data_root_dir / f"{sid}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"session_id": sid, "mode": "continuous"}))
        archive.writestr("quality.json", "{}")
        archive.writestr("payload.bin", bytes([len(sid) % 256]) * size)
    return ledger.register_bundle(path)


class Server:
    def __init__(self):
        self.condition = threading.Condition()
        self.calls = []
        self.init_release = {}
        self.chunk_release = {}
        self.fail_init = set()
        self.chunks = {}
        self.completed = set()
        self.closed = threading.Event()

    def wait_for(self, predicate):
        with self.condition:
            assert self.condition.wait_for(lambda: predicate(self.calls), timeout=5), self.calls

    def __call__(self, request):
        path = request.url.path.removeprefix("/api/v1")
        if path == "/uploads":
            sid = json.loads(request.content)["fileName"].rsplit("-", 1)[0]
        else:
            sid = path.split("/")[2]
        with self.condition:
            self.calls.append((request.method, path, sid))
            self.condition.notify_all()
        if path == "/uploads":
            if sid in self.init_release:
                assert self.init_release[sid].wait(5)
            if sid in self.fail_init:
                return httpx.Response(500, json={"detail": "init failed"})
            return httpx.Response(201, json={"uploadId": sid, "chunkSize": 65536})
        if request.method == "PUT":
            if sid in self.chunk_release:
                assert self.chunk_release[sid].wait(5)
            with self.condition:
                self.chunks.setdefault(sid, {})[int(path.split("/")[-1])] = request.content
        elif path.endswith("/complete"):
            body = b"".join(data for _, data in sorted(self.chunks[sid].items()))
            assert (
                hashlib.sha256(body).hexdigest() == json.loads(request.content)["expectedFileHash"]
            )
            self.completed.add(sid)
        elif request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "chunkSize": 65536,
                    "uploadedChunks": list(self.chunks.get(sid, {})),
                    "ingest_status": "succeeded" if sid in self.completed else "pending",
                    "experiment_id": int(sid.removeprefix("s")) + 100,
                },
            )
        return httpx.Response(200, json={})

    def release_all(self):
        for event in (*self.init_release.values(), *self.chunk_release.values()):
            event.set()


@contextmanager
def manager_at(tmp_path, server, **kwargs):
    ledger = SessionLedger(tmp_path)

    class Transport(httpx.MockTransport):
        def close(self):
            server.closed.set()
            super().close()

    client = AuthClient(
        "http://platform", credentials=MemoryCredentials(), transport=Transport(server)
    )
    client._tokens = AuthTokens("old", "refresh")
    manager = CloudUploadManager(client, ledger, **kwargs)
    try:
        yield manager
    finally:
        server.release_all()
        manager.shutdown()
        assert manager.wait_closed(5)


@pytest.mark.parametrize("value", [0, 11, -1, True, False, 5.0, "5", None])
def test_concurrency_strict_validation(value):
    with pytest.raises(ConfigValidationError):
        CloudPlatformConfig(max_concurrent_uploads=value).validate()
    with pytest.raises(ValueError):
        CloudUploadManager._validate_limit(value)


@pytest.mark.parametrize("value", [1, 5, 10])
def test_config_round_trip_and_old_default(value):
    assert AppConfig.from_dict({"cloud": {}}).cloud.max_concurrent_uploads == 5
    config = AppConfig.from_dict({"cloud": {"max_concurrent_uploads": value}})
    assert AppConfig.from_dict(config.to_dict()).cloud.max_concurrent_uploads == value


@pytest.mark.parametrize("limit", [1, 5, 10])
def test_real_inflight_limit_and_sqlite_progress_isolation(tmp_path, limit):
    server = Server()
    release = threading.Event()
    server.init_release = {f"s{i}": release for i in range(13)}
    with manager_at(
        tmp_path, server, **({} if limit == 5 else {"max_concurrent_uploads": limit})
    ) as m:
        records = [record(m.ledger, f"s{i}") for i in range(13)]
        batch = m.submit_bundles(records)
        server.wait_for(lambda calls: len(calls) == limit)
        assert len(m.active_session_ids) == 13
        snapshots = m.task_snapshots()
        assert sum(s.status == "uploading" for s in snapshots) == limit
        assert sum(s.status == "queued" for s in snapshots) == 13 - limit
        # Network waits hold neither the scheduling lock nor SQLite's transaction.
        with m.ledger._connect() as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        release.set()
        for entry in batch.accepted:
            assert entry.future.result(10).session_id == entry.session_id
        assert not m.active_session_ids
        assert all(s.status == "completed" for s in m.task_snapshots())
        for item in records:
            job = m.ledger.get_upload_job_for_session(item.session_id)
            assert job["upload_id"] == item.session_id
            assert job["bytes_sent"] == job["total_bytes"] == item.size_bytes
            assert job["status"] == "completed"
            assert m.ledger.get_session(item.session_id).uploaded


def test_resize_grows_immediately_and_shrinks_after_running_tasks(tmp_path):
    server = Server()
    server.init_release = {f"s{i}": threading.Event() for i in range(6)}
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as m:
        batch = m.submit_bundles(record(m.ledger, f"s{i}") for i in range(6))
        server.wait_for(lambda calls: len(calls) == 1)
        m.set_max_concurrent_uploads(5)
        server.wait_for(lambda calls: len(calls) == 5)
        m.set_max_concurrent_uploads(1)
        for i in range(4):
            server.init_release[f"s{i}"].set()
            batch.accepted[i].future.result(5)
        assert not any(sid == "s5" for _, _, sid in server.calls)
        server.init_release["s4"].set()
        server.wait_for(lambda calls: any(sid == "s5" for _, _, sid in calls))
        server.release_all()
        for entry in batch.accepted:
            entry.future.result(5)


def test_atomic_dedup_uploaded_skips_and_failed_retry(tmp_path):
    server = Server()
    server.init_release["s1"] = threading.Event()
    server.fail_init.add("s2")
    with manager_at(tmp_path, server) as m:
        r1, r2, r3 = [record(m.ledger, f"s{i}") for i in range(1, 4)]
        m.ledger.set_uploaded("s3")
        barrier = threading.Barrier(4)

        def submit():
            barrier.wait(5)
            return m.submit_bundles([r1, r1, r3])

        with ThreadPoolExecutor(max_workers=4) as pool:
            batches = list(pool.map(lambda _: submit(), range(4)))
        assert sum(len(b.accepted) for b in batches) == 1
        assert sum(s.reason == "uploaded" for b in batches for s in b.skipped) == 4
        active = next(b.accepted[0].future for b in batches if b.accepted)
        assert m.submit_bundle(r1) is active
        failed = m.submit_bundle(r2)
        with pytest.raises(ApiError):
            failed.result(5)
        assert "s1" in m.active_session_ids
        server.fail_init.clear()
        assert m.submit_bundle(r2).result(5).session_id == "s2"
        server.release_all()
        active.result(5)
        assert sum(path == "/uploads" and sid == "s1" for _, path, sid in server.calls) == 1


def test_queued_cancel_releases_edit_lock_and_notifies_wait(tmp_path):
    server = Server()
    server.init_release["s1"] = threading.Event()
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as m:
        first, pending = [record(m.ledger, f"s{i}") for i in (1, 2)]
        active = m.submit_bundle(first)
        queued = m.submit_bundle(pending)
        with pytest.raises(RuntimeError, match="正在上传"):
            m.ledger.update_session_metadata("s2", notes="blocked")
        with pytest.raises(RuntimeError, match="正在上传"):
            m.ledger.delete_session("s2")
        assert queued.cancel()
        assert wait([queued], timeout=1).done == {queued}
        assert "s2" not in m.active_session_ids
        assert m.ledger.get_upload_job_for_session("s2")["status"] == "paused"
        m.ledger.update_session_metadata("s2", notes="allowed")
        m.ledger.sync_metadata("s2")
        server.release_all()
        active.result(5)
        assert m.submit_bundle(pending).result(5).session_id == "s2"


def test_freeze_all_resume_and_cancel_one_without_unfreezing(tmp_path, monkeypatch):
    server = Server()
    release = threading.Event()
    server.init_release = {"s1": release, "s2": release}
    with manager_at(tmp_path, server) as m:
        batch = m.submit_bundles(record(m.ledger, f"s{i}") for i in (1, 2))
        server.wait_for(lambda calls: len(calls) == 2)
        frozen_wait = threading.Event()
        original = m.gate.wait_until_open

        def gate_wait(timeout=None):
            if m.gate.frozen:
                frozen_wait.set()
            return original(timeout)

        monkeypatch.setattr(m.gate, "wait_until_open", gate_wait)
        m.set_collection_active(True)
        release.set()
        assert frozen_wait.wait(5)
        with pytest.raises(UploadFrozen):
            m.submit_bundles([])
        assert all(s.status == "paused" and s.active for s in m.task_snapshots())
        assert m.cancel("s1")
        with pytest.raises(CancelledError):
            batch.accepted[0].future.result(2)
        assert not batch.accepted[1].future.done()
        assert m.gate.frozen
        assert len(server.calls) == 2
        m.set_collection_active(False)
        batch.accepted[1].future.result(5)
        assert m.submit_bundle(m.ledger.get_session("s1")).result(5).session_id == "s1"


def test_shutdown_waits_for_all_inflight_requests_before_closing_resources(tmp_path):
    server = Server()
    server.init_release = {"s1": threading.Event(), "s2": threading.Event()}
    with manager_at(tmp_path, server, max_concurrent_uploads=2) as m:
        batch = m.submit_bundles(record(m.ledger, f"s{i}") for i in (1, 2, 3))
        server.wait_for(lambda calls: len(calls) == 2)
        m.set_collection_active(True)
        m.shutdown()
        with pytest.raises(RuntimeError, match="closed"):
            m.submit_bundles([])
        assert batch.accepted[2].future.cancelled()
        assert not server.closed.is_set()
        assert not m.ledger._closed
        server.init_release["s1"].set()
        with pytest.raises(CancelledError):
            batch.accepted[0].future.result(5)
        assert not server.closed.is_set()
        assert not m.ledger._closed
        server.init_release["s2"].set()
        with pytest.raises(CancelledError):
            batch.accepted[1].future.result(5)
        assert m.wait_closed(5)
        assert server.closed.is_set() and m.ledger._closed


def test_parallel_401_refreshes_once_for_entire_batch(tmp_path):
    server = Server()
    barrier = threading.Barrier(5)
    refreshes = []
    client = None

    def handler(request):
        if request.url.path.endswith("/auth/refresh"):
            refreshes.append(request)
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "rotated"})
        if request.headers["Authorization"] == "Bearer old":
            barrier.wait(5)
            return httpx.Response(401, json={})
        return server(request)

    with manager_at(tmp_path, server) as m:
        client = m.client
        client._transport = httpx.MockTransport(handler)
        batch = m.submit_bundles(record(m.ledger, f"s{i}") for i in range(5))
        for entry in batch.accepted:
            entry.future.result(10)
        assert len(refreshes) == 1
        assert client.access_token == "new"


@pytest.mark.parametrize("endpoint", ["/uploads", "/uploads/s1/chunks/0"])
def test_retry_after_and_freeze_cover_initialization_and_chunks(tmp_path, endpoint):
    server = Server()
    delays = []
    throttled = False
    ledger = SessionLedger(tmp_path)
    item = record(ledger, "s1")

    def handler(request):
        nonlocal throttled
        if request.url.path == "/api/v1" + endpoint and not throttled:
            throttled = True
            return httpx.Response(429, headers={"Retry-After": "2.5"})
        return server(request)

    client = AuthClient(
        "http://platform", credentials=MemoryCredentials(), transport=httpx.MockTransport(handler)
    )
    try:
        worker = ResumableUploadWorker(client, ledger, sleep=delays.append)
        assert worker.upload(item).ingest_status == "succeeded"
        assert delays == [2.5]
    finally:
        client.close()
        ledger.close()


def test_retry_after_http_date_and_invalid_values():
    future = datetime.now(UTC) + timedelta(seconds=60)
    result = AuthClient._error(
        httpx.Response(429, headers={"Retry-After": format_datetime(future)})
    )
    assert 58 <= result.retry_after <= 60
    for value in ["nan", "inf", "garbage"]:
        assert (
            AuthClient._error(httpx.Response(429, headers={"Retry-After": value})).retry_after
            is None
        )
    assert AuthClient._error(httpx.Response(429, headers={"Retry-After": "-1"})).retry_after == 0


def test_account_switch_between_requests_fails_old_active_and_queued_tasks(tmp_path):
    server = Server()
    changed = threading.Event()
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as m:

        def handler(request):
            if request.url.path.endswith("/auth/login"):
                return httpx.Response(200, json={"access_token": "other", "refresh_token": "other"})
            assert request.headers["Authorization"] == "Bearer old"
            return server(request)

        m.client._transport = httpx.MockTransport(handler)

        def on_progress(sid):
            if sid == "s1" and not changed.is_set():
                job = m.ledger.get_upload_job_for_session(sid)
                if job and job["bytes_sent"]:
                    changed.set()
                    m.client.login("another", "password")

        m.ledger.subscribe_changes(on_progress)
        batch = m.submit_bundles(record(m.ledger, f"s{i}") for i in (1, 2))
        for entry in batch.accepted:
            with pytest.raises(ApiError) as caught:
                entry.future.result(5)
            assert caught.value.code == "SESSION_CHANGED"
        assert changed.is_set()
        assert not any(sid == "s2" for _, _, sid in server.calls)
        assert not any(path.endswith("/complete") for _, path, _ in server.calls)


def test_preparation_failure_releases_reservation_and_other_task_completes(tmp_path):
    server = Server()
    with manager_at(tmp_path, server) as m:
        one, two = [record(m.ledger, f"s{i}") for i in (1, 2)]
        Path(one.bundle_path).unlink()
        batch = m.submit_bundles([one, two])
        with pytest.raises(FileNotFoundError):
            batch.accepted[0].future.result(5)
        batch.accepted[1].future.result(5)
        assert not m.active_session_ids
        assert m.ledger.get_upload_job_for_session("s1")["status"] == "failed"


def test_http_failure_during_freeze_remains_failure_in_both_views(tmp_path):
    server = Server()
    server.init_release["s1"] = threading.Event()
    server.fail_init.add("s1")
    with manager_at(tmp_path, server) as m:
        future = m.submit_bundle(record(m.ledger, "s1"))
        server.wait_for(lambda calls: len(calls) == 1)
        m.set_collection_active(True)
        server.release_all()
        with pytest.raises(ApiError):
            future.result(5)
        assert m.task_snapshots()[0].status == "failed"
        assert m.ledger.get_upload_job_for_session("s1")["status"] == "failed"


def test_refresh_follower_can_cancel_while_leader_is_frozen(tmp_path, monkeypatch):
    server = Server()
    with manager_at(tmp_path, server) as m:
        leader = ResumableUploadWorker(m.client, m.ledger, gate=m.gate)
        follower = ResumableUploadWorker(m.client, m.ledger, gate=m.gate)
        leader_waiting = threading.Event()
        follower_waiting = threading.Event()
        original_wait = m.client._refresh_lock.wait

        def condition_wait(timeout=None):
            follower_waiting.set()
            return original_wait(timeout)

        monkeypatch.setattr(m.client._refresh_lock, "wait", condition_wait)

        def before_leader():
            leader_waiting.set()
            leader._wait_until_open()

        m.set_collection_active(True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(m.client.refresh, before_send=before_leader)
            assert leader_waiting.wait(5)
            second = pool.submit(m.client.refresh, before_send=follower._wait_until_open)
            try:
                assert follower_waiting.wait(5)
                follower.cancel()
                with pytest.raises(CancelledError):
                    second.result(1)
                assert not first.done()
                assert m.gate.frozen
            finally:
                leader.cancel()
                follower.cancel()
                m.set_collection_active(False)


@pytest.mark.parametrize("freeze_at", ["unauthorized", "refresh"])
def test_auth_refresh_and_retry_respect_collection_freeze(tmp_path, monkeypatch, freeze_at):
    server = Server()
    frozen_wait = threading.Event()
    refreshes = []
    old_attempts = []
    with manager_at(tmp_path, server) as m:
        original = m.gate.wait_until_open

        def gate_wait(timeout=None):
            if m.gate.frozen:
                frozen_wait.set()
            return original(timeout)

        monkeypatch.setattr(m.gate, "wait_until_open", gate_wait)

        def handler(request):
            if request.url.path.endswith("/auth/refresh"):
                refreshes.append(request)
                if freeze_at == "refresh":
                    m.set_collection_active(True)
                return httpx.Response(200, json={"access_token": "new", "refresh_token": "new"})
            if request.headers["Authorization"] == "Bearer old":
                old_attempts.append(request)
                if freeze_at == "unauthorized":
                    m.set_collection_active(True)
                return httpx.Response(401, json={})
            return server(request)

        m.client._transport = httpx.MockTransport(handler)
        future = m.submit_bundle(record(m.ledger, "s1"))
        assert frozen_wait.wait(5)
        assert len(old_attempts) == 1
        assert len(refreshes) == (1 if freeze_at == "refresh" else 0)
        assert not server.calls
        assert not future.done()
        m.set_collection_active(False)
        assert future.result(5).ingest_status == "succeeded"
        assert len(refreshes) == 1


@pytest.mark.parametrize("cancel", [True, False])
def test_backoff_is_cancellable_and_retry_cannot_bypass_freeze(tmp_path, monkeypatch, cancel):
    ledger = SessionLedger(tmp_path)
    item = record(ledger, "s1")
    server = Server()
    backoff = threading.Event()
    release = threading.Event()
    frozen_wait = threading.Event()
    attempts = []
    delays = []

    def handler(request):
        if request.url.path.endswith("/uploads"):
            attempts.append(request)
            if len(attempts) == 1:
                return httpx.Response(429, headers={"Retry-After": "60"})
        return server(request)

    client = AuthClient(
        "http://platform", credentials=MemoryCredentials(), transport=httpx.MockTransport(handler)
    )
    worker = ResumableUploadWorker(client, ledger)
    original = worker.gate.wait_until_open

    def gate_wait(timeout=None):
        if worker.gate.frozen:
            frozen_wait.set()
        return original(timeout)

    monkeypatch.setattr(worker.gate, "wait_until_open", gate_wait)

    def delay(seconds):
        delays.append(seconds)
        backoff.set()
        if cancel:
            worker._wait_delay(seconds)
        else:
            assert release.wait(5)

    worker._sleep = delay
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker.upload, item)
            try:
                assert backoff.wait(5)
                worker.gate.set_collection_active(True)
                if cancel:
                    worker.cancel()
                    with pytest.raises(CancelledError):
                        future.result(1)
                else:
                    release.set()
                    assert frozen_wait.wait(5)
                    assert len(attempts) == 1
                    worker.gate.set_collection_active(False)
                    assert future.result(5).ingest_status == "succeeded"
                assert delays == [60]
            finally:
                worker.cancel()
                release.set()
                worker.gate.set_collection_active(False)
    finally:
        client.close()
        ledger.close()


def test_init_throttle_uses_bounded_exponential_fallback(tmp_path):
    ledger = SessionLedger(tmp_path)
    item = record(ledger, "s1")
    attempts, delays = [], []

    def handler(request):
        attempts.append(request)
        return httpx.Response(429)

    client = AuthClient(
        "http://platform", credentials=MemoryCredentials(), transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ApiError) as error:
            ResumableUploadWorker(client, ledger, sleep=delays.append).upload(item)
        assert error.value.status_code == 429
        assert len(attempts) == 5
        assert delays == [1, 2, 4, 8]
    finally:
        client.close()
        ledger.close()


def test_manager_resumes_only_unacknowledged_chunks_after_cancel(tmp_path):
    server = Server()
    cancelled = threading.Event()
    with manager_at(tmp_path, server) as m:
        item = record(m.ledger, "s1")

        def progress(sid):
            if sid != "s1" or cancelled.is_set():
                return
            job = m.ledger.get_upload_job_for_session(sid)
            if job and job["bytes_sent"]:
                cancelled.set()
                m.cancel(sid)

        unsubscribe = m.ledger.subscribe_changes(progress)
        with pytest.raises(CancelledError):
            m.submit_bundle(item).result(5)
        unsubscribe()
        assert m.ledger.get_upload_job_for_session("s1")["bytes_sent"] == 65536
        assert m.submit_bundle(item).result(5).file_hash == item.sha256
        assert [path for method, path, _ in server.calls if method == "PUT"] == [
            "/uploads/s1/chunks/0",
            "/uploads/s1/chunks/1",
            "/uploads/s1/chunks/2",
        ]
        assert sum(path == "/uploads" for _, path, _ in server.calls) == 1


def test_manager_uploads_latest_metadata_from_stale_record(tmp_path, monkeypatch):
    server = Server()
    names = []
    with manager_at(tmp_path, server) as m:
        item = record(m.ledger, "s1")
        monkeypatch.setattr(m.ledger, "_queue_metadata_sync", lambda _: None)
        m.ledger.update_session_metadata("s1", experiment_name="最新实验", notes="最新备注")

        def handler(request):
            if request.url.path.endswith("/uploads"):
                names.append(json.loads(request.content)["experimentName"])
            return server(request)

        m.client._transport = httpx.MockTransport(handler)
        result = m.submit_bundle(item).result(5)
        assert names == ["最新实验"]
        assert result.file_hash != item.sha256
        assert m.ledger.get_session("s1").uploaded
        with ZipFile(item.bundle_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["experiment_name"] == "最新实验"
        assert manifest["notes"] == "最新备注"


@pytest.mark.parametrize("success", [True, False])
def test_ingest_state_is_visible_and_completion_is_terminal(tmp_path, success):
    server = Server()
    started, release = threading.Event(), threading.Event()
    with manager_at(tmp_path, server) as m:

        def handler(request):
            if request.method == "GET":
                started.set()
                assert release.wait(5)
                return httpx.Response(
                    200,
                    json={
                        "ingest_status": "succeeded" if success else "failed",
                        "ingest_error_message": None if success else "转换失败",
                    },
                )
            return server(request)

        m.client._transport = httpx.MockTransport(handler)
        future = m.submit_bundle(record(m.ledger, "s1"))
        try:
            assert started.wait(5)
            snapshot = m.task_snapshots()[0]
            assert snapshot.status == "ingesting" and snapshot.active
            assert snapshot.bytes_sent == snapshot.total_bytes
        finally:
            release.set()
        future.result(5)
        snapshot = m.task_snapshots()[0]
        assert snapshot.status == ("completed" if success else "failed")
        assert not snapshot.active
        assert m.ledger.get_session("s1").uploaded == success


def test_shutdown_wakes_tasks_blocked_in_collection_gate(tmp_path, monkeypatch):
    server = Server()
    server.init_release["s1"] = threading.Event()
    waiting = threading.Event()
    with manager_at(tmp_path, server) as m:
        original = m.gate.wait_until_open

        def gate_wait(timeout=None):
            if m.gate.frozen:
                waiting.set()
            return original(timeout)

        monkeypatch.setattr(m.gate, "wait_until_open", gate_wait)
        future = m.submit_bundle(record(m.ledger, "s1"))
        server.wait_for(lambda calls: len(calls) == 1)
        m.set_collection_active(True)
        server.release_all()
        assert waiting.wait(5)
        m.shutdown()
        with pytest.raises(CancelledError):
            future.result(1)
        assert m.wait_closed(5)
        assert len(server.calls) == 1


def test_lazy_http_pool_has_upload_and_metadata_capacity(monkeypatch):
    # Observe constructor arguments without reaching any remote service.
    original, limits = httpx.Client, []

    def construct(**kwargs):
        limits.append(kwargs["limits"])
        return original(**kwargs)

    monkeypatch.setattr(httpx, "Client", construct)
    client = AuthClient(
        "http://platform",
        credentials=MemoryCredentials(),
        transport=httpx.MockTransport(lambda _: httpx.Response(200)),
    )
    assert client._http is None
    try:
        client.request("GET", "/probe")
        assert client._http is not None
        assert limits[0].max_connections >= 12
        assert limits[0].max_keepalive_connections >= 10
    finally:
        client.close()


def test_queued_retry_retains_acknowledged_progress_in_snapshots(tmp_path):
    server = Server()
    server.init_release["s2"] = threading.Event()
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as m:
        one, two = [record(m.ledger, f"s{i}") for i in (1, 2)]
        m.ledger.save_upload_job(
            "previous",
            "s1",
            status="paused",
            upload_id="s1",
            file_hash=one.sha256,
            bytes_sent=65536,
            total_bytes=one.size_bytes,
        )
        active = m.submit_bundle(two)
        server.wait_for(lambda calls: len(calls) == 1)
        queued = m.submit_bundle(one)
        snapshot = next(s for s in m.task_snapshots() if s.session_id == "s1")
        assert snapshot.status == "queued"
        assert snapshot.bytes_sent == 65536
        queued.cancel()
        snapshot = next(s for s in m.task_snapshots() if s.session_id == "s1")
        assert snapshot.status == "paused" and snapshot.bytes_sent == 65536
        server.release_all()
        active.result(5)
