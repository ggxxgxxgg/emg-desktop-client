"""Upload ownership and execution-time checks for the data page."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import httpx
import pytest

from emg_client.cloud.auth_client import ApiError
from emg_client.storage.sqlite_repo import SessionLedger
from tests.test_v110_s015_concurrent_uploads import Server, manager_at, record


def test_tag_mutations_follow_upload_reservations_across_connections(tmp_path):
    server = Server()
    server.init_release["s1"] = threading.Event()
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as manager:
        items = [record(manager.ledger, sid) for sid in ("s1", "s2")]
        ui_ledger = SessionLedger(tmp_path)
        try:
            for item in items:
                ui_ledger.set_tags(item.session_id, {"group": "original"})
            batch = manager.submit_bundles(items)
            server.wait_for(lambda calls: bool(calls))
            manager.set_collection_active(True)
            assert all(task.status == "paused" and task.active for task in manager.task_snapshots())
            for item in items:
                sid = item.session_id
                with pytest.raises(RuntimeError, match="正在上传"):
                    ui_ledger.set_tags(sid, {"group": "new"})
                with pytest.raises(RuntimeError, match="正在上传"):
                    ui_ledger.remove_tag(sid, "group")
                assert ui_ledger.get_session(sid).tags == {"group": "original"}

            queued = next(task for task in manager.task_snapshots() if task.session_id == "s2")
            assert not manager.cancel("s2", task_id="earlier-attempt")
            assert manager.cancel("s2", task_id=queued.task_id)
            assert batch.accepted[1].future.cancelled()
            ui_ledger.remove_tag("s2", "group")
            assert not ui_ledger.get_session("s2").tags
            with pytest.raises(RuntimeError, match="正在上传"):
                ui_ledger.remove_tag("s1", "group")

            manager.set_collection_active(False)
            server.release_all()
            batch.accepted[0].future.result(5)
            ui_ledger.set_tags("s1", {"group": "new"})
            assert ui_ledger.get_session("s1").tags == {"group": "new"}
        finally:
            ui_ledger.close()


def test_progress_and_persisted_lookup_follow_bundle_hash_after_replacement(tmp_path):
    server = Server()
    server.init_release = {sid: threading.Event() for sid in ("s1", "s2")}
    with manager_at(tmp_path, server, max_concurrent_uploads=1) as manager:
        lead, original = [record(manager.ledger, sid) for sid in ("s1", "s2")]
        manager.ledger.save_upload_job(
            "old-progress", "s2", status="paused", upload_id="old-upload",
            file_hash=original.sha256, bytes_sent=65536, total_bytes=original.size_bytes,
        )
        batch = manager.submit_bundles([lead, original])
        queued = manager.task_snapshots()[1]
        assert queued.session_id == "s2" and queued.status == "queued"
        assert queued.bundle_sha256 == original.sha256 and queued.bytes_sent == 65536

        with ZipFile(original.bundle_path, "a") as archive:
            archive.writestr("replacement", "new ZIP bytes")
        server.init_release["s1"].set()
        server.wait_for(lambda calls: any(sid == "s2" for _, _, sid in calls))

        current = manager.ledger.get_session("s2")
        uploading = manager.task_snapshots()[1]
        assert uploading.task_id == queued.task_id
        assert uploading.bundle_sha256 == current.sha256 != original.sha256
        assert uploading.bytes_sent == 0 and uploading.total_bytes == current.size_bytes

        manager.ledger.save_upload_job(
            "late-old-progress", "s2", status="failed", file_hash=original.sha256,
        )
        jobs = manager.ledger.get_upload_jobs_for_records([lead, current])
        assert set(jobs) == {"s1", "s2"}
        assert jobs["s2"]["job_id"] == uploading.task_id
        assert jobs["s2"]["file_hash"] == current.sha256
        server.release_all()
        assert batch.accepted[1].future.result(5).file_hash == current.sha256


@pytest.mark.parametrize("batch", [False, True])
def test_upload_submission_rejects_account_change_during_local_preparation(tmp_path, batch):
    server = Server()
    with manager_at(tmp_path, server) as manager:
        item = record(manager.ledger, "s1")
        before_save = manager.client.session_version

        def handler(request):
            if request.url.path.endswith("/auth/login"):
                return httpx.Response(200, json={"access_token": "new", "refresh_token": "next"})
            return server(request)

        manager.client._transport = httpx.MockTransport(handler)
        manager.client.login("other-account", "password")
        submit = manager.submit_bundles if batch else manager.submit_bundle
        with pytest.raises(ApiError) as rejected:
            submit([item] if batch else item, session_version=before_save)
        assert rejected.value.code == "SESSION_CHANGED"
        assert not manager.task_snapshots()
        assert manager.ledger.get_upload_job_for_session("s1") is None
        assert not server.calls


@pytest.mark.parametrize("ingest_status", ["failed", "error"])
def test_terminal_platform_failure_is_failed_in_both_upload_views(tmp_path, ingest_status):
    server = Server()
    with manager_at(tmp_path, server) as manager:
        def handler(request):
            response = server(request)
            if request.method == "GET":
                return httpx.Response(200, json={"ingest_status": ingest_status})
            return response

        manager.client._transport = httpx.MockTransport(handler)
        item = record(manager.ledger, "s1")
        result = manager.submit_bundle(item).result(5)
        assert result.ingest_status == ingest_status
        snapshot, = manager.task_snapshots()
        assert snapshot.status == "failed" and not snapshot.active
        assert not manager.ledger.get_session("s1").uploaded
        assert manager.ledger.get_upload_jobs_for_records([item])["s1"]["status"] == "failed"


@pytest.mark.parametrize(
    "outcome", ["queued", "reconciled", "changed", "file_unavailable", "recycled"],
)
def test_retry_recovers_failed_ingest_using_existing_upload_when_possible(tmp_path, outcome):
    server = Server()
    calls = []
    with manager_at(tmp_path, server) as manager:
        item = record(manager.ledger, "s1")
        manager.ledger.save_upload_job(
            "previous-attempt", "s1", status="failed", upload_id="previous-upload",
            file_hash=item.sha256, bytes_sent=item.size_bytes, total_bytes=item.size_bytes,
        )

        def handler(request):
            path = request.url.path
            if not path.startswith("/api/v1/uploads/previous-upload"):
                return server(request)
            calls.append(request.method)
            if request.method == "GET":
                first_read = calls == ["GET"]
                return httpx.Response(200, json={
                    "status": "completed", "fileHash": item.sha256,
                    "ingest_status": "failed" if first_read else "completed",
                    "experiment_id": None if first_read else 302,
                })
            assert request.method == "POST" and path.endswith("/reingest")
            if outcome == "queued":
                return httpx.Response(200, json={"outcome": "queued", "ingest_status": "pending"})
            if outcome == "reconciled":
                return httpx.Response(200, json={
                    "outcome": "reconciled", "ingest_status": "completed", "experiment_id": 302,
                })
            return httpx.Response(409, json={
                "code": (
                    "UPLOAD_MERGED_GONE" if outcome == "file_unavailable"
                    else "UPLOAD_NOT_REINGESTABLE"
                ),
                "outcome": outcome, "detail": "recovery refused",
            })

        manager.client._transport = httpx.MockTransport(handler)
        future = manager.submit_bundles([item]).accepted[0].future
        if outcome == "recycled":
            with pytest.raises(ApiError, match="recovery refused"):
                future.result(5)
            assert calls == ["GET", "POST"]
            assert not server.calls
            return

        assert future.result(5).experiment_id == (101 if outcome == "file_unavailable" else 302)
        assert manager.ledger.get_session("s1").uploaded
        if outcome == "file_unavailable":
            assert calls == ["GET", "POST"]
            assert any(method == "PUT" for method, _, _ in server.calls)
        else:
            assert calls == (["GET", "POST"] if outcome == "reconciled" else ["GET", "POST", "GET"])
            assert not server.calls


def test_try_task_snapshots_does_not_wait_for_reservations(tmp_path, monkeypatch):
    server = Server()
    reserving = threading.Event()
    release = threading.Event()
    with manager_at(tmp_path, server) as manager, ThreadPoolExecutor() as pool:
        item = record(manager.ledger, "s1")
        reserve_upload = manager.ledger.reserve_upload

        def hold_reservation(*args, **kwargs):
            reserving.set()
            assert release.wait(5)
            return reserve_upload(*args, **kwargs)

        monkeypatch.setattr(manager.ledger, "reserve_upload", hold_reservation)
        submit = pool.submit(manager.submit_bundles, [item])
        try:
            assert reserving.wait(5)
            observer = pool.submit(manager.try_task_snapshots)
            assert observer.result(1) is None
        finally:
            release.set()
        [attempt] = submit.result(5).accepted
        attempt.future.result(5)
        assert manager.try_task_snapshots() == manager.task_snapshots()
