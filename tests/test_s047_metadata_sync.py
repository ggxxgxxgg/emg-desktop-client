"""Metadata durability, version races, restart recovery and competing operations."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import stat
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx
import pytest

from emg_client.cloud.upload_worker import ResumableUploadWorker
from emg_client.storage import metadata_sync as ms
from emg_client.storage.garbage_collector import StorageGarbageCollector
from emg_client.storage.metadata_zip import bundle_lock, file_hash
from emg_client.storage.sqlite_repo import SessionLedger
from tests.test_s046_session_ledger import _legacy_db
from tests.test_s046_upload import _client
from tests.test_s047_metadata_zip import bundle


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch):
    # Deterministic crash/ordering injection; production automatically runs the same sync method.
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    with closing(SessionLedger(tmp_path)) as result:
        result.register_bundle(bundle(tmp_path / "session.zip"))
        yield result


def test_commit_no_bundle_io_and_noop_revisions(ledger, monkeypatch) -> None:
    path = Path(ledger.get_session("session").bundle_path)
    original = path.read_bytes()
    ledger.set_tags("session", {"cohort": "pilot"})
    ledger.set_uploaded("session")
    ledger.upsert_cloud_mirror("8", 2, {"session_id": "session"})
    with monkeypatch.context() as patch:
        patch.setattr(
            ms, "prepare_metadata_zip", lambda *_a, **_k: pytest.fail("ZIP I/O on commit")
        )
        updated = ledger.update_session_metadata("session", subject_id="S047", notes="latest")
    assert updated.metadata_pending and not updated.uploaded
    assert path.read_bytes() == original
    assert ledger.list_sessions(search="latest")[0].subject_id == "S047"
    assert ledger.update_session_metadata("session", notes="latest").metadata_revision == 1
    assert not ledger.set_uploaded("session", matching_record=updated)
    assert not ledger.is_uploaded(path)
    assert ledger.discover_bundles()[0].notes == "latest"
    assert ledger.register_bundle(path).notes == "latest"
    synced = ledger.sync_metadata("session")
    assert not synced.metadata_pending
    assert synced.tags == {"cohort": "pilot"}
    assert ledger.get_cloud_mirror("session")["experiment_id"] == "8"
    assert synced.sha256 == file_hash(path)


def test_slow_zip_does_not_hold_sqlite_or_lose_later_edits(ledger, monkeypatch) -> None:
    entered, release = threading.Event(), threading.Event()
    prepare = ms.prepare_metadata_zip
    calls = []

    def delayed(*args, **kwargs):
        result = prepare(*args, **kwargs)
        calls.append(args[1])
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(ms, "prepare_metadata_zip", delayed)
    ledger.update_session_metadata("session", notes="first", experiment_name="第一次命名")
    with ThreadPoolExecutor() as pool, closing(SessionLedger(ledger.data_root_dir)) as peer:
        pending = pool.submit(ledger.sync_metadata, "session")
        assert entered.wait(5)
        try:
            saved = peer.update_session_metadata("session", subject_id="second")
            assert saved.notes == "first" and saved.metadata_revision == 2
            assert saved.experiment_name == "第一次命名"
            saved = peer.update_session_metadata(
                "session", notes="last", experiment_name="最后命名",
            )
            assert saved.subject_id == "second" and saved.metadata_revision == 3
        finally:
            release.set()
        result = pending.result(5)
    assert result.notes == "last" and result.metadata_synced_revision == 3
    assert len(calls) == 2
    with zipfile.ZipFile(result.bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["notes"] == "last"
        assert manifest["experiment_name"] == result.experiment_name == "最后命名"


@pytest.mark.parametrize("stage", ["prepare", "replace", "acknowledge"])
def test_failure_and_restart_preserve_edits(ledger, monkeypatch, stage: str) -> None:
    path = Path(ledger.get_session("session").bundle_path)
    original = path.read_bytes()
    ledger.update_session_metadata("session", notes="persisted", experiment_name="保存的名称")

    def fail(*args, **kwargs):
        raise OSError(f"injected {stage} failure")

    with monkeypatch.context() as patch:
        if stage == "prepare":
            patch.setattr(ms, "prepare_metadata_zip", fail)
        elif stage == "replace":
            patch.setattr(ms.os, "replace", fail)
        else:
            patch.setattr(ledger, "_acknowledge_metadata", fail)
        with pytest.raises(OSError, match="injected"):
            ledger.sync_metadata("session")
    assert ledger.get_session("session").notes == "persisted"
    assert ledger.get_session("session").metadata_error
    if stage != "acknowledge":
        assert path.read_bytes() == original
    else:
        # Discovery must not overwrite a still newer editor value after replace.
        ledger.update_session_metadata("session", notes="newer", experiment_name="更新的名称")
        assert ledger.discover_bundles()[0].notes == "newer"
    ledger.close()
    with closing(SessionLedger(ledger.data_root_dir)) as reopened:
        result = reopened.sync_metadata("session")
        assert not result.metadata_pending and result.metadata_error is None
        assert result.notes == ("newer" if stage == "acknowledge" else "persisted")
        expected = "更新的名称" if stage == "acknowledge" else "保存的名称"
        assert result.experiment_name == expected
        with zipfile.ZipFile(path) as archive:
            assert json.loads(archive.read("manifest.json"))["experiment_name"] == expected
        assert result.sha256 == file_hash(path)
    assert not list(path.parent.glob(".emg-metadata-*.tmp"))


def test_external_replacement_preserves_pending_values_and_package(ledger) -> None:
    path = Path(ledger.get_session("session").bundle_path)
    ledger.update_session_metadata("session", notes="never lose")
    path.write_bytes(b"externally replaced")
    assert ledger.discover_bundles()[0].notes == "never lose"
    with pytest.raises(OSError):
        ledger.sync_metadata("session")
    assert path.read_bytes() == b"externally replaced"
    assert ledger.get_session("session").notes == "never lose"


def test_export_syncs_latest_and_fresh_ledger_rebuilds(ledger, tmp_path) -> None:
    ledger.update_session_metadata("session", notes="exported", task=None, hand_side="right")
    target = ledger.export_bundle("session", tmp_path / "exported" / "renamed.zip")
    with closing(SessionLedger(tmp_path / "new-ledger")) as fresh:
        record = fresh.register_bundle(target)
        assert record.notes == "exported" and record.task == "free" and record.hand_side == "right"


def test_gc_rechecks_edit_committed_after_initial_upload_check(ledger) -> None:
    path = Path(ledger.get_session("session").bundle_path)
    ledger.set_uploaded("session")

    def stale_check(candidate):
        assert ledger.is_uploaded(candidate)
        ledger.update_session_metadata("session", notes="committed during GC")
        return True

    collector = StorageGarbageCollector(
        ledger.data_root_dir,
        is_uploaded_fn=stale_check,
        delete_uploaded_fn=ledger.delete_uploaded_bundle,
    )
    # Avoid inspect_usage's later check invoking the one-shot race again.
    original = collector.is_zip_uploaded
    calls = 0

    def once(candidate):
        nonlocal calls
        calls += 1
        return original(candidate) if calls == 1 else ledger.is_uploaded(candidate)

    collector.is_zip_uploaded = once
    result = collector.run_policy_sweep(clean_uploaded_cache=True)
    assert not result.removed_uploaded_zip_paths
    assert path.exists() and not ledger.is_uploaded(path)
    with pytest.raises(RuntimeError, match="同步"):
        ledger.delete_session("session")
    ledger.sync_metadata("session")
    ledger.set_uploaded("session")
    assert ledger.delete_uploaded_bundle(path)


def test_upload_waits_for_zip_and_reserves_revision(ledger) -> None:
    requested = ledger.get_session("session")
    ledger.update_session_metadata("session", subject_id="latest", experiment_name="最新上传名称")
    bodies = []

    def handler(request):
        if request.url.path.endswith("/uploads"):
            current = ledger.get_session("session")
            assert not current.metadata_pending and current.subject_id == "latest"
            assert current.sha256 != requested.sha256
            with pytest.raises(RuntimeError, match="上传"):
                ledger.update_session_metadata("session", experiment_name="上传中禁改")
            bodies.append(json.loads(request.content))
            return httpx.Response(201, json={"uploadId": "new", "chunkSize": 65536})
        if request.method == "GET":
            return httpx.Response(200, json={"ingest_status": "succeeded", "experiment_id": 9})
        return httpx.Response(200, json={})

    with closing(_client(handler)) as client:
        result = ResumableUploadWorker(client, ledger).upload(requested)
    assert result.file_hash == ledger.get_session("session").sha256
    assert result.file_hash in bodies[0]["fileName"]
    assert bodies[0]["experimentName"] == "最新上传名称"
    assert ledger.get_session("session").uploaded
    stale = ledger.get_session("session")
    ledger.update_session_metadata("session", notes="next revision")
    with pytest.raises(RuntimeError, match="元数据"):
        ledger.save_upload_job("stale", "session", file_hash=stale.sha256, matching_record=stale)


def _commit_and_exit(root: str, stage: str) -> None:
    ledger = SessionLedger(root)
    ledger._queue_metadata_sync = lambda *_: None
    ledger.update_session_metadata("session", notes="survives process exit")
    if stage == "after_replace":
        ledger._acknowledge_metadata = lambda *_: os._exit(47)
        ledger.sync_metadata("session")
    os._exit(47)


@pytest.mark.parametrize("stage", ["after_commit", "after_replace"])
def test_real_process_exit_recovery_and_automatic_startup(tmp_path, stage) -> None:
    with closing(SessionLedger(tmp_path)) as original:
        original.register_bundle(bundle(tmp_path / "session.zip"))
    child = mp.get_context("spawn").Process(target=_commit_and_exit, args=(str(tmp_path), stage))
    child.start()
    child.join(10)
    assert child.exitcode == 47
    with closing(SessionLedger(tmp_path)) as restored:
        restored.initialize()
        thread = restored._sync_thread
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()
        record = restored.get_session("session")
        assert record.notes == "survives process exit" and not record.metadata_pending
        with restored._connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 3
            assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"


def _hold_lock(path: str, ready, release) -> None:
    with bundle_lock(Path(path)):
        ready.set()
        release.wait(10)


def test_close_cancels_worker_waiting_for_other_process(tmp_path) -> None:
    path = bundle(tmp_path / "session.zip")
    ledger = SessionLedger(tmp_path)
    ledger.register_bundle(path)
    context = mp.get_context("spawn")
    ready, release = context.Event(), context.Event()
    child = context.Process(target=_hold_lock, args=(str(path), ready, release))
    child.start()
    assert ready.wait(5)
    try:
        ledger.update_session_metadata("session", notes="resume next start")
        ledger.close()
        assert ledger._db is None
    finally:
        release.set()
        child.join(5)
    with closing(SessionLedger(tmp_path)) as reopened:
        assert reopened.sync_metadata("session").notes == "resume next start"


def test_legacy_metadata_edit_before_first_discovery(tmp_path, monkeypatch) -> None:
    from tests.test_s046_session_ledger import _bundle

    managed = _bundle(tmp_path / "managed.zip", "managed-id")
    external = _bundle(tmp_path / "external.zip", "external-id")
    _legacy_db(tmp_path, managed, external)
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    with closing(SessionLedger(tmp_path)) as ledger:
        assert ledger.get_session("managed-id").file_mtime_ns is None
        ledger.update_session_metadata("managed-id", notes="edited old database")
        result = ledger.sync_metadata("managed-id")
        assert not result.metadata_pending and result.notes == "edited old database"
        assert result.file_mtime_ns == managed.stat().st_mtime_ns
        assert result.tags == {"cohort": "pilot"}


def test_later_edit_between_replace_and_ack_is_not_overwritten(ledger, monkeypatch) -> None:
    acknowledge = ledger._acknowledge_metadata
    seen = []

    def late_edit(session_id, path, publication):
        seen.append(publication["revision"])
        if len(seen) == 1:
            with closing(SessionLedger(ledger.data_root_dir)) as peer:
                peer.update_session_metadata(session_id, notes="after replace")
        acknowledge(session_id, path, publication)

    monkeypatch.setattr(ledger, "_acknowledge_metadata", late_edit)
    ledger.update_session_metadata("session", notes="before replace")
    result = ledger.sync_metadata("session")
    assert seen == [1, 2] and result.notes == "after replace"
    assert result.metadata_revision == result.metadata_synced_revision == 2


def test_two_ledger_workers_publish_same_revision_once(ledger, monkeypatch) -> None:
    prepare = ms.prepare_metadata_zip
    calls = []

    def count(*args, **kwargs):
        calls.append(args[1])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(ms, "prepare_metadata_zip", count)
    ledger.update_session_metadata("session", notes="one publication")
    with closing(SessionLedger(ledger.data_root_dir)) as peer, ThreadPoolExecutor(2) as pool:
        first = pool.submit(ledger.sync_metadata, "session")
        second = pool.submit(peer.sync_metadata, "session")
        assert first.result(5) == second.result(5)
    assert len(calls) == 1


def test_export_retries_a_concurrent_edit_and_preserves_destination_on_failure(
    ledger,
    monkeypatch,
    tmp_path,
) -> None:
    target = tmp_path / "export.zip"
    target.write_bytes(b"old export")
    copy = ms.shutil.copy2
    calls = []

    def change_during_copy(*args, **kwargs):
        result = copy(*args, **kwargs)
        calls.append(result)
        if len(calls) == 1:
            ledger.update_session_metadata("session", notes="changed during export")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ms.shutil, "copy2", change_during_copy)
        ledger.export_bundle("session", target)
    assert len(calls) == 2
    with zipfile.ZipFile(target) as archive:
        assert json.loads(archive.read("manifest.json"))["notes"] == "changed during export"
    exported = target.read_bytes()
    ledger.update_session_metadata("session", notes="next")

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ms, "prepare_metadata_zip", disk_full)
    with pytest.raises(OSError, match="disk full"):
        ledger.export_bundle("session", target)
    assert target.read_bytes() == exported


def test_export_failure_removes_read_only_temporary_copy(ledger, monkeypatch, tmp_path):
    source = Path(ledger.sync_metadata("session").bundle_path)
    target = tmp_path / "export.zip"
    target.write_bytes(b"previous export")
    original_mode = source.stat().st_mode
    copy = ms.shutil.copy2

    def failed_copy(*args, **kwargs):
        copy(*args, **kwargs)
        raise OSError("injected failure after read-only copy")

    try:
        source.chmod(stat.S_IREAD)
        monkeypatch.setattr(ms.shutil, "copy2", failed_copy)
        with pytest.raises(OSError, match="injected failure after read-only copy"):
            ledger.export_bundle("session", target)
        assert target.read_bytes() == b"previous export"
        assert not list(tmp_path.glob(".emg-export-*"))
    finally:
        source.chmod(original_mode)


def test_summary_registration_does_not_undo_pending_edit(tmp_path, monkeypatch) -> None:
    from tests.test_s046_p4_ledger_and_gc import _writer

    summary = _writer(tmp_path, "session", "session.zip").finalize()
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    with closing(SessionLedger(tmp_path)) as ledger:
        ledger.register_bundle_from_summary(summary)
        ledger.update_session_metadata("session", notes="latest")
        assert ledger.register_bundle_from_summary(summary).notes == "latest"
        assert ledger.sync_metadata("session").notes == "latest"
