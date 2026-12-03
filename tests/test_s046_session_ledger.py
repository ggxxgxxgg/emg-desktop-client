"""Legacy migration, incremental discovery, and lifecycle regressions for S046."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from zipfile import ZipFile

import pytest

from emg_client.storage.sqlite_repo import DB_FILENAME, SessionLedger

_LEGACY_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, bundle_path TEXT NOT NULL UNIQUE,
    subject_id TEXT, mode TEXT NOT NULL, task TEXT NOT NULL,
    hand_side TEXT NOT NULL, source TEXT NOT NULL, source_kind TEXT NOT NULL,
    producer TEXT NOT NULL, created_utc TEXT, finalized_utc TEXT,
    sample_rate_hz INTEGER NOT NULL DEFAULT 0, rate_hint_fps INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL DEFAULT 0, sha256 TEXT NOT NULL DEFAULT '',
    quality_json TEXT NOT NULL DEFAULT '{}', uploaded INTEGER NOT NULL DEFAULT 0,
    deleted_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE tags (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    name TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (session_id, name)
);
CREATE TABLE upload_jobs (
    job_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    status TEXT NOT NULL, upload_id TEXT, file_hash TEXT NOT NULL DEFAULT '',
    experiment_id TEXT, bytes_sent INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at TEXT NOT NULL
);
CREATE TABLE cloud_experiment_mirror (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    experiment_id TEXT, version INTEGER, payload_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE TABLE sync_cursor (name TEXT PRIMARY KEY, cursor TEXT, updated_at TEXT NOT NULL);
"""
_QUALITY = {
    "emg_quality_metrics": {"quality_state": "TRACKED"},
    "vision_diagnostics": {"latest_quality_state": "WEAK"},
}


def _bundle(path: Path, session_id: str, *, task: str = "gesture") -> Path:
    with ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({"session_id": session_id, "task": task}))
        bundle.writestr("quality.json", json.dumps(_QUALITY))
    return path


def _legacy_db(root: Path, managed: Path, external: Path) -> None:
    db = sqlite3.connect(root / DB_FILENAME)
    try:
        db.executescript(_LEGACY_SCHEMA)
        with db:
            for session_id, path in (("managed-id", managed), ("external-id", external)):
                db.execute(
                    """INSERT INTO sessions(
                        session_id, bundle_path, mode, task, hand_side, source, source_kind,
                        producer, finalized_utc, size_bytes, sha256, quality_json, uploaded,
                        created_at, updated_at
                    ) VALUES (?, ?, 'discrete', 'gesture', 'left', 'desktop', 'mock', '',
                              '2026-11-29T07:00:00Z', ?, ?, ?, 1, 'now', 'now')""",
                    (session_id, str(path), path.stat().st_size,
                     hashlib.sha256(path.read_bytes()).hexdigest(), json.dumps(_QUALITY)),
                )
            db.execute("INSERT INTO tags VALUES ('managed-id', 'cohort', 'pilot')")
            db.execute(
                """INSERT INTO upload_jobs VALUES (
                      'job', 'managed-id', 'paused', 'upload-1', 'old-hash', 'exp',
                      27, 100, NULL, '2026-11-29T07:00:00Z'
                   )"""
            )
            db.execute(
                "INSERT INTO cloud_experiment_mirror VALUES ('managed-id', 'exp', 7, '{}', 'now')"
            )
            db.execute("INSERT INTO sync_cursor VALUES ('experiments', '7', 'now')")
    finally:
        db.close()


def test_legacy_migration_preserves_existing_data_and_rechecks_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "managed"
    root.mkdir()
    managed = _bundle(root / "different-name.zip", "managed-id")
    external = _bundle(tmp_path / "imported.zip", "external-id")
    _legacy_db(root, managed, external)
    ledger = SessionLedger(root)
    peer = SessionLedger(root)
    try:
        gate = Barrier(2)

        def initialize(candidate: SessionLedger) -> None:
            gate.wait(timeout=3)
            candidate.initialize()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(initialize, candidate) for candidate in (ledger, peer)]
            for future in futures:
                future.result(timeout=5)
        legacy = ledger.get_session("managed-id")
        assert legacy is not None
        assert legacy.uploaded and legacy.tags == {"cohort": "pilot"}
        assert legacy.file_mtime_ns is None
        assert not ledger.is_uploaded(managed)
        assert ledger.get_sync_cursor("experiments") == "7"
        assert ledger.get_cloud_mirror("managed-id")["version"] == 7
        job = ledger.get_upload_job_for_session("managed-id")
        assert (job["upload_id"], job["bytes_sent"], job["file_hash"]) == (
            "upload-1", 27, "old-hash"
        )
        for quality in ("TRACKED", "WEAK"):
            assert [r.session_id for r in ledger.list_sessions(quality_state=quality)] == [
                "external-id", "managed-id"
            ]
        assert ledger.list_sessions(tag_name="cohort", tag_value="pilot") == [legacy]

        read = ledger._read_bundle
        reads = []

        def count(path: Path):
            reads.append(path)
            return read(path)

        monkeypatch.setattr(ledger, "_read_bundle", count)
        assert ledger.discover_bundles()[0].file_mtime_ns == managed.stat().st_mtime_ns
        assert ledger.discover_bundles()[0].finalized_utc == legacy.finalized_utc
        assert reads == [managed]
        assert peer.is_uploaded(managed)
        assert ledger.get_session("external-id").uploaded

        with ledger._connect() as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert db.execute("PRAGMA synchronous").fetchone()[0] == 1
            assert db.execute("PRAGMA temp_store").fetchone()[0] == 2
            assert db.execute("PRAGMA user_version").fetchone()[0] == 3
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        peer.close()
        ledger.close()


def test_same_connection_serializes_threads_and_fetches_tags_in_bulk(tmp_path: Path) -> None:
    ledger = SessionLedger(tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(ledger.register_bundle, _bundle(tmp_path / f"{i}.zip", str(i)))
                for i in range(24)
            ]
            for future in futures:
                result = future.result(timeout=5)
                ledger.set_tags(result.session_id, {"cohort": "cross-thread"})
        sql = []
        with ledger._connect() as db:
            db.set_trace_callback(sql.append)
        assert len(ledger.list_sessions(tag_name="cohort")) == 24
        assert len([s for s in sql if s.lstrip().upper().startswith("SELECT")]) == 2
        assert all("CREATE " not in s and "PRAGMA" not in s for s in sql)
        ledger.close()
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            ledger.list_sessions()
    finally:
        ledger.close()


def test_discovery_revalidates_changed_files_and_preserves_missing_and_imported_metadata(
    tmp_path: Path
) -> None:
    root = tmp_path / "managed"
    root.mkdir()
    managed = _bundle(root / "different-name.zip", "managed")
    external = _bundle(tmp_path / "imported.zip", "external")
    ledger = SessionLedger(root)
    try:
        ledger.register_bundle(managed, uploaded=True)
        ledger.set_tags("managed", {"source": "pilot"})
        ledger.register_bundle(external, uploaded=True)
        external.unlink()
        archived = tmp_path / "removed.zip"
        managed.rename(archived)
        assert ledger.discover_bundles() == []
        assert ledger.get_session("managed") is None
        assert ledger.get_session("external").uploaded

        archived.rename(managed)
        restored = ledger.discover_bundles()[0]
        assert restored.uploaded and restored.tags == {"source": "pilot"}
        os.utime(managed, ns=(managed.stat().st_atime_ns, restored.file_mtime_ns + 20_000_000))
        assert ledger.discover_bundles()[0].uploaded

        _bundle(managed, "managed", task="changed")
        assert not ledger.is_uploaded(managed)
        changed = ledger.discover_bundles()[0]
        assert changed.task == "changed" and not changed.uploaded
        assert changed.sha256 != restored.sha256

        _bundle(managed, "replacement")
        assert [record.session_id for record in ledger.discover_bundles()] == ["replacement"]
        assert ledger.get_session("managed") is None
        assert not ledger.is_uploaded(managed)
        _bundle(root / "restored.zip", "managed")
        ledger.discover_bundles()
        assert ledger.get_session("managed").tags == {"source": "pilot"}
    finally:
        ledger.close()


def test_purged_mirror_does_not_reappear_from_historical_upload_job(tmp_path: Path) -> None:
    ledger = SessionLedger(tmp_path)
    try:
        record = ledger.register_bundle(_bundle(tmp_path / "original.zip", "local"), uploaded=True)
        ledger.save_upload_job("job", "local", status="completed", experiment_id="71")
        assert ledger.get_cloud_mirror("local")["experiment_id"] == "71"
        assert ledger.apply_mirror_changes(
            [{"kind": "purged", "experiment_id": 71, "change_seq": 8}],
            cursor_name="experiments", next_cursor="8", expected_cursor=None,
        ) == (0, 1)
        ledger.upsert_cloud_mirror("71", 7, {"session_id": "local"})
        assert ledger.get_cloud_mirror("local") is None
        assert ledger.get_upload_job_for_session("local")["experiment_id"] == "71"
        assert ledger.is_uploaded(record.bundle_path)
    finally:
        ledger.close()


def test_completed_new_file_version_changes_current_cloud_experiment(tmp_path: Path) -> None:
    ledger = SessionLedger(tmp_path)
    try:
        ledger.register_bundle(_bundle(tmp_path / "original.zip", "local"))
        ledger.save_upload_job("old", "local", status="completed", experiment_id="71")
        ledger.upsert_cloud_mirror("71", 80, {"session_id": "local"})
        ledger.save_upload_job("new", "local", status="completed", experiment_id="72")
        ledger.upsert_cloud_mirror("72", 0, {"session_id": "local"})
        ledger.apply_mirror_changes(
            [{"kind": "upsert", "experiment_id": 71, "change_seq": 81}],
            cursor_name="experiments", next_cursor="81", expected_cursor=None,
        )
        assert ledger.get_cloud_mirror("local")["experiment_id"] == "72"
    finally:
        ledger.close()
