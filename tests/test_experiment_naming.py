"""S013 local-time names, non-destructive migration and versioned bundle edits."""

from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, timedelta, timezone
from threading import Barrier
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import pytest

from emg_client.storage import bundle_writer
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.storage.metadata_zip import file_hash, prepare_metadata_zip
from emg_client.storage.naming import (
    default_experiment_name,
    format_local_datetime_minute,
    format_local_datetime_tooltip,
    normalize_experiment_name,
)
from emg_client.storage.sqlite_repo import DB_FILENAME, LocalSessionRecord, SessionLedger
from tests.test_s046_session_ledger import _bundle, _legacy_db


@pytest.mark.parametrize("stamp", [
    "2026-12-03T06:03:18Z", "2026-12-03T06:03:18.123456+00:00",
    "2026-12-03T06:03:18", "2026-12-03T14:03:18+08:00",
])
def test_iso_formats_share_local_minute_and_seconds_tooltip(stamp):
    tz = timezone(timedelta(hours=8))
    assert format_local_datetime_minute(stamp, tz=tz) == "2026-12-03 14:03"
    assert format_local_datetime_tooltip(stamp, tz=tz) == "2026-12-03 14:03:18 (UTC+08:00)"
    assert default_experiment_name(stamp, None, "continuous", tz=tz) == (
        "2026-12-03 14:03:18 连续采集"
    )


@pytest.mark.parametrize("stamp, expected", [
    ("2026-01-01T01:02:03Z", "2025-12-31 20:02:03 (UTC-05:00)"),
    ("2026-07-01T01:02:03Z", "2026-06-30 21:02:03 (UTC-04:00)"),
])
def test_local_offset_follows_the_timestamp_including_dst(stamp, expected):
    assert format_local_datetime_tooltip(stamp, tz=ZoneInfo("America/New_York")) == expected


@pytest.mark.parametrize("stamp", [None, "", " ", "invalid", "2026-02-30T12:00:00Z"])
def test_invalid_time_falls_back_and_never_leaks_iso_strings(stamp):
    assert format_local_datetime_minute(stamp) == "未知"
    assert format_local_datetime_tooltip(stamp) == "未知"
    assert default_experiment_name(stamp, None, "discrete") == "未记录时间 离散手势"
    assert default_experiment_name(stamp, "2026-12-03T06:03:18Z", "discrete", tz=UTC) == (
        "2026-12-03 06:03:18 离散手势"
    )


def test_name_normalization_and_record_fallback():
    assert normalize_experiment_name("  名称 " + "名" * 220, None, None, "continuous") == (
        "名称 " + "名" * 197
    )
    for name in (None, "", "  "):
        record = LocalSessionRecord("id", "/bundle.zip", experiment_name=name)
        assert record.display_name == "未记录时间 连续采集"
    record = LocalSessionRecord("id", "/bundle.zip", experiment_name="  自定义  ")
    assert record.display_name == "自定义"


@pytest.mark.parametrize("pending", [False, True])
def test_v2_migration_is_concurrent_idempotent_and_does_not_rewrite_bundles(
    tmp_path, monkeypatch, pending,
):
    managed = _bundle(tmp_path / "managed.zip", "managed-id")
    external = _bundle(tmp_path / "external.zip", "external-id")
    _legacy_db(tmp_path, managed, external)
    with closing(sqlite3.connect(tmp_path / DB_FILENAME)) as db:
        db.row_factory = sqlite3.Row
        SessionLedger._migrate(db)
        SessionLedger._migrate_metadata(db)
        if pending:
            with db:
                db.execute("UPDATE sessions SET metadata_revision=1, metadata_json=?",
                           (json.dumps({"notes": "pending old edit"}),))
        before = [dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY session_id")]
    original_bytes = {path: path.read_bytes() for path in (managed, external)}
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    gate = Barrier(2)

    def initialize(ledger):
        gate.wait(timeout=5)
        ledger.initialize()

    with closing(SessionLedger(tmp_path)) as first, closing(SessionLedger(tmp_path)) as second:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(initialize, ledger) for ledger in (first, second)]
            for future in futures:
                future.result(timeout=10)
        first.initialize()
        with first._connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 3
            after = [dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY session_id")]
        for old, new in zip(before, after, strict=True):
            assert new.pop("experiment_name") == default_experiment_name(
                old["created_utc"], old["finalized_utc"], old["mode"],
            )
            assert new == old
        assert first.get_session("managed-id").uploaded
        assert first.get_cloud_mirror("managed-id")["version"] == 7
        assert first.get_session("managed-id").tags == {"cohort": "pilot"}
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_legacy_reimport_keeps_default_name_and_original_time(tmp_path):
    path = _bundle(tmp_path / "old.zip", "old")
    with closing(SessionLedger(tmp_path)) as ledger:
        first = ledger.register_bundle(path, finalized_utc="2026-12-01T01:02:03Z")
        second = ledger.register_bundle(path, finalized_utc="2026-12-03T08:09:10Z")
        assert first.display_name == second.display_name
        assert first.finalized_utc == second.finalized_utc
        assert second.display_name == default_experiment_name(None, first.finalized_utc, first.mode)
        assert second.metadata_revision == 0
        with ZipFile(path) as archive:
            assert "experiment_name" not in json.loads(archive.read("manifest.json"))


@pytest.mark.parametrize("replaced", [False, True])
def test_v2_publication_recovery_keeps_backfilled_name_and_pending_edit(
    tmp_path, monkeypatch, replaced,
):
    path = _bundle(tmp_path / "managed.zip", "managed-id")
    other = _bundle(tmp_path / "external.zip", "external-id")
    _legacy_db(tmp_path, path, other)
    updates = {"notes": "old pending edit"}
    candidate = prepare_metadata_zip(
        path, updates, expected_hash=file_hash(path), crc_verified=False,
    )
    with closing(sqlite3.connect(tmp_path / DB_FILENAME)) as db:
        db.row_factory = sqlite3.Row
        SessionLedger._migrate(db)
        SessionLedger._migrate_metadata(db)
        with db:
            db.execute("UPDATE sessions SET notes=?, metadata_revision=1, metadata_json=? "
                       "WHERE session_id='managed-id'", (updates["notes"], json.dumps(updates)))
            db.execute("INSERT INTO metadata_publications VALUES (?, ?, ?, ?, ?, ?)", (
                "managed-id", 1, str(candidate.path), candidate.sha256,
                candidate.size, candidate.mtime_ns,
            ))
    if replaced:
        os.replace(candidate.path, path)
    before = path.read_bytes()
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    with closing(SessionLedger(tmp_path)) as ledger:
        ledger.initialize()
        assert path.read_bytes() == before
        name = ledger.get_session("managed-id").display_name
        record = ledger.sync_metadata("managed-id")
        assert record.metadata_revision == record.metadata_synced_revision == 1
        assert record.notes == updates["notes"]
        assert record.display_name == name
        assert record.sha256 == file_hash(path)
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["notes"] == updates["notes"]
            assert "experiment_name" not in manifest


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_new_bundle_manifest_and_both_registration_paths_share_name(tmp_path, monkeypatch, mode):
    stamp = "2026-12-03T06:03:18Z"
    monkeypatch.setattr(bundle_writer, "_utc_now_iso", lambda: stamp)
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id=mode, mode=mode,
                                 sample_rate_hz=1000, rate_hint_fps=30)
    writer.start()
    summary = writer.finalize()
    expected = default_experiment_name(stamp, None, mode)
    assert summary.manifest["experiment_name"] == expected
    with ZipFile(summary.zip_path) as archive:
        assert json.loads(archive.read("manifest.json"))["experiment_name"] == expected
    with closing(SessionLedger(tmp_path)) as ledger:
        assert ledger.register_bundle_from_summary(summary).display_name == expected
        assert ledger.register_bundle(summary.zip_path).experiment_name == expected
        assert ledger.get_session(mode).metadata_revision == 0


def test_rename_clear_search_sort_and_explicit_none_preserve_zip_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(SessionLedger, "_queue_metadata_sync", lambda *_: None)
    with closing(SessionLedger(tmp_path)) as ledger:
        for sid in ("a", "b"):
            ledger.register_bundle(_bundle(tmp_path / f"{sid}.zip", sid))
        original = ledger.get_session("a")
        with ZipFile(original.bundle_path) as archive:
            quality = archive.read("quality.json")
        changed = ledger.update_session_metadata("a", experiment_name="  B-研究  ")
        assert changed.experiment_name == "B-研究"
        assert changed.metadata_revision == 1
        assert ledger.update_session_metadata("a", experiment_name="B-研究").metadata_revision == 1
        ledger.update_session_metadata("b", experiment_name="A-对照")
        assert [r.session_id for r in ledger.list_sessions(sort_by="experiment_name",
                                                         descending=False)] == ["b", "a"]
        assert [r.session_id for r in ledger.list_sessions(search="研究")] == ["a"]
        assert ledger.update_session_metadata("a", notes="later edit").experiment_name == "B-研究"
        result = ledger.sync_metadata("a")
        with ZipFile(result.bundle_path) as archive:
            assert json.loads(archive.read("manifest.json"))["experiment_name"] == "B-研究"
            assert archive.read("quality.json") == quality
        for cleared in ("   ", None):
            ledger.update_session_metadata("a", experiment_name="名" * 201)
            assert ledger.get_session("a").experiment_name == "名" * 200
            restored = ledger.update_session_metadata("a", experiment_name=cleared)
            assert restored.experiment_name == original.display_name
            ledger.sync_metadata("a")
            with ZipFile(restored.bundle_path) as archive:
                assert json.loads(archive.read("manifest.json"))["experiment_name"] == (
                    original.display_name
                )
