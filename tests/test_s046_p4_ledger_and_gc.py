from __future__ import annotations

import json
import os
import queue
import sqlite3
from pathlib import Path

import pytest

from emg_client.config.models import AppConfig, GarbageCollectionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.storage import bundle_writer, sqlite_repo
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.storage.garbage_collector import UPLOAD_REGISTRY_FILENAME, StorageGarbageCollector
from emg_client.storage.sqlite_repo import DB_FILENAME, SessionLedger


def _command(command_type: ControlCommandType, **payload: object) -> ControlCommand:
    return ControlCommand(
        command_type=command_type,
        target_role=ProcessRole.P4_STORAGE,
        command_id=command_type.value,
        payload=payload,
    )


def _writer(root: Path, session_id: str, zip_filename: str) -> SessionBundleWriter:
    writer = SessionBundleWriter(
        data_root_dir=root,
        session_id=session_id,
        mode="continuous",
        sample_rate_hz=1000,
        rate_hint_fps=30,
        zip_filename=zip_filename,
    )
    writer.start()
    return writer


def test_p4_registers_published_summary_at_active_root_without_reopening_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_root = tmp_path / "default"
    target_root = tmp_path / "acquisition"
    next_root = tmp_path / "next"
    statuses: queue.Queue = queue.Queue()
    runtime = P4StorageRuntime(AppConfig(data_root_dir=str(config_root)), queue.Queue(), statuses)

    def unexpected_read(*args: object) -> None:
        pytest.fail("P4 reread a ZIP that it already published")

    monkeypatch.setattr(SessionLedger, "_read_bundle", staticmethod(unexpected_read))
    monkeypatch.setattr(sqlite_repo, "_sha256", unexpected_read)
    runtime.handle_command(_command(
        ControlCommandType.START_SESSION, session_id="acquisition-id",
        zip_filename="report.zip", data_root_dir=str(target_root),
    ))
    runtime.handle_command(_command(
        ControlCommandType.UPDATE_CONFIG, config=AppConfig(data_root_dir=str(next_root)).to_dict(),
    ))
    runtime.handle_command(_command(ControlCommandType.STOP_SESSION, session_id="acquisition-id"))

    assert statuses.get_nowait().event_type == StatusEventType.SESSION_STARTED
    assert statuses.get_nowait().event_type == StatusEventType.CONFIG_UPDATED
    assert statuses.get_nowait().event_type == StatusEventType.SESSION_STOPPED
    summary = runtime.last_finalize_summary
    assert summary is not None
    assert Path(summary.zip_path) == target_root / "report.zip"
    ledger = SessionLedger(target_root)
    record = ledger.get_session("acquisition-id")
    assert record is not None
    assert record.sha256 == summary.zip_sha256
    assert record.file_mtime_ns == summary.file_mtime_ns
    assert summary.file_mtime_ns == Path(summary.zip_path).stat().st_mtime_ns
    assert record.bundle_path == summary.zip_path
    ledger.close()
    for other_root in (config_root, next_root):
        other = SessionLedger(other_root)
        assert other.get_session("acquisition-id") is None
        other.close()

    runtime.handle_command(_command(ControlCommandType.START_SESSION, session_id="next-id"))
    assert runtime.garbage_collector.data_root_dir == next_root
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_p4_retains_finalized_zip_and_reports_stop_when_ledger_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    statuses: queue.Queue = queue.Queue()
    runtime = P4StorageRuntime(AppConfig(data_root_dir=str(tmp_path)), queue.Queue(), statuses)

    def unavailable(*args: object) -> None:
        raise sqlite3.OperationalError("test ledger write failure")

    runtime.handle_command(_command(ControlCommandType.START_SESSION, session_id="recoverable-id"))
    with monkeypatch.context() as patch:
        patch.setattr(SessionLedger, "register_bundle_from_summary", unavailable, raising=False)
        runtime.handle_command(_command(
            ControlCommandType.STOP_SESSION, session_id="recoverable-id",
        ))
    assert statuses.get_nowait().event_type == StatusEventType.SESSION_STARTED
    event = statuses.get_nowait()
    assert event.event_type == StatusEventType.SESSION_STOPPED
    assert Path(event.payload["bundle_summary"]["zip_path"]).is_file()
    assert runtime.session_active is False
    ledger = SessionLedger(tmp_path)
    assert ledger.get_session("recoverable-id") is None
    recovered, = ledger.discover_bundles()
    assert recovered.session_id == "recoverable-id"
    assert not recovered.uploaded
    ledger.close()
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_p4_start_protects_recovery_material_in_requested_root(tmp_path: Path) -> None:
    acquisition_root = tmp_path / "acquisition"
    recovery = acquisition_root / "existing-id.recovery"
    recovery.mkdir(parents=True)
    (recovery / "emg_raw.csv").write_bytes(b"previous acquisition")
    statuses: queue.Queue = queue.Queue()
    runtime = P4StorageRuntime(
        AppConfig(data_root_dir=str(tmp_path / "default")), queue.Queue(), statuses,
    )

    runtime.handle_command(_command(
        ControlCommandType.START_SESSION, session_id="existing-id",
        data_root_dir=str(acquisition_root),
    ))
    event = statuses.get_nowait()
    assert event.event_type == StatusEventType.ERROR
    assert "Recovery material already exists" in event.payload["error"]
    assert not (acquisition_root / "existing-id.partial").exists()
    assert (recovery / "emg_raw.csv").read_bytes() == b"previous acquisition"
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_p4_startup_gc_uses_ledger_by_exact_verified_bundle_path(tmp_path: Path) -> None:
    ledger = SessionLedger(tmp_path)
    confirmed = _writer(tmp_path, "confirmed-id", "downloadable.zip").finalize()
    changed = _writer(tmp_path, "changed-id", "changed.zip").finalize()
    _writer(tmp_path, "missing-id", "missing.zip").finalize()
    for summary in (confirmed, changed):
        ledger.register_bundle(summary.zip_path, uploaded=True)
    ledger.close()
    changed_path = Path(changed.zip_path)
    changed_stat = changed_path.stat()
    os.utime(changed_path, ns=(changed_stat.st_atime_ns, changed_stat.st_mtime_ns - 1_000_000_000))
    (tmp_path / UPLOAD_REGISTRY_FILENAME).write_text(json.dumps({"uploaded": [
        "changed", "missing", "confirmed-id",
    ]}), encoding="utf-8")

    config = AppConfig(
        data_root_dir=str(tmp_path), gc=GarbageCollectionConfig(auto_clean_uploaded_cache=True),
    )
    runtime = P4StorageRuntime(config, queue.Queue(), queue.Queue())
    sweep = runtime.last_gc_result
    assert sweep is not None
    assert sweep.removed_uploaded_zip_paths == [confirmed.zip_path]
    assert set(sweep.protected_unuploaded_zip_paths) == {
        changed.zip_path, str(tmp_path / "missing.zip"),
    }
    assert changed_path.is_file()
    assert (tmp_path / "missing.zip").is_file()
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_startup_gc_protects_old_registry_entries_when_ledger_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "unconfirmed.zip"
    path.write_bytes(b"formal package")
    (tmp_path / DB_FILENAME).mkdir()
    (tmp_path / UPLOAD_REGISTRY_FILENAME).write_text(json.dumps({"uploaded": [
        "unconfirmed",
    ]}), encoding="utf-8")
    config = AppConfig(
        data_root_dir=str(tmp_path), gc=GarbageCollectionConfig(auto_clean_uploaded_cache=True),
    )

    runtime = P4StorageRuntime(config, queue.Queue(), queue.Queue())
    sweep = runtime.last_gc_result
    assert sweep is not None
    assert sweep.protected_unuploaded_zip_paths == [str(path)]
    assert path.is_file()
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_gc_rechecks_file_identity_before_unlink(tmp_path: Path) -> None:
    path = tmp_path / "uploaded.zip"
    replacement = tmp_path / "replacement"
    path.write_bytes(b"old archive")
    replacement.write_bytes(b"new archive")

    def replace_after_confirmation(candidate: Path) -> bool:
        assert candidate == path
        if replacement.is_file():
            replacement.replace(path)
            return True
        return False

    collector = StorageGarbageCollector(tmp_path, is_uploaded_fn=replace_after_confirmation)
    sweep = collector.run_one_click_cleanup()
    assert sweep.protected_unuploaded_zip_paths == [str(path)]
    assert path.read_bytes() == b"new archive"


def test_finalize_rejects_changed_temp_file_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = _writer(tmp_path, "changed-after-hash", "report.zip")
    hash_file = bundle_writer.compute_file_sha256

    def change_after_hash(path: Path) -> tuple[int, str]:
        result = hash_file(path)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns - 1_000_000_000))
        return result

    monkeypatch.setattr(bundle_writer, "compute_file_sha256", change_after_hash)
    with pytest.raises(OSError, match="changed before publication"):
        writer.finalize()
    assert not (tmp_path / "report.zip").exists()
