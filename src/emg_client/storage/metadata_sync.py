"""Durable metadata edits and restartable, versioned ZIP publication for SessionLedger."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from emg_client.storage.metadata_zip import (
    bundle_lock,
    check_cancel,
    file_hash,
    metadata_temp_prefix,
    prepare_metadata_zip,
    sync_directory,
)
from emg_client.storage.naming import normalize_experiment_name

if TYPE_CHECKING:
    from emg_client.storage.sqlite_repo import LocalSessionRecord

_UNSET = object()
_ACTIVE_JOBS = "('queued', 'uploading', 'ingesting')"


class MetadataSyncRepository:
    """Storage-only implementation; the GUI consumes committed records immediately."""

    @staticmethod
    def _migrate_metadata(db: sqlite3.Connection) -> None:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] >= 2:
                return
            columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
            for name, declaration in {
                "metadata_revision": "INTEGER NOT NULL DEFAULT 0",
                "metadata_synced_revision": "INTEGER NOT NULL DEFAULT 0",
                "metadata_json": "TEXT",
                "metadata_error": "TEXT",
                "zip_crc_verified": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE sessions ADD COLUMN {name} {declaration}")
            db.execute("""CREATE TABLE IF NOT EXISTS metadata_publications (
                session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                revision INTEGER NOT NULL, temp_path TEXT NOT NULL,
                sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL, file_mtime_ns INTEGER NOT NULL
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS idx_metadata_pending ON sessions(session_id)
                WHERE metadata_revision > metadata_synced_revision""")
            db.execute("PRAGMA user_version = 2")

    @contextmanager
    def _metadata_transaction(self, *, durable: bool = False) -> Iterator[sqlite3.Connection]:
        # Edits retain S046's WAL/NORMAL durability. Before replacing the only ZIP, FULL
        # flushes both the desired revision and publication journal; acknowledgement also
        # uses FULL. No archive I/O occurs in these short transactions.
        with self._connect() as db:
            if durable:
                db.execute("PRAGMA synchronous = FULL")
            try:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    yield db
            finally:
                if durable:
                    db.execute("PRAGMA synchronous = NORMAL")

    def _queue_metadata_sync(self, session_id: str) -> None:
        with self._lock:
            if self._closing.is_set():
                return
            self._sync_requested.add(session_id)
            if self._sync_thread is None:
                self._sync_thread = threading.Thread(
                    target=self._metadata_worker, name="emg-metadata", daemon=True
                )
                self._sync_thread.start()

    def _metadata_worker(self) -> None:
        while True:
            with self._lock:
                if self._closing.is_set() or not self._sync_requested:
                    self._sync_thread = None
                    return
                session_id = self._sync_requested.pop()
            try:
                self.sync_metadata(session_id)
            except Exception:
                # sync_metadata persists a useful error. Explicit retries, later edits and
                # next startup retry once; a disk failure must not become a busy loop.
                pass

    def update_session_metadata(
        self,
        session_id: str,
        *,
        subject_id: Any = _UNSET,
        hand_side: Any = _UNSET,
        task: Any = _UNSET,
        notes: Any = _UNSET,
        experiment_name: Any = _UNSET,
    ) -> LocalSessionRecord:
        """Commit edits and their revision before queuing ZIP I/O; return that snapshot.

        ``metadata_pending`` means the ZIP still needs synchronization. Consumers of
        physical bytes must use sync_metadata/export_bundle or the upload reservation.
        """
        with self._metadata_transaction() as db:
            row = db.execute(
                """SELECT * FROM sessions WHERE session_id = ?
                AND deleted_at IS NULL AND bundle_missing = 0""",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(session_id)
            if db.execute(
                f"""SELECT 1 FROM upload_jobs WHERE session_id = ?
                AND status IN {_ACTIVE_JOBS} LIMIT 1""",
                (session_id,),
            ).fetchone():
                raise RuntimeError("当前实验正在上传或入库处理中，请等待完成后再修改本地元数据")

            def clean(value: Any, old: str | None) -> str | None:
                if value is _UNSET:
                    return old
                return (str(value).strip() if value is not None else "") or None

            subject = clean(subject_id, row["subject_id"])
            hand = row["hand_side"] if hand_side is _UNSET else str(hand_side or "").strip().lower()
            if hand not in {"left", "right", "unknown"}:
                raise ValueError(f"hand_side must be left, right, or unknown, got {hand_side!r}")
            previous = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            raw_task = clean(task, previous.get("task", row["task"]))
            new_notes = clean(notes, row["notes"])
            name = normalize_experiment_name(
                row["experiment_name"] if experiment_name is _UNSET else experiment_name,
                row["created_utc"], row["finalized_utc"], row["mode"],
            )
            values = (subject, hand, raw_task or "free", new_notes, name)
            if values != (row["subject_id"], row["hand_side"], row["task"], row["notes"],
                          row["experiment_name"]):
                desired = {
                    "subject_id": subject,
                    "hand_side": hand,
                    "task": raw_task,
                    "notes": new_notes,
                    "experiment_name": name,
                }
                db.execute(
                    """UPDATE sessions
                    SET subject_id = ?, hand_side = ?, task = ?, notes = ?, experiment_name = ?,
                    metadata_revision = metadata_revision + 1, metadata_json = ?,
                    metadata_error = NULL, uploaded = 0,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE session_id = ?""",
                    (*values, json.dumps(desired, ensure_ascii=False), session_id),
                )
                row = db.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            record = self._records_with_tags(db, [row])[0]
        if record.metadata_pending:
            self._queue_metadata_sync(session_id)
        return record

    def sync_metadata(self, session_id: str) -> LocalSessionRecord:
        """Wait for this bundle's lease and publish all currently committed revisions.

        Safe to call from a background/export/upload task or after restarting. Source
        conflicts and I/O failures preserve the original bundle and committed edits.
        """
        record = self.get_session(session_id)
        if record is None:
            raise KeyError(session_id)
        if not record.metadata_pending:
            return record
        try:
            with bundle_lock(Path(record.bundle_path), self._closing):
                return self._sync_metadata_locked(session_id, Path(record.bundle_path))
        except CancelledError:
            raise
        except Exception as exc:
            with self._connect() as db:
                db.execute(
                    """UPDATE sessions SET metadata_error = ? WHERE session_id = ?
                    AND metadata_revision > metadata_synced_revision""",
                    (str(exc), session_id),
                )
            raise
        finally:
            self.notify_changed(session_id)

    def _acknowledge_metadata(self, session_id: str, path: Path, publication: Any) -> None:
        with self._metadata_transaction(durable=True) as db:
            current = path.stat()
            if (current.st_size, current.st_mtime_ns) != (
                publication["size_bytes"],
                publication["file_mtime_ns"],
            ):
                raise OSError("Published metadata ZIP changed before ledger acknowledgement")
            changed = db.execute(
                """UPDATE sessions
                SET sha256 = ?, size_bytes = ?, file_mtime_ns = ?,
                metadata_synced_revision = ?, metadata_error = NULL, zip_crc_verified = 1,
                uploaded = 0 WHERE session_id = ? AND bundle_path = ?
                AND metadata_synced_revision < ?""",
                (
                    publication["sha256"],
                    current.st_size,
                    current.st_mtime_ns,
                    publication["revision"],
                    session_id,
                    str(path),
                    publication["revision"],
                ),
            ).rowcount
            if not changed:
                raise OSError("Metadata publication no longer belongs to this ledger row")
            db.execute("DELETE FROM metadata_publications WHERE session_id = ?", (session_id,))

    def _sync_metadata_locked(self, session_id: str, path: Path) -> LocalSessionRecord:
        with self._connect() as db:
            publication = db.execute(
                "SELECT * FROM metadata_publications WHERE session_id = ?", (session_id,)
            ).fetchone()
        if publication is not None:
            record = self.get_session(session_id)
            digest = file_hash(path, self._closing)
            if digest == publication["sha256"]:
                # Replace completed, but confirmation did not. Never import the older
                # manifest over newer committed editor values during this recovery.
                recovered = dict(publication)
                recovered["file_mtime_ns"] = path.stat().st_mtime_ns
                sync_directory(path.parent)
                self._acknowledge_metadata(session_id, path, recovered)
            elif record is None or digest != record.sha256:
                raise OSError("Bundle conflicts with both source and pending publication")
            else:
                with self._metadata_transaction(durable=True) as db:
                    db.execute(
                        "DELETE FROM metadata_publications WHERE session_id = ?", (session_id,)
                    )
            Path(publication["temp_path"]).unlink(missing_ok=True)
        # A crash while preparing (before the journal commit) may leave our private temp.
        for orphan in path.parent.glob(f"{metadata_temp_prefix(path)}*.tmp"):
            orphan.unlink(missing_ok=True)
        while True:
            check_cancel(self._closing)
            with self._connect() as db:
                row = db.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if row is None or row["bundle_path"] != str(path):
                    raise KeyError(session_id)
                if row["metadata_revision"] == row["metadata_synced_revision"]:
                    return self._records_with_tags(db, [row])[0]
            before = path.stat()
            if before.st_size != row["size_bytes"] or (
                row["file_mtime_ns"] is not None and before.st_mtime_ns != row["file_mtime_ns"]
            ):
                raise OSError("Bundle fingerprint changed before metadata synchronization")
            prepared = prepare_metadata_zip(
                path,
                json.loads(row["metadata_json"]),
                expected_hash=row["sha256"],
                crc_verified=bool(row["zip_crc_verified"]),
                cancel=self._closing,
            )
            journaled = False
            try:
                after = path.stat()
                if (
                    before.st_ino,
                    before.st_dev,
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                ) != (
                    after.st_ino,
                    after.st_dev,
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                ):
                    raise OSError("Bundle changed while preparing metadata ZIP")
                with self._metadata_transaction(durable=True) as db:
                    latest = db.execute(
                        "SELECT metadata_revision FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    if latest is None:
                        raise KeyError(session_id)
                    if latest[0] != row["metadata_revision"]:
                        continue
                    db.execute(
                        "INSERT INTO metadata_publications VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            session_id,
                            row["metadata_revision"],
                            str(prepared.path),
                            prepared.sha256,
                            prepared.size,
                            prepared.mtime_ns,
                        ),
                    )
                journaled = True
                check_cancel(self._closing)
                latest_stat = path.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    latest_stat.st_ino,
                    latest_stat.st_size,
                    latest_stat.st_mtime_ns,
                    latest_stat.st_ctime_ns,
                ):
                    raise OSError("Bundle changed before metadata ZIP replacement")
                os.replace(prepared.path, path)
                sync_directory(path.parent)
                self._acknowledge_metadata(
                    session_id,
                    path,
                    {
                        "revision": row["metadata_revision"],
                        "sha256": prepared.sha256,
                        "size_bytes": prepared.size,
                        "file_mtime_ns": prepared.mtime_ns,
                    },
                )
            finally:
                # Keep a journaled candidate until recovery can determine whether replace
                # occurred. An unjournaled candidate has no durable ownership and is disposable.
                if not journaled:
                    prepared.path.unlink(missing_ok=True)

    def _export_current_bundle(self, session_id: str, destination: str | Path) -> Path:
        record = self.get_session(session_id)
        if record is None:
            raise KeyError(session_id)
        source = Path(record.bundle_path)
        target = Path(destination)
        if target.is_dir():
            target /= source.name
        if target.resolve() == source:
            self.sync_metadata(session_id)
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with bundle_lock(source, self._closing):
            while True:
                record = self._sync_metadata_locked(session_id, source)
                before = source.stat()
                fd, name = tempfile.mkstemp(prefix=".emg-export-", suffix=".tmp", dir=target.parent)
                temp = Path(name)
                try:
                    # Keep the writable handle obtained by mkstemp even when
                    # copy2 transfers a read-only mode from the original bundle.
                    with os.fdopen(fd, "r+b") as stream:
                        shutil.copy2(source, temp)
                        if file_hash(temp, self._closing) != record.sha256:
                            raise OSError("Bundle changed during export")
                        os.fsync(stream.fileno())
                    with self._metadata_transaction() as db:
                        row = db.execute(
                            "SELECT metadata_revision FROM sessions WHERE session_id = ?",
                            (session_id,),
                        ).fetchone()
                        if row is None:
                            raise KeyError(session_id)
                        if row[0] != record.metadata_revision:
                            continue
                        after = source.stat()
                        if (
                            before.st_ino,
                            before.st_size,
                            before.st_mtime_ns,
                            before.st_ctime_ns,
                        ) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                            raise OSError("Bundle changed during export")
                        os.replace(temp, target)
                    sync_directory(target.parent)
                    return target
                finally:
                    if temp.exists():
                        temp.chmod(temp.stat().st_mode | stat.S_IWUSR)
                        temp.unlink()
