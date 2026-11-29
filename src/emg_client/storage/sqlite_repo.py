"""SQLite ledger for finalized local experiment bundles (REQ-007)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DB_FILENAME = "sessions.sqlite3"
_UNSET = object()


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(slots=True)
class LocalSessionRecord:
    session_id: str
    bundle_path: str
    mode: str = "continuous"
    task: str = "free"
    subject_id: str | None = None
    hand_side: str = "unknown"
    source: str = "desktop"
    source_kind: str = "unknown"
    producer: str = ""
    created_utc: str | None = None
    finalized_utc: str | None = None
    sample_rate_hz: int = 0
    rate_hint_fps: int = 0
    size_bytes: int = 0
    sha256: str = ""
    quality: dict[str, Any] = field(default_factory=dict)
    uploaded: bool = False
    tags: dict[str, str] = field(default_factory=dict)
    notes: str | None = None

    @property
    def quality_state(self) -> str:
        metrics = self.quality.get("emg_quality_metrics", {})
        if isinstance(metrics, dict) and metrics.get("quality_state"):
            return str(metrics["quality_state"])
        diagnostics = self.quality.get("vision_diagnostics", {})
        if isinstance(diagnostics, dict) and diagnostics.get("latest_quality_state"):
            return str(diagnostics["latest_quality_state"])
        return "unknown"


class SessionLedger:
    """SQLite-backed session, tag, upload and cloud-mirror repository."""

    def __init__(self, data_root_dir: str | Path) -> None:
        self.data_root_dir = Path(data_root_dir)
        self.db_path = self.data_root_dir / DB_FILENAME

    def _connect(self) -> sqlite3.Connection:
        self.data_root_dir.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db_path, timeout=10.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA journal_mode = WAL")
        return db

    def initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, bundle_path TEXT NOT NULL UNIQUE,
                    subject_id TEXT, mode TEXT NOT NULL, task TEXT NOT NULL,
                    hand_side TEXT NOT NULL, source TEXT NOT NULL, source_kind TEXT NOT NULL,
                    producer TEXT NOT NULL, created_utc TEXT, finalized_utc TEXT,
                    sample_rate_hz INTEGER NOT NULL DEFAULT 0,
                    rate_hint_fps INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0, sha256 TEXT NOT NULL DEFAULT '',
                    quality_json TEXT NOT NULL DEFAULT '{}', uploaded INTEGER NOT NULL DEFAULT 0,
                    notes TEXT,
                    deleted_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tags (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    name TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (session_id, name)
                );
                CREATE TABLE IF NOT EXISTS upload_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    status TEXT NOT NULL, upload_id TEXT, file_hash TEXT NOT NULL DEFAULT '',
                    experiment_id TEXT, bytes_sent INTEGER NOT NULL DEFAULT 0,
                    total_bytes INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cloud_experiment_mirror (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                    experiment_id TEXT, version INTEGER, payload_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sync_cursor (
                    name TEXT PRIMARY KEY, cursor TEXT, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_sessions_mode ON sessions(mode);
                CREATE INDEX IF NOT EXISTS idx_sessions_uploaded ON sessions(uploaded);
                """
            )
            session_columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
            if "notes" not in session_columns:
                db.execute("ALTER TABLE sessions ADD COLUMN notes TEXT")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(upload_jobs)")}
            if "file_hash" not in columns:
                db.execute("ALTER TABLE upload_jobs ADD COLUMN file_hash TEXT NOT NULL DEFAULT ''")
            if "experiment_id" not in columns:
                db.execute("ALTER TABLE upload_jobs ADD COLUMN experiment_id TEXT")

    @staticmethod
    def _read_bundle(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        manifest: dict[str, Any] = {}
        quality: dict[str, Any] = {}
        with zipfile.ZipFile(path) as bundle:
            for name, target in (("manifest.json", manifest), ("quality.json", quality)):
                try:
                    payload = json.loads(bundle.read(name).decode("utf-8"))
                except (KeyError, UnicodeDecodeError, json.JSONDecodeError):
                    payload = {}
                if isinstance(payload, dict):
                    target.update(payload)
        return manifest, quality

    def register_bundle(
        self,
        bundle_path: str | Path,
        *,
        uploaded: bool | None = None,
        finalized_utc: str | None = None,
    ) -> LocalSessionRecord:
        """Read a finalized ZIP and insert or update its ledger row idempotently."""
        path = Path(bundle_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".zip":
            raise FileNotFoundError(f"Bundle ZIP does not exist: {path}")
        manifest, quality = self._read_bundle(path)
        session_id = str(manifest.get("session_id") or path.stem)
        now = _utc_now()
        notes_raw = manifest.get("notes")
        notes_val = str(notes_raw).strip() or None if notes_raw is not None else None
        record = LocalSessionRecord(
            session_id=session_id,
            bundle_path=str(path),
            mode=str(manifest.get("mode") or "continuous"),
            task=str(manifest.get("task") or "free"),
            subject_id=manifest.get("subject_id"),
            hand_side=str(manifest.get("hand_side") or "unknown"),
            source=str(manifest.get("source") or "desktop"),
            source_kind=str(quality.get("source_kind") or "unknown"),
            producer=str(manifest.get("producer") or ""),
            created_utc=manifest.get("created_utc"),
            finalized_utc=finalized_utc or now,
            sample_rate_hz=int(
                manifest.get("sample_rate_hz") or manifest.get("emg_sample_rate_hz") or 0
            ),
            rate_hint_fps=int(
                manifest.get("rate_hint_fps") or manifest.get("camera_fps") or 0
            ),
            size_bytes=path.stat().st_size,
            sha256=_sha256(path),
            quality=quality,
            uploaded=bool(uploaded) if uploaded is not None else False,
            notes=notes_val,
        )
        self.initialize()
        with self._connect() as db:
            old = db.execute(
                "SELECT uploaded FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            effective_uploaded = bool(old[0]) if uploaded is None and old else record.uploaded
            db.execute(
                """
                INSERT INTO sessions (
                    session_id, bundle_path, subject_id, mode, task, hand_side, source,
                    source_kind, producer, created_utc, finalized_utc, sample_rate_hz,
                    rate_hint_fps, size_bytes, sha256, quality_json, uploaded, notes,
                    deleted_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    bundle_path=excluded.bundle_path, subject_id=excluded.subject_id,
                    mode=excluded.mode, task=excluded.task, hand_side=excluded.hand_side,
                    source=excluded.source, source_kind=excluded.source_kind,
                    producer=excluded.producer, created_utc=excluded.created_utc,
                    finalized_utc=excluded.finalized_utc, sample_rate_hz=excluded.sample_rate_hz,
                    rate_hint_fps=excluded.rate_hint_fps, size_bytes=excluded.size_bytes,
                    sha256=excluded.sha256, quality_json=excluded.quality_json,
                    uploaded=excluded.uploaded, notes=excluded.notes, deleted_at=NULL,
                    updated_at=excluded.updated_at
                """,
                (
                    record.session_id,
                    record.bundle_path,
                    record.subject_id,
                    record.mode,
                    record.task,
                    record.hand_side,
                    record.source,
                    record.source_kind,
                    record.producer,
                    record.created_utc,
                    record.finalized_utc,
                    record.sample_rate_hz,
                    record.rate_hint_fps,
                    record.size_bytes,
                    record.sha256,
                    json.dumps(record.quality, ensure_ascii=False, sort_keys=True),
                    int(effective_uploaded),
                    record.notes,
                    now,
                    now,
                ),
            )
        return self.get_session(session_id) or record

    def discover_bundles(self) -> list[LocalSessionRecord]:
        records: list[LocalSessionRecord] = []
        if not self.data_root_dir.is_dir():
            return records
        for path in sorted(self.data_root_dir.glob("*.zip")):
            try:
                records.append(self.register_bundle(path))
            except (OSError, ValueError, zipfile.BadZipFile):
                continue
        return records

    @staticmethod
    def _row_to_record(row: sqlite3.Row, tags: dict[str, str] | None = None) -> LocalSessionRecord:
        try:
            quality = json.loads(row["quality_json"] or "{}")
        except json.JSONDecodeError:
            quality = {}
        return LocalSessionRecord(
            session_id=row["session_id"],
            bundle_path=row["bundle_path"],
            subject_id=row["subject_id"],
            mode=row["mode"],
            task=row["task"],
            hand_side=row["hand_side"],
            source=row["source"],
            source_kind=row["source_kind"],
            producer=row["producer"],
            created_utc=row["created_utc"],
            finalized_utc=row["finalized_utc"],
            sample_rate_hz=row["sample_rate_hz"],
            rate_hint_fps=row["rate_hint_fps"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            quality=quality if isinstance(quality, dict) else {},
            uploaded=bool(row["uploaded"]),
            tags=tags or {},
            notes=row["notes"] if "notes" in row.keys() else None,
        )

    def get_session(self, session_id: str) -> LocalSessionRecord | None:
        self.initialize()
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            tags = db.execute(
                "SELECT name, value FROM tags WHERE session_id = ? ORDER BY name", (session_id,)
            ).fetchall()
            return self._row_to_record(row, {item["name"]: item["value"] for item in tags})

    def list_sessions(
        self,
        *,
        search: str = "",
        mode: str | None = None,
        uploaded: bool | None = None,
        quality_state: str | None = None,
        tag_name: str | None = None,
        tag_value: str | None = None,
    ) -> list[LocalSessionRecord]:
        self.initialize()
        clauses = ["deleted_at IS NULL"]
        params: list[Any] = []
        if search.strip():
            needle = f"%{search.strip()}%"
            clauses.append(
                "(session_id LIKE ? OR subject_id LIKE ? OR task LIKE ? "
                "OR COALESCE(notes, '') LIKE ?)"
            )
            params.extend([needle, needle, needle, needle])
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        if uploaded is not None:
            clauses.append("uploaded = ?")
            params.append(int(uploaded))
        if quality_state and quality_state != "all":
            clauses.append(
                "(json_extract(quality_json, '$.emg_quality_metrics.quality_state') = ? "
                "OR json_extract(quality_json, '$.vision_diagnostics.latest_quality_state') = ?)"
            )
            params.extend([quality_state, quality_state])
        if tag_name:
            clauses.append(
                "EXISTS (SELECT 1 FROM tags t WHERE t.session_id = sessions.session_id "
                "AND t.name = ? AND (? IS NULL OR t.value = ?))"
            )
            params.extend([tag_name, tag_value, tag_value])
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM sessions WHERE "
                + " AND ".join(clauses)
                + " ORDER BY COALESCE(created_utc, finalized_utc) DESC, session_id",
                params,
            ).fetchall()
            records: list[LocalSessionRecord] = []
            for row in rows:
                tags = db.execute(
                    "SELECT name, value FROM tags WHERE session_id = ? ORDER BY name",
                    (row["session_id"],),
                ).fetchall()
                records.append(
                    self._row_to_record(row, {item["name"]: item["value"] for item in tags})
                )
            return records

    def set_tags(self, session_id: str, tags: dict[str, str]) -> None:
        self.initialize()
        with self._connect() as db:
            db.execute("DELETE FROM tags WHERE session_id = ?", (session_id,))
            db.executemany(
                "INSERT INTO tags(session_id, name, value) VALUES (?, ?, ?)",
                [
                    (session_id, str(name), str(value))
                    for name, value in tags.items()
                    if str(name).strip()
                ],
            )

    def remove_tag(self, session_id: str, name: str) -> None:
        self.initialize()
        with self._connect() as db:
            db.execute(
                "DELETE FROM tags WHERE session_id = ? AND name = ?",
                (session_id, str(name)),
            )

    def update_session_metadata(
        self,
        session_id: str,
        *,
        subject_id: Any = _UNSET,
        hand_side: Any = _UNSET,
        task: Any = _UNSET,
        notes: Any = _UNSET,
    ) -> LocalSessionRecord:
        """Atomically update editable metadata in the local ZIP manifest and SQLite ledger."""
        self.initialize()
        record = self.get_session(session_id)
        if record is None:
            raise KeyError(session_id)
        job = self.get_upload_job_for_session(session_id)
        if job and job.get("status") in {"queued", "uploading", "ingesting"}:
            raise RuntimeError("当前实验正在上传或入库处理中，请等待完成后再修改本地元数据")

        if subject_id is _UNSET:
            new_subject = record.subject_id
        else:
            cleaned_subject = "" if subject_id is None else str(subject_id).strip()
            new_subject = cleaned_subject or None
        if hand_side is _UNSET:
            new_hand = record.hand_side
        else:
            new_hand = str(hand_side or "").strip().lower()
            if new_hand not in {"left", "right", "unknown"}:
                raise ValueError(f"hand_side must be left, right, or unknown, got {hand_side!r}")
        if task is _UNSET:
            new_task = record.task
            manifest_task: str | None = record.task
        else:
            cleaned_task = "" if task is None else str(task).strip()
            new_task = cleaned_task or "free"
            manifest_task = cleaned_task or None
        new_notes = (
            record.notes
            if notes is _UNSET
            else (None if notes is None or not str(notes).strip() else str(notes).strip())
        )

        zip_path = Path(record.bundle_path)
        if not zip_path.is_file():
            raise FileNotFoundError(zip_path)

        manifest = self._rewrite_zip_manifest(
            zip_path,
            {
                "subject_id": new_subject,
                "hand_side": new_hand,
                "task": manifest_task,
                "notes": new_notes,
            },
        )
        del manifest
        new_size = zip_path.stat().st_size
        new_sha = _sha256(zip_path)
        now = _utc_now()
        with self._connect() as db:
            db.execute(
                """
                UPDATE sessions
                SET subject_id = ?, hand_side = ?, task = ?, notes = ?,
                    size_bytes = ?, sha256 = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (new_subject, new_hand, new_task, new_notes, new_size, new_sha, now, session_id),
            )
            db.execute(
                "DELETE FROM upload_jobs WHERE session_id = ? AND status IN ('paused', 'failed')",
                (session_id,),
            )
        return self.get_session(session_id) or record

    @staticmethod
    def _rewrite_zip_manifest(zip_path: Path, updates: dict[str, Any]) -> dict[str, Any]:
        with zipfile.ZipFile(zip_path, "r") as zin:
            try:
                manifest = json.loads(zin.read("manifest.json").decode("utf-8"))
            except (KeyError, UnicodeDecodeError, json.JSONDecodeError):
                manifest = {}
            if not isinstance(manifest, dict):
                manifest = {}
            for key in ("subject_id", "hand_side", "task"):
                if key in updates:
                    manifest[key] = updates[key]
            if "notes" in updates:
                if updates["notes"] is not None:
                    manifest["notes"] = updates["notes"]
                else:
                    manifest.pop("notes", None)

            fd, tmp_name = tempfile.mkstemp(
                dir=zip_path.parent,
                prefix=f".{zip_path.stem}.",
                suffix=".tmp.zip",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                with zipfile.ZipFile(
                    tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
                ) as zout:
                    manifest_bytes = json.dumps(
                        manifest, ensure_ascii=False, indent=2
                    ).encode("utf-8")
                    m_info = zipfile.ZipInfo(
                        "manifest.json",
                        date_time=datetime.now(UTC).timetuple()[:6],
                    )
                    m_info.compress_type = zipfile.ZIP_DEFLATED
                    zout.writestr(m_info, manifest_bytes)
                    for info in zin.infolist():
                        if info.filename == "manifest.json":
                            continue
                        new_info = zipfile.ZipInfo(
                            filename=info.filename, date_time=info.date_time
                        )
                        new_info.compress_type = info.compress_type
                        new_info.external_attr = info.external_attr
                        with zin.open(info, "r") as src, zout.open(new_info, "w") as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
                with tmp_path.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(tmp_path, zip_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        return manifest

    def set_uploaded(self, session_id: str, uploaded: bool = True) -> None:
        self.initialize()
        with self._connect() as db:
            db.execute(
                "UPDATE sessions SET uploaded = ?, updated_at = ? WHERE session_id = ?",
                (int(uploaded), _utc_now(), session_id),
            )

    def delete_session(self, session_id: str, *, delete_bundle: bool = True) -> bool:
        self.initialize()
        record = self.get_session(session_id)
        if record is None:
            return False
        if delete_bundle:
            Path(record.bundle_path).unlink(missing_ok=True)
        with self._connect() as db:
            db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return True

    def export_bundle(self, session_id: str, destination: str | Path) -> Path:
        record = self.get_session(session_id)
        if record is None:
            raise KeyError(session_id)
        source = Path(record.bundle_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        target = Path(destination)
        if target.is_dir():
            target = target / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target

    def save_upload_job(self, job_id: str, session_id: str, **fields: Any) -> None:
        self.initialize()
        values = {
            key: fields[key]
            for key in (
                "status",
                "upload_id",
                "file_hash",
                "experiment_id",
                "bytes_sent",
                "total_bytes",
                "error",
            )
            if key in fields
        }
        values.setdefault("status", "queued")
        with self._connect() as db:
            db.execute(
                """INSERT INTO upload_jobs(job_id, session_id, status, upload_id, file_hash,
                    experiment_id, bytes_sent, total_bytes, error, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,
                    upload_id=excluded.upload_id, file_hash=excluded.file_hash,
                    experiment_id=excluded.experiment_id, bytes_sent=excluded.bytes_sent,
                    total_bytes=excluded.total_bytes, error=excluded.error,
                    updated_at=excluded.updated_at""",
                (
                    job_id,
                    session_id,
                    values["status"],
                    values.get("upload_id"),
                    values.get("file_hash", ""),
                    values.get("experiment_id"),
                    int(values.get("bytes_sent", 0)),
                    int(values.get("total_bytes", 0)),
                    values.get("error"),
                    _utc_now(),
                ),
            )

    def get_upload_job_for_session(self, session_id: str) -> dict[str, Any] | None:
        self.initialize()
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM upload_jobs WHERE session_id = ? ORDER BY updated_at DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_sync_cursor(self, name: str) -> str | None:
        self.initialize()
        with self._connect() as db:
            row = db.execute("SELECT cursor FROM sync_cursor WHERE name = ?", (name,)).fetchone()
            return row[0] if row is not None else None

    def upsert_cloud_mirror(
        self, experiment_id: str, version: int, payload: dict[str, Any]
    ) -> None:
        self.initialize()
        session_id = str(payload.get("session_id") or payload.get("sessionId") or experiment_id)
        with self._connect() as db:
            row = db.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                row = db.execute(
                    "SELECT session_id FROM upload_jobs WHERE experiment_id = ? "
                    "ORDER BY updated_at DESC LIMIT 1",
                    (experiment_id,),
                ).fetchone()
            if row is None:
                return
            session_id = row["session_id"]
            db.execute(
                """INSERT INTO cloud_experiment_mirror(session_id, experiment_id, version,
                   payload_json, updated_at) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET experiment_id=excluded.experiment_id,
                   version=excluded.version, payload_json=excluded.payload_json,
                   updated_at=excluded.updated_at""",
                (
                    session_id,
                    experiment_id,
                    int(version),
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    _utc_now(),
                ),
            )

    def delete_cloud_mirror(self, experiment_id: str) -> None:
        self.initialize()
        with self._connect() as db:
            db.execute(
                "DELETE FROM cloud_experiment_mirror WHERE experiment_id = ?", (experiment_id,)
            )

    def get_cloud_mirror(self, session_id: str) -> dict[str, Any] | None:
        self.initialize()
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM cloud_experiment_mirror WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                row = db.execute(
                    "SELECT experiment_id, upload_id FROM upload_jobs WHERE session_id = ? "
                    "AND experiment_id IS NOT NULL ORDER BY updated_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "session_id": session_id,
                    "experiment_id": row["experiment_id"],
                    "payload": {},
                }
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                payload = {}
            return {
                "session_id": row["session_id"],
                "experiment_id": row["experiment_id"],
                "version": row["version"],
                "payload": payload,
            }

    def set_sync_cursor(self, name: str, cursor: str | None) -> None:
        self.initialize()
        with self._connect() as db:
            db.execute(
                """INSERT INTO sync_cursor(name, cursor, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET cursor=excluded.cursor,
                   updated_at=excluded.updated_at""",
                (name, cursor, _utc_now()),
            )


__all__ = ["DB_FILENAME", "LocalSessionRecord", "SessionLedger"]
