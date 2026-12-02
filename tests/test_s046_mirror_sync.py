"""S046 cloud mirror recovery through the desktop API entry point."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import httpx
import pytest

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens
from emg_client.cloud.mirror_sync import MirrorSyncClient
from emg_client.storage.sqlite_repo import SessionLedger


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[SessionLedger]:
    with closing(SessionLedger(tmp_path)) as repository:
        yield repository


def _register(ledger: SessionLedger, session_id: str) -> None:
    with ZipFile(ledger.data_root_dir / f"{session_id}.zip", "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({"session_id": session_id}))
    ledger.register_bundle(ledger.data_root_dir / f"{session_id}.zip")


def _response(
    next_cursor: int, *items: dict[str, Any], more: bool = False, stale: bool = False
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "items": items,
            "next_cursor": next_cursor,
            "has_more": more,
            "requires_full_resync": stale,
        },
    )


def _mirror(
    ledger: SessionLedger,
    handler: Callable[[int], httpx.Response],
    *,
    requested_limits: list[int] | None = None,
) -> MirrorSyncClient:
    def fetch(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/v1/experiments/changes"
        if requested_limits is not None:
            requested_limits.append(int(request.url.params["limit"]))
        return handler(int(request.url.params["cursor"]))

    client = AuthClient("http://platform/api/v1", transport=httpx.MockTransport(fetch))
    client._tokens = AuthTokens("access", "refresh")
    return MirrorSyncClient(client, ledger)


def test_page_rollback_replays_purge_upsert_and_cursor_together(ledger: SessionLedger) -> None:
    for session_id in ("purged", "explicit", "job-mapped"):
        _register(ledger, session_id)
    ledger.upsert_cloud_mirror("33", 7, {"session_id": "purged"})
    ledger.save_upload_job("job", "job-mapped", status="completed", experiment_id="42")
    ledger.set_sync_cursor("experiments", "7")

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute(
            "CREATE TRIGGER reject_mirror BEFORE INSERT ON cloud_experiment_mirror "
            "WHEN NEW.experiment_id = '42' BEGIN SELECT RAISE(ABORT, 'mirror rejected'); END"
        )

    def fetch(cursor: int) -> httpx.Response:
        assert cursor == 7
        return _response(
            10,
            {"kind": "purged", "experiment_id": 33, "change_seq": 8},
            {"kind": "upsert", "experiment_id": 41, "change_seq": 9, "sessionId": "explicit"},
            {"kind": "upsert", "experiment_id": 42, "change_seq": 10, "name": "云端实验"},
        )

    mirror = _mirror(ledger, fetch)
    with pytest.raises(sqlite3.IntegrityError, match="mirror rejected"):
        mirror.sync_once()
    assert ledger.get_sync_cursor("experiments") == "7"
    assert ledger.get_cloud_mirror("purged")["experiment_id"] == "33"
    assert ledger.get_cloud_mirror("explicit") is None
    assert ledger.get_cloud_mirror("job-mapped")["payload"] == {}

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute("DROP TRIGGER reject_mirror")
    result = mirror.sync_once()
    assert (result.applied, result.purged, result.next_cursor) == (2, 1, "10")
    assert ledger.get_sync_cursor("experiments") == "10"
    assert ledger.get_cloud_mirror("purged") is None
    assert ledger.get_cloud_mirror("explicit")["experiment_id"] == "41"
    assert ledger.get_cloud_mirror("job-mapped")["payload"]["name"] == "云端实验"


def test_concurrent_cursor_advance_discards_an_older_response(ledger: SessionLedger) -> None:
    _register(ledger, "local")
    ledger.set_sync_cursor("experiments", "7")
    requests = []

    def fetch(cursor: int) -> httpx.Response:
        requests.append(cursor)
        if cursor == 7:
            with closing(SessionLedger(ledger.data_root_dir)) as writer:
                writer.upsert_cloud_mirror("41", 10, {"session_id": "local", "name": "new"})
                writer.set_sync_cursor("experiments", "10")
            return _response(9, {"experiment_id": 41, "change_seq": 9, "session_id": "local"})
        assert cursor == 10
        return _response(10)

    result = _mirror(ledger, fetch).sync_once()
    assert requests == [7, 10]
    assert result.next_cursor == "10"
    assert ledger.get_cloud_mirror("local")["payload"]["name"] == "new"
    assert ledger.get_sync_cursor("experiments") == "10"


SNAPSHOT_TOKEN = "85c24c8a-324e-4fae-8aeb-c909984810cf"


def _snapshot_response(page_items: list[dict[str, Any]], *, seq: int, after: int,
                       total: int, **overrides: Any) -> httpx.Response:
    payload = {"items": page_items, "snapshot_token": SNAPSHOT_TOKEN, "snapshot_seq": seq,
               "next_cursor": seq, "next_after": after, "total_items": total,
               "has_more": after < total}
    payload.update(overrides)
    return httpx.Response(200, json=payload)


def _snapshot_client(ledger: SessionLedger,
                     handler: Callable[[httpx.Request], httpx.Response]) -> MirrorSyncClient:
    client = AuthClient("http://platform/api/v1", transport=httpx.MockTransport(handler))
    client._tokens = AuthTokens("access", "refresh")
    return MirrorSyncClient(client, ledger)


def _seed(ledger: SessionLedger, count: int = 1) -> None:
    # Exercise the real persistent ledger without creating 1,201 unrelated ZIPs.
    with ledger._connect() as db:
        db.executemany(
            """INSERT INTO sessions(session_id, bundle_path, mode, task, hand_side,
               source, source_kind, producer, created_at, updated_at)
               VALUES (?, ?, 'continuous', '', 'left', '', '', '', '2026', '2026')""",
            [(f"s{i}", f"{i}.zip") for i in range(1, count + 1)],
        )
    ledger.upsert_cloud_mirror("1", 7, {"session_id": "s1", "name": "original"})
    ledger.set_sync_cursor("experiments", "7")


def _items(start: int, end: int) -> list[dict[str, Any]]:
    return [{"kind": "upsert", "experiment_id": i, "change_seq": i + 10,
             "session_id": f"s{i}", "name": "snapshot"} for i in range(start, end)]


def test_three_page_snapshot_is_atomic_then_concurrent_changes_converge(
    ledger: SessionLedger,
) -> None:
    _seed(ledger, 1202)
    calls = []

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            assert ledger.get_sync_cursor("experiments") == "1300"
            return httpx.Response(204)
        if request.url.path.endswith("/snapshot"):
            after = int(request.url.params["after"])
            calls.append(after)
            assert ledger.get_sync_cursor("experiments") == "7"
            assert ledger.get_cloud_mirror("s1")["payload"]["name"] == "original"
            if after:
                assert request.url.params["snapshot_token"] == SNAPSHOT_TOKEN
            last = min(after + 500, 1201)
            return _snapshot_response(_items(after + 1, last + 1), seq=1300,
                                      after=last, total=1201)
        cursor = int(request.url.params["cursor"])
        if cursor == 7:
            return _response(7, stale=True)
        assert cursor == 1300
        return _response(1303,
                         {"kind": "purged", "experiment_id": 1, "change_seq": 1301},
                         {"kind": "upsert", "experiment_id": 2, "change_seq": 1302,
                          "session_id": "s2", "name": "changed-after-snapshot"},
                         {"kind": "upsert", "experiment_id": 1202, "change_seq": 1303,
                          "session_id": "s1202"})

    results = _snapshot_client(ledger, fetch).sync_all()
    assert calls == [0, 500, 1000]
    assert [r.applied for r in results] == [1201, 2]
    assert ledger.get_sync_cursor("experiments") == "1303"
    assert ledger.get_cloud_mirror("s1") is None
    assert ledger.get_cloud_mirror("s2")["payload"]["name"] == "changed-after-snapshot"
    assert ledger.get_cloud_mirror("s1202")["version"] == 1303
    with ledger._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM cloud_experiment_mirror").fetchone()[0] == 1201


@pytest.mark.parametrize("failure_page", [1, 2])
@pytest.mark.parametrize("failure", ["http", "timeout", "json", "token", "sequence",
                                      "position", "empty", "count", "item", "duplicate"])
def test_failed_snapshot_preserves_mirror_and_cursor(
    ledger: SessionLedger, failure_page: int, failure: str,
) -> None:
    _seed(ledger, 3)

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if not request.url.path.endswith("/snapshot"):
            return _response(7, stale=True)
        after = int(request.url.params["after"])
        if after != failure_page:
            return _snapshot_response(_items(after + 1, after + 2), seq=50,
                                      after=after + 1, total=3)
        if failure == "http":
            return httpx.Response(500, json={"message": "page unavailable"})
        if failure == "timeout":
            raise httpx.ReadTimeout("page timeout")
        if failure == "json":
            return httpx.Response(200, text="{broken")
        overrides = {
            "token": {"snapshot_token": "31f2082b-c199-4281-bb9f-320242bc8a81"},
            "sequence": {"snapshot_seq": 51}, "position": {"next_after": after},
            "empty": {"items": [], "has_more": True}, "count": {"total_items": 4},
            "item": {"items": [{"kind": "upsert", "change_seq": 0}]},
            "duplicate": {"items": _items(1, 2)},
        }[failure]
        return _snapshot_response(_items(after + 1, after + 2), seq=50,
                                  after=after + 1, total=3, **overrides)

    with pytest.raises((RuntimeError, ValueError, httpx.HTTPError, ApiError)):
        _snapshot_client(ledger, fetch).sync_all()
    assert ledger.get_sync_cursor("experiments") == "7"
    assert ledger.get_cloud_mirror("s1")["payload"]["name"] == "original"
    assert ledger.get_cloud_mirror("s2") is None


def test_snapshot_publication_database_failure_rolls_back_and_retries(
    ledger: SessionLedger,
) -> None:
    _seed(ledger, 2)
    with ledger._connect() as db:
        db.execute("CREATE TRIGGER reject_mirror BEFORE INSERT ON cloud_experiment_mirror "
                   "WHEN NEW.experiment_id = '2' BEGIN SELECT RAISE(ABORT, 'rejected'); END")

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path.endswith("/snapshot"):
            return _snapshot_response(_items(1, 3), seq=50, after=2, total=2)
        return _response(7, stale=True)

    mirror = _snapshot_client(ledger, fetch)
    with pytest.raises(sqlite3.IntegrityError):
        mirror.sync_once()
    assert ledger.get_sync_cursor("experiments") == "7"
    assert ledger.get_cloud_mirror("s1")["version"] == 7
    with ledger._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM purged_cloud_experiments").fetchone()[0] == 0
        assert not db.execute(
            "SELECT name FROM sqlite_master WHERE name='mirror_recovery_seen'"
        ).fetchall()
        db.execute("DROP TRIGGER reject_mirror")
    assert mirror.sync_once().applied == 2
    assert ledger.get_sync_cursor("experiments") == "50"


def test_concurrent_cursor_advance_discards_complete_snapshot(ledger: SessionLedger) -> None:
    _seed(ledger, 2)

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path.endswith("/snapshot"):
            after = int(request.url.params["after"])
            if after:
                with closing(SessionLedger(ledger.data_root_dir)) as writer:
                    writer.upsert_cloud_mirror("1", 100, {"session_id": "s1", "name": "new"})
                    writer.set_sync_cursor("experiments", "100")
            return _snapshot_response(_items(after + 1, after + 2), seq=50,
                                      after=after + 1, total=2)
        cursor = int(request.url.params["cursor"])
        return _response(cursor, stale=cursor == 7)

    assert _snapshot_client(ledger, fetch).sync_all()[-1].next_cursor == "100"
    assert ledger.get_cloud_mirror("s1")["payload"]["name"] == "new"
    assert ledger.get_cloud_mirror("s2") is None


def test_repeated_recovery_preserves_mapping_and_removes_upload_fallback(
    ledger: SessionLedger,
) -> None:
    _seed(ledger, 2)
    ledger.save_upload_job("old", "s2", status="completed", experiment_id="2")
    item = {"kind": "upsert", "experiment_id": 1, "change_seq": 11}

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        return _snapshot_response([item], seq=50, after=1, total=1)

    mirror = _snapshot_client(ledger, fetch)
    for _ in range(2):
        ledger.set_sync_cursor("experiments", "0")
        mirror.sync_once()
        assert ledger.get_cloud_mirror("s1")["version"] == 11
        assert ledger.get_cloud_mirror("s2") is None
        assert ledger.get_sync_cursor("experiments") == "50"


def test_unversioned_snapshot_is_rejected(ledger: SessionLedger) -> None:
    _seed(ledger)
    def fetch(request: httpx.Request) -> httpx.Response:
        return _response(7, stale=not request.url.path.endswith("/snapshot"))
    with pytest.raises(RuntimeError, match="snapshot token"):
        _snapshot_client(ledger, fetch).sync_once()
    assert ledger.get_sync_cursor("experiments") == "7"
    assert ledger.get_cloud_mirror("s1")["version"] == 7


@pytest.mark.parametrize("same_session", [True, False])
def test_upload_completed_during_snapshot_survives_publication_and_incremental(
    ledger: SessionLedger, same_session: bool,
) -> None:
    _seed(ledger, 2)
    session_id = "s1" if same_session else "s2"

    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if not request.url.path.endswith("/snapshot"):
            return _response(7, stale=True)
        with closing(SessionLedger(ledger.data_root_dir)) as writer:
            writer.save_upload_job(
                "new-upload", session_id, status="completed", experiment_id="999"
            )
            writer.upsert_cloud_mirror("999", 0, {"session_id": session_id})
        items = _items(1, 2) if same_session else []
        return _snapshot_response(items, seq=50, after=len(items), total=len(items))

    _snapshot_client(ledger, fetch).sync_once()
    assert ledger.get_cloud_mirror(session_id)["experiment_id"] == "999"
    ledger.apply_mirror_changes(
        [{"kind": "upsert", "experiment_id": 999, "change_seq": 51,
          "session_id": session_id}], cursor_name="experiments", next_cursor="51",
        expected_cursor="50",
    )
    assert ledger.get_cloud_mirror(session_id)["version"] == 51


def test_snapshot_upgrades_same_experiment_uploaded_after_request_started(
    ledger: SessionLedger,
) -> None:
    _seed(ledger)
    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if not request.url.path.endswith("/snapshot"):
            return _response(7, stale=True)
        ledger.save_upload_job("job", "s1", status="completed", experiment_id="999")
        ledger.upsert_cloud_mirror("999", 0, {"session_id": "s1"})
        return _snapshot_response(
            [{"kind": "upsert", "experiment_id": 999, "change_seq": 49,
              "session_id": "s1", "name": "authoritative"}], seq=50, after=1, total=1,
        )
    _snapshot_client(ledger, fetch).sync_once()
    assert ledger.get_cloud_mirror("s1")["version"] == 49
    assert ledger.get_cloud_mirror("s1")["payload"]["name"] == "authoritative"


def test_first_page_cas_discard_releases_server_lease(ledger: SessionLedger) -> None:
    _seed(ledger)
    released = []
    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            released.append(request.url.path)
            return httpx.Response(204)
        if request.url.path.endswith("/snapshot"):
            ledger.set_sync_cursor("experiments", "100")
            return _snapshot_response([], seq=50, after=0, total=0)
        cursor = int(request.url.params["cursor"])
        return _response(cursor, stale=cursor == 7)
    _snapshot_client(ledger, fetch).sync_all()
    assert released == [f"/api/v1/experiments/changes/snapshot/{SNAPSHOT_TOKEN}"]
    assert ledger.get_sync_cursor("experiments") == "100"


def test_recovery_reconciles_latest_completed_upload_after_interrupted_mirror_write(
    ledger: SessionLedger,
) -> None:
    _seed(ledger)
    ledger.save_upload_job("job", "s1", status="completed", experiment_id="2")
    def fetch(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        if not request.url.path.endswith("/snapshot"):
            return _response(7, stale=True)
        return _snapshot_response(
            [{"kind": "upsert", "experiment_id": i, "change_seq": i + 10}
             for i in (1, 2)], seq=50, after=2, total=2,
        )
    _snapshot_client(ledger, fetch).sync_once()
    assert ledger.get_cloud_mirror("s1")["experiment_id"] == "2"
    assert ledger.get_cloud_mirror("s1")["version"] == 12
