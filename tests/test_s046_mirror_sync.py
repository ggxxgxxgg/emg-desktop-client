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

from emg_client.cloud.auth_client import AuthClient, AuthTokens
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


def test_full_resync_replaces_old_mirror_then_continues_paging(ledger: SessionLedger) -> None:
    for session_id in ("vanished", "a", "b"):
        _register(ledger, session_id)
    ledger.upsert_cloud_mirror("30", 7, {"session_id": "vanished"})
    ledger.save_upload_job("job-a", "a", status="completed", experiment_id="40")
    ledger.set_sync_cursor("experiments", "7")
    requests = []
    limits: list[int] = []

    def fetch(cursor: int) -> httpx.Response:
        requests.append(cursor)
        if cursor == 7:
            return _response(7, stale=True)
        if cursor == 0:
            assert ledger.get_cloud_mirror("vanished")["experiment_id"] == "30"
            assert ledger.get_sync_cursor("experiments") == "7"
            return _response(41, {"experiment_id": 40, "change_seq": 41}, more=True)
        if cursor == 41:
            assert ledger.get_cloud_mirror("vanished")["experiment_id"] == "30"
            assert ledger.get_cloud_mirror("a")["payload"] == {}
            assert ledger.get_sync_cursor("experiments") == "7"
            return _response(
                43, {"experiment_id": 42, "change_seq": 43, "session_id": "b"}, more=True
            )
        assert cursor == 43
        assert ledger.get_cloud_mirror("vanished") is None
        assert ledger.get_cloud_mirror("a")["version"] == 41
        assert ledger.get_cloud_mirror("b")["version"] == 43
        return _response(43)

    results = _mirror(ledger, fetch, requested_limits=limits).sync_all()
    assert requests == [7, 0, 41, 43]
    assert limits == [200, 500, 200, 200]
    assert [result.applied for result in results] == [0, 1, 1, 0]
    assert ledger.get_sync_cursor("experiments") == "43"
    assert ledger.get_cloud_mirror("b")["experiment_id"] == "42"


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


def test_resync_rejection_keeps_last_checkpoint_and_stops(ledger: SessionLedger) -> None:
    _register(ledger, "local")
    ledger.upsert_cloud_mirror("30", 7, {"session_id": "local"})
    ledger.set_sync_cursor("experiments", "7")
    requests = []

    def fetch(cursor: int) -> httpx.Response:
        requests.append(cursor)
        return _response(cursor, stale=True)

    with pytest.raises(RuntimeError, match="full mirror resync"):
        _mirror(ledger, fetch).sync_all()
    assert requests == [7, 0]
    assert ledger.get_sync_cursor("experiments") == "7"
    assert ledger.get_cloud_mirror("local")["version"] == 7


@pytest.mark.parametrize("stored_cursor", ["7", "0"])
def test_purge_watermark_rejecting_a_rebuilt_next_page_stops_without_looping(
    ledger: SessionLedger,
    stored_cursor: str,
) -> None:
    _register(ledger, "local")
    ledger.upsert_cloud_mirror("30", 7, {"session_id": "local"})
    ledger.set_sync_cursor("experiments", stored_cursor)
    requests = []

    def fetch(cursor: int) -> httpx.Response:
        requests.append(cursor)
        if cursor == 0:
            return _response(
                10, {"experiment_id": 30, "change_seq": 10, "session_id": "local"}, more=True
            )
        return _response(cursor, stale=True)

    with pytest.raises(RuntimeError, match="full mirror resync"):
        _mirror(ledger, fetch).sync_all()
    assert requests == ([7, 0, 10] if stored_cursor == "7" else [0, 10])
    assert ledger.get_sync_cursor("experiments") == stored_cursor
    assert ledger.get_cloud_mirror("local")["version"] == 7


@pytest.mark.parametrize("continuation_stale", [False, True])
def test_concurrent_advance_discards_prefetched_recovery(
    ledger: SessionLedger, continuation_stale: bool
) -> None:
    _register(ledger, "local")
    ledger.set_sync_cursor("experiments", "7")
    requests = []

    def fetch(cursor: int) -> httpx.Response:
        requests.append(cursor)
        if cursor == 7:
            return _response(7, stale=True)
        if cursor == 0:
            return _response(
                10, {"experiment_id": 30, "change_seq": 10, "session_id": "local"}, more=True
            )
        if cursor == 10:
            with closing(SessionLedger(ledger.data_root_dir)) as writer:
                writer.upsert_cloud_mirror("41", 100, {"session_id": "local"})
                writer.set_sync_cursor("experiments", "100")
            return _response(10, stale=continuation_stale)
        assert cursor == 100
        return _response(100)

    assert _mirror(ledger, fetch).sync_all()[-1].next_cursor == "100"
    assert requests == [7, 0, 10, 100]
    assert ledger.get_sync_cursor("experiments") == "100"
    assert ledger.get_cloud_mirror("local")["experiment_id"] == "41"
