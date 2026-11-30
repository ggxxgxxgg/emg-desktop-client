"""Incremental cloud experiment mirror and optimistic-lock helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from emg_client.cloud.auth_client import ApiError, AuthClient
from emg_client.storage.sqlite_repo import SessionLedger

_CURSOR_NAME = "experiments"
_MAX_PAGE_SIZE = 500


@dataclass(frozen=True, slots=True)
class MirrorSyncResult:
    applied: int
    purged: int
    next_cursor: str | None
    has_more: bool
    requires_full_resync: bool


@dataclass(frozen=True, slots=True)
class MetadataConflict:
    experiment_id: int | str
    current_change_seq: int | None
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ChangesPage:
    cursor: int
    next_cursor: int
    items: list[dict[str, Any]]
    has_more: bool
    requires_full_resync: bool


class MirrorSyncClient:
    def __init__(self, client: AuthClient, ledger: SessionLedger, *, page_size: int = 200) -> None:
        self.client = client
        self.ledger = ledger
        self.page_size = max(1, min(_MAX_PAGE_SIZE, int(page_size)))

    def sync_once(self) -> MirrorSyncResult:
        while True:
            raw_cursor = self.ledger.get_sync_cursor(_CURSOR_NAME)
            page = self._fetch_page(int(raw_cursor or 0), self.page_size)
            result = self._apply_page(page, raw_cursor)
            if result is not None:
                return result

    def _fetch_page(self, cursor: int, limit: int) -> _ChangesPage:
        response = self.client.request(
            "GET", "/experiments/changes", params={"cursor": cursor, "limit": limit}
        )
        payload = response.json()
        next_cursor = int(payload.get("next_cursor", cursor))
        has_more = bool(payload.get("has_more"))
        stale = bool(payload.get("requires_full_resync"))
        if not stale and (next_cursor < cursor or (has_more and next_cursor == cursor)):
            raise RuntimeError("platform changes feed did not advance its cursor")
        items = payload.get("items", [])
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise RuntimeError("platform changes feed returned invalid items")
        return _ChangesPage(cursor, next_cursor, items, has_more, stale)

    def _apply_page(
        self, page: _ChangesPage, expected_cursor: str | None
    ) -> MirrorSyncResult | None:
        if page.requires_full_resync:
            if self.ledger.get_sync_cursor(_CURSOR_NAME) != expected_cursor:
                return None
            return MirrorSyncResult(0, 0, str(page.next_cursor), page.has_more, True)
        # A cursor-zero snapshot omits purged experiments. Clear old rows with its first page.
        counts = self.ledger.apply_mirror_changes(
            page.items,
            cursor_name=_CURSOR_NAME,
            next_cursor=str(page.next_cursor),
            expected_cursor=expected_cursor,
            reset=page.cursor == 0,
        )
        if counts is None:
            return None
        applied, purged = counts
        return MirrorSyncResult(applied, purged, str(page.next_cursor), page.has_more, False)

    def _fetch_recovery(
        self, expected_cursor: str | None
    ) -> tuple[_ChangesPage, _ChangesPage | None] | None:
        first = self._fetch_page(0, _MAX_PAGE_SIZE)
        # A full page can still end below the server's purge watermark. Verify continuation
        # before replacing the existing mirror and keep the response for its own transaction.
        continuation = (
            self._fetch_page(first.next_cursor, self.page_size)
            if first.has_more and not first.requires_full_resync
            else None
        )
        if first.requires_full_resync or (
            continuation is not None and continuation.requires_full_resync
        ):
            if self.ledger.get_sync_cursor(_CURSOR_NAME) != expected_cursor:
                return None
            raise RuntimeError("platform repeatedly requires a full mirror resync")
        return first, continuation

    def sync_all(self) -> list[MirrorSyncResult]:
        results: list[MirrorSyncResult] = []
        rejected_cursor: str | None = None
        restarted = False
        prefetched: _ChangesPage | None = None
        while True:
            raw_cursor = self.ledger.get_sync_cursor(_CURSOR_NAME)
            cursor = int(raw_cursor or 0)
            continuation = None
            if cursor == 0 or raw_cursor == rejected_cursor:
                recovery = self._fetch_recovery(raw_cursor)
                if recovery is None:
                    continue
                page, continuation = recovery
            elif prefetched is not None and cursor == prefetched.cursor:
                page = prefetched
            else:
                page = self._fetch_page(cursor, self.page_size)
            prefetched = None
            result = self._apply_page(page, raw_cursor)
            if result is None:
                continue
            results.append(result)
            if result.requires_full_resync:
                if page.cursor == 0 or restarted:
                    raise RuntimeError("platform repeatedly requires a full mirror resync")
                rejected_cursor = raw_cursor
                restarted = True
                continue
            rejected_cursor = None
            prefetched = continuation
            if not result.has_more:
                return results

    def update_metadata(
        self,
        experiment_id: int | str,
        *,
        name: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        expected_change_seq: int | None = None,
    ) -> dict[str, Any] | MetadataConflict:
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        if tags is not None:
            body["tags"] = tags
        if expected_change_seq is not None:
            body["expected_change_seq"] = expected_change_seq
        try:
            payload = self.client.request("PUT", f"/experiments/{experiment_id}", json=body).json()
        except ApiError as exc:
            if exc.status_code != 409:
                raise
            return MetadataConflict(
                experiment_id=experiment_id,
                current_change_seq=(exc.payload or {}).get("current_change_seq"),
                payload=exc.payload if isinstance(exc.payload, dict) else {},
            )
        if isinstance(payload, dict):
            self.ledger.upsert_cloud_mirror(
                str(experiment_id),
                int(payload.get("change_seq") or expected_change_seq or 0),
                payload,
            )
        return payload


__all__ = ["MetadataConflict", "MirrorSyncClient", "MirrorSyncResult"]
