"""Incremental cloud experiment mirror and optimistic-lock helpers."""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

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
            if int(raw_cursor or 0) == 0:
                result = self._recover(raw_cursor)
            else:
                page = self._fetch_page(int(raw_cursor), self.page_size)
                result = (
                    self._recover(raw_cursor) if page.requires_full_resync
                    else self._apply_page(page, raw_cursor)
                )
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
        counts = self.ledger.apply_mirror_changes(
            page.items,
            cursor_name=_CURSOR_NAME,
            next_cursor=str(page.next_cursor),
            expected_cursor=expected_cursor,
        )
        if counts is None:
            return None
        return MirrorSyncResult(*counts, str(page.next_cursor), page.has_more, False)

    def _recover(self, expected_cursor: str | None) -> MirrorSyncResult | None:
        token: str | None = None
        seq: int | None = None
        total: int | None = None
        after = last_version = 0
        started_at = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        try:
            # A disk file bounds memory to one page and holds no ledger write lock
            # while the network is in flight. It is unlinked even on failed recovery.
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as staged:
                while True:
                    if self.ledger.get_sync_cursor(_CURSOR_NAME) != expected_cursor:
                        return None
                    params: dict[str, Any] = {"limit": _MAX_PAGE_SIZE, "after": after}
                    if token is not None:
                        params["snapshot_token"] = token
                    payload = self.client.request(
                        "GET", "/experiments/changes/snapshot", params=params,
                        timeout=130.0 if token is None else 30.0,
                    ).json()
                    if not isinstance(payload, dict):
                        raise RuntimeError("invalid mirror snapshot response")
                    page_token = payload.get("snapshot_token")
                    try:
                        if not isinstance(page_token, str) or str(UUID(page_token)) != page_token:
                            raise ValueError
                    except ValueError as exc:
                        raise RuntimeError("invalid mirror snapshot token") from exc
                    if token is None:
                        token = page_token
                    if self.ledger.get_sync_cursor(_CURSOR_NAME) != expected_cursor:
                        return None
                    numbers = [payload.get(k) for k in (
                        "snapshot_seq", "next_cursor", "next_after", "total_items"
                    )]
                    if any(type(n) is not int or n < 0 for n in numbers):
                        raise RuntimeError("invalid mirror snapshot counters")
                    page_seq, next_cursor, next_after, page_total = numbers
                    if seq is None:
                        seq, total = page_seq, page_total
                    items = payload.get("items")
                    more = payload.get("has_more")
                    if (page_token != token or page_seq != seq or next_cursor != seq
                            or page_total != total or not isinstance(items, list)
                            or len(items) > _MAX_PAGE_SIZE or type(more) is not bool
                            or next_after != after + len(items) or next_after > total
                            or more != (next_after < total) or (more and not items)):
                        raise RuntimeError("inconsistent mirror snapshot page")
                    for item in items:
                        if (not isinstance(item, dict) or item.get("kind") != "upsert"
                                or type(item.get("experiment_id")) is not int
                                or item["experiment_id"] <= 0
                                or type(item.get("change_seq")) is not int
                                or not last_version < item["change_seq"] <= seq):
                            raise RuntimeError("invalid mirror snapshot item")
                        last_version = item["change_seq"]
                        staged.write(json.dumps(item, ensure_ascii=False) + "\n")
                    after = next_after
                    if not more:
                        break
                staged.seek(0)
                counts = self.ledger.apply_mirror_changes(
                    (json.loads(line) for line in staged),
                    cursor_name=_CURSOR_NAME,
                    next_cursor=str(seq),
                    expected_cursor=expected_cursor,
                    reset=True,
                    snapshot_started_at=started_at,
                )
                if counts is None:
                    return None
                return MirrorSyncResult(*counts, str(seq), False, False)
        finally:
            if token is not None:
                try:
                    self.client.request(
                        "DELETE", f"/experiments/changes/snapshot/{token}", timeout=5.0
                    )
                except Exception:
                    # Expiring server leases cover interrupted/offline clients. Cleanup
                    # failure must not mask a fetch error or a committed publication.
                    logging.getLogger(__name__).warning("Could not release mirror snapshot")

    def sync_all(self) -> list[MirrorSyncResult]:
        results: list[MirrorSyncResult] = []
        recovered = False
        while True:
            raw_cursor = self.ledger.get_sync_cursor(_CURSOR_NAME)
            if int(raw_cursor or 0) == 0 and not recovered:
                result = self._recover(raw_cursor)
                was_snapshot = True
            else:
                page = self._fetch_page(int(raw_cursor or 0), self.page_size)
                was_snapshot = page.requires_full_resync
                if was_snapshot:
                    if recovered:
                        raise RuntimeError("platform repeatedly requires a full mirror resync")
                    result = self._recover(raw_cursor)
                else:
                    result = self._apply_page(page, raw_cursor)
            if result is None:
                continue
            results.append(result)
            if was_snapshot:
                recovered = True
                # Capture writes committed after the snapshot read view. Even an
                # empty snapshot has a global sequence boundary for this continuation.
                continue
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
