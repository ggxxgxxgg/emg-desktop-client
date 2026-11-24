"""Incremental cloud experiment mirror and optimistic-lock helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from emg_client.cloud.auth_client import ApiError, AuthClient
from emg_client.storage.sqlite_repo import SessionLedger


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


class MirrorSyncClient:
    def __init__(self, client: AuthClient, ledger: SessionLedger, *, page_size: int = 200) -> None:
        self.client = client
        self.ledger = ledger
        self.page_size = max(1, min(500, int(page_size)))

    def sync_once(self) -> MirrorSyncResult:
        raw_cursor = self.ledger.get_sync_cursor("experiments")
        cursor = int(raw_cursor or 0)
        response = self.client.request(
            "GET", "/experiments/changes", params={"cursor": cursor, "limit": self.page_size}
        )
        payload = response.json()
        applied = purged = 0
        for item in payload.get("items", []):
            if item.get("kind") == "purged":
                self.ledger.delete_cloud_mirror(str(item.get("experiment_id")))
                purged += 1
            else:
                experiment_id = item.get("experiment_id")
                if experiment_id is None:
                    continue
                self.ledger.upsert_cloud_mirror(
                    str(experiment_id), int(item.get("change_seq") or 0), item
                )
                applied += 1
        next_cursor = payload.get("next_cursor", cursor)
        self.ledger.set_sync_cursor("experiments", str(next_cursor))
        return MirrorSyncResult(
            applied=applied,
            purged=purged,
            next_cursor=str(next_cursor),
            has_more=bool(payload.get("has_more")),
            requires_full_resync=bool(payload.get("requires_full_resync")),
        )

    def sync_all(self) -> list[MirrorSyncResult]:
        results: list[MirrorSyncResult] = []
        while True:
            result = self.sync_once()
            results.append(result)
            if result.requires_full_resync:
                self.ledger.set_sync_cursor("experiments", "0")
                break
            if not result.has_more:
                break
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
