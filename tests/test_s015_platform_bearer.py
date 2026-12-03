"""The deployed auth response says 'bearer'; the deployed filter expects 'Bearer '."""
from __future__ import annotations

import json

import httpx
import pytest

from emg_client.cloud.auth_client import AuthClient, AuthTokens
from tests.test_s013_cloud_integration import MemoryCredentials


@pytest.mark.parametrize("origin", ["login", "saved", "refresh"])
def test_deployed_lowercase_token_type_authorizes_subsequent_requests(origin):
    credentials = MemoryCredentials()
    headers = []

    def handler(request):
        if request.url.path in ("/api/v1/auth/login", "/api/v1/auth/refresh"):
            return httpx.Response(200, json={
                "access_token": "valid", "refresh_token": "refresh", "token_type": "bearer",
            })
        headers.append(request.headers.get("Authorization"))
        if headers[-1] != "Bearer valid":
            return httpx.Response(401, json={"code": "UNAUTHORIZED", "detail": "请先登录"})
        return httpx.Response(200, json={"ok": True})

    client = AuthClient("https://platform.invalid", credentials=credentials,
                        transport=httpx.MockTransport(handler))
    try:
        if origin == "login":
            client.login("operator", "not-a-real-password")
        else:
            client._persist(AuthTokens("valid", "refresh", "bearer"))
            client.load_saved_session()
            if origin == "refresh":
                client.refresh()
        assert client.request("GET", "/users/me").json() == {"ok": True}
        assert headers == ["Bearer valid"]
        assert json.loads(next(iter(credentials.values.values())))["token_type"] == "bearer"
    finally:
        client.close()


def test_upload_metadata_tags_follow_platform_contract(tmp_path):
    import re

    from emg_client.cloud.upload_worker import ResumableUploadWorker
    from emg_client.storage.sqlite_repo import SessionLedger
    from tests.test_s013_cloud_integration import _bundle

    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(_bundle(tmp_path))
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert len(payload["tags"]) <= 10
        assert all(len(tag) <= 50 and re.fullmatch(r"[A-Za-z0-9_.\-\u3400-\u9fff]+", tag)
                   for tag in payload["tags"])
        assert payload["source"] == "desktop"
        assert payload["experimentName"] == record.display_name
        return httpx.Response(201, json={"uploadId": "id", "chunkSize": 65536})

    client = AuthClient("http://platform.invalid", transport=httpx.MockTransport(handler),
                        credentials=MemoryCredentials())
    worker = ResumableUploadWorker(client, ledger)
    try:
        worker._init_upload(record, tmp_path / "session-1.zip")
        assert requests[-1]["tags"] == []
        record.tags = {"task_group": "baseline", "动作": "握拳"}
        worker._init_upload(record, tmp_path / "session-1.zip")
        assert requests[-1]["tags"] == ["task_group.baseline", "动作.握拳"]
        record.tags = {"bad": "has spaces"}
        with pytest.raises(ValueError, match="标签"):
            worker._init_upload(record, tmp_path / "session-1.zip")
        assert len(requests) == 2
    finally:
        client.close()


def test_full_upload_after_actual_auth_response_shape(tmp_path):
    from emg_client.cloud.upload_worker import ResumableUploadWorker
    from emg_client.storage.sqlite_repo import SessionLedger
    from tests.test_s013_cloud_integration import _bundle

    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(_bundle(tmp_path))
    sequence = []

    def handler(request):
        suffix = request.url.path.removeprefix("/api/v1")
        sequence.append((request.method, suffix))
        if suffix == "/auth/login":
            return httpx.Response(200, json={"access_token": "access", "refresh_token": "refresh",
                                             "token_type": "bearer", "expires_in": 1800})
        assert request.headers["Authorization"] == "Bearer access"
        if suffix == "/uploads":
            body = json.loads(request.content)
            assert body["tags"] == [] and body["source"] == "desktop"
            return httpx.Response(201, json={"uploadId": "upload", "chunkSize": 1024 * 1024})
        if suffix.endswith("/chunks/0"):
            return httpx.Response(200, json={"receivedBytes": len(request.content)})
        if suffix.endswith("/complete"):
            assert json.loads(request.content)["expectedFileHash"] == record.sha256
            return httpx.Response(200, json={"uploadId": "upload"})
        if suffix == "/uploads/upload":
            return httpx.Response(200, json={"ingest_status": "completed", "experiment_id": 9})
        return httpx.Response(404)

    client = AuthClient("https://platform.invalid", credentials=MemoryCredentials(),
                        transport=httpx.MockTransport(handler))
    try:
        client.login("operator", "not-a-real-password")
        result = ResumableUploadWorker(client, ledger).upload(record)
        assert result.experiment_id == 9
        assert ledger.get_session(record.session_id).uploaded
        assert ledger.get_cloud_mirror(record.session_id)["experiment_id"] == "9"
        assert sequence == [("POST", "/auth/login"), ("POST", "/uploads"),
                            ("PUT", "/uploads/upload/chunks/0"),
                            ("POST", "/uploads/upload/complete"), ("GET", "/uploads/upload")]
    finally:
        client.close()
