"""Inherited proxy configuration must not prevent offline collection or safe shutdown."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens
from tests.test_s013_cloud_integration import MemoryCredentials


def bad_proxy(monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ALL_PROXY", "socks://proxy-user:proxy-secret@127.0.0.1:7897/")


def test_offline_client_and_saved_session_do_not_parse_bad_proxy_or_create_http(monkeypatch):
    bad_proxy(monkeypatch)
    credentials = MemoryCredentials()
    client = AuthClient("http://127.0.0.1:8080", credentials=credentials)
    client._persist(AuthTokens("access", "refresh"))
    assert client.load_saved_session().access_token == "access"
    assert client._http is None
    client.close()
    client.close()
    assert client._http is None


def test_invalid_proxy_is_reported_only_for_cloud_operation_without_direct_fallback(monkeypatch):
    bad_proxy(monkeypatch)
    original = dict(os.environ)
    client = AuthClient("https://platform.invalid", credentials=MemoryCredentials())
    requests = []
    monkeypatch.setattr(httpx.Client, "request", lambda *a, **k: requests.append((a, k)))
    try:
        with pytest.raises(ApiError) as caught:
            client.login("operator", "password")
        assert caught.value.code == "NETWORK_CONFIGURATION_INVALID"
        assert "代理" in str(caught.value)
        assert "proxy-user" not in str(caught.value) and "proxy-secret" not in str(caught.value)
        assert client._http is None and not requests
        assert dict(os.environ) == original
    finally:
        client.close()


def test_failed_initialization_can_retry_after_environment_correction(monkeypatch):
    bad_proxy(monkeypatch)
    real_client = httpx.Client
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials())
    try:
        with pytest.raises(ApiError):
            client.login("operator", "password")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:7897")
        calls = []

        def construct(**kwargs):
            calls.append(kwargs)
            assert kwargs.get("trust_env", True) is True
            return real_client(transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={
                    "access_token": "access", "refresh_token": "refresh",
                })
            ))

        monkeypatch.setattr(httpx, "Client", construct)
        assert client.login("operator", "password").access_token == "access"
        assert len(calls) == 1
    finally:
        client.close()


def test_first_concurrent_cloud_requests_share_one_lazy_client(monkeypatch):
    original = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
    constructed = []

    def construct(**kwargs):
        constructed.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(httpx, "Client", construct)
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials(),
                        transport=transport)
    assert not constructed
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: client.request("GET", "/probe"), range(8)))
        assert len(constructed) == 1
        assert all(response.json() == {"ok": True} for response in responses)
        client.close()
        with pytest.raises(ApiError) as caught:
            client.request("GET", "/probe")
        assert caught.value.code == "CLIENT_CLOSED"
        assert len(constructed) == 1
    finally:
        client.close()


def test_injected_http_client_stays_usable_and_is_closed(monkeypatch):
    bad_proxy(monkeypatch)
    injected = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"ok": True})
    ))
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials(),
                        http_client=injected)
    assert client.request("GET", "/probe").json() == {"ok": True}
    client.close()
    assert injected.is_closed


@pytest.mark.parametrize("error", [ImportError("missing optional proxy dependency"),
                                  OSError("unreadable CA file")])
def test_network_environment_setup_errors_remain_local_to_cloud_use(monkeypatch, error):
    def fail(**kwargs):
        raise error

    monkeypatch.setattr(httpx, "Client", fail)
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials())
    try:
        with pytest.raises(ApiError) as caught:
            client.request("GET", "/probe")
        assert caught.value.code == "NETWORK_CONFIGURATION_INVALID"
        assert client._http is None
    finally:
        client.close()


def test_unused_injected_transport_is_closed_once_without_building_client(monkeypatch):
    closed = []

    class Transport(httpx.BaseTransport):
        def close(self):
            closed.append(True)

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: pytest.fail("No HTTP before first use"))
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials(),
                        transport=Transport())
    client.close()
    client.close()
    assert closed == [True]


def test_invalid_proxy_logout_still_clears_local_session(monkeypatch):
    bad_proxy(monkeypatch)
    credentials = MemoryCredentials()
    client = AuthClient("http://platform.invalid", credentials=credentials)
    client._tokens = AuthTokens("access", "refresh")
    client._persist(client._tokens)
    try:
        client.logout()
        assert client.tokens is None and not credentials.values
        assert client._http is None
    finally:
        client.close()


def test_gui_starts_and_shows_cloud_configuration_error_without_blocking_local_capture(
    tmp_path, monkeypatch,
):
    bad_proxy(monkeypatch)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.config.models import AppConfig
    from emg_client.gui.app import EmgMainWindow

    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    try:
        window.show()
        app.processEvents()
        assert window.isVisible()
        assert window.cloud_client._http is None
        panel = window.session_panel
        panel.username_edit.setText("operator")
        panel.password_edit.setText("password")
        panel.login_platform()
        import time

        from PySide6.QtTest import QTest

        deadline = time.monotonic() + 3.0
        while panel.is_cloud_busy() and time.monotonic() < deadline:
            QTest.qWait(20)
        assert not panel.is_cloud_busy()
        assert "登录失败" in panel.account_status.text()
        assert "代理" in panel.account_status.text()
        assert window.isVisible()
    finally:
        window.cloud_upload_manager.shutdown()
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
