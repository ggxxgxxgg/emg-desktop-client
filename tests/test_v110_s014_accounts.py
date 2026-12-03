"""S014 API, lifecycle, and desktop account acceptance regressions."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens, UserProfile
from emg_client.config.models import AppConfig
from emg_client.gui.account_dialogs import (
    AccountCenterDialog,
    ChangePasswordDialog,
    LoginRegisterDialog,
    password_strength,
    validate_password,
    validate_registration,
)
from emg_client.gui.app import EmgMainWindow
from tests.test_s013_cloud_integration import MemoryCredentials

PROFILE = {"id": 7, "username": "researcher", "real_name": "林研究员", "role": "LAB_LEADER",
           "email": "lab@example.org", "group_id": 4, "last_login_at": "2026-12-03T02:15:00Z"}
TOKENS = {"access_token": "access", "refresh_token": "refresh"}


def client_for(handler):
    return AuthClient("http://platform.invalid", credentials=MemoryCredentials(),
                      transport=httpx.MockTransport(handler))


def authenticated_client(handler):
    client = client_for(handler)
    client._tokens = AuthTokens(**TOKENS)
    client._profile = UserProfile.placeholder()
    client._persist(client.tokens)
    return client


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("status", [200, 202])
def test_register_is_anonymous_and_uses_exact_contract(status):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json={"message": "等待审批"})

    client = authenticated_client(handler)
    result = client.register(username="researcher", password="Password1", email="", reason="  ")
    assert result["message"] == "等待审批"
    request = requests[-1]
    assert request.url.path == "/api/v1/registration"
    assert "Authorization" not in request.headers
    assert json.loads(request.content) == {"username": "researcher", "password": "Password1"}
    client.register(username="researcher", password="Password1", email="a@b.org",
                    real_name="真实姓名", reason="科研采集")
    assert json.loads(requests[-1].content) == {
        "username": "researcher", "password": "Password1", "email": "a@b.org",
        "realName": "真实姓名", "reason": "科研采集",
    }
    client.close()


def test_profile_model_and_me_contract():
    def handler(request):
        assert request.url.path == "/api/v1/auth/me"
        assert request.headers["Authorization"] == "Bearer access"
        return httpx.Response(200, json=PROFILE)

    client = authenticated_client(handler)
    assert client.me() == UserProfile(**PROFILE)
    assert client.profile.display_name == "林研究员"
    assert UserProfile(real_name=" ", username="alice").display_name == "alice"
    assert UserProfile.placeholder().display_name == "研究员"
    client.close()


@pytest.mark.parametrize("status", [429, 500, 503, 401, 403])
def test_profile_refresh_failure_keeps_only_recoverable_sessions(status):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(status, json={"detail": "refresh error"})
        return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})

    client = authenticated_client(handler)
    with pytest.raises(ApiError) as caught:
        client.me()
    assert caught.value.status_code == status
    assert len(calls) == 2
    assert bool(client.tokens) == (status not in (401, 403))
    assert bool(client.profile) == bool(client.tokens)
    assert bool(client.credentials.values) == bool(client.tokens)
    client.close()


def test_me_rejected_after_successful_refresh_clears_credentials():
    def handler(request):
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(200, json=TOKENS)
        return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})

    client = authenticated_client(handler)
    with pytest.raises(ApiError):
        client.me()
    assert client.tokens is client.profile is None
    assert not client.credentials.values
    client.close()


@pytest.mark.parametrize("status", [204, 401, 429])
def test_change_password_contract_and_business_401_no_refresh(status):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.url.path == "/api/v1/users/me/password"
        assert json.loads(request.content) == {"oldPassword": "old", "newPassword": "NewPass123",
                                               "currentRefreshToken": "refresh"}
        return httpx.Response(status, json={"code": "INVALID_CREDENTIALS"})

    client = authenticated_client(handler)
    if status == 204:
        client.change_password("old", "NewPass123")
    else:
        with pytest.raises(ApiError) as caught:
            client.change_password("old", "NewPass123")
        assert caught.value.status_code == status
    assert len(calls) == 1
    assert client.tokens and client.credentials.values
    client.close()


def test_change_password_expired_access_retries_with_current_refresh_token():
    calls = []

    def handler(request):
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-refresh"})
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})
        assert request.headers["Authorization"] == "Bearer new"
        return httpx.Response(204)

    client = authenticated_client(handler)
    client.change_password("old", "NewPass123")
    assert [body["currentRefreshToken"] for body in calls] == ["refresh", "new-refresh"]
    client.close()


@pytest.mark.parametrize("operation", ["me", "refresh", "login"])
@pytest.mark.parametrize("next_action", ["logout", "login"])
def test_late_auth_operations_cannot_restore_old_session(operation, next_action):
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        path = request.url.path
        if path.endswith(f"/auth/{operation}") and not entered.is_set():
            entered.set()
            assert release.wait(3)
            return httpx.Response(200, json=PROFILE if operation == "me" else TOKENS)
        if path.endswith("/auth/login"):
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-ref"})
        return httpx.Response(204)

    client = authenticated_client(handler)
    fn = (lambda: client.login("old-user", "pw")) if operation == "login" else (
        getattr(client, operation))
    with ThreadPoolExecutor() as pool:
        future = pool.submit(fn)
        assert entered.wait(1)
        if next_action == "logout":
            client.logout()
        else:
            client.login("new-user", "pw")
        release.set()
        with pytest.raises(ApiError, match="账号状态已变更"):
            future.result(2)
    assert client.access_token == ("new" if next_action == "login" else None)
    assert client.profile == (UserProfile.placeholder() if next_action == "login" else None)
    client.close()


def test_logout_offline_and_slow_keyring_never_blocks_state_read():
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    client = authenticated_client(handler)
    original = client.credentials.delete_password

    def slow_delete(*args):
        entered.set()
        assert release.wait(3)
        original(*args)

    client.credentials.delete_password = slow_delete
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.logout)
        assert entered.wait(1)
        started = time.monotonic()
        assert client.tokens is client.profile is None
        assert time.monotonic() - started < 0.1
        release.set()
        future.result(2)
    assert not client.credentials.values
    client.close()


@pytest.mark.parametrize(("username", "valid"), [
    ("ab", False), ("abc", True), ("a" * 50, True), ("a" * 51, False),
    ("1abc", False), ("中abc", False), ("a.-_1", True), ("a b", False),
])
def test_registration_username_boundaries(username, valid):
    errors = validate_registration(
        username=username, password="Password1", confirmation="Password1")
    assert ("username" not in errors) == valid


@pytest.mark.parametrize("password,valid", [
    ("Aa12345", False), ("Aa123456", True), ("A1" + "a" * 126, True),
    ("A1" + "a" * 127, False), ("abcde123", False), ("ABCDE123", False), ("Abcdefgh", False),
])
def test_password_policy_boundaries(password, valid):
    assert (not validate_password(password, password)) == valid
    assert validate_password("Password1", "different")


@pytest.mark.parametrize("key,value,valid", [
    ("email", "", True), ("email", "a@b.org", True), ("email", "a@b", False),
    ("email", "a" * 114 + "@b.org", True), ("email", "a" * 115 + "@b.org", False),
    ("real_name", "名" * 100, True), ("real_name", "名" * 101, False),
    ("reason", "理" * 500, True), ("reason", "理" * 501, False),
])
def test_optional_field_boundaries(key, value, valid):
    errors = validate_registration(username="abc", password="Password1", confirmation="Password1",
                                   **{key: value})
    assert (key not in errors) == valid
    assert password_strength("") == 0
    assert password_strength("StrongPassword1!") == 4


def test_login_updates_shared_header_and_lazy_management(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(AuthClient, "load_saved_session", lambda self: None)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client.credentials = MemoryCredentials()
    window.cloud_client._transport = httpx.MockTransport(lambda r: httpx.Response(
        200, json=TOKENS if r.url.path.endswith("/login") else PROFILE))
    try:
        window.show()
        window.account_button.click()
        dialog = window.account_controller.dialog
        assert isinstance(dialog, LoginRegisterDialog)
        dialog.username.setText("researcher")
        dialog.password.setText("Password1")
        dialog.submit()
        assert not dialog.username.isEnabled()
        wait_for(lambda: window.account_controller.dialog is None)
        assert window.account_button.text() == "林研究员"
        assert not window.session_panel_created
        assert window.session_panel.account_pill.text() == "林研究员"
        assert not hasattr(window.session_panel, "account_panel")
    finally:
        dispose(window)


@pytest.mark.parametrize("status,message", [(401, "用户名或密码错误"), (403, "账号审批中"),
                                            (429, "操作过于频繁"), (503, "暂不可用")])
def test_login_error_messages(qapp, status, message):
    client = client_for(lambda r: httpx.Response(status, json={"detail": "账号审批中"}))
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("pw")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert message in dialog.error.text()
    assert dialog.username.isEnabled()
    dispose(dialog)
    client.close()


def test_registration_validation_and_202_confirmation(qapp):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(202, json={"message": "申请已进入审批队列"})

    client = client_for(handler)
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.switch_view()
    dialog.submit()
    assert not requests
    assert dialog.field_errors["username"].isVisible()
    for key, value in {"username": "researcher", "password": "Password1",
                       "confirmation": "Password1"}.items():
        dialog.fields[key].setText(value)
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert dialog._notice.text() == "申请已进入审批队列"
    assert dialog._registering
    dialog._notice.accept()
    assert not dialog._registering
    assert dialog.username.text() == "researcher"
    dispose(dialog)
    client.close()


def test_account_center_devices_confirmation_password_and_logout(qapp):
    requests = []
    devices = [
        {"tokenId": 1, "deviceLabel": "本机采集工作站", "createdIp": "192.0.2.1", "isCurrent": True,
         "lastUsedAt": "2026-12-03T02:15:00Z"},
        {"tokenId": 2, "deviceLabel": "旧采集工作站", "createdIp": "192.0.2.2", "isCurrent": False},
    ]

    def handler(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=devices)
        if request.method == "DELETE":
            devices.pop()
        return httpx.Response(204)

    client = authenticated_client(handler)
    client._profile = UserProfile(**PROFILE)
    dialog = AccountCenterDialog(client)
    dialog.open()
    wait_for(lambda: not dialog.busy)
    assert dialog.display_name.text() == "林研究员"
    assert not dialog.device_buttons[0].isEnabled()
    dialog.device_buttons[1].click()
    assert len(requests) == 1
    dialog._confirm.done(QMessageBox.StandardButton.No)
    assert len(requests) == 1
    dialog.device_buttons[1].click()
    dialog._confirm.done(QMessageBox.StandardButton.Yes)
    wait_for(lambda: len(dialog.device_buttons) == 1 and not dialog.busy)
    assert requests[1].url.path.endswith("/devices/2")
    dialog.change_password()
    change = dialog._password_dialog
    change.current_password.setText("old")
    change.new_password.setText("NewPassword123!")
    change.confirmation.setText("NewPassword123!")
    change.submit()
    wait_for(lambda: not change.busy)
    wait_for(lambda: len([r for r in requests if r.method == "GET"]) == 3 and not dialog.busy)
    for box in dialog.findChildren(QMessageBox):
        box.accept()
    dialog.logout()
    wait_for(lambda: not dialog.isVisible())
    assert client.tokens is client.profile is None
    assert not client.credentials.values
    dispose(dialog)
    client.close()


@pytest.mark.parametrize("status,code,message", [(401, "INVALID_CREDENTIALS", "当前密码错误"),
                                                (429, "RATE_LIMITED", "操作过于频繁")])
def test_change_password_dialog_failure(qapp, status, code, message):
    client = authenticated_client(lambda r: httpx.Response(status, json={"code": code}))
    dialog = ChangePasswordDialog(client)
    dialog.open()
    dialog.current_password.setText("old")
    dialog.new_password.setText("Password123!")
    dialog.confirmation.setText("Password123!")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert message in dialog.error.text()
    assert client.tokens
    dispose(dialog)
    client.close()


@pytest.mark.parametrize("ending", ["close", "reject", "delete"])
def test_late_dialog_callback_is_detached_and_does_not_block_gui(qapp, ending):
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        entered.set()
        assert release.wait(3)
        return httpx.Response(503, json={"detail": "later"})

    client = authenticated_client(handler)
    dialog = AccountCenterDialog(client)
    dialog.open()
    assert entered.wait(1)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(5)
    QTest.qWait(50)
    assert len(ticks) >= 2
    jobs = dialog.jobs
    if ending == "delete":
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    else:
        getattr(dialog, ending)()
    assert jobs.closed
    release.set()
    QTest.qWait(50)
    timer.stop()
    if ending != "delete":
        dispose(dialog)
    client.close()


@pytest.mark.parametrize("response", ["offline", 429, 503, 401])
def test_startup_profile_recovery_nonblocking_and_classifies_errors(qapp, tmp_path, monkeypatch,
                                                                   response):
    entered, release = threading.Event(), threading.Event()

    def restore(self):
        self._tokens = AuthTokens(**TOKENS)
        self._profile = UserProfile.placeholder()
        return self.tokens

    def handler(request):
        entered.set()
        assert release.wait(3)
        if response == "offline":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(response, json={"detail": "unavailable"})

    monkeypatch.setattr(AuthClient, "load_saved_session", restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client.credentials = MemoryCredentials()
    window.cloud_client._transport = httpx.MockTransport(handler)
    try:
        window.show()
        wait_for(lambda: entered.is_set())
        assert window._credential_restore_finished
        assert not window.session_panel_created
        assert window.account_button.text() == "研究员"
        release.set()
        if response == 401:
            wait_for(lambda: window.account_button.text() == "登录 / 未登录")
        else:
            QTest.qWait(100)
            assert window.account_button.text() == "研究员"
            assert window.cloud_client.tokens
    finally:
        release.set()
        dispose(window)


def test_corrupt_slow_keyring_read_does_not_delete_new_login():
    entered, release = threading.Event(), threading.Event()
    client = client_for(lambda r: httpx.Response(200, json=TOKENS))

    def slow_read(*_args):
        entered.set()
        assert release.wait(3)
        return "broken old JSON"

    client.credentials.get_password = slow_read
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.load_saved_session)
        assert entered.wait(1)
        client.login("researcher", "password")
        release.set()
        assert future.result(2) == client.tokens
    assert client.credentials.values
    client.close()


def test_inflight_request_and_refresh_do_not_cross_accounts():
    entered, release = threading.Event(), threading.Event()
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("/users/me/password"):
            entered.set()
            assert release.wait(3)
            return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-ref"})

    client = authenticated_client(handler)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.change_password, "old", "NewPassword1")
        assert entered.wait(1)
        client.login("new-user", "pw")
        release.set()
        with pytest.raises(ApiError) as caught:
            future.result(2)
        assert caught.value.code == "SESSION_CHANGED"
    assert len(requests) == 2
    assert json.loads(requests[0].content)["currentRefreshToken"] == "refresh"
    assert client.access_token == "new"
    client.close()


def test_account_center_profile_refresh_and_device_retry(qapp):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/auth/me"):
            return httpx.Response(200, json=PROFILE)
        return httpx.Response(503, json={}) if len(calls) == 1 else httpx.Response(200, json=[])

    client = authenticated_client(handler)
    dialog = AccountCenterDialog(client)
    dialog.open()
    wait_for(lambda: not dialog.busy)
    assert dialog.retry_button.isVisible()
    assert "暂不可用" in dialog.error.text()
    client.me()
    wait_for(lambda: dialog.display_name.text() == "林研究员")
    dialog.retry_button.click()
    wait_for(lambda: not dialog.busy)
    assert not dialog.retry_button.isVisible()
    assert not dialog.error.isVisible()
    dispose(dialog)
    client.close()


def test_close_window_during_profile_fetch_ignores_completion(qapp, tmp_path, monkeypatch):
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()

    def restore(self):
        self._tokens = AuthTokens(**TOKENS)
        return self.tokens

    def handler(request):
        entered.set()
        assert release.wait(3)
        returned.set()
        return httpx.Response(200, json=PROFILE)

    monkeypatch.setattr(AuthClient, "load_saved_session", restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client._transport = httpx.MockTransport(handler)
    window.show()
    wait_for(entered.is_set)
    assert not window.session_panel_created
    window.close()
    release.set()
    assert returned.wait(2)
    QTest.qWait(50)
    assert window.account_controller.jobs.closed
    assert not window.session_panel_created
    dispose(window)


def test_login_network_error_and_offline_profile_fallback(qapp):
    def handler(request):
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json=TOKENS)
        raise httpx.ConnectError("offline", request=request)

    client = client_for(handler)
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("password")
    dialog.submit()
    wait_for(lambda: not dialog.isVisible())
    assert client.profile == UserProfile.placeholder()
    assert client.tokens
    dispose(dialog)
    client.close()

    client = client_for(lambda r: (_ for _ in ()).throw(httpx.ConnectError("offline", request=r)))
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("password")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert "网络" in dialog.error.text()
    dispose(dialog)
    client.close()


def test_login_does_not_scroll_for_hidden_registration_form(qapp):
    from PySide6.QtWidgets import QScrollArea

    client = client_for(lambda r: httpx.Response(200, json={}))
    dialog = LoginRegisterDialog(client)
    dialog.open()
    QTest.qWait(20)
    assert not dialog.findChild(QScrollArea).verticalScrollBar().isVisible()
    dialog.switch_view()
    dialog.resize(500, 480)
    QTest.qWait(20)
    assert dialog.findChild(QScrollArea).verticalScrollBar().isVisible()
    assert dialog.submit_button.isVisible()
    assert dialog.cancel_button.isVisible()
    dispose(dialog)
    client.close()


def test_registration_strips_http_client_default_auth():
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(202, json={})

    http = httpx.Client(headers={"Authorization": "Bearer default-token"},
                        auth=("default-user", "default-password"),
                        transport=httpx.MockTransport(handler))
    client = AuthClient("http://platform.invalid", http_client=http,
                        credentials=MemoryCredentials())
    assert "message" in client.register(username="user", password="Password1")
    client.close()


def test_unavailable_keyring_read_does_not_delete_persisted_session():
    client = client_for(lambda r: httpx.Response(200, json={}))
    client._persist(AuthTokens(**TOKENS))
    client.credentials.get_password = lambda *_args: None  # Temporarily unavailable backend.
    assert client.load_saved_session() is None
    assert client.credentials.values
    client.close()
