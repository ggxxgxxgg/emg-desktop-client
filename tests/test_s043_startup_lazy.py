"""S043 startup, lazy management construction, and credential restore regressions."""

from __future__ import annotations

import threading
import time

import httpx
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import QApplication

from emg_client.cloud.auth_client import AuthClient, AuthTokens
from emg_client.config.models import AppConfig
from emg_client.gui.app import EmgMainWindow


def _app(monkeypatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _dispose(app: QApplication, window: EmgMainWindow) -> None:
    window._credential_restore_active = False
    window.cloud_upload_manager.shutdown()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_management_page_is_constructed_once_on_first_visit(tmp_path, monkeypatch) -> None:
    app = _app(monkeypatch)
    monkeypatch.setattr(AuthClient, "load_saved_session", lambda self: None)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    try:
        assert not window.session_panel_created
        first_visit_started = time.perf_counter()
        window._select_page(1)
        first_elapsed = time.perf_counter() - first_visit_started
        panel = window.session_panel
        assert window.session_panel_created
        assert panel.upload_button.text() == "上传到平台"
        assert panel.replay_button.text() == "打开平台回放"

        window._select_page(0)
        window._select_page(1)
        assert window.session_panel is panel
        assert first_elapsed >= 0
    finally:
        _dispose(app, window)


def test_saved_credentials_restore_off_gui_thread_and_update_lazy_page(
    tmp_path, monkeypatch,
) -> None:
    app = _app(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    worker_threads: list[str] = []

    def slow_restore(self):
        worker_threads.append(threading.current_thread().name)
        entered.set()
        assert release.wait(3)
        tokens = AuthTokens("saved-access", "saved-refresh")
        with self._refresh_lock:
            self._tokens = tokens
            self._token_version += 1
        return tokens

    monkeypatch.setattr(AuthClient, "load_saved_session", slow_restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client._transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"username": "researcher"}),
    )
    try:
        window.show()
        app.processEvents()
        assert entered.wait(1)
        assert worker_threads == ["emg-keyring-restore"]
        assert not window.session_panel_created

        panel = window.session_panel
        release.set()
        deadline = time.monotonic() + 2
        while not window._credential_restore_finished and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert window._credential_restore_finished
        assert "已登录平台" in panel.account_status.text()
        assert panel.account_pill.text() in ("研究员", "researcher")
    finally:
        release.set()
        _dispose(app, window)


def test_close_ignores_late_credential_restore_callback(tmp_path, monkeypatch) -> None:
    app = _app(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    restore_returned = threading.Event()

    def slow_restore(self):
        entered.set()
        assert release.wait(3)
        try:
            return AuthTokens("late-access", "late-refresh")
        finally:
            restore_returned.set()

    monkeypatch.setattr(AuthClient, "load_saved_session", slow_restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.show()
    app.processEvents()
    assert entered.wait(1)
    panel = window.session_panel
    window.close_deferred = True
    window.close()
    assert not window._credential_restore_active
    release.set()
    assert restore_returned.wait(1)
    window._on_saved_session_restored(
        AuthTokens("late-access", "late-refresh"), (None, time.perf_counter()),
    )
    assert window._credential_restore_ignored_callbacks == 1
    assert window._credential_restore_tokens is None
    assert panel.account_status.text() != "已恢复平台登录"
    window.close_deferred = False
    _dispose(app, window)


def test_saved_restore_does_not_overwrite_newer_auth_state() -> None:
    entered = threading.Event()
    release = threading.Event()

    class SlowCredentials:
        def get_password(self, _service: str, _username: str) -> str:
            entered.set()
            assert release.wait(3)
            return '{"access_token":"old","refresh_token":"old-refresh"}'

        def set_password(self, *_args: str) -> None:
            pass

        def delete_password(self, *_args: str) -> None:
            pass

    client = AuthClient("http://platform.invalid", credentials=SlowCredentials())
    result: list[AuthTokens | None] = []
    thread = threading.Thread(target=lambda: result.append(client.load_saved_session()))
    thread.start()
    assert entered.wait(1)
    newer = AuthTokens("new", "new-refresh")
    with client._refresh_lock:
        client._tokens = newer
        client._token_version += 1
    release.set()
    thread.join(2)
    try:
        assert not thread.is_alive()
        assert result == [newer]
        assert client.tokens == newer
    finally:
        client.close()


def test_window_stylesheet_accessor_tracks_single_application_theme(
    tmp_path, monkeypatch,
) -> None:
    app = _app(monkeypatch)
    previous_stylesheet = app.styleSheet()
    previous_palette = QPalette(app.palette())
    previous_font = QFont(app.font())
    previous_theme = app.property("emg_theme")
    monkeypatch.setattr(AuthClient, "load_saved_session", lambda self: None)
    setter = app.setStyleSheet
    calls: list[str] = []

    def record_stylesheet(stylesheet: str) -> None:
        calls.append(stylesheet)
        setter(stylesheet)

    monkeypatch.setattr(app, "setStyleSheet", record_stylesheet)
    current_theme = app.property("emg_theme") or "light"
    first_config = AppConfig(data_root_dir=str(tmp_path / "one"))
    first_config.gui.theme = current_theme
    first = EmgMainWindow(first_config)
    initial_count = len(calls)
    second_config = AppConfig(data_root_dir=str(tmp_path / "two"))
    second_config.gui.theme = current_theme
    second = EmgMainWindow(second_config)
    try:
        assert len(calls) == initial_count
        assert ("#F2F5F7" in first.styleSheet()) == (current_theme == "light")
        next_theme = "dark" if current_theme == "light" else "light"
        second.apply_theme(next_theme)
        assert len(calls) == initial_count + 1
        assert first.styleSheet() == app.styleSheet()
        assert ("#F2F5F7" in first.styleSheet()) == (next_theme == "light")
    finally:
        _dispose(app, first)
        _dispose(app, second)
        app.setStyleSheet(previous_stylesheet)
        app.setPalette(previous_palette)
        app.setFont(previous_font)
        app.setProperty("emg_theme", previous_theme)
