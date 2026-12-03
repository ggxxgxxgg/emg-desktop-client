"""S016 acceptance through the data page, real upload manager and offline Qt."""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager

import httpx
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from emg_client.cloud.auth_client import AuthClient, AuthTokens
from emg_client.config.models import AppConfig
from emg_client.gui import controller as controller_module
from emg_client.gui.account_dialogs import LoginRegisterDialog
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.processes.supervisor import ProcessSupervisor
from tests.gui_wait import wait_panel, wait_until
from tests.test_v110_s014_accounts import PROFILE, TOKENS
from tests.test_v110_s015_concurrent_uploads import Server, manager_at, record


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def dispose(widget):
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


@contextmanager
def management_panel(manager, root):
    panel = SessionManagementPanel(AppConfig(data_root_dir=str(root)), upload_manager=manager)
    panel.resize(1380, 840)
    panel.show()
    panel.refresh(discover=False)  # The test setup already registered the fixture bundles.
    try:
        wait_panel(panel)
        yield panel
    finally:
        panel.close()
        wait_until(panel.backend.stopped.is_set)
        assert not panel.backend.shutdown_errors
        dispose(panel)


def table_index(panel, sid, column):
    model = panel.table_model
    return model.index(model.row_for_session(sid), column)


def click_row_checkbox(panel, sid):
    index = table_index(panel, sid, panel.table_model.CHECK_COLUMN)
    assert index.isValid()
    panel.table.scrollTo(index)
    QTest.mouseClick(
        panel.table.viewport(), Qt.MouseButton.LeftButton,
        pos=panel.table.visualRect(index).center(),
    )


def click_header_checkbox(panel):
    header = panel.table.horizontalHeader()
    column = panel.table_model.CHECK_COLUMN
    center_x = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
    QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton,
                     pos=QPoint(center_x, header.height() // 2))


def test_checkboxes_are_independent_and_visible_actions_keep_hidden_selection(
    qapp, tmp_path, monkeypatch,
):
    with manager_at(tmp_path, Server()) as manager:
        for sid, name in (("s0", "手势甲"), ("s1", "手势乙"), ("s2", "连续采集")):
            record(manager.ledger, sid)
            manager.ledger.update_session_metadata(sid, experiment_name=name)
            manager.ledger.sync_metadata(sid)
        manager.ledger.set_uploaded("s1")
        with management_panel(manager, tmp_path) as panel:
            table = panel.table
            model = panel.table_model

            def header_state():
                return model.headerData(model.CHECK_COLUMN, Qt.Orientation.Horizontal,
                                        Qt.ItemDataRole.CheckStateRole)

            table.selectRow(model.row_for_session("s2"))
            assert header_state() == Qt.CheckState.Unchecked
            click_row_checkbox(panel, "s0")
            assert panel._selected_id() == "s2"
            assert model.checked_session_ids == {"s0"}
            assert header_state() == Qt.CheckState.PartiallyChecked
            click_header_checkbox(panel)
            assert model.checked_session_ids == {"s0", "s1", "s2"}
            assert header_state() == Qt.CheckState.Checked
            click_header_checkbox(panel)
            assert not model.checked_session_ids
            click_row_checkbox(panel, "s2")

            panel.search.setText("手势")
            wait_until(lambda: {item.session_id for item in model.records} == {"s0", "s1"})
            assert header_state() == Qt.CheckState.Unchecked
            assert "1" in panel.batch_upload_button.text()
            panel.select_unuploaded_button.click()
            assert model.checked_session_ids == {"s0", "s2"}
            assert header_state() == Qt.CheckState.PartiallyChecked
            panel.select_all_button.click()
            assert model.checked_session_ids == {"s0", "s1", "s2"}
            click_header_checkbox(panel)
            assert model.checked_session_ids == {"s2"}
            panel.search.clear()
            wait_until(lambda: model.rowCount() == 3)
            table.sortByColumn(model.NAME_COLUMN, Qt.SortOrder.AscendingOrder)
            wait_panel(panel)
            assert model.checked_session_ids == {"s2"}

            record(manager.ledger, "s3")
            panel.refresh(discover=False)
            wait_until(lambda: model.rowCount() == 4)
            assert model.checked_session_ids == {"s2"}
            table.selectRow(model.row_for_session("s2"))
            monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
            panel.delete_button.click()
            wait_until(lambda: model.row_for_session("s2") < 0)
            assert not model.checked_session_ids
            panel.select_all_button.click()
            panel.search.setText("手势")
            wait_until(lambda: model.rowCount() == 2)
            assert model.checked_session_ids == {"s0", "s1", "s3"}
            manager.ledger.delete_session("s3")
            panel.refresh(discover=False)
            wait_until(lambda: model.checked_session_ids == {"s0", "s1"})
            panel.clear_checked_button.click()
            assert not model.checked_session_ids


class LoginServer(Server):
    def __call__(self, request):
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json=TOKENS)
        if request.url.path.endswith("/me"):
            return httpx.Response(200, json=PROFILE)
        return super().__call__(request)


def test_batch_login_keeps_checks_and_waits_for_explicit_submission(qapp, tmp_path):
    server = LoginServer()
    with manager_at(tmp_path, server) as manager:
        manager.client._tokens = None
        for sid in ("s0", "s1"):
            record(manager.ledger, sid)
        with management_panel(manager, tmp_path) as panel:
            click_row_checkbox(panel, "s1")
            selected = panel._selected_id()
            panel.batch_upload_button.click()
            dialog = panel.account_controller.dialog
            assert isinstance(dialog, LoginRegisterDialog) and dialog.isVisible()
            assert panel.table_model.checked_session_ids == {"s1"}
            dialog.username.setText("researcher")
            dialog.password.setText("Password1")
            dialog.submit()
            wait_until(lambda: panel.account_controller.dialog is None)
            assert panel._selected_id() == selected
            assert panel.table_model.checked_session_ids == {"s1"}
            assert not server.calls
            panel.batch_upload_button.click()
            wait_until(lambda: manager.ledger.get_session("s1").uploaded)
            assert not manager.ledger.get_session("s0").uploaded


class ProgressServer(Server):
    """Hold the second chunk after the first has acknowledged, with no timing guesses."""

    def __init__(self):
        super().__init__()
        self.release_second_chunks = threading.Event()
        self.fail_ingest = {"s2"}

    def __call__(self, request):
        if request.method == "PUT" and request.url.path.endswith("/chunks/1"):
            assert self.release_second_chunks.wait(15)
        response = super().__call__(request)
        path = request.url.path.removeprefix("/api/v1")
        if request.method == "POST" and path.endswith("/reingest"):
            sid = path.split("/")[2]
            assert sid in self.fail_ingest
            self.fail_ingest.remove(sid)
            return httpx.Response(200, json={"outcome": "queued", "ingest_status": "pending"})
        sid = path.rsplit("/", 1)[-1]
        if request.method == "GET" and sid in self.fail_ingest and sid in self.completed:
            return httpx.Response(200, json={
                "status": "completed", "ingest_status": "failed", "chunkSize": 65536,
                "ingest_error_message": "测试入库失败",
            })
        if request.method == "GET" and sid in self.completed:
            return httpx.Response(200, json={**response.json(), "status": "completed"})
        return response

    def release_all(self):
        self.release_second_chunks.set()
        super().release_all()


def test_failed_ingest_can_retry_while_other_rows_upload(qapp, tmp_path):
    server = ProgressServer()
    with manager_at(tmp_path, server) as manager:
        record(manager.ledger, "s1", size=145_000)
        record(manager.ledger, "s2", size=12_000)
        with management_panel(manager, tmp_path) as panel:
            panel.select_all_button.click()
            panel.batch_upload_button.click()
            try:
                wait_until(panel.retry_failed_button.isEnabled)
                assert manager.active_session_ids == {"s1"}
                panel.retry_failed_button.click()
                wait_until(lambda: manager.ledger.get_session("s2").uploaded)
                assert manager.active_session_ids == {"s1"}
                wait_until(lambda: "已完成 1" in panel.batch_summary_label.text())
                assert "总计 2" in panel.batch_summary_label.text()
            finally:
                server.release_second_chunks.set()


def test_five_progress_rows_batch_skips_freeze_cancel_and_retry(qapp, tmp_path):
    server = ProgressServer()
    with manager_at(tmp_path, server) as manager:
        sessions = {
            f"s{i}": record(manager.ledger, f"s{i}", size=145_000 + i * 22_000)
            for i in range(8)
        }
        manager.ledger.set_uploaded("s7")
        with management_panel(manager, tmp_path) as panel:
            previously_active = manager.submit_bundle(sessions["s0"])
            model = panel.table_model

            def upload_text(sid):
                return table_index(panel, sid, model.UPLOAD_COLUMN).data()

            panel.select_all_button.click()
            panel.batch_upload_button.click()
            wait_until(lambda: len(manager.active_session_ids) == 7)
            wait_until(lambda: "跳过" in panel.list_status_label.text())
            message = panel.list_status_label.text()
            assert "6" in message and "已上传" in message and "进行中" in message

            def progress_rows():
                return {
                    item.session_id for item in model.records
                    if re.fullmatch(r"上传\s+[1-9]\d?%", upload_text(item.session_id) or "")
                }

            wait_until(lambda: len(progress_rows()) == 5)
            uploading = progress_rows()
            assert len({upload_text(sid) for sid in uploading}) == 5
            queued = manager.active_session_ids - uploading
            assert len(queued) == 2
            assert all(upload_text(sid) == "排队中" for sid in queued)
            assert upload_text("s7") == "已上传"
            for sid in manager.active_session_ids:
                panel.table.selectRow(model.row_for_session(sid))
                assert not panel.meta_name_edit.isEnabled()
                assert "上传期间只读" in panel.summary_title_label.text()
                assert not panel.save_tag_button.isEnabled()
                assert not panel.delete_button.isEnabled()

            manager.set_collection_active(True)
            wait_until(lambda: all(upload_text(sid).startswith("暂停") for sid in uploading))
            assert not panel.batch_upload_button.isEnabled()
            assert "采集" in (panel.batch_upload_button.toolTip() + panel.list_status_label.text())
            cancelled = min(queued - {"s2"})
            panel.table.selectRow(model.row_for_session(cancelled))
            assert not panel.meta_name_edit.isEnabled()
            assert panel.cancel_upload_button.isEnabled()
            panel.cancel_upload_button.click()
            wait_until(lambda: cancelled not in manager.active_session_ids)
            wait_until(panel.meta_name_edit.isEnabled)
            assert panel.delete_button.isEnabled() and panel.save_tag_button.isEnabled()
            assert not panel.retry_failed_button.isEnabled()
            assert not previously_active.done()
            manager.set_collection_active(False)
            wait_until(lambda: all(upload_text(sid).startswith("上传") for sid in uploading))
            server.release_second_chunks.set()
            wait_until(lambda: not manager.active_session_ids)
            wait_until(lambda: "进行中 0" in panel.batch_summary_label.text())
            assert panel.retry_failed_button.isEnabled()
            summary = panel.batch_summary_label.text()
            assert re.search(r"已完成\D*4\b", summary)
            assert re.search(r"总计\D*6\b", summary)
            assert re.search(r"失败\D*2\b", summary)
            wait_until(lambda: upload_text("s2") == "失败")
            wait_until(lambda: upload_text(cancelled).startswith("暂停"))
            previous = {snapshot.session_id: snapshot.task_id
                        for snapshot in manager.task_snapshots()}
            sent_chunks = {call for call in server.calls if call[0] == "PUT" and call[2] == "s2"}
            panel.retry_failed_button.click()
            wait_until(lambda: all(manager.ledger.get_session(sid).uploaded
                                   for sid in ("s2", cancelled)))
            wait_until(lambda: not panel.retry_failed_button.isVisible())
            assert {snapshot.session_id for snapshot in manager.task_snapshots()
                    if previous[snapshot.session_id] != snapshot.task_id} == {"s2", cancelled}
            assert server.calls.count(("POST", "/uploads/s2/reingest", "s2")) == 1
            assert server.calls.count(("POST", "/uploads/s2/complete", "s2")) == 1
            assert all(server.calls.count(chunk) == 1 for chunk in sent_chunks)


def test_unsaved_selected_item_does_not_block_other_checked_uploads(qapp, tmp_path, monkeypatch):
    server = Server()
    with manager_at(tmp_path, server) as manager:
        for sid in ("s0", "s1"):
            record(manager.ledger, sid)
        with management_panel(manager, tmp_path) as panel:
            panel.table.selectRow(panel.table_model.row_for_session("s0"))

            def fail(*_args, **_kwargs):
                raise OSError("测试目录只读")

            monkeypatch.setattr(panel.ledger, "update_session_metadata", fail)
            panel.meta_task_edit.setText("请保留尚未写入的修改")
            panel.select_all_button.click()
            panel.batch_upload_button.click()
            wait_until(lambda: manager.ledger.get_session("s1").uploaded)
            wait_until(lambda: not panel._metadata_tokens)
            assert "测试目录只读" in panel.meta_status_label.text()
            assert panel.meta_task_edit.text() == "请保留尚未写入的修改"
            assert {sid for _, _, sid in server.calls} == {"s1"}
            assert not manager.ledger.get_session("s0").uploaded


def test_switching_account_behind_storage_barrier_cannot_upload_under_new_identity(qapp, tmp_path):
    server = LoginServer()
    with manager_at(tmp_path, server) as manager:
        record(manager.ledger, "s0")
        with management_panel(manager, tmp_path) as panel:
            entered, release = threading.Event(), threading.Event()

            def block_storage():
                entered.set()
                assert release.wait(5)

            panel.backend.storage.submit("test_barrier", block_storage)
            wait_until(entered.is_set)
            try:
                panel.select_all_button.click()
                panel.batch_upload_button.click()
                assert not panel.meta_name_edit.isEnabled()
                manager.client.login("different-user", "Password1")
            finally:
                release.set()
            wait_until(lambda: "平台登录状态已变化" in panel.list_status_label.text())
            assert panel.meta_name_edit.isEnabled()
            assert panel.table_model.checked_session_ids == {"s0"}
            assert not manager.active_session_ids and not server.calls


def test_replaced_zip_does_not_inherit_failed_progress_of_old_content(qapp, tmp_path):
    server = ProgressServer()
    server.release_all()
    with manager_at(tmp_path, server) as manager:
        previous = record(manager.ledger, "s2")
        with management_panel(manager, tmp_path) as panel:
            column = panel.table_model.UPLOAD_COLUMN
            panel.select_all_button.click()
            panel.batch_upload_button.click()
            wait_until(lambda: table_index(panel, "s2", column).data() == "失败")
            renewed = record(manager.ledger, "s2", size=200_000)
            assert renewed.sha256 != previous.sha256
            panel.refresh(discover=False)
            wait_until(lambda: table_index(panel, "s2", column).data() == "未上传")


@pytest.mark.parametrize("close_window", [False, True])
def test_closed_view_is_detached_from_late_batch_upload_results(
    qapp, tmp_path, monkeypatch, close_window,
):
    monkeypatch.setattr(AuthClient, "load_saved_session", lambda self: None)
    server = ProgressServer()
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window._credential_restore_active = False
    window.cloud_client._transport = httpx.MockTransport(server)
    window.cloud_client._tokens = AuthTokens(**TOKENS)
    manager = window.cloud_upload_manager
    record(manager.ledger, "s0")
    window.show()
    window._select_page(1)
    panel = window.session_panel
    backend = panel.backend
    mailbox_events = []
    panel.task_finished.connect(mailbox_events.append)
    window_disposed = False
    try:
        wait_panel(panel)
        panel.select_all_button.click()
        panel.batch_upload_button.click()
        wait_until(lambda: any(s.bytes_sent == 65536 for s in manager.task_snapshots()))

        target = window if close_window else panel
        target.close()
        count = len(mailbox_events)
        if close_window:
            dispose(window)
            window_disposed = True
        assert not server.release_second_chunks.is_set()
        assert manager.active_session_ids == {"s0"}
        server.release_all()
        wait_until(lambda: not manager.active_session_ids)
        wait_until(backend.stopped.is_set)
        assert not backend.shutdown_errors
        assert len(mailbox_events) == count
        if not close_window:
            # Closing just the page leaves the main window's independent upload running.
            assert manager.ledger.get_session("s0").uploaded
    finally:
        server.release_all()
        if not window_disposed:
            window.close()
        assert manager.wait_closed(5)
        if not window_disposed:
            dispose(window)


def test_concurrency_spin_updates_engine_persists_and_reports_write_failure(
    qapp, tmp_path, monkeypatch,
):
    monkeypatch.setattr(AuthClient, "load_saved_session", lambda self: None)
    settings = tmp_path / "appsettings.json"
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "data")))
    controller = WorkbenchController(window, ProcessSupervisor(window.config), settings,
                                     prepare_camera_on_start=False)
    controller._poll.start()  # Service settings completion without starting acquisition workers.
    window.show()
    miswrite = threading.Event()
    spin = window.session_panel.upload_concurrency_spin
    try:
        assert (spin.minimum(), spin.maximum(), spin.value()) == (1, 10, 5)
        spin.setValue(9)
        assert window.cloud_upload_manager.max_concurrent_uploads == 9
        wait_until(lambda: settings.exists() and controller._settings_write is None)
        restored = AppConfig.load_json(settings)
        assert restored.cloud.max_concurrent_uploads == 9

        def fail(*_args):
            miswrite.set()
            raise OSError("测试目录只读")

        monkeypatch.setattr(controller_module, "_save_settings", fail)
        spin.setValue(2)
        assert window.cloud_upload_manager.max_concurrent_uploads == 2
        wait_until(lambda: miswrite.is_set() and "保存设置失败" in window.notice.text())
        assert AppConfig.load_json(settings).cloud.max_concurrent_uploads == 9
    finally:
        window.close()
        wait_until(lambda: not window.isVisible())
        assert window.cloud_upload_manager.wait_closed(5)
        dispose(window)

    reopened = EmgMainWindow(restored)
    try:
        assert reopened.session_panel.upload_concurrency_spin.value() == 9
        assert reopened.cloud_upload_manager.max_concurrent_uploads == 9
    finally:
        reopened.close()
        assert reopened.cloud_upload_manager.wait_closed(5)
        dispose(reopened)
