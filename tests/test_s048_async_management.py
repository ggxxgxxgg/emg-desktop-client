"""S048 event delivery, query generations, editor isolation and task ownership."""

from __future__ import annotations

import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest
from PySide6.QtCore import (
    QAbstractTableModel,
    QCoreApplication,
    QEvent,
    QPersistentModelIndex,
    Qt,
    QTimer,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from emg_client.config.models import AppConfig
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.gui.session_model import SessionTableModel
from emg_client.storage import metadata_sync
from emg_client.storage.naming import format_local_datetime_minute, format_local_datetime_tooltip
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger
from tests.gui_wait import wait_panel, wait_until
from tests.test_s012_session_management import _bundle


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    _bundle(tmp_path, "a")
    _bundle(tmp_path, "b")
    page = SessionManagementPanel(AppConfig(data_root_dir=str(tmp_path)))
    page.resize(1380, 840)
    page.show()
    page.refresh()
    wait_panel(page)
    yield page
    page.shutdown()
    wait_until(page.backend.stopped.is_set)
    assert not page.backend.shutdown_errors
    page.close()
    page.deleteLater()
    QCoreApplication.sendPostedEvents(page, QEvent.Type.DeferredDelete)
    app.processEvents()


def select(panel, sid):
    panel.table.selectRow(panel.table_model.row_for_session(sid))
    wait_until(lambda: sid in panel._cloud_state)


def test_refresh_is_nonblocking_and_gui_ticks_during_storage_io(panel, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    threads = []
    original = panel.backend.discover

    def slow():
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(3)
        return original()

    monkeypatch.setattr(panel.backend, "discover", slow)
    ticks = []
    clock = QTimer(panel)
    clock.setInterval(10)
    clock.timeout.connect(lambda: ticks.append(time.monotonic()))
    clock.start()
    try:
        start = time.perf_counter()
        panel.refresh()
        assert time.perf_counter() - start < .015
        wait_until(entered.is_set)
        QTest.qWait(100)
        assert len(ticks) >= 3
        assert threads == [threads[0]] and threads[0] != threading.get_ident()
    finally:
        release.set()
        clock.stop()
    wait_panel(panel)
    assert panel.table.model().rowCount() == 2


def test_filter_sort_search_never_scan_zip_or_disk(panel, monkeypatch):
    def forbidden():
        pytest.fail("Filtering performed storage discovery/usage I/O")

    monkeypatch.setattr(panel.ledger, "discover_bundles", forbidden)
    monkeypatch.setattr(panel.backend, "usage", forbidden)
    calls = []
    original = panel.ledger.list_sessions

    def query(**filters):
        calls.append((filters, threading.get_ident()))
        return original(**filters)

    monkeypatch.setattr(panel.ledger, "list_sessions", query)
    for text in ("P", "P0", "P01"):
        panel.search.setText(text)
        QTest.qWait(35)
    QTest.qWait(100)
    assert not calls
    wait_until(lambda: len(calls) == 1)
    wait_panel(panel)
    assert calls[0][0]["search"] == "P01"
    assert calls[0][1] != threading.get_ident()
    panel.mode_filter.setCurrentIndex(panel.mode_filter.findData("continuous"))
    wait_panel(panel)
    assert panel.table_model.rowCount() == 0
    panel.mode_filter.setCurrentIndex(0)
    wait_panel(panel)
    select(panel, "b")
    panel.table.sortByColumn(SessionTableModel.NAME_COLUMN, Qt.SortOrder.DescendingOrder)
    wait_panel(panel)
    assert panel._selected_id() == "b"

def test_upload_progress_freeze_and_late_completion_belong_to_original_session(
    tmp_path, monkeypatch,
):
    import httpx

    from emg_client.cloud.auth_client import AuthClient, AuthTokens
    from emg_client.cloud.upload_worker import CloudUploadManager
    from tests.test_s013_cloud_integration import MemoryCredentials

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    _bundle(tmp_path, "a")
    _bundle(tmp_path, "b")
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        if request.url.path.endswith("/uploads"):
            entered.set()
            assert release.wait(3)
            return httpx.Response(201, json={"uploadId": "upload", "chunkSize": 65536})
        if "/chunks/" in request.url.path or request.url.path.endswith("/complete"):
            return httpx.Response(200, json={})
        if request.url.path.endswith("/uploads/upload"):
            return httpx.Response(200, json={"ingest_status": "succeeded", "experiment_id": 70})
        return httpx.Response(404)

    client = AuthClient("http://mock/api/v1", credentials=MemoryCredentials(),
                        transport=httpx.MockTransport(handler))
    client._tokens = AuthTokens("a", "r")
    manager = CloudUploadManager(client, SessionLedger(tmp_path))
    page = SessionManagementPanel(AppConfig(data_root_dir=str(tmp_path)), upload_manager=manager)
    page.refresh()
    wait_panel(page)
    try:
        select(page, "a")
        page.meta_task_edit.setText("ordered before upload")
        page.upload_selected()
        wait_until(entered.is_set)
        wait_until(lambda: page.upload_state_pill.text() == "分片上传中")
        assert not page.meta_task_edit.isEnabled()
        assert not page.meta_name_edit.isEnabled()
        assert page.ledger.get_session("a").task == "ordered before upload"
        manager.set_collection_active(True)
        wait_until(lambda: page.upload_state_pill.text() == "因采集暂停")
        select(page, "b")
        release.set()
        QTest.qWait(80)
        assert not page.ledger.get_session("a").uploaded
        assert "70" not in page.upload_status.text()
        manager.set_collection_active(False)
        wait_until(lambda: not manager.active_session_ids)
        wait_panel(page)
        assert page._selected_id() == "b"
        assert not page._records["b"].uploaded
        assert page.ledger.get_session("a").uploaded
        assert "70" not in page.upload_status.text()
        select(page, "a")
        wait_until(lambda: page.replay_button.isEnabled() and "70" in page.upload_status.text())
        assert not page.upload_button.isEnabled()
    finally:
        release.set()
        page.shutdown()
        manager.shutdown()
        wait_until(page.backend.stopped.is_set)
        page.deleteLater()
        QCoreApplication.sendPostedEvents(page, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_notes_debounce_and_focus_loss_commit(panel):
    select(panel, "a")
    panel.meta_notes_edit.setPlainText("notes after pause")
    QTest.qWait(300)
    assert panel.ledger.get_session("a").notes is None
    wait_until(lambda: panel.ledger.get_session("a").notes == "notes after pause", timeout=3)
    panel.meta_subject_edit.setFocus()
    panel.meta_subject_edit.setText("focus-saved")
    panel.meta_task_edit.setFocus()
    wait_until(lambda: panel.ledger.get_session("a").subject_id == "focus-saved")


def test_name_return_focus_loss_and_clear_restore_visible_default(panel):
    select(panel, "a")
    default = panel.ledger.get_session("a").display_name
    panel.meta_name_edit.setFocus()
    panel.meta_name_edit.setText("回车保存实验")
    QTest.keyClick(panel.meta_name_edit, Qt.Key.Key_Return)
    wait_until(lambda: panel.ledger.get_session("a").experiment_name == "回车保存实验")
    panel.meta_name_edit.setText("失焦保存实验")
    panel.meta_subject_edit.setFocus()
    wait_until(lambda: panel.ledger.get_session("a").experiment_name == "失焦保存实验")
    panel.meta_name_edit.setFocus()
    panel.meta_name_edit.clear()
    QTest.keyClick(panel.meta_name_edit, Qt.Key.Key_Return)
    wait_until(lambda: not panel._metadata_tokens)
    wait_until(lambda: panel.meta_name_edit.text() == default)
    assert panel.ledger.get_session("a").experiment_name == default
    assert panel.summary_session_label.text() == "a"


def test_name_column_local_time_tooltips_search_and_sort(panel):
    for sid, name in (("a", "B-唯一样本"), ("b", "A-对照")):
        panel.ledger.update_session_metadata(sid, experiment_name=name)
    panel.refresh(discover=False)
    wait_panel(panel)
    panel.table.sortByColumn(SessionTableModel.NAME_COLUMN, Qt.SortOrder.AscendingOrder)
    wait_panel(panel)
    assert list(panel._records) == ["b", "a"]
    model = panel.table_model
    record = panel._records["a"]
    name_index = model.index(1, model.NAME_COLUMN)
    time_index = model.index(1, model.TIME_COLUMN)
    assert model.headerData(model.NAME_COLUMN, Qt.Orientation.Horizontal) == "实验名称"
    assert name_index.data() == "B-唯一样本"
    assert name_index.data(Qt.ItemDataRole.ToolTipRole) == "B-唯一样本\n会话 ID：a"
    assert name_index.data(Qt.ItemDataRole.UserRole) == "a"
    assert time_index.data() == format_local_datetime_minute(record.created_utc)
    assert time_index.data(Qt.ItemDataRole.ToolTipRole) == (
        format_local_datetime_tooltip(record.created_utc)
    )
    panel.search.setText("唯一样本")
    wait_until(lambda: list(panel._records) == ["a"])
    assert "B-唯一样本" in panel.details.toPlainText()


def test_snapshot_notification_runs_on_gui_thread_and_stops_after_shutdown(panel):
    threads = []
    panel.task_finished.connect(lambda _: threads.append(threading.get_ident()))
    panel.ledger.notify_changed("a")
    wait_until(lambda: bool(threads))
    assert set(threads) == {threading.get_ident()}
    panel.shutdown()
    before = len(threads)
    panel.ledger.notify_changed("a")
    QTest.qWait(100)
    assert len(threads) == before


def test_invalid_summary_reports_failure_without_rescan(panel, monkeypatch):
    monkeypatch.setattr(panel.ledger, "discover_bundles",
                        lambda: pytest.fail("Invalid summary must not scan other files"))
    failures = []
    panel.task_failed.connect(lambda op, message: failures.append((op, message)))
    panel.accept_bundle_summary({"session_id": "invalid"})
    wait_until(lambda: bool(failures))
    assert failures[0][0] == "summary"
    assert panel.table_model.rowCount() == 2


def test_authentication_does_not_wait_for_unrelated_disk_task(panel):
    from emg_client.cloud.auth_client import ApiError, AuthClient
    from emg_client.gui.account_dialogs import LoginRegisterDialog
    from tests.test_s013_cloud_integration import MemoryCredentials

    entered, release = threading.Event(), threading.Event()

    def busy():
        entered.set()
        assert release.wait(3)

    panel.backend.storage.submit("blocked-disk", busy)
    wait_until(entered.is_set)
    client = AuthClient("http://platform.invalid", credentials=MemoryCredentials())

    def login(*_args):
        raise ApiError(0, "代理地址格式错误")

    client.login = login
    dialog = LoginRegisterDialog(client, panel)
    try:
        dialog.open()
        dialog.username.setText("user")
        dialog.password.setText("password")
        dialog.submit()
        wait_until(lambda: not dialog.busy, timeout=1)
        assert "代理" in dialog.error.text()
        assert not release.is_set()
    finally:
        release.set()
        dialog.close()
        client.close()


def test_export_does_not_silently_use_old_version_after_editor_commit_failed(
    panel, monkeypatch, tmp_path,
):
    select(panel, "a")
    destination = tmp_path / "must-not-exist.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_: (str(destination), "ZIP"))
    original = panel.ledger.update_session_metadata

    def unavailable(*_args, **_kwargs):
        raise OSError("cannot commit")

    monkeypatch.setattr(panel.ledger, "update_session_metadata", unavailable)
    panel.meta_subject_edit.setText("new subject")
    panel.export_selected()
    wait_until(lambda: not panel._metadata_tokens and "export" not in panel._storage_busy)
    assert not destination.exists()
    assert panel.meta_subject_edit.text() == "new subject"
    assert "尚未保存" in panel.list_status_label.text()
    monkeypatch.setattr(panel.ledger, "update_session_metadata", original)
    panel.export_selected()
    wait_until(lambda: not panel._metadata_tokens and "export" not in panel._storage_busy)
    assert destination.exists()
    assert panel.ledger.get_session("a").subject_id == "new subject"


def test_query_returning_during_new_search_debounce_is_rejected(panel, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = panel.backend.query
    applied = []
    panel.query_applied.connect(lambda version: applied.append(version))

    def delayed(version, filters, *, checked=frozenset()):
        result = original(version, filters, checked=checked)
        if filters["search"] == "a":
            entered.set()
            assert release.wait(3)
        return result

    monkeypatch.setattr(panel.backend, "query", delayed)
    try:
        panel.search.setText("a")
        wait_until(entered.is_set)
        panel.search.setText("b")
        latest = panel._query_version
        release.set()
        QTest.qWait(100)
        assert latest - 1 not in applied
        wait_until(lambda: latest in applied)
        assert list(panel._records) == ["b"]
    finally:
        release.set()


def test_sorted_model_preserves_persistent_indexes_and_updates_without_reset():
    app = QApplication.instance() or QApplication([])
    model = SessionTableModel()
    records = [LocalSessionRecord("a", "/a", size_bytes=9),
               LocalSessionRecord("b", "/b", size_bytes=100)]
    model.set_records(records)
    index = QPersistentModelIndex(model.index(0, model.NAME_COLUMN))
    resets = []
    model.modelReset.connect(lambda: resets.append(1))
    model.set_records(list(reversed(records)))
    assert index.data(Qt.ItemDataRole.UserRole) == "a"
    assert index.row() == 1
    model.update_record(replace(records[0], subject_id="new"))
    assert model.index(1, model.SUBJECT_COLUMN).data() == "new"
    model.set_records([LocalSessionRecord("c", "/c"), *model.records])
    assert index.row() == 2 and index.data() == records[0].display_name
    assert not resets
    assert isinstance(model, QAbstractTableModel)
    app.processEvents()


def test_sql_sort_uses_numeric_size_and_rejects_unknown_field(panel):
    with panel.ledger._connect() as db:
        db.execute("UPDATE sessions SET size_bytes=9 WHERE session_id='a'")
        db.execute("UPDATE sessions SET size_bytes=100 WHERE session_id='b'")
    panel.table.sortByColumn(SessionTableModel.SIZE_COLUMN, Qt.SortOrder.AscendingOrder)
    wait_panel(panel)
    assert list(panel._records) == ["a", "b"]
    panel.table.sortByColumn(SessionTableModel.SIZE_COLUMN, Qt.SortOrder.DescendingOrder)
    wait_panel(panel)
    assert list(panel._records) == ["b", "a"]
    with pytest.raises(ValueError):
        panel.ledger.list_sessions(sort_by="size_bytes; DROP TABLE sessions")


@pytest.mark.parametrize("field", ["subject_id", "experiment_name"])
def test_old_save_ack_does_not_overwrite_new_uncommitted_draft(panel, monkeypatch, field):
    select(panel, "a")
    editor = panel.meta_name_edit if field == "experiment_name" else panel.meta_subject_edit
    entered, release = threading.Event(), threading.Event()
    original = panel.backend.save_metadata

    def delayed(*args):
        result = original(*args)
        entered.set()
        assert release.wait(3)
        return result

    monkeypatch.setattr(panel.backend, "save_metadata", delayed)
    try:
        editor.setText("first")
        editor.editingFinished.emit()
        wait_until(entered.is_set)
        editor.setText("still typing")
        release.set()
        wait_until(lambda: not panel._metadata_tokens)
        wait_panel(panel)
        assert editor.text() == "still typing"
        assert panel.inspector.drafts["a"].values[field] == "still typing"
        select(panel, "b")  # Switching rows must commit a, never b.
        panel.meta_notes_edit.setPlainText("belongs to b")
        panel.meta_notes_edit.editing_committed.emit()
        wait_until(lambda: not panel._metadata_tokens)
        assert getattr(panel.ledger.get_session("a"), field) == "still typing"
        assert panel.ledger.get_session("b").notes == "belongs to b"
        select(panel, "a")
        assert editor.text() == "still typing"
        assert panel.meta_notes_edit.toPlainText() == ""
    finally:
        release.set()


@pytest.mark.parametrize("field", ["task", "experiment_name"])
def test_metadata_failure_keeps_draft_and_retry_commits(panel, monkeypatch, field):
    select(panel, "a")
    editor = panel.meta_name_edit if field == "experiment_name" else panel.meta_task_edit
    original = panel.backend.save_metadata

    def fail(*_args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(panel.backend, "save_metadata", fail)
    editor.setText("never discard")
    editor.editingFinished.emit()
    wait_until(lambda: not panel._metadata_tokens)
    assert editor.text() == "never discard"
    assert "disk unavailable" in panel.meta_status_label.text()
    panel.refresh(discover=False)
    wait_panel(panel)
    assert editor.text() == "never discard"
    monkeypatch.setattr(panel.backend, "save_metadata", original)
    editor.editingFinished.emit()
    wait_until(lambda: not panel._metadata_tokens)
    assert getattr(panel.ledger.get_session("a"), field) == "never discard"


def test_zip_failure_is_event_driven_and_can_retry(panel, monkeypatch):
    select(panel, "a")
    original = metadata_sync.prepare_metadata_zip

    def fail(*_args, **_kwargs):
        raise OSError("simulated ZIP failure")

    monkeypatch.setattr(metadata_sync, "prepare_metadata_zip", fail)
    panel.meta_notes_edit.setPlainText("committed despite ZIP failure")
    panel.meta_notes_edit.editing_committed.emit()
    wait_until(lambda: "simulated ZIP failure" in panel.meta_status_label.text())
    assert panel.retry_metadata_button.isEnabled()
    assert panel.ledger.get_session("a").notes == "committed despite ZIP failure"
    monkeypatch.setattr(metadata_sync, "prepare_metadata_zip", original)
    panel.retry_metadata_button.click()
    wait_until(lambda: not panel._records["a"].metadata_pending)
    assert not panel._records["a"].metadata_error
    assert "已同步" in panel.meta_status_label.text()


def test_tag_writes_use_latest_record_in_order(panel):
    select(panel, "a")
    panel.tag_name.setText("one")
    panel.tag_value.setText("1")
    panel._save_tag()
    panel.tag_name.setText("two")
    panel.tag_value.setText("2")
    panel._save_tag()
    wait_until(lambda: panel.ledger.get_session("a").tags == {"one": "1", "two": "2"})
    panel.remove_session_tag("one")
    wait_until(lambda: panel.ledger.get_session("a").tags == {"two": "2"})


def test_export_is_off_thread_waits_for_editor_commit_and_keeps_selection(
    panel, monkeypatch, tmp_path,
):
    select(panel, "a")
    target = tmp_path / "exported.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), "ZIP"))
    panel.meta_task_edit.setText("export latest")
    panel.export_selected()
    select(panel, "b")
    wait_until(lambda: "export" not in panel._storage_busy)
    with closing(SessionLedger(tmp_path / "import")) as ledger:
        assert ledger.register_bundle(target).task == "export latest"
    assert panel._selected_id() == "b"


def test_storage_failure_is_visible_and_does_not_clear_selection(panel, monkeypatch, tmp_path):
    select(panel, "a")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_: (str(tmp_path / "failed.zip"), "ZIP"))
    monkeypatch.setattr(panel.ledger, "export_bundle",
                        lambda *_: (_ for _ in ()).throw(OSError("read only")))
    panel.export_selected()
    wait_until(lambda: "export" not in panel._storage_busy)
    assert "read only" in panel.list_status_label.text()
    assert panel._selected_id() == "a"


def test_close_drains_confirmed_edit_behind_running_io_and_detaches_results(panel):
    select(panel, "a")
    entered, release = threading.Event(), threading.Event()

    def busy():
        entered.set()
        assert release.wait(3)

    panel.backend.storage.submit("test-block", busy)
    wait_until(entered.is_set)
    panel.meta_subject_edit.setText("persist on close")
    panel.meta_subject_edit.editingFinished.emit()
    backend = panel.backend
    try:
        start = time.perf_counter()
        panel.close()
        assert time.perf_counter() - start < .05
        assert not backend.stopped.is_set()
        release.set()
        wait_until(backend.stopped.is_set)
        assert backend.ledger._db is None and backend.ledger._closed
        with closing(SessionLedger(panel.config.data_root_dir)) as reopened:
            assert reopened.get_session("a").subject_id == "persist on close"
    finally:
        release.set()


def test_deleting_parent_during_background_io_has_no_late_qt_access(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    page = window.session_panel
    wait_panel(page)
    entered, release = threading.Event(), threading.Event()
    backend = page.backend

    def busy():
        entered.set()
        assert release.wait(3)
        return 123

    backend.storage.submit("late", busy)
    wait_until(entered.is_set)
    try:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        release.set()
        wait_until(backend.stopped.is_set)
        app.processEvents()
        assert not backend.shutdown_errors
    finally:
        release.set()


def test_stop_summary_uses_no_discovery_or_zip_reader(panel, monkeypatch, tmp_path):
    from tests.test_s046_p4_ledger_and_gc import _writer

    writer = _writer(tmp_path, "new-from-p4", "new-from-p4.zip")
    summary = writer.finalize()
    monkeypatch.setattr(panel.ledger, "discover_bundles",
                        lambda: pytest.fail("stop summary scanned directory"))
    monkeypatch.setattr(SessionLedger, "_read_bundle",
                        lambda *_: pytest.fail("stop summary reopened ZIP"))
    select(panel, "b")
    panel.accept_bundle_summary(summary.to_dict())
    wait_until(lambda: "new-from-p4" in panel._records)
    assert panel._selected_id() == "b"


def test_all_ui_read_paths_remain_responsive_during_ledger_lock(panel):
    select(panel, "a")
    entered, release = threading.Event(), threading.Event()

    def block():
        with panel.ledger._lock:
            entered.set()
            assert release.wait(3)

    worker = threading.Thread(target=block)
    worker.start()
    try:
        wait_until(entered.is_set)
        start = time.perf_counter()
        panel.table.selectRow(panel.table_model.row_for_session("b"))
        panel._update_cloud_buttons()
        panel.meta_task_edit.setText("queued safely")
        panel.meta_task_edit.editingFinished.emit()
        panel.refresh(discover=False)
        assert time.perf_counter() - start < .05
        QTest.qWait(70)
        assert not panel.backend.stopped.is_set()
    finally:
        release.set()
        worker.join()
    wait_until(lambda: not panel._metadata_tokens)
    wait_panel(panel)
