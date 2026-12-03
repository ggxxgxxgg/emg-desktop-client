"""Repeated background results must preserve the user's current inspection state."""

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QPushButton

from emg_client.gui.session_model import SessionTableModel
from emg_client.storage.sqlite_repo import LocalSessionRecord
from tests import test_s048_async_management as fixtures
from tests.gui_wait import wait_panel

panel = fixtures.panel


def test_unchanged_snapshot_preserves_diagnostic_selection_and_tag_widgets(panel):
    record = replace(panel._selected_record(), tags={"cohort": "pilot"})
    panel._merge_record(record)
    panel._rebuild_tag_chips(record)
    chips = panel.tags_container.findChildren(QPushButton)
    cursor = panel.details.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(8, QTextCursor.MoveMode.KeepAnchor)
    panel.details.setTextCursor(cursor)
    selected = cursor.selectedText()
    for _ in range(3):
        panel._apply_snapshot({"session_id": record.session_id, "record": replace(record)})
    assert panel.details.textCursor().selectedText() == selected
    assert panel.tags_container.findChildren(QPushButton) == chips
    changed = replace(record, tags={"cohort": "updated"}, subject_id="new subject")
    panel._apply_snapshot({"session_id": changed.session_id, "record": changed})
    assert "new subject" in panel.details.toPlainText()
    assert "updated" in panel.tags_chip_row.itemAt(0).widget().text()
    panel._replace_records([])
    assert panel.details.toPlainText() == ""
    panel._replace_records([changed])
    assert changed.session_id in panel.details.toPlainText()


def test_new_selection_requests_one_snapshot_but_new_change_still_requeries(panel, monkeypatch):
    wait_panel(panel)
    panel._replace_records([])
    calls = []
    monkeypatch.setattr(panel, "_request_snapshot", calls.append)
    record = LocalSessionRecord("new", "/unused/new.zip")
    panel._replace_records([record])
    assert calls == ["new"]
    panel._replace_records([record])
    assert calls == ["new", "new"]
    panel._changed_ids.add("new")
    panel._drain_changes()
    assert calls == ["new", "new", "new"]


def test_model_notifies_only_changed_records_and_formats_only_requested_column(panel, monkeypatch):
    model = SessionTableModel()
    record = LocalSessionRecord("one", "/unused/one.zip", size_bytes=2048)
    model.set_records([record])
    events = []
    model.dataChanged.connect(lambda *args: events.append(args))
    model.update_record(replace(record))
    assert events == []
    model.update_record(replace(record, uploaded=True))
    assert len(events) == 1
    assert model.data(model.index(0, model.UPLOAD_COLUMN)) == "已上传"
    import emg_client.gui.session_model as module
    calls = []
    monkeypatch.setattr(module, "format_bytes", lambda value: calls.append(value) or "2.0 KiB")
    for col in (
        model.CHECK_COLUMN, model.TIME_COLUMN, model.NAME_COLUMN, model.MODE_COLUMN,
        model.SUBJECT_COLUMN, model.QUALITY_COLUMN, model.UPLOAD_COLUMN,
    ):
        model.data(model.index(0, col))
        model.data(model.index(0, col), Qt.ItemDataRole.ToolTipRole)
    assert calls == []
    assert model.data(model.index(0, model.SIZE_COLUMN)) == "2.0 KiB"
    assert calls == [2048]
