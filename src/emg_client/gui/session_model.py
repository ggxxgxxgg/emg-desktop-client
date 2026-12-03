"""GUI-thread snapshots for the experiment table; sorting is a background SQL query."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal

from emg_client.storage.naming import format_local_datetime_minute, format_local_datetime_tooltip
from emg_client.storage.sqlite_repo import LocalSessionRecord


def format_bytes(value: int) -> str:
    amount = float(max(0, value))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024.0 or unit == "GiB":
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    return "0 B"


class SessionTableModel(QAbstractTableModel):
    """Rows contain records, never per-cell widgets. Persistent indexes follow IDs."""

    sort_requested = Signal(int, object)
    HEADERS = ("时间", "实验名称", "模式", "受试者", "质量", "大小", "上传")
    SORT_FIELDS = ("sort_utc", "experiment_name", "mode", "subject_id",
                   "quality_state", "size_bytes", "uploaded")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._records: list[LocalSessionRecord] = []
        self._rows: dict[str, int] = {}

    @property
    def records(self) -> tuple[LocalSessionRecord, ...]:
        return tuple(self._records)

    def set_records(self, records: Sequence[LocalSessionRecord]) -> None:
        records = list(records)
        ids = [record.session_id for record in records]
        previous = [record.session_id for record in self._records]
        if not previous and ids:
            self.beginInsertRows(QModelIndex(), 0, len(records) - 1)
            self._records = records
            self._rows = {sid: row for row, sid in enumerate(ids)}
            self.endInsertRows()
            return
        if ids == previous:
            changed = [i for i, (a, b) in enumerate(zip(self._records, records, strict=True))
                       if a != b]
            self._records = records
            for row in changed:
                self.dataChanged.emit(self.index(row, 0), self.index(row, 6))
            return
        if set(ids) == set(previous):
            self.layoutAboutToBeChanged.emit()
            indexes = self.persistentIndexList()
            owners = [(previous[index.row()], index.column()) for index in indexes]
            self._records = records
            self._rows = {sid: row for row, sid in enumerate(ids)}
            self.changePersistentIndexList(
                indexes, [self.index(self._rows[sid], col) for sid, col in owners],
            )
            self.layoutChanged.emit()
            return
        # Stop-time additions and deletions normally retain relative order.
        wanted = set(ids)
        retained = [sid for sid in previous if sid in wanted]
        if (len(wanted.symmetric_difference(self._rows)) < 100
                and retained == [sid for sid in ids if sid in self._rows]):
            for row in range(len(self._records) - 1, -1, -1):
                if self._records[row].session_id not in wanted:
                    self.beginRemoveRows(QModelIndex(), row, row)
                    self._records.pop(row)
                    self.endRemoveRows()
            for row, record in enumerate(records):
                if row >= len(self._records) or self._records[row].session_id != record.session_id:
                    self.beginInsertRows(QModelIndex(), row, row)
                    self._records.insert(row, record)
                    self.endInsertRows()
                elif self._records[row] != record:
                    self._records[row] = record
                    self.dataChanged.emit(self.index(row, 0), self.index(row, 6))
            self._rows = {sid: row for row, sid in enumerate(ids)}
            return
        self.beginResetModel()
        self._records = records
        self._rows = {sid: row for row, sid in enumerate(ids)}
        self.endResetModel()

    def update_record(self, record: LocalSessionRecord) -> None:
        row = self._rows.get(record.session_id)
        if row is not None and self._records[row] != record:
            self._records[row] = record
            self.dataChanged.emit(self.index(row, 0), self.index(row, 6))

    def row_for_session(self, session_id: str | None) -> int:
        return self._rows.get(session_id, -1)

    def rowCount(self, parent=None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self._records)

    def columnCount(self, parent=None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section] if 0 <= section < len(self.HEADERS) else None
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._records):
            return None
        record = self._records[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return record.session_id
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            match index.column():
                case 0:
                    stamp = record.created_utc or record.finalized_utc
                    if role == Qt.ItemDataRole.ToolTipRole:
                        return format_local_datetime_tooltip(stamp)
                    return format_local_datetime_minute(stamp)
                case 1:
                    if role == Qt.ItemDataRole.ToolTipRole:
                        return f"{record.display_name}\n会话 ID：{record.session_id}"
                    return record.display_name
                case 2:
                    return "离散" if record.mode == "discrete" else "连续"
                case 3:
                    return record.subject_id or "—"
                case 4:
                    return record.quality_state
                case 5:
                    return format_bytes(record.size_bytes)
                case 6:
                    return "已上传" if record.uploaded else "未上传"
        if role == Qt.ItemDataRole.TextAlignmentRole and index.column() == 5:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        if 0 <= column < len(self.HEADERS):
            self.sort_requested.emit(column, order)
