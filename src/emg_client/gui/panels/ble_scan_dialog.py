"""Live scan results remain visible independently of service/name recognition."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from emg_client.gui.components import CollapsibleSectionCard, StatusPill


def _display_device_name(raw_name: object) -> tuple[str, str]:
    text = str(raw_name or "").strip()
    if not text or text.lower() == "unknown":
        hint = (
            "设备广播名为 unknown（可按地址选择）"
            if text.lower() == "unknown"
            else "设备未广播名称"
        )
        return "未命名设备", hint
    return text, text


class BleScanDialog(QDialog):
    scan_requested = Signal()
    stop_requested = Signal()
    connect_requested = Signal(str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("扫描蓝牙设备")
        self.resize(860, 520)
        self.setMinimumSize(640, 380)
        self._scanning = False
        self._busy = False
        self._last_report_path: str = ""
        self._device_records: list[dict] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Top status bar
        status_card = QFrame()
        status_card.setProperty("role", "subtleCard")
        status_layout = QHBoxLayout(status_card)
        status_layout.setContentsMargins(12, 8, 12, 8)
        status_layout.setSpacing(10)
        self.state_pill = StatusPill("就绪")
        self.status = QLabel("点击“重新扫描”开始监听周边蓝牙腕带广播。")
        self.status.setWordWrap(True)
        status_layout.addWidget(self.state_pill)
        status_layout.addWidget(self.status, 1)
        layout.addWidget(status_card)

        # Filter controls (non-destructive: all scanned devices stay in the table model)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("按设备名称、MAC 地址或 UUID 筛选…")
        self.filter_input.setAccessibleName("筛选蓝牙设备")
        self.filter_input.textChanged.connect(self._apply_filter)
        self.recognized_only = QCheckBox("仅看已识别腕带服务")
        self.recognized_only.toggled.connect(self._apply_filter)
        self.clear_filter_button = QPushButton("清除筛选")
        self.clear_filter_button.setProperty("role", "ghost")
        self.clear_filter_button.clicked.connect(self._clear_filter)
        self.clear_filter_button.hide()
        filter_row.addWidget(self.filter_input, 1)
        filter_row.addWidget(self.recognized_only)
        filter_row.addWidget(self.clear_filter_button)
        layout.addLayout(filter_row)

        # Live table
        self.table = QTableWidget(0, 4)
        self.table.setAccessibleName("实时蓝牙扫描列表")
        self.table.setHorizontalHeaderLabels(["设备名称", "设备地址 / ID", "信号", "识别依据"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, 1)

        # Clear empty / filtered-empty guidance
        self.empty = QLabel("尚未收到设备广播，扫描就绪后请按需开启腕带电源。")
        self.empty.setProperty("role", "muted")
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty)

        note = QLabel(
            "显示全部收到的 BLE 设备；“未命名设备”或“服务待验证”均可选中并在连接时验证腕带服务。"
        )
        note.setProperty("role", "caption")
        note.setWordWrap(True)
        layout.addWidget(note)

        # Collapsible diagnostic evidence path (keeps the main dialog uncluttered)
        self.diagnostics_card = CollapsibleSectionCard(
            "扫描诊断记录", expanded=False, subtle=True
        )
        self.evidence = QLabel("暂无扫描记录")
        self.evidence.setProperty("role", "caption")
        self.evidence.setWordWrap(True)
        self.evidence.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        diag_actions = QHBoxLayout()
        diag_actions.setSpacing(8)
        self.copy_path_button = QPushButton("复制路径")
        self.copy_path_button.setProperty("role", "ghost")
        self.copy_path_button.setEnabled(False)
        self.copy_path_button.clicked.connect(self._copy_report_path)
        self.open_dir_button = QPushButton("打开所在目录")
        self.open_dir_button.setProperty("role", "ghost")
        self.open_dir_button.setEnabled(False)
        self.open_dir_button.clicked.connect(self._open_report_dir)
        diag_actions.addWidget(self.copy_path_button)
        diag_actions.addWidget(self.open_dir_button)
        diag_actions.addStretch(1)
        self.diagnostics_card.body_layout.addWidget(self.evidence)
        self.diagnostics_card.body_layout.addLayout(diag_actions)
        layout.addWidget(self.diagnostics_card)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.rescan_button = QPushButton("重新扫描")
        self.stop_button = QPushButton("停止扫描")
        close_button = QPushButton("关闭")
        self.connect_button = QPushButton("连接选中设备")
        self.connect_button.setProperty("role", "accent")
        buttons.addWidget(self.rescan_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        buttons.addWidget(self.connect_button)
        layout.addLayout(buttons)

        self.rescan_button.clicked.connect(self.scan_requested)
        self.stop_button.clicked.connect(self.stop_requested)
        self.connect_button.clicked.connect(self._connect)
        close_button.clicked.connect(self.reject)
        self.table.itemSelectionChanged.connect(self._refresh_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self._connect())
        self._refresh_buttons()

    def selected_id(self) -> str | None:
        row = self.table.currentRow()
        item = self.table.item(row, 1) if row >= 0 else None
        return item.text() if item else None

    def _clear_filter(self) -> None:
        self.filter_input.clear()
        self.recognized_only.setChecked(False)

    def _copy_report_path(self) -> None:
        if self._last_report_path:
            QApplication.clipboard().setText(self._last_report_path)

    def _open_report_dir(self) -> None:
        if self._last_report_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_report_path).parent)))

    def _refresh_buttons(self) -> None:
        self.rescan_button.setEnabled(not self._scanning and not self._busy)
        self.stop_button.setEnabled(self._scanning and not self._busy)
        self.connect_button.setEnabled(bool(self.selected_id()) and not self._busy)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh_buttons()

    def set_scanning(self, scanning: bool) -> None:
        self._scanning = scanning
        if scanning:
            self.set_devices([])
            self.state_pill.set_status("扫描中", "warning")
            self.status.setText("正在启动扫描，等待 BLE 广播…")
            self._last_report_path = ""
            self.evidence.setText("扫描进行中…")
            self.copy_path_button.setEnabled(False)
            self.open_dir_button.setEnabled(False)
            self.show()
            self.raise_()
            self.activateWindow()
        self._refresh_buttons()

    def set_devices(self, devices: list[dict]) -> None:
        self._device_records = list(devices)
        if not devices:
            self.table.setRowCount(0)
        # Update cells in place so incoming RSSI/late-name changes never move a selected row.
        existing = {self.table.item(row, 1).text(): row for row in range(self.table.rowCount())}
        with QSignalBlocker(self.table):
            for device in devices:
                identity = device["device_id"]
                row = existing.get(identity)
                if row is None:
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    existing[identity] = row
                display_name, name_hint = _display_device_name(device.get("name"))
                rssi_val = device.get("rssi")
                rssi_text = f"{rssi_val} dBm" if rssi_val is not None else "未知"
                recognition = str(device.get("recognition", "服务待验证"))
                values = (display_name, identity, rssi_text, recognition)
                for column, value in enumerate(values):
                    item = self.table.item(row, column)
                    if item is None:
                        item = QTableWidgetItem()
                        self.table.setItem(row, column, item)
                    item.setText(value)
                    if column == 0:
                        item.setToolTip(name_hint)
                    elif column == 3:
                        uuids = "\n".join(device.get("service_uuids", []))
                        item.setToolTip(f"{value}\n{uuids}".strip())
                    else:
                        item.setToolTip(value)
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, recognition)
        self._apply_filter()
        self._refresh_buttons()

    def _apply_filter(self) -> None:
        needle = self.filter_input.text().strip().lower()
        only_recognized = self.recognized_only.isChecked()
        filtering = bool(needle or only_recognized)
        self.clear_filter_button.setVisible(filtering)

        visible_rows = 0
        total_rows = self.table.rowCount()
        for row in range(total_rows):
            name = (self.table.item(row, 0).text() if self.table.item(row, 0) else "").lower()
            dev_id = (self.table.item(row, 1).text() if self.table.item(row, 1) else "").lower()
            recog = (self.table.item(row, 3).text() if self.table.item(row, 3) else "")
            matches_text = not needle or needle in name or needle in dev_id
            matches_recog = not only_recognized or recog in {"腕带服务", "已选设备"}
            hidden = not (matches_text and matches_recog)
            self.table.setRowHidden(row, hidden)
            if not hidden:
                visible_rows += 1

        if total_rows == 0:
            self.empty.setVisible(True)
        elif visible_rows == 0:
            self.empty.setText(
                f"已收到 {total_rows} 台设备，当前筛选条件匹配 0 台；可点击“清除筛选”恢复全部列表。"
            )
            self.empty.setVisible(True)
        else:
            self.empty.setVisible(False)

    def update_status(self, text: str, payload: dict | None = None) -> None:
        self.status.setText(text)
        if payload:
            if payload.get("error"):
                self.state_pill.set_status("扫描失败", "danger")
            elif self._scanning:
                self.state_pill.set_status("扫描中", "warning")
            elif payload.get("cancelled"):
                self.state_pill.set_status("已停止", "neutral")
            elif payload.get("matched_count", 0) > 0:
                self.state_pill.set_status(f"匹配 {payload['matched_count']} 台", "positive")
            elif self.table.rowCount() > 0:
                self.state_pill.set_status(f"收到 {self.table.rowCount()} 台", "warning")
            else:
                self.state_pill.set_status("无设备", "warning")

            if payload.get("report_path"):
                self._last_report_path = str(payload["report_path"])
                self.evidence.setText(f"扫描报告：{self._last_report_path}")
                self.copy_path_button.setEnabled(True)
                self.open_dir_button.setEnabled(True)
            elif payload.get("evidence_error"):
                self._last_report_path = ""
                self.evidence.setText("扫描记录保存失败：" + str(payload["evidence_error"]))
                self.copy_path_button.setEnabled(False)
                self.open_dir_button.setEnabled(False)

        if not self._scanning and not self.table.rowCount():
            self.empty.setText("本轮未收到可展示的设备广播。请检查蓝牙适配器与腕带供电后重试。")
        elif self._scanning and not self.table.rowCount():
            self.empty.setText("尚未收到设备广播，扫描就绪后请按需开启腕带电源。")
        self._apply_filter()

    def _connect(self) -> None:
        identity = self.selected_id()
        if identity is None or self._busy:
            return
        self.hide()
        self.connect_requested.emit(identity)

    def reject(self) -> None:
        if self._scanning:
            self.stop_requested.emit()
        super().reject()


__all__ = ["BleScanDialog"]
