"""Live scan results remain visible independently of service/name recognition."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class BleScanDialog(QDialog):
    scan_requested = Signal()
    stop_requested = Signal()
    connect_requested = Signal(str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("扫描蓝牙设备")
        self.resize(840, 460)
        self.setMinimumSize(650, 350)
        self._scanning = False
        self._busy = False
        layout = QVBoxLayout(self)
        self.status = QLabel("正在启动扫描…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 4)
        self.table.setAccessibleName("实时蓝牙扫描列表")
        self.table.setHorizontalHeaderLabels(["设备名称", "设备地址 / ID", "信号", "识别依据"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents,
            )
        layout.addWidget(self.table, 1)
        self.empty = QLabel("尚未收到设备广播，扫描就绪后请按需开启腕带广播。")
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty)
        note = QLabel("显示全部收到的 BLE 设备。名称或服务信息可能稍后到达；"
                      "“服务待验证”仍可选择，连接时会检查是否支持腕带服务。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.evidence = QLabel()
        self.evidence.setWordWrap(True)
        self.evidence.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.evidence)
        buttons = QHBoxLayout()
        self.rescan_button = QPushButton("重新扫描")
        self.stop_button = QPushButton("停止扫描")
        self.connect_button = QPushButton("连接选中设备")
        self.connect_button.setProperty("role", "accent")
        close_button = QPushButton("关闭")
        for button in (self.rescan_button, self.stop_button, self.connect_button, close_button):
            buttons.addWidget(button)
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
            self.status.setText("正在启动扫描…")
            self.evidence.clear()
            self.show()
            self.raise_()
            self.activateWindow()
        self._refresh_buttons()

    def set_devices(self, devices: list[dict]) -> None:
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
                values = (device.get("name") or "未命名设备", identity,
                          f"{device['rssi']} dBm" if device.get("rssi") is not None else "未知",
                          device.get("recognition", "服务待验证"))
                for column, value in enumerate(values):
                    item = self.table.item(row, column)
                    if item is None:
                        item = QTableWidgetItem()
                        self.table.setItem(row, column, item)
                    item.setText(value)
                    item.setToolTip(value + ("\n" + "\n".join(device.get("service_uuids", []))
                                             if column == 3 else ""))
        self.empty.setVisible(self.table.rowCount() == 0)
        self._refresh_buttons()

    def update_status(self, text: str, payload: dict | None = None) -> None:
        self.status.setText(text)
        if payload and payload.get("report_path"):
            self.evidence.setText("本轮扫描记录：" + payload["report_path"])
        if payload and payload.get("evidence_error"):
            self.evidence.setText("扫描记录保存失败：" + payload["evidence_error"])
        if not self._scanning and not self.table.rowCount():
            self.empty.setText("本轮没有可展示的设备。请查看上方扫描结果，或点击重新扫描。")
        elif self._scanning:
            self.empty.setText("尚未收到设备广播，扫描就绪后请按需开启腕带广播。")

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
