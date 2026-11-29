"""BLE and mock selection with worker-driven status."""

from dataclasses import asdict

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QPushButton

from emg_client.config.models import EmgConfig
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DeviceSelectorRow,
    LabeledSliderSpin,
    MetricBadge,
)
from emg_client.gui.panels.ble_scan_dialog import BleScanDialog
from emg_client.gui.panels.controls import combo


class BleDevicePanel(CollapsibleSectionCard):
    changed = Signal()
    scan_requested = Signal()
    cancel_scan_requested = Signal()
    connection_requested = Signal(object)
    sample_rate_changed = Signal(int)

    def __init__(self, config: EmgConfig):
        super().__init__("EMG 设备", "未连接", expanded=True)
        self.config = config
        self._connected = False
        self._busy = False
        self._locked = False
        self._scanning = False
        self.connection_ready = False
        self._maintaining = False
        self._ble_devices: list[tuple[str, str]] = []
        self.scan_dialog = BleScanDialog(self)
        self.scan_dialog.scan_requested.connect(self.scan_requested)
        self.scan_dialog.stop_requested.connect(self.cancel_scan_requested)
        self.scan_dialog.connect_requested.connect(self._connect_scanned_device)
        self.source = combo(
            "数据源", (("Mock 模拟设备", "mock"), ("蓝牙腕带", "ble")), config.source_kind
        )
        self.tick_unit = combo("设备时间戳单位", (("毫秒 (ms)", "ms"), ("微秒 (µs)", "us")),
                               config.tick_unit)
        self.device_row = DeviceSelectorRow("EMG 设备")
        self.sample_rate = LabeledSliderSpin(
            "目标采样率", 1000, 2000, config.sample_rate_hz, suffix=" Hz"
        )
        self.connect_button = QPushButton("连接")
        self.connect_button.setToolTip("连接选中的 EMG 设备")
        self.rate = MetricBadge("到达率")
        self.drops = MetricBadge("丢包")
        self.ticks = MetricBadge("异常 tick")
        form = QFormLayout()
        form.addRow("数据源", self.source)
        form.addRow("时间戳单位", self.tick_unit)
        self.body_layout.addLayout(form)
        self.body_layout.addWidget(self.device_row)
        self.device_row.refresh.setText("扫描设备")
        self.device_details = QLabel()
        self.device_details.setWordWrap(True)
        self.body_layout.addWidget(self.device_details)
        self.scan_status = QLabel("点击扫描设备，选择腕带后连接。")
        self.scan_status.setWordWrap(True)
        self.link_status = QLabel("连接后自动保活，停止采集保留连接。")
        self.link_status.setWordWrap(True)
        self.body_layout.addWidget(self.scan_status)
        self.body_layout.addWidget(self.link_status)
        self.body_layout.addWidget(self.sample_rate)
        self.body_layout.addWidget(self.connect_button)
        stats = QHBoxLayout()
        for badge in (self.rate, self.drops, self.ticks):
            stats.addWidget(badge)
        stats.addStretch(1)
        self.body_layout.addLayout(stats)
        self._set_options()
        self._refresh_enabled()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.tick_unit.currentIndexChanged.connect(self._tick_unit_changed)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.sample_rate.value_changed.connect(
            lambda value: self.sample_rate_changed.emit(int(value))
        )
        self.connect_button.clicked.connect(self._connect_clicked)

    def _source_changed(self) -> None:
        self.config.source_kind = self.source.currentData()
        self.config.target_device_id = None
        self.connection_ready = False
        self._maintaining = False
        self._set_options()
        self._refresh_enabled()
        self.changed.emit()

    def _tick_unit_changed(self) -> None:
        self.config.tick_unit = self.tick_unit.currentData()
        self.changed.emit()

    def _device_changed(self) -> None:
        self.config.target_device_id = self.device_row.device.currentData()
        self._show_device_details()
        self._refresh_enabled()
        self.changed.emit()

    def _set_options(self) -> None:
        target = self.config.target_device_id
        if self.config.source_kind == "mock":
            mock_id = target or DEFAULT_MOCK_DEVICE_ID
            candidates = [("模拟腕带", mock_id)]
            self.device_row.set_options(candidates, mock_id)
            self.device_row.status.set_status("Mock", "mock")
            self._show_device_details()
            return
        candidates = [("请选择腕带", None), *self._ble_devices]
        if target and target not in {device_id for _, device_id in candidates}:
            candidates.append((target, target))
        self.device_row.set_options(candidates, target)
        self.device_row.status.set_status("BLE")
        self._show_device_details()

    def _show_device_details(self) -> None:
        box = self.device_row.device
        text = box.currentText() if self.config.source_kind == "ble" and box.currentData() else ""
        self.device_details.setText(text)
        box.setToolTip(text)

    def set_devices(self, devices: list[dict]) -> None:
        self.scan_dialog.set_devices(devices)
        self._ble_devices = [
            (f"{item.get('name') or '腕带'} · {item['device_id']} · "
             + (f"{item['rssi']} dBm" if item.get('rssi') is not None else "RSSI未知"),
             item["device_id"]) for item in devices
        ]
        if not self._ble_devices or self.config.source_kind != "ble":
            self._set_options()
        else:
            # Keep an open popup and its selection stable while RSSI/name updates arrive.
            box = self.device_row.device
            with QSignalBlocker(box):
                for name, device_id in self._ble_devices:
                    index = box.findData(device_id)
                    if index < 0:
                        box.addItem(name, device_id)
                    else:
                        box.setItemText(index, name)
            self._show_device_details()
        if not self._ble_devices and self.config.source_kind == "ble":
            self.device_row.status.set_status("未发现", "warning")
        elif self.config.source_kind == "ble":
            self.device_row.status.set_status(f"{len(self._ble_devices)} 台")

    def _connect_scanned_device(self, identity: str) -> None:
        index = self.device_row.device.findData(identity)
        if index < 0:
            return
        self.device_row.device.setCurrentIndex(index)
        self._connect_clicked()

    def set_scan_status(self, text: str, payload: dict | None = None) -> None:
        self.scan_status.setText(text)
        self.scan_dialog.update_status(text, payload)

    def _connect_clicked(self) -> None:
        self.connection_requested.emit({
            "connect": not (self._connected or self._maintaining),
            "emg_config": asdict(self.config),
        })

    def set_scanning(self, scanning: bool) -> None:
        self._scanning = scanning
        self.scan_dialog.set_scanning(scanning)
        self.device_row.refresh.setText("停止扫描" if scanning else "扫描设备")
        if scanning:
            self.device_row.status.set_status("扫描中", "warning")
        self._refresh_enabled()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        self.scan_dialog.set_busy(locked or self._busy or self._connected or self._maintaining)
        self._refresh_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.scan_dialog.set_busy(busy or self._locked or self._connected or self._maintaining)
        if busy and not self._connected:
            self.summary.set_status("正在连接／处理", "warning")
        self._refresh_enabled()

    def _refresh_enabled(self) -> None:
        idle = not self._locked and not self._busy
        is_ble = self.config.source_kind == "ble"
        editable = idle and not self._connected and not self._maintaining
        self.source.setEnabled(editable and not self._scanning)
        self.tick_unit.setEnabled(editable and not self._scanning)
        self.device_row.device.setEnabled(editable and is_ble)
        self.device_row.refresh.setEnabled(editable and is_ble)
        self.sample_rate.setEnabled(editable and not self._scanning)
        self.connect_button.setEnabled(
            idle and (self._connected or self._maintaining or not is_ble
                      or bool(self.config.target_device_id))
        )

    def update_status(self, payload: dict) -> None:
        if payload.get("source_kind", self.config.source_kind) != self.config.source_kind:
            return
        self._connected = bool(payload.get("is_connected"))
        link = payload.get("ble_link_diagnostics", {})
        self._maintaining = bool(payload.get("connection_requested", self._connected))
        self.connection_ready = self._connected and bool(link.get("phase1_ready", True))
        streaming = bool(payload.get("is_streaming"))
        self.connect_button.setText("断开" if self._connected else (
            "取消重连" if self._maintaining else "连接"
        ))
        self.summary.set_status(
            "采集中" if streaming else ("连接就绪" if self.connection_ready else (
                "正在连接" if self._busy else "未连接"
            )),
            "positive" if self._connected else "neutral",
        )
        if link:
            phase = {"idle": "未连接", "connecting": "正在连接", "reconnecting": "正在重连",
                     "connected_phase1": "连接就绪", "streaming": "采集中",
                     "starting_phase2": "正在开流", "disconnecting": "正在断开"}.get(
                         link.get("phase"), link.get("phase", "")
                     )
            if link.get("unexpected_disconnect_count") and not self._connected:
                phase = "连接中断／等待恢复"
            self.link_status.setText(
                f"{phase} · 保活发送 {link.get('cmd4_heartbeat_sent_count', 0)} / "
                f"应答 {link.get('heartbeat_ack_count', 0)} / "
                f"缺应答 {link.get('heartbeat_ack_timeout_count', 0)}\n"
                f"重连 {link.get('reconnect_success_count', 0)} / "
                f"{link.get('reconnect_attempt_count', 0)} · "
                f"MTU {link.get('negotiated_mtu') or '未知'}"
            )
        quality = payload.get("quality_metrics", {})
        drops = payload.get("sample_accounting", {}).get("drop_overflow", 0)
        ticks = quality.get("non_positive_tick_count", 0)
        self.rate.set_value(f'{quality.get("effective_hz", 0):.0f} Hz' if streaming else "—")
        self.drops.set_value(str(drops), "warning" if drops else "neutral")
        self.ticks.set_value(str(ticks), "warning" if ticks else "neutral")
        self._refresh_enabled()
