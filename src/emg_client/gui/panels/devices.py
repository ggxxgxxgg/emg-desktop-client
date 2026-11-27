"""BLE and mock selection with worker-driven status."""

from dataclasses import asdict

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QPushButton

from emg_client.config.models import EmgConfig
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DeviceSelectorRow,
    LabeledSliderSpin,
    MetricBadge,
)
from emg_client.gui.panels.controls import combo


class BleDevicePanel(CollapsibleSectionCard):
    changed = Signal()
    scan_requested = Signal()
    connection_requested = Signal(object)
    sample_rate_changed = Signal(int)

    def __init__(self, config: EmgConfig):
        super().__init__("EMG 设备", "未连接", expanded=True)
        self.config = config
        self._connected = False
        self._busy = False
        self._locked = False
        self._ble_devices: list[tuple[str, str]] = []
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
        self._set_options()
        self._refresh_enabled()
        self.changed.emit()

    def _tick_unit_changed(self) -> None:
        self.config.tick_unit = self.tick_unit.currentData()
        self.changed.emit()

    def _device_changed(self) -> None:
        self.config.target_device_id = self.device_row.device.currentData()
        self._refresh_enabled()
        self.changed.emit()

    def _set_options(self) -> None:
        target = self.config.target_device_id
        if self.config.source_kind == "mock":
            mock_id = target or DEFAULT_MOCK_DEVICE_ID
            candidates = [("模拟腕带", mock_id)]
            self.device_row.set_options(candidates, mock_id)
            self.device_row.status.set_status("Mock", "mock")
            return
        candidates = [("请选择腕带", None), *self._ble_devices]
        if target and target not in {device_id for _, device_id in candidates}:
            candidates.append((target, target))
        self.device_row.set_options(candidates, target)
        self.device_row.status.set_status("BLE")

    def set_devices(self, devices: list[dict]) -> None:
        self._ble_devices = [(item.get("name") or item["device_id"], item["device_id"])
                             for item in devices]
        self._set_options()
        if not self._ble_devices and self.config.source_kind == "ble":
            self.device_row.status.set_status("未发现", "warning")

    def _connect_clicked(self) -> None:
        self.connection_requested.emit({
            "connect": not self._connected, "emg_config": asdict(self.config),
        })

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        self._refresh_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh_enabled()

    def _refresh_enabled(self) -> None:
        idle = not self._locked and not self._busy
        is_ble = self.config.source_kind == "ble"
        editable = idle and not self._connected
        self.source.setEnabled(editable)
        self.tick_unit.setEnabled(editable)
        self.device_row.device.setEnabled(editable and is_ble)
        self.device_row.refresh.setEnabled(editable and is_ble)
        self.sample_rate.setEnabled(editable)
        self.connect_button.setEnabled(
            idle and (self._connected or not is_ble or bool(self.config.target_device_id))
        )

    def update_status(self, payload: dict) -> None:
        self._connected = bool(payload.get("is_connected"))
        streaming = bool(payload.get("is_streaming"))
        self.connect_button.setText("断开" if self._connected else "连接")
        self.summary.set_status(
            "采集中" if streaming else ("已连接" if self._connected else "未连接"),
            "positive" if self._connected else "neutral",
        )
        quality = payload.get("quality_metrics", {})
        drops = payload.get("sample_accounting", {}).get("drop_overflow", 0)
        ticks = quality.get("non_positive_tick_count", 0)
        self.rate.set_value(f'{quality.get("effective_hz", 0):.0f} Hz' if streaming else "—")
        self.drops.set_value(str(drops), "warning" if drops else "neutral")
        self.ticks.set_value(str(ticks), "warning" if ticks else "neutral")
        self._refresh_enabled()
