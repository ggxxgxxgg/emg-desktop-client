"""Camera selection, capture format, and MediaPipe settings."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QPushButton

from emg_client.config.models import VisionConfig
from emg_client.gui.components import CollapsibleSectionCard, DeviceSelectorRow, LabeledSliderSpin
from emg_client.gui.panels.controls import combo
from emg_client.platform_adapters.base import CameraDeviceInfo


def _camera_label(device: CameraDeviceInfo) -> str:
    location = device.device_path or f"设备 {device.device_index + 1}"
    return f"{device.display_name} · {location}"


class CameraVisionPanel(CollapsibleSectionCard):
    changed = Signal()
    scan_requested = Signal()
    preview_requested = Signal()

    def __init__(self, config: VisionConfig):
        super().__init__("摄像头与 MediaPipe", "待机")
        self.config = config
        self._devices: list[CameraDeviceInfo] = []
        self.device_row = DeviceSelectorRow("摄像头")
        sizes = [
            (f"{w} × {h}", (w, h))
            for w, h in ((640, 480), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))
        ]
        dimensions = (config.width, config.height)
        if dimensions not in [value for _, value in sizes]:
            sizes.append((f"{config.width} × {config.height}", dimensions))
        self.resolution = combo("分辨率", sizes, dimensions)
        self.fps = LabeledSliderSpin("目标帧率", 30, 120, config.target_fps, suffix=" Hz")
        self.mjpeg = QCheckBox("优先使用 MJPEG")
        self.mjpeg.setChecked(config.prefer_mjpeg)
        self.accelerator = combo(
            "加速策略",
            (("自动", "auto"), ("仅 CPU", "cpu"), ("优先 GPU", "gpu")),
            config.accelerator_preference,
        )
        self.workers = LabeledSliderSpin(
            "推理 Worker 数", 1, max(16, config.mediapipe_workers), config.mediapipe_workers
        )
        self.record = QCheckBox("保存本地原始视频")
        self.record.setChecked(config.record_raw_video)
        self.backfill = QCheckBox("采集后全帧补算")
        self.backfill.setChecked(config.offline_full_frame_backfill)
        self._select_devices()
        self.backfill.setEnabled(self.record.isChecked())

        self.body_layout.addWidget(self.device_row)
        self.preview_button = QPushButton("重新加载预览")
        self.preview_button.clicked.connect(self.preview_requested)
        self.body_layout.addWidget(self.preview_button)

        common_form = QFormLayout()
        common_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        common_form.setSpacing(8)
        common_form.addRow("分辨率", self.resolution)
        self.body_layout.addLayout(common_form)
        self.body_layout.addWidget(self.fps)
        self.body_layout.addWidget(self.record)

        self.advanced_section = CollapsibleSectionCard(
            "高级视觉与补算设置", expanded=False, subtle=True
        )
        adv_form = QFormLayout()
        adv_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        adv_form.setSpacing(8)
        adv_form.addRow("加速策略", self.accelerator)
        self.advanced_section.body_layout.addLayout(adv_form)
        for control in (self.mjpeg, self.workers, self.backfill):
            self.advanced_section.body_layout.addWidget(control)
        self.body_layout.addWidget(self.advanced_section)

        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        for control in (self.resolution, self.accelerator):
            control.currentIndexChanged.connect(self._update)
        for control in (self.fps, self.workers):
            control.value_changed.connect(self._update)
        for control in (self.mjpeg, self.record, self.backfill):
            control.toggled.connect(self._update)

    def set_devices(self, devices: list[CameraDeviceInfo]) -> None:
        self._devices = devices
        self._select_devices()
        active = self.device_row.device.currentData()
        if active is not None and (
            active.camera_id, active.device_index, active.device_path
        ) != (self.config.camera_id, self.config.device_index, self.config.device_path):
            self._device_changed()
        self.device_row.status.set_status(
            f"{len(devices)} 台" if devices else "无实体设备",
            "neutral" if devices else "warning",
        )

    def _select_devices(self) -> None:
        choices = [("模拟摄像头", None)]
        choices.extend((_camera_label(device), device) for device in self._devices)
        active_camera = None
        if self.config.source_kind == "opencv":
            # Scan-local cam numbers may be reassigned when another device disappears.
            active_camera = next(
                (
                    device for device in self._devices
                    if (device.device_path == self.config.device_path
                        if self.config.device_path
                        else device.camera_id == self.config.camera_id
                        if self.config.camera_id.startswith(("windows-", "macos-"))
                        else device.device_index == self.config.device_index)
                ),
                None,
            )
            if active_camera is None:
                active_camera = CameraDeviceInfo(
                    self.config.camera_id,
                    self.config.device_index,
                    self.config.device_path or f"摄像头 {self.config.device_index}",
                    self.config.device_path,
                )
                choices.append((f"未发现 · {_camera_label(active_camera)}", active_camera))
        self.device_row.set_options(choices, active_camera)
        box = self.device_row.device
        for index in range(box.count()):
            box.setItemData(index, box.itemText(index), Qt.ItemDataRole.ToolTipRole)
        box.setToolTip(box.currentText())
        self.device_row.status.set_status(
            "模拟" if active_camera is None else "摄像头",
            "mock" if active_camera is None else "neutral",
        )

    def _device_changed(self) -> None:
        self.device_row.device.setToolTip(self.device_row.device.currentText())
        device = self.device_row.device.currentData()
        cfg = self.config
        if device is None:
            cfg.source_kind, cfg.camera_id, cfg.device_index, cfg.device_path = (
                "synthetic",
                "cam0",
                0,
                None,
            )
        else:
            cfg.source_kind = "opencv"
            cfg.camera_id = device.camera_id
            cfg.device_index = device.device_index
            cfg.device_path = device.device_path
        self.device_row.status.set_status(
            "模拟" if device is None else "摄像头",
            "mock" if device is None else "neutral",
        )
        self.changed.emit()

    def _update(self) -> None:
        cfg = self.config
        cfg.width, cfg.height = self.resolution.currentData()
        cfg.target_fps = int(self.fps.value())
        cfg.prefer_mjpeg = self.mjpeg.isChecked()
        cfg.accelerator_preference = self.accelerator.currentData()
        cfg.mediapipe_workers = int(self.workers.value())
        cfg.record_raw_video = self.record.isChecked()
        cfg.offline_full_frame_backfill = self.backfill.isChecked()
        self.backfill.setEnabled(cfg.record_raw_video)
        self.changed.emit()

    def set_locked(self, locked: bool) -> None:
        self.body.setEnabled(not locked)

    def update_status(self, payload: dict) -> None:
        active = bool(payload.get("is_streaming"))
        fps = payload.get("diagnostics", {}).get("capture_fps", 0.0)
        preview = bool(payload.get("preview_enabled"))
        text = (
            f"{fps:.1f} FPS"
            if payload.get("session_active")
            else ("预览就绪" if preview and active else "待机")
        )
        self.summary.set_status(text, "positive" if active else "neutral")
