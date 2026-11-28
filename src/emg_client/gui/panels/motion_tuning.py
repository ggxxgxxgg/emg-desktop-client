"""Editable motion parameters, explicit runtime apply, and explicit default persistence."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
)

from emg_client.config.models import DiscreteCollectionConfig
from emg_client.gui.components import CollapsibleSectionCard
from emg_client.gui.panels.controls import combo


class MotionTuningPanel(CollapsibleSectionCard):
    apply_requested = Signal(object)
    save_requested = Signal(object)

    def __init__(self, config: DiscreteCollectionConfig) -> None:
        super().__init__("动作检测 · 实时调参", expanded=True)
        self._config = config
        self.mode = combo(
            "检测方式", (("手指／手腕动作", "finger_wrist"), ("整手平移", "whole_hand")),
            config.motion_mode,
        )
        form = QFormLayout()
        form.addRow("检测方式", self.mode)
        self.controls: dict[str, QDoubleSpinBox] = {}
        for key, title, unit, low, high, decimals, step in (
            ("finger_motion_on", "手指／手腕 · 开始", " m/s", .002, 10, 3, .01),
            ("finger_motion_off", "手指／手腕 · 停稳", " m/s", .001, 9.999, 3, .01),
            ("image_motion_on", "整手 · 开始", " 图像/s", .002, 10, 3, .01),
            ("image_motion_off", "整手 · 停稳", " 图像/s", .001, 9.999, 3, .01),
            ("min_motion_duration_ms", "运动确认时长", " ms", 1, 2000, 1, 10),
            ("min_still_duration_ms", "停稳确认时长", " ms", 1, 2000, 1, 10),
            ("motion_ema_tau_s", "速度平滑时间常数", " s", .001, 2, 6, .01),
            ("max_tracking_gap_ms", "最大跟踪间隔", " ms", 50, 2000, 1, 10),
            ("finger_z_weight", "手指／手腕 · 深度权重", "", 0, 2, 3, .05),
            ("image_z_weight", "整手 · 尺度变化权重", "", 0, 2, 3, .05),
        ):
            control = QDoubleSpinBox()
            control.setDecimals(decimals)
            control.setRange(low, high)
            control.setSingleStep(step)
            control.setSuffix(unit)
            control.setAccessibleName(key)
            control.setValue(getattr(config, key))
            control.setKeyboardTracking(False)
            self.controls[key] = control
            form.addRow(title, control)
        self.body_layout.addLayout(form)
        note = QLabel(
            "采集中可改参数，点击应用立即生效。当前未完成的检测会重置，已确认动作保留。\n"
            "连续采集可反复做动作观察；离散采集每个窗口仍只记录一次。\n"
            "开始阈值须高于停稳阈值。整手前后仅用掌面大小估计，请固定相机。"
        )
        note.setWordWrap(True)
        self.body_layout.addWidget(note)
        self.apply_button = QPushButton("应用参数")
        self.save_button = QPushButton("保存为默认值")
        buttons = QHBoxLayout()
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.save_button)
        self.body_layout.addLayout(buttons)
        self.status = QLabel("修改后点击应用；保存默认值不改变当前检测。")
        self.status.setWordWrap(True)
        self.feedback = QLabel("启动采集后显示实时检测状态。")
        self.feedback.setWordWrap(True)
        self.body_layout.addWidget(self.status)
        self.body_layout.addWidget(self.feedback)
        self.apply_button.clicked.connect(lambda: self._submit(self.apply_requested))
        self.save_button.clicked.connect(lambda: self._submit(self.save_requested))
        self.mode.currentIndexChanged.connect(self._edited)
        for control in self.controls.values():
            control.valueChanged.connect(self._edited)

    def values(self) -> dict:
        values = {key: control.value() for key, control in self.controls.items()}
        # Retain the exact legacy tau unless the user actually changes its displayed value.
        control = self.controls["motion_ema_tau_s"]
        if control.value() == round(self._config.motion_ema_tau_s, control.decimals()):
            values["motion_ema_tau_s"] = self._config.motion_ema_tau_s
        values["motion_mode"] = self.mode.currentData()
        return self._config.with_motion_settings(values).motion_settings()

    def _edited(self) -> None:
        self.status.setText("有未应用的修改；点击应用参数即时更新。")

    def _submit(self, signal: Signal) -> None:
        try:
            values = self.values()
        except (ValueError, TypeError) as exc:
            self.status.setText(f"参数无效：{exc}")
            return
        signal.emit(values)

    def show_feedback(self, data: dict | None) -> None:
        if not data or not data.get("sample"):
            return
        sample = data["sample"]
        state = {
            "idle": "静止", "candidate": "运动候选", "confirmed": "运动已确认",
            "settling": "等待停稳", "latched": "动作完成", "invalid": "跟踪中断",
        }.get(sample["evidence_state"], sample["evidence_state"])
        if sample.get("input_status") == "missing_or_invalid":
            state = "未检测到手／跟踪无效"
        mode = "整手" if data["motion_mode"] == "whole_hand" else "手指／手腕"
        self.feedback.setText(
            f"当前生效 #{data['config_revision']} · {mode} · {state}\n"
            f"原始 {sample['raw_velocity_m_s']:.3f} / 平滑 "
            f"{sample['smoothed_velocity_m_s']:.3f} {data['metric_unit']}\n"
            f"开始 {data['threshold_on']:.3f} / 停稳 {data['threshold_off']:.3f} · "
            f"已完成 {data['completed_count']} 次"
        )
