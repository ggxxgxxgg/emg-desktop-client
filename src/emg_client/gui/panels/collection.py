"""Continuous and discrete collection task controls."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from emg_client.config.models import ConfigValidationError, DiscreteCollectionConfig
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DraggableTrialListWidget,
    LabeledSliderSpin,
)
from emg_client.gui.panels.controls import combo
from emg_client.gui.panels.motion_tuning import MotionTuningPanel
from emg_client.vision.discrete_gesture import (
    SUPPORTED_ASSET_EXTENSIONS,
    DiscreteTrialPlan,
    GestureLabelCatalog,
)


class CollectionTaskPanel(CollapsibleSectionCard):
    """Edit collection settings and snapshot the exact displayed plan when starting."""

    changed = Signal()
    start_requested = Signal(object)
    stop_requested = Signal()
    save_requested = Signal()
    discard_requested = Signal()
    readiness_action_requested = Signal(str)

    def __init__(self, config: DiscreteCollectionConfig) -> None:
        super().__init__("采集任务与试次", "待采集", expanded=True)
        self.config = config
        self.catalog = GestureLabelCatalog.from_config(config)
        self._readiness_action_key = ""

        # Core session fields & primary CTA mounted inside the pinned workbench bar.
        self.mode = combo(
            "采集模式", (("连续采集", "continuous"), ("离散手势", "discrete")), "continuous"
        )
        self.subject_id = QLineEdit()
        self.subject_id.setPlaceholderText("受试者 ID (可选)")
        self.subject_id.setMinimumWidth(118)
        self.subject_id.setMaximumWidth(180)
        self.hand_side = combo("采集手", (("右手", "right"), ("左手", "left")), "right")

        self.task_fields = QWidget()
        fields_layout = QHBoxLayout(self.task_fields)
        fields_layout.setContentsMargins(0, 0, 0, 0)
        fields_layout.setSpacing(8)
        for caption, widget in (
            ("模式", self.mode),
            ("受试者", self.subject_id),
            ("采集手", self.hand_side),
        ):
            lbl = QLabel(caption)
            lbl.setProperty("role", "caption")
            fields_layout.addWidget(lbl)
            fields_layout.addWidget(widget)

        self.start_button = QPushButton("开始采集")
        self.start_button.setProperty("role", "accent")
        self.start_button.setMinimumHeight(34)
        self.start_button.setMinimumWidth(96)
        self.start_button.clicked.connect(self._start)

        self.stop_button = QPushButton("停止采集")
        self.stop_button.setProperty("role", "danger")
        self.stop_button.setMinimumHeight(34)
        self.stop_button.setMinimumWidth(96)
        self.stop_button.clicked.connect(self.stop_requested)

        self.save_button = QPushButton("保存数据")
        self.save_button.setProperty("role", "accent")
        self.save_button.setMinimumHeight(34)
        self.save_button.setMinimumWidth(96)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_requested)

        self.discard_button = QPushButton("丢弃数据")
        self.discard_button.setProperty("role", "danger")
        self.discard_button.setMinimumHeight(34)
        self.discard_button.setMinimumWidth(96)
        self.discard_button.setEnabled(False)
        self.discard_button.clicked.connect(self.discard_requested)

        self.readiness_label = QLabel("就绪")
        self.readiness_label.setProperty("role", "muted")
        self.readiness_label.setWordWrap(False)
        self.readiness_label.setMinimumWidth(0)
        self.readiness_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.readiness_action = QPushButton()
        self.readiness_action.setProperty("role", "ghost")
        self.readiness_action.hide()
        self.readiness_action.clicked.connect(
            lambda: self.readiness_action_requested.emit(self._readiness_action_key)
        )

        # Own detached surfaces until the workbench layouts reparent them.
        # A standalone panel must not leave them to unordered PySide exit cleanup.
        self.task_bar = QFrame(self)
        self.task_bar.setObjectName("workbenchTaskBar")
        bar_layout = QHBoxLayout(self.task_bar)
        bar_layout.setContentsMargins(16, 8, 16, 8)
        bar_layout.setSpacing(12)
        bar_layout.addWidget(self.task_fields)
        bar_layout.addWidget(self.readiness_label, 1)
        bar_layout.addWidget(self.readiness_action)
        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        cta_row.addWidget(self.start_button)
        cta_row.addWidget(self.stop_button)
        cta_row.addWidget(self.save_button)
        cta_row.addWidget(self.discard_button)
        bar_layout.addLayout(cta_row)

        # Secondary settings hosted inside the collapsible task drawer section.
        self.discrete_section = QWidget(self)
        discrete_layout = QVBoxLayout(self.discrete_section)
        discrete_layout.setContentsMargins(0, 2, 0, 0)
        discrete_layout.setSpacing(8)
        discrete_title = QLabel("离散试次编排", self.discrete_section)
        discrete_title.setProperty("role", "sectionTitle")
        discrete_layout.addWidget(discrete_title)

        self.timing_section = self._build_timing_section()
        self.motion_section = MotionTuningPanel(config)
        self.motion_section.setParent(self)
        self.motion_mode = self.motion_section.mode
        self.catalog_section = self._build_catalog_section()

        self.trial_count = QSpinBox()
        self.trial_count.setAccessibleName("试次数")
        self.trial_count.setRange(1, config.max_actions_per_session)
        self.trial_count.setValue(config.max_actions_per_session)
        self.trial_count.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.trial_count.setMinimumWidth(84)
        self.strategy = combo(
            "生成顺序",
            (("均衡随机", "balanced_random"), ("顺序排列", "sequential")),
            "balanced_random",
        )
        self.strategy.setMinimumWidth(0)
        self.strategy.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.generate_button = QPushButton("生成列表")
        self.generate_button.setProperty("role", "accent")
        self.generate_button.clicked.connect(self.generate_trials)

        generation = QHBoxLayout()
        generation.setSpacing(6)
        count_lbl = QLabel("试次数")
        count_lbl.setProperty("role", "caption")
        generation.addWidget(count_lbl)
        generation.addWidget(self.trial_count)
        generation.addWidget(self.strategy, 1)

        self.trial_list = DraggableTrialListWidget()
        self.trial_list.setFixedHeight(144)
        self.trial_list.setMinimumWidth(0)
        discrete_layout.addLayout(generation)
        discrete_layout.addWidget(self.generate_button)
        discrete_layout.addWidget(self.trial_list)
        self.plan_status = QLabel()
        self.plan_status.setProperty("role", "caption")
        self.plan_status.setWordWrap(True)
        discrete_layout.addWidget(self.plan_status)
        for section in (self.timing_section, self.catalog_section):
            discrete_layout.addWidget(section)

        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setProperty("role", "danger")
        self.error.hide()

        self.continuous_hint = QLabel(
            "连续采集模式会持续记录 16 通道 EMG 与 21 点手部关节点，无需预先生成试次。"
        )
        self.continuous_hint.setProperty("role", "caption")
        self.continuous_hint.setWordWrap(True)

        self.body_layout.addWidget(self.error)
        self.body_layout.addWidget(self.continuous_hint)
        self.body_layout.addWidget(self.discrete_section)

        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.trial_list.order_changed.connect(self.changed)
        self._mode_changed()
        self.set_active(False)

    def set_readiness_hint(
        self,
        text: str,
        *,
        tone: str = "muted",
        action_label: str | None = None,
        action_key: str = "",
    ) -> None:
        role = (
            tone
            if tone in {"danger", "positive", "warning"}
            else "muted"
        )
        self.readiness_label.setText(text)
        if self.readiness_label.property("role") != role:
            self.readiness_label.setProperty("role", role)
            self.readiness_label.style().unpolish(self.readiness_label)
            self.readiness_label.style().polish(self.readiness_label)
        self._readiness_action_key = action_key
        if action_label:
            self.readiness_action.setText(action_label)
            self.readiness_action.show()
        else:
            self.readiness_action.hide()

    def _build_timing_section(self) -> CollapsibleSectionCard:
        section = CollapsibleSectionCard("动作时序与节奏", expanded=False, subtle=True)
        self.sub_mode = combo(
            "完成后切换",
            (("快速流转", "fast_transition"), ("固定窗口", "fixed_window")),
            self.config.sub_mode,
        )
        self.sub_mode.setMinimumWidth(0)
        self.sub_mode.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setSpacing(6)
        form.addRow("完成后切换", self.sub_mode)
        section.body_layout.addLayout(form)
        self.sub_mode.currentIndexChanged.connect(
            lambda: self._set_timing("sub_mode", self.sub_mode.currentData())
        )
        for key, title in (
            ("start_pause_sec", "开始停顿"),
            ("prepare_countdown_sec", "准备倒计时"),
            ("action_window_sec", "动作窗口"),
        ):
            value = getattr(self.config, key)
            control = LabeledSliderSpin(
                title,
                0.01,
                max(value, self.config.max_session_duration_sec),
                value,
                decimals=2,
                suffix=" s",
            )
            control.value_changed.connect(lambda seconds, key=key: self._set_timing(key, seconds))
            section.body_layout.addWidget(control)
        return section

    def _set_timing(self, key: str, value: str | float) -> None:
        setattr(self.config, key, value)
        self._show_plan_status()
        self.changed.emit()

    def _build_catalog_section(self) -> CollapsibleSectionCard:
        section = CollapsibleSectionCard("手势标签与素材管理", expanded=False, subtle=True)
        self.labels = QComboBox()
        self.labels.setAccessibleName("选择手势标签")
        self.labels.setMinimumWidth(0)
        self.labels.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.label_name = QLineEdit()
        self.label_name.setAccessibleName("手势名称")
        self.label_name.setPlaceholderText("手势名称")
        self.label_name.setMinimumWidth(0)
        self.asset_display = QLineEdit()
        self.asset_display.setAccessibleName("绑定素材路径")
        self.asset_display.setPlaceholderText("可选图片或 GIF")
        self.asset_display.setReadOnly(True)
        self.asset_display.setMinimumWidth(0)
        self.choose_asset_button = QPushButton("选择素材")
        self.clear_asset_button = QPushButton("移除素材")
        self.choose_asset_button.clicked.connect(self._choose_asset)
        self.clear_asset_button.clicked.connect(self.asset_display.clear)
        asset_buttons = QHBoxLayout()
        asset_buttons.setSpacing(6)
        asset_buttons.addWidget(self.choose_asset_button, 1)
        asset_buttons.addWidget(self.clear_asset_button, 1)

        self.save_label_button = QPushButton("新增标签")
        self.delete_label_button = QPushButton("删除标签")
        self.save_label_button.clicked.connect(self._save_label)
        self.delete_label_button.clicked.connect(self._delete_label)
        edit_buttons = QHBoxLayout()
        edit_buttons.setSpacing(6)
        edit_buttons.addWidget(self.save_label_button, 1)
        edit_buttons.addWidget(self.delete_label_button, 1)
        for widget in (self.labels, self.label_name, self.asset_display):
            section.body_layout.addWidget(widget)
        section.body_layout.addLayout(asset_buttons)
        section.body_layout.addLayout(edit_buttons)
        self.labels.currentIndexChanged.connect(self._load_label)
        self.asset_display.textChanged.connect(
            lambda path: self.clear_asset_button.setEnabled(bool(path))
        )
        self._refresh_labels()
        return section

    def _refresh_labels(self, selected: int | None = None) -> None:
        with QSignalBlocker(self.labels):
            self.labels.clear()
            self.labels.addItem("新建手势标签", None)
            for label in self.catalog.active_labels():
                self.labels.addItem(f"{label.code}  {label.name}", label.code)
            self.labels.setCurrentIndex(max(0, self.labels.findData(selected)))
        self._load_label()

    def _load_label(self) -> None:
        code = self.labels.currentData()
        label = self.catalog.get_label(code) if code is not None else None
        self.label_name.setText(label.name if label else "")
        path = (label.asset_path or "") if label else ""
        self.asset_display.setText(path)
        self.asset_display.setToolTip(path)
        self.clear_asset_button.setEnabled(bool(path))
        self.delete_label_button.setEnabled(label is not None)
        self.save_label_button.setText("保存标签" if label else "新增标签")

    def _choose_asset(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_ASSET_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "选择手势素材", self.asset_display.text(), f"图片和 GIF ({patterns})"
        )
        if path:
            absolute_path = str(Path(path).absolute())
            self.asset_display.setText(absolute_path)
            self.asset_display.setToolTip(absolute_path)

    def _save_label(self) -> None:
        name = self.label_name.text().strip()
        if not name:
            self._show_error("请输入手势名称。")
            self.label_name.setFocus()
            return
        code = self.labels.currentData()
        path = self.asset_display.text() or None
        try:
            if code is None:
                label = self.catalog.add_label(name, asset_path=path, verify_asset_exists=True)
            else:
                current = self.catalog.get_label(code)
                label = self.catalog.update_label(
                    code,
                    name=name,
                    asset_path=path,
                    clear_asset=path is None,
                    verify_asset_exists=path != current.asset_path,
                )
        except ConfigValidationError:
            self._show_error("请选择现有的图片或 GIF 素材。")
            return
        self._apply_catalog_change(label.code)

    def _delete_label(self) -> None:
        code = self.labels.currentData()
        if code is None:
            return
        label = self.catalog.get_label(code)
        answer = QMessageBox.question(
            self,
            "删除手势标签",
            f"删除「{label.name}」及本次列表中的对应试次？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.catalog.remove_label(code)
            self._apply_catalog_change()

    def _apply_catalog_change(self, selected: int | None = None) -> None:
        self.catalog.apply_to_config(self.config)
        self._refresh_labels(selected)
        plan = self.trial_list.plan
        if plan is not None:
            labels = {label.code: label for label in self.catalog.active_labels()}
            updated = [
                replace(
                    trial,
                    gesture_name=labels[trial.gesture_code].name,
                    asset_path=labels[trial.gesture_code].asset_path,
                )
                for trial in plan
                if trial.gesture_code in labels
            ]
            self.trial_list.set_plan(
                DiscreteTrialPlan(
                    updated,
                    strategy=plan.strategy,
                    max_actions_per_session=self.config.max_actions_per_session,
                )
                if updated
                else None
            )
            if updated:
                self.trial_count.setValue(len(updated))
        self.error.hide()
        self._show_plan_status()
        self.changed.emit()

    def generate_trials(self) -> None:
        if not self.catalog.active_labels():
            self._show_error("请先新增手势标签。")
            return
        self.trial_list.set_plan(
            DiscreteTrialPlan.generate(
                self.catalog,
                num_trials=self.trial_count.value(),
                strategy=self.strategy.currentData(),
                max_actions_per_session=self.config.max_actions_per_session,
            )
        )
        self.error.hide()
        self._show_plan_status()
        self.changed.emit()

    def _duration_estimate(self, plan: DiscreteTrialPlan) -> float:
        per_trial = self.config.prepare_countdown_sec + self.config.action_window_sec
        if self.config.sub_mode == "fast_transition":
            per_trial += self.config.fast_transition_delay_sec
        return self.config.start_pause_sec + len(plan) * per_trial

    def _show_plan_status(self) -> None:
        plan = self.trial_list.plan
        if plan is None:
            self.plan_status.setText("离散模式需先生成试次列表。")
            return
        duration = self._duration_estimate(plan)
        limit = self.config.max_session_duration_sec
        strategy = self.strategy.itemText(self.strategy.findData(plan.strategy))
        feedback = f"{strategy} · {len(plan)} 个试次 · 最长约 {duration:g} s"
        if duration > limit + 1e-9:
            feedback += f"，超过 {limit} s 上限"
        self.plan_status.setText(feedback)

    def _mode_changed(self) -> None:
        is_discrete = self.mode.currentData() == "discrete"
        self.discrete_section.setVisible(is_discrete)
        self.continuous_hint.setVisible(not is_discrete)
        self.error.hide()
        self._show_plan_status()
        self.changed.emit()

    def _show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()

    def _start(self) -> None:
        mode = self.mode.currentData()
        subject_id = self.subject_id.text().strip()
        payload = {
            "collection_mode": mode,
            "subject_id": subject_id or None,
            "hand_side": self.hand_side.currentData(),
        }
        if mode == "discrete":
            plan = self.trial_list.plan
            if plan is None:
                self._show_error("请先生成离散试次列表。")
                self.readiness_action_requested.emit("open_task")
                return
            if self._duration_estimate(plan) > self.config.max_session_duration_sec + 1e-9:
                self._show_error("请缩短动作时序或减少试次数，再开始采集。")
                self.readiness_action_requested.emit("open_task")
                return
            payload.update(trial_plan=plan.to_list(), trial_strategy=plan.strategy)
        self.error.hide()
        self.start_requested.emit(payload)

    def set_active(
        self, active: bool, *, pending: bool = False, save_ready: bool = False,
    ) -> None:
        editable = not active and not pending
        self.task_fields.setEnabled(editable)
        self.discrete_section.setEnabled(editable)
        self.motion_section.setEnabled(not pending)
        self.start_button.setEnabled(editable)
        self.stop_button.setEnabled(active and not pending)
        self.save_button.setEnabled(save_ready)
        self.discard_button.setEnabled(save_ready)
        if pending:
            self.summary.set_status("处理中", "warning")
        elif active:
            self.summary.set_status("采集中", "positive")
        else:
            self.summary.set_status("待采集")


__all__ = ["CollectionTaskPanel"]
