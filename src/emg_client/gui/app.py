"""P1 workbench shell, responsive monitor layout, and offscreen smoke verifier."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QCloseEvent, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from emg_client import __version__
from emg_client.cloud.auth_client import AuthClient
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig, ConfigValidationError
from emg_client.gui.camera_monitor import CameraMonitor, CameraViewportStage
from emg_client.gui.components import ActionBanner, MetricBadge, StatusPill
from emg_client.gui.panels.camera_vision import CameraVisionPanel
from emg_client.gui.panels.collection import CollectionTaskPanel
from emg_client.gui.panels.devices import BleDevicePanel
from emg_client.gui.panels.emg_processing import EmgProcessingPanel
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.gui.theme import APP_FONT_FAMILIES, apply_widget_theme
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.storage.sqlite_repo import SessionLedger

_DOCK_BREAKPOINT_PX = 1180
_DRAWER_WIDTH_PX = 360


def _label(text: str, role: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    return label


class _CameraMonitorPane(QFrame):
    """Right-hand monitor container that sizes the video stage to the frame aspect ratio."""

    def __init__(
        self,
        stage: CameraViewportStage,
        header_widget: QWidget,
        feedback_widget: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "monitorPane")
        self.stage = stage
        self.header_widget = header_widget
        self.feedback_widget = feedback_widget
        self._focus_mode = False

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 8, 10, 10)
        self._layout.setSpacing(8)
        self._layout.addWidget(self.header_widget)
        self._layout.addWidget(self.stage)
        self._layout.addWidget(self.feedback_widget, 1)

        self.stage.monitor.aspect_changed.connect(lambda _ratio: self._update_stage_geometry())

    def set_focus_mode(self, focused: bool) -> None:
        self._focus_mode = focused
        self.stage.set_focus_mode(focused)
        if focused:
            self._layout.setStretchFactor(self.stage, 1)
            self._layout.setStretchFactor(self.feedback_widget, 0)
            self.stage.setMinimumHeight(200)
            self.stage.setMaximumHeight(16_777_215)
        else:
            self._layout.setStretchFactor(self.stage, 0)
            self._layout.setStretchFactor(self.feedback_widget, 1)
            self._update_stage_geometry()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._focus_mode:
            self._update_stage_geometry()

    def _update_stage_geometry(self) -> None:
        if self._focus_mode:
            return
        avail_w = max(180, self.width() - 20)
        header_h = max(28, self.header_widget.sizeHint().height())
        feedback_min_h = max(118, self.feedback_widget.minimumSizeHint().height())
        max_stage_h = max(150, self.height() - header_h - feedback_min_h - 34)
        target_h = self.stage.target_height_for_width(avail_w, max_stage_h)
        if self.stage.height() != target_h or self.stage.maximumHeight() != target_h:
            self.stage.setFixedHeight(target_h)


class EmgZoomDialog(QDialog):
    """Standalone resizable/maximizable EMG waveform inspector synced with live stream."""

    closed = Signal()

    def __init__(self, source: EmgWaveformMonitor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("EMG 波形放大视图")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1180, 740)
        self.setMinimumSize(860, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        card = QFrame(self)
        card.setProperty("role", "monitorPane")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 12)
        card_layout.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        hdr.addWidget(_label("EMG 波形放大视图", "monitorTitle"))
        self.view_pill = StatusPill("16 通道总览")
        hdr.addWidget(self.view_pill)
        hdr.addStretch(1)

        self.all_btn = QPushButton("全 16 通道")
        self.all_btn.setProperty("role", "ghost")
        self.focus_ch_btn = QPushButton("放大当前通道")
        self.focus_ch_btn.setProperty("role", "ghost")
        close_btn = QPushButton("关闭")
        close_btn.setProperty("role", "ghost")
        close_btn.clicked.connect(self.close)
        hdr.addWidget(self.all_btn)
        hdr.addWidget(self.focus_ch_btn)
        hdr.addWidget(close_btn)
        card_layout.addLayout(hdr)

        self.monitor = EmgWaveformMonitor(
            self,
            channels=source.channels,
            sample_rate_hz=source.sample_rate_hz,
            history_seconds=source.history_seconds,
            refresh_hz=source.refresh_hz,
        )
        self.monitor.sync_from(source)
        card_layout.addWidget(self.monitor, 1)
        root.addWidget(card, 1)

        self.all_btn.clicked.connect(lambda: self.monitor.set_focused_channel(None))
        self.focus_ch_btn.clicked.connect(
            lambda: self.monitor.set_focused_channel(
                0 if self.monitor.focused_channel is None else self.monitor.focused_channel
            )
        )
        self.monitor.channel_focus_changed.connect(self._sync_view_pill)
        self._sync_view_pill(self.monitor.focused_channel)

        self._source = source
        source.batch_appended.connect(self._on_batch)
        source.cleared.connect(self.monitor.clear)
        source.sample_rate_changed.connect(self.monitor.set_sample_rate)
        source.processing_changed.connect(self._sync_processing)

    def _sync_processing(self, mode: str, normalized: bool) -> None:
        self.monitor.set_rectify_mode(mode)
        self.monitor.set_signal_normalized(normalized)

    def _on_batch(self, batch, warmup: int) -> None:
        self.monitor.append_batch(batch, warmup_samples=warmup)

    def _sync_view_pill(self, ch: int | None) -> None:
        if ch is None:
            self.view_pill.set_status("16 通道总览", "neutral")
            self.all_btn.setEnabled(False)
            self.focus_ch_btn.setText("放大 CH01")
        else:
            self.view_pill.set_status(f"单通道放大 · CH{ch + 1:02d}", "accent")
            self.all_btn.setEnabled(True)
            self.focus_ch_btn.setText(f"CH{ch + 1:02d}")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        for sig, slot in (
            (self._source.batch_appended, self._on_batch),
            (self._source.cleared, self.monitor.clear),
            (self._source.sample_rate_changed, self.monitor.set_sample_rate),
            (self._source.processing_changed, self._sync_processing),
        ):
            try:
                sig.disconnect(slot)
            except RuntimeError:
                pass
        self.monitor.stop()
        self.closed.emit()
        super().closeEvent(event)


class EmgMainWindow(QMainWindow):
    """Native workbench with aspect-fitted video, scaled EMG, and on-demand drawer."""

    changed = Signal()
    closing = Signal()

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.close_deferred = False
        self._focus_target = "none"
        self._drawer_overlay = False
        self._emg_zoom_dialog: EmgZoomDialog | None = None
        self.setWindowTitle(f"EMG Desktop Acquisition Client v{__version__}")
        self.setMinimumSize(960, 600)
        self.resize(1380, 840)
        font = QFont(self.font())
        font.setFamilies(APP_FONT_FAMILIES)
        self.setFont(font)

        self.ble_panel = BleDevicePanel(self.config.emg)
        self.processing_panel = EmgProcessingPanel(self.config.emg)
        self.camera_panel = CameraVisionPanel(self.config.vision)
        self.task_panel = CollectionTaskPanel(self.config.discrete)
        self.cloud_client = AuthClient(
            self.config.cloud.base_url,
            device_label=self.config.cloud.device_label,
        )
        self.cloud_upload_manager = CloudUploadManager(
            self.cloud_client,
            SessionLedger(self.config.data_root_dir),
            chunk_size=self.config.cloud.chunk_size_bytes,
        )
        self.session_panel = SessionManagementPanel(
            self.config,
            upload_manager=self.cloud_upload_manager,
        )
        if self.cloud_client.load_saved_session() is not None:
            self.session_panel.account_status.setText("已恢复平台登录")
            self.session_panel._sync_account_badge()
        self.ble_panel.sample_rate_changed.connect(self.processing_panel.set_sample_rate)
        self.ble_panel.changed.connect(self.changed)
        self.processing_panel.update_requested.connect(self._on_processing_updated)
        self.camera_panel.changed.connect(self.changed)
        self.task_panel.changed.connect(self.changed)

        central = QWidget(self)
        central.setObjectName("workspace")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.pages = QStackedWidget()
        layout.addWidget(self._make_header())

        self.notice_banner = ActionBanner(self)
        self.notice = self.notice_banner.label
        layout.addWidget(self.notice_banner)

        self.workbench_page = self._make_workbench()
        self.pages.addWidget(self.workbench_page)

        management = QWidget()
        management_layout = QVBoxLayout(management)
        management_layout.setContentsMargins(16, 14, 16, 14)
        management_layout.setSpacing(10)
        mgmt_header = QHBoxLayout()
        mgmt_header.addWidget(_label("实验数据管理", "pageTitle"))
        mgmt_header.addStretch(1)
        mgmt_header.addWidget(_label(f"存储目录  {self.config.data_root_dir}", "muted"))
        management_layout.addLayout(mgmt_header)
        management_layout.addWidget(self.session_panel, 1)
        self.pages.currentChanged.connect(self._on_page_changed)
        self.pages.addWidget(management)

        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self._drawer_shortcut = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        self._drawer_shortcut.activated.connect(self.drawer_button.click)
        self._tab1_shortcut = QShortcut(QKeySequence("Ctrl+1"), self)
        self._tab1_shortcut.activated.connect(lambda: self._select_page(0))
        self._tab2_shortcut = QShortcut(QKeySequence("Ctrl+2"), self)
        self._tab2_shortcut.activated.connect(lambda: self._select_page(1))

        self.apply_theme(self.config.gui.theme)
        self._toggle_drawer(False)

    def _select_page(self, index: int) -> None:
        button = self._nav_group.button(index)
        if button is not None:
            button.setChecked(True)
        self.pages.setCurrentIndex(index)

    def _on_page_changed(self, index: int) -> None:
        self.drawer_button.setEnabled(index == 0)
        if index == 1:
            self.session_panel.refresh()

    def _on_processing_updated(self, payload: dict) -> None:
        self.waveform_monitor.set_rectify_mode(payload["pipeline_config"]["rectify_mode"])
        self.waveform_monitor.set_signal_normalized(bool(self.config.emg.enable_normalize))
        self.changed.emit()

    def _make_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("workbenchHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(10)

        self.header_label = _label("EMG 采集工作台", "heading")
        layout.addWidget(self.header_label)

        # Inline segmented primary navigation (frees horizontal space vs a permanent left rail)
        self._nav_group = QButtonGroup(header)
        for index, label in enumerate(("实时采集", "实验数据")):
            btn = QPushButton(label)
            btn.setProperty("role", "navTab")
            btn.setCheckable(True)
            self._nav_group.addButton(btn, index)
            layout.addWidget(btn)
        self._nav_group.button(0).setChecked(True)
        self._nav_group.idClicked.connect(self.pages.setCurrentIndex)

        layout.addStretch(1)

        self.session_badge = StatusPill("待采集")
        self.source_badge = StatusPill()
        self.set_source_badge()
        self.emg_badge = MetricBadge("EMG")
        self.vision_badge = MetricBadge("相机")
        self.drop_badge = MetricBadge("丢包")
        self.drop_badge.hide()

        self.drawer_button = QPushButton("展开参数")
        self.drawer_button.setCheckable(True)
        self.drawer_button.setChecked(False)
        self.drawer_button.setToolTip("展开或收起设备与参数面板 (Ctrl+Shift+D)")
        self.drawer_button.toggled.connect(self._toggle_drawer)

        self.theme_button = QPushButton()
        self.theme_button.setProperty("role", "ghost")
        self.theme_button.clicked.connect(self._toggle_theme)

        for item in (
            self.session_badge,
            self.source_badge,
            self.emg_badge,
            self.vision_badge,
            self.drop_badge,
            self.drawer_button,
            self.theme_button,
        ):
            layout.addWidget(item)
        self.ble_panel.changed.connect(self.set_source_badge)
        return header

    def _make_workbench(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)
        root.addWidget(self.task_panel.task_bar)

        self._workbench_body = QWidget()
        self._body_layout = QHBoxLayout(self._workbench_body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(12)

        self.monitor_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.monitor_splitter.setChildrenCollapsible(False)
        self.monitor_splitter.setHandleWidth(5)

        # Left Monitor Pane: 16-Channel EMG Waveform
        self.waveform_pane = QFrame()
        self.waveform_pane.setProperty("role", "monitorPane")
        wf_layout = QVBoxLayout(self.waveform_pane)
        wf_layout.setContentsMargins(10, 8, 10, 10)
        wf_layout.setSpacing(6)
        wf_header = QHBoxLayout()
        wf_header.addWidget(_label("EMG 波形", "monitorTitle"))
        wf_header.addWidget(_label("16 通道", "muted"))
        wf_header.addStretch(1)
        self.emg_popout_button = QPushButton("放大窗口")
        self.emg_popout_button.setProperty("role", "ghost")
        self.emg_popout_button.setToolTip("打开独立可最大化 EMG 放大窗口（不遮挡右侧摄像头画面）")
        self.emg_popout_button.clicked.connect(self.open_emg_zoom_dialog)
        wf_header.addWidget(self.emg_popout_button)
        self.emg_focus_button = QPushButton("聚焦波形")
        self.emg_focus_button.setProperty("role", "ghost")
        self.emg_focus_button.setCheckable(True)
        self.emg_focus_button.toggled.connect(
            lambda checked: self._set_focus_mode("emg" if checked else "none")
        )
        wf_header.addWidget(self.emg_focus_button)
        wf_layout.addLayout(wf_header)

        self.waveform_monitor = EmgWaveformMonitor(
            sample_rate_hz=self.config.emg.sample_rate_hz
        )
        self.waveform_monitor.set_signal_normalized(bool(self.config.emg.enable_normalize))
        self.waveform_monitor.set_rectify_mode(
            self.config.emg.rectify_mode
            or ("full_wave" if self.config.emg.enable_rectify else "none")
        )
        wf_layout.addWidget(self.waveform_monitor, 1)

        wf_footer = QHBoxLayout()
        wf_footer.setSpacing(6)
        btn_proc = QPushButton("EMG 预处理")
        btn_proc.setProperty("role", "ghost")
        btn_proc.clicked.connect(lambda: self.open_drawer_section("processing"))
        btn_task = QPushButton("离散试次设置")
        btn_task.setProperty("role", "ghost")
        btn_task.clicked.connect(lambda: self.open_drawer_section("task"))
        wf_footer.addWidget(btn_proc)
        wf_footer.addWidget(btn_task)
        wf_footer.addStretch(1)
        wf_layout.addLayout(wf_footer)
        self.monitor_splitter.addWidget(self.waveform_pane)

        # Right Monitor Pane: Aspect-Fitted Camera Stage + Live Action Feedback
        cam_header = QWidget()
        cam_hdr_layout = QHBoxLayout(cam_header)
        cam_hdr_layout.setContentsMargins(0, 0, 0, 0)
        cam_hdr_layout.setSpacing(8)
        cam_hdr_layout.addWidget(_label("摄像头监视", "monitorTitle"))
        self.camera_res_label = _label(
            f"{self.config.vision.width}×{self.config.vision.height} · 预览", "muted"
        )
        cam_hdr_layout.addWidget(self.camera_res_label)
        cam_hdr_layout.addStretch(1)
        self.camera_diag_toggle = QPushButton("诊断")
        self.camera_diag_toggle.setProperty("role", "ghost")
        self.camera_diag_toggle.setCheckable(True)
        cam_hdr_layout.addWidget(self.camera_diag_toggle)
        self.camera_focus_button = QPushButton("聚焦画面")
        self.camera_focus_button.setProperty("role", "ghost")
        self.camera_focus_button.setCheckable(True)
        self.camera_focus_button.toggled.connect(
            lambda checked: self._set_focus_mode("camera" if checked else "none")
        )
        cam_hdr_layout.addWidget(self.camera_focus_button)

        self.camera_monitor = CameraMonitor()
        self.camera_monitor.set_expected_resolution(
            self.config.vision.width, self.config.vision.height
        )
        self.camera_monitor.frame_dimensions_changed.connect(self._update_camera_res_label)
        self.camera_monitor.mode_changed.connect(
            lambda m: self.live_motion_bar.setVisible(m != "discrete")
        )
        self.camera_stage = CameraViewportStage(self.camera_monitor)

        self.live_feedback_card = self._build_live_feedback_card()
        self.camera_pane = _CameraMonitorPane(
            self.camera_stage, cam_header, self.live_feedback_card
        )
        self.monitor_splitter.addWidget(self.camera_pane)
        self.monitor_splitter.setStretchFactor(0, 58)
        self.monitor_splitter.setStretchFactor(1, 42)
        self._body_layout.addWidget(self.monitor_splitter, 1)

        # On-Demand Parameter Drawer
        self.drawer = self._build_drawer()
        self._body_layout.addWidget(self.drawer)
        root.addWidget(self._workbench_body, 1)
        return page

    def _build_live_feedback_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("role", "subtleCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.live_phase_pill = StatusPill("待采集", "neutral")
        self.live_phase_label = QLabel("预览运行中；选择模式并连接设备后即可开始采集。")
        self.live_phase_label.setWordWrap(True)
        top.addWidget(self.live_phase_pill)
        top.addWidget(self.live_phase_label, 1)
        layout.addLayout(top)

        self.live_motion_bar = QProgressBar()
        self.live_motion_bar.setRange(0, 100)
        self.live_motion_bar.setValue(0)
        self.live_motion_bar.setFormat("运动检测 · 0.000 m/s")
        layout.addWidget(self.live_motion_bar)

        self.live_hw_label = QLabel("腕带：未连接 · 相机：预加载中")
        self.live_hw_label.setProperty("role", "caption")
        self.live_hw_label.setWordWrap(True)
        layout.addWidget(self.live_hw_label)

        self.camera_diag_label = QLabel("帧诊断：尚未接收帧")
        self.camera_diag_label.setProperty("role", "caption")
        self.camera_diag_label.setWordWrap(True)
        self.camera_diag_label.hide()
        self.camera_diag_toggle.toggled.connect(self.camera_diag_label.setVisible)
        layout.addWidget(self.camera_diag_label)

        quick = QHBoxLayout()
        quick.setSpacing(6)
        for text, key in (
            ("腕带设备", "ble"),
            ("摄像头设置", "camera"),
            ("动作调参", "motion"),
        ):
            btn = QPushButton(text)
            btn.setProperty("role", "ghost")
            btn.clicked.connect(lambda _c=False, k=key: self.open_drawer_section(k))
            quick.addWidget(btn)
        quick.addStretch(1)
        layout.addLayout(quick)
        return card

    def _build_drawer(self) -> QFrame:
        drawer = QFrame()
        drawer.setObjectName("parameterDrawer")
        drawer.setProperty("role", "surface")
        drawer.setFixedWidth(_DRAWER_WIDTH_PX)
        outer = QVBoxLayout(drawer)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self._drawer_tabs: dict[str, QPushButton] = {}
        for key, title in (
            ("ble", "设备"),
            ("processing", "处理"),
            ("camera", "相机"),
            ("task", "任务"),
            ("motion", "调参"),
        ):
            tab = QPushButton(title)
            tab.setProperty("role", "compactGhost")
            tab.setCheckable(True)
            tab.clicked.connect(lambda _c=False, k=key: self.open_drawer_section(k))
            self._drawer_tabs[key] = tab
            hdr.addWidget(tab)
        hdr.addStretch(1)
        close_btn = QPushButton("收起")
        close_btn.setProperty("role", "compactGhost")
        close_btn.clicked.connect(lambda: self.drawer_button.setChecked(False))
        hdr.addWidget(close_btn)
        outer.addLayout(hdr)

        self._drawer_scroll = QScrollArea()
        self._drawer_scroll.setWidgetResizable(True)
        stack = QWidget()
        cards = QVBoxLayout(stack)
        cards.setContentsMargins(0, 0, 4, 0)
        cards.setSpacing(8)
        self._drawer_sections = {
            "ble": self.ble_panel,
            "processing": self.processing_panel,
            "camera": self.camera_panel,
            "task": self.task_panel,
            "motion": self.task_panel.motion_section,
        }
        # Default collapsed state for secondary panels inside the drawer (keeps test_s009 contract)
        self.processing_panel.set_expanded(False)
        self.camera_panel.set_expanded(False)
        for panel in (
            self.ble_panel,
            self.camera_panel,
            self.task_panel,
            self.task_panel.motion_section,
            self.processing_panel,
        ):
            cards.addWidget(panel)
        cards.addStretch(1)
        self._drawer_scroll.setWidget(stack)
        outer.addWidget(self._drawer_scroll, 1)
        return drawer

    def open_drawer_section(self, key: str) -> None:
        if self.pages.currentIndex() != 0:
            self._select_page(0)
        if not self.drawer_button.isChecked():
            self.drawer_button.setChecked(True)
        for tab_key, tab in self._drawer_tabs.items():
            tab.setChecked(tab_key == key)
        target = self._drawer_sections.get(key)
        if target is None:
            return
        for sec_key, sec in self._drawer_sections.items():
            sec.set_expanded(sec_key == key)
        self._drawer_scroll.ensureWidgetVisible(target)

    def _set_focus_mode(self, mode: str) -> None:
        self._focus_target = mode
        with (
            QSignalBlocker(self.emg_focus_button),
            QSignalBlocker(self.camera_focus_button),
        ):
            if mode == "emg":
                self.waveform_pane.show()
                self.camera_pane.hide()
                self.camera_pane.set_focus_mode(False)
                self.emg_focus_button.setText("返回总览")
                self.camera_focus_button.setText("聚焦画面")
                self.emg_focus_button.setChecked(True)
                self.camera_focus_button.setChecked(False)
            elif mode == "camera":
                self.waveform_pane.hide()
                self.camera_pane.show()
                self.camera_pane.set_focus_mode(True)
                self.camera_focus_button.setText("返回总览")
                self.emg_focus_button.setText("聚焦波形")
                self.emg_focus_button.setChecked(False)
                self.camera_focus_button.setChecked(True)
            else:
                self.waveform_pane.show()
                self.camera_pane.show()
                self.camera_pane.set_focus_mode(False)
                self.emg_focus_button.setText("聚焦波形")
                self.camera_focus_button.setText("聚焦画面")
                self.emg_focus_button.setChecked(False)
                self.camera_focus_button.setChecked(False)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_drawer()

    def _layout_drawer(self) -> None:
        narrow = self.width() < _DOCK_BREAKPOINT_PX
        if narrow and not self._drawer_overlay:
            self._drawer_overlay = True
            self._body_layout.removeWidget(self.drawer)
            self.drawer.setParent(self._workbench_body)
        elif not narrow and self._drawer_overlay:
            self._drawer_overlay = False
            self.drawer.setParent(self._workbench_body)
            self._body_layout.addWidget(self.drawer)
        if self._drawer_overlay:
            drawer_w = min(_DRAWER_WIDTH_PX, max(280, self._workbench_body.width() - 48))
            self.drawer.setFixedWidth(drawer_w)
            self.drawer.setGeometry(
                max(0, self._workbench_body.width() - drawer_w),
                0,
                drawer_w,
                max(200, self._workbench_body.height()),
            )
            if self.drawer.isVisible():
                self.drawer.raise_()
        else:
            self.drawer.setFixedWidth(_DRAWER_WIDTH_PX)

    def set_source_badge(self) -> None:
        mock = self.config.emg.source_kind == "mock"
        self.source_badge.set_status(
            "Mock 源" if mock else "BLE 腕带",
            "mock" if mock else "neutral",
        )

    def show_notice(
        self,
        text: str,
        *,
        error: bool = False,
        tone: str | None = None,
        action_label: str | None = None,
    ) -> None:
        effective_tone = tone or ("danger" if error else "neutral")
        self.notice.setToolTip("")
        self.notice_banner.set_message(text, tone=effective_tone, action_label=action_label)

    def _toggle_drawer(self, expanded: bool) -> None:
        self.drawer.setVisible(expanded)
        self.drawer_button.setText("收起参数" if expanded else "展开参数")
        self._layout_drawer()

    def _toggle_theme(self) -> None:
        self.apply_theme("light" if self.config.gui.theme == "dark" else "dark")
        self.changed.emit()

    def _update_camera_res_label(self, width: int, height: int) -> None:
        state_lbl = "采集中" if self.camera_monitor.camera_state == "streaming" else "预览"
        self.camera_res_label.setText(f"{width}×{height} · {state_lbl}")

    def open_emg_zoom_dialog(self, channel: int | None = None) -> EmgZoomDialog:
        """Open or focus the standalone maximizable EMG monitor window."""
        if self._emg_zoom_dialog is None:
            dlg = EmgZoomDialog(self.waveform_monitor, self)
            apply_widget_theme(dlg, self.config.gui.theme)
            dlg.closed.connect(self._on_emg_zoom_closed)
            self._emg_zoom_dialog = dlg
        if channel is not None:
            self._emg_zoom_dialog.monitor.set_focused_channel(channel)
        self._emg_zoom_dialog.show()
        self._emg_zoom_dialog.raise_()
        self._emg_zoom_dialog.activateWindow()
        return self._emg_zoom_dialog

    def _on_emg_zoom_closed(self) -> None:
        dlg = self._emg_zoom_dialog
        self._emg_zoom_dialog = None
        if dlg is not None:
            dlg.deleteLater()

    def apply_theme(self, theme: str) -> None:
        if theme not in ("light", "dark"):
            raise ConfigValidationError(f"Unknown GUI theme {theme!r}")
        self.config.gui.theme = theme
        apply_widget_theme(self, theme)
        self.camera_monitor.set_theme(theme)
        self.waveform_monitor.set_theme(theme)
        if self._emg_zoom_dialog is not None:
            apply_widget_theme(self._emg_zoom_dialog, theme)
            self._emg_zoom_dialog.monitor.set_theme(theme)
        self.theme_button.setText("深色主题" if theme == "light" else "浅色主题")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing.emit()
        if self.close_deferred:
            event.ignore()
        else:
            if self._emg_zoom_dialog is not None:
                self._emg_zoom_dialog.close()
            self.session_panel.shutdown()
            super().closeEvent(event)


def run_offscreen_smoke(config: AppConfig | None = None) -> dict[str, object]:
    """Create and render the window without starting acquisition workers."""
    app = QApplication.instance()
    created_app = app is None
    if app is None:
        app = QApplication([])
    window = EmgMainWindow(config=config)
    window.show()
    app.processEvents()
    snapshot = {
        "window_title": window.windowTitle(),
        "theme": window.config.gui.theme,
        "is_visible": window.isVisible(),
        "platform_name": app.platformName(),
    }
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()
    if created_app:
        app.quit()
    return snapshot
