"""P1 workbench shell and offscreen smoke verifier."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, Qt, Signal
from PySide6.QtGui import QCloseEvent, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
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
from emg_client.gui.camera_monitor import CameraMonitor
from emg_client.gui.components import MetricBadge, StatusPill
from emg_client.gui.panels.camera_vision import CameraVisionPanel
from emg_client.gui.panels.collection import CollectionTaskPanel
from emg_client.gui.panels.devices import BleDevicePanel
from emg_client.gui.panels.emg_processing import EmgProcessingPanel
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.gui.theme import apply_widget_theme
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.storage.sqlite_repo import SessionLedger


def _label(text: str, role: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    return label


class EmgMainWindow(QMainWindow):
    """Native workbench with monitor slots and independently collapsible controls."""

    changed = Signal()
    closing = Signal()

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.close_deferred = False
        self.setWindowTitle(f"EMG Desktop Acquisition Client v{__version__}")
        self.setMinimumSize(960, 600)
        self.resize(1380, 840)
        font = QFont(self.font())
        font.setFamilies(["Inter", "Noto Sans CJK SC", "Microsoft YaHei UI", "PingFang SC"])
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
            self.config, upload_manager=self.cloud_upload_manager,
        )
        if self.cloud_client.load_saved_session() is not None:
            self.session_panel.account_status.setText("已恢复平台登录")
        self.ble_panel.sample_rate_changed.connect(self.processing_panel.set_sample_rate)
        self.ble_panel.changed.connect(self.changed)
        self.processing_panel.update_requested.connect(self.changed)
        self.camera_panel.changed.connect(self.changed)
        self.task_panel.changed.connect(self.changed)

        central = QWidget(self)
        central.setObjectName("workspace")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._make_header())
        self.notice = _label("", "muted")
        self.notice.setWordWrap(True)
        self.notice.setContentsMargins(16, 7, 16, 7)
        self.notice.hide()
        layout.addWidget(self.notice)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._make_workbench())
        management = QWidget()
        management_layout = QVBoxLayout(management)
        management_layout.setContentsMargins(20, 20, 20, 20)
        management_layout.addWidget(_label("实验数据", "heading"))
        management_layout.addWidget(_label(f"存储目录  {self.config.data_root_dir}", "muted"))
        management_layout.addWidget(self.session_panel, 1)
        self.pages.currentChanged.connect(
            lambda index: self.session_panel.refresh() if index == 1 else None
        )
        self.pages.addWidget(management)
        content = QHBoxLayout()
        content.setSpacing(0)
        content.addWidget(self._make_navigation())
        content.addWidget(self.pages, 1)
        layout.addLayout(content, 1)
        self.setCentralWidget(central)
        self.pages.currentChanged.connect(lambda index: self.drawer_button.setEnabled(index == 0))
        self._drawer_shortcut = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        self._drawer_shortcut.activated.connect(self.drawer_button.click)
        self.apply_theme(self.config.gui.theme)

    def _make_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("workbenchHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 10, 18, 10)
        layout.setSpacing(8)
        self.header_label = _label("EMG 采集工作台", "heading")
        self.session_badge = StatusPill("待采集")
        self.emg_badge = MetricBadge("EMG")
        self.vision_badge = MetricBadge("相机")
        self.drop_badge = MetricBadge("丢包")
        self.source_badge = StatusPill()
        self.set_source_badge()
        self.theme_button = QPushButton()
        self.theme_button.clicked.connect(self._toggle_theme)
        self.drawer_button = QPushButton("收起控制栏")
        self.drawer_button.setCheckable(True)
        self.drawer_button.setChecked(True)
        self.drawer_button.setToolTip("显示或收起控制栏 (Ctrl+Shift+D)")
        self.drawer_button.toggled.connect(self._toggle_drawer)
        layout.addWidget(self.header_label)
        layout.addStretch(1)
        for item in (
            self.session_badge, self.source_badge, self.emg_badge, self.vision_badge,
            self.drop_badge, self.theme_button, self.drawer_button,
        ):
            layout.addWidget(item)
        self.ble_panel.changed.connect(self.set_source_badge)
        return header

    def _make_navigation(self) -> QFrame:
        nav = QFrame()
        nav.setObjectName("navigation")
        layout = QVBoxLayout(nav)
        layout.setContentsMargins(10, 12, 10, 12)
        layout.setSpacing(7)
        buttons = QButtonGroup(nav)
        for index, label in enumerate(("实时采集", "实验数据")):
            button = QPushButton(label)
            button.setCheckable(True)
            buttons.addButton(button, index)
            layout.addWidget(button)
        buttons.button(0).setChecked(True)
        buttons.idClicked.connect(self.pages.setCurrentIndex)
        layout.addStretch(1)
        return nav

    def _make_workbench(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        self.monitor_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.monitor_splitter.setChildrenCollapsible(False)
        self.monitor_splitter.setHandleWidth(5)
        self.waveform_slot = self._add_monitor("EMG 波形", "16 通道")
        self.waveform_monitor = EmgWaveformMonitor(sample_rate_hz=self.config.emg.sample_rate_hz)
        self.waveform_slot.addWidget(self.waveform_monitor, 1)
        self.camera_slot = self._add_monitor("摄像头监视", "预览")
        self.camera_monitor = CameraMonitor()
        self.camera_slot.addWidget(self.camera_monitor, 1)
        self.monitor_splitter.setStretchFactor(0, 3)
        self.monitor_splitter.setStretchFactor(1, 2)
        layout.addWidget(self.monitor_splitter, 1)

        self.drawer = QScrollArea()
        self.drawer.setAccessibleName("采集控制栏")
        self.drawer.setWidgetResizable(True)
        self.drawer.setFixedWidth(376)
        stack = QWidget()
        cards = QVBoxLayout(stack)
        cards.setContentsMargins(0, 0, 6, 0)
        cards.setSpacing(8)
        for panel in (self.ble_panel, self.camera_panel, self.task_panel, self.processing_panel):
            cards.addWidget(panel)
        cards.addStretch(1)
        self.drawer.setWidget(stack)
        layout.addWidget(self.drawer)
        return page

    def _add_monitor(self, name: str, detail: str) -> QVBoxLayout:
        frame = QFrame()
        frame.setProperty("role", "surface")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 12)
        header = QHBoxLayout()
        header.addWidget(_label(name, "monitorTitle"))
        header.addStretch(1)
        header.addWidget(_label(detail, "muted"))
        layout.addLayout(header)
        inset = QFrame()
        inset.setProperty("role", "inset")
        slot = QVBoxLayout(inset)
        slot.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(inset, 1)
        self.monitor_splitter.addWidget(frame)
        return slot

    def set_source_badge(self) -> None:
        mock = self.config.emg.source_kind == "mock"
        self.source_badge.set_status("Mock" if mock else "BLE", "mock" if mock else "neutral")

    def show_notice(self, text: str, *, error: bool = False) -> None:
        self.notice.setProperty("role", "danger" if error else "muted")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _toggle_drawer(self, expanded: bool) -> None:
        self.drawer.setVisible(expanded)
        self.drawer_button.setText("收起控制栏" if expanded else "展开控制栏")

    def _toggle_theme(self) -> None:
        self.apply_theme("light" if self.config.gui.theme == "dark" else "dark")
        self.changed.emit()

    def apply_theme(self, theme: str) -> None:
        if theme not in ("light", "dark"):
            raise ConfigValidationError(f"Unknown GUI theme {theme!r}")
        self.config.gui.theme = theme
        apply_widget_theme(self, theme)
        self.camera_monitor.update()
        self.waveform_monitor.update()
        self.theme_button.setText("深色主题" if theme == "light" else "浅色主题")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing.emit()
        if self.close_deferred:
            event.ignore()
        else:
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
