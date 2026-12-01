"""Local experiment ledger, async platform sync, and storage management page (S012/S013/S022)."""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFocusEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from emg_client.cloud.auth_client import ApiError
from emg_client.cloud.mirror_sync import MetadataConflict, MirrorSyncClient
from emg_client.cloud.upload_worker import CloudUploadManager, UploadFrozen
from emg_client.config.models import AppConfig
from emg_client.gui.components import CollapsibleSectionCard, StatusPill
from emg_client.storage.garbage_collector import StorageGarbageCollector
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger

_HAND_LABELS = {"right": "右手", "left": "左手", "unknown": "未指定"}


class _AutoSavePlainTextEdit(QPlainTextEdit):
    """Compact multi-line editor that emits `editing_committed` on focus loss."""

    editing_committed = Signal()

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.editing_committed.emit()


def _format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    amount = float(max(0, value))
    for unit in units:
        if amount < 1024.0 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    return "0 B"


class SessionManagementPanel(QWidget):
    """Manage finalized local bundles, async cloud login/upload, and storage GC."""

    session_deleted = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        parent: QWidget | None = None,
        upload_manager: CloudUploadManager | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.ledger = SessionLedger(config.data_root_dir)
        self.gc = StorageGarbageCollector(
            config.data_root_dir, config.gc, is_uploaded_fn=self.ledger.is_uploaded,
            delete_uploaded_fn=self.ledger.delete_uploaded_bundle,
        )
        self.upload_manager = upload_manager
        self._cloud_future: Future | None = None
        self._cloud_action = ""
        self._net_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emg-cloud-ui")
        self._net_future: Future | None = None
        self._net_op = ""
        self._closed = False
        self._records: dict[str, LocalSessionRecord] = {}
        self._active_session_id: str | None = None
        self._populating_summary = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Top Toolbar: Filters + Account Drawer Toggle + Cloud Sync
        toolbar = QFrame()
        toolbar.setProperty("role", "surface")
        tb_layout = QVBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 10, 12, 10)
        tb_layout.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索会话 ID、受试者、任务或备注…")
        self.search.setAccessibleName("实验搜索")
        self.mode_filter = QComboBox()
        self.mode_filter.addItem("全部模式", None)
        self.mode_filter.addItem("连续", "continuous")
        self.mode_filter.addItem("离散", "discrete")
        self.mode_filter.setAccessibleName("模式筛选")
        self.upload_filter = QComboBox()
        self.upload_filter.addItem("全部上传状态", None)
        self.upload_filter.addItem("未上传", False)
        self.upload_filter.addItem("已上传", True)
        self.upload_filter.setAccessibleName("上传状态筛选")
        self.quality_filter = QComboBox()
        self.quality_filter.addItem("全部质量", "all")
        for state in ("TRACKED", "WEAK", "NO_HAND", "unknown"):
            self.quality_filter.addItem(state, state)
        self.quality_filter.setAccessibleName("质量筛选")
        self.refresh_button = QPushButton("刷新台账")
        self.refresh_button.clicked.connect(self.refresh)

        self.account_pill = StatusPill("未登录", "neutral")
        self.account_toggle = QPushButton("平台账号")
        self.account_toggle.setCheckable(True)
        self.sync_button = QPushButton("同步云端实验")
        self.sync_button.clicked.connect(self.sync_cloud)

        filter_row.addWidget(self.search, 1)
        filter_row.addWidget(self.mode_filter)
        filter_row.addWidget(self.upload_filter)
        filter_row.addWidget(self.quality_filter)
        filter_row.addWidget(self.refresh_button)
        filter_row.addWidget(self.account_pill)
        filter_row.addWidget(self.account_toggle)
        filter_row.addWidget(self.sync_button)
        tb_layout.addLayout(filter_row)

        # Collapsible Account Panel (keeps login separate from selected session details)
        self.account_panel = QFrame()
        self.account_panel.setProperty("role", "subtleCard")
        acc_layout = QHBoxLayout(self.account_panel)
        acc_layout.setContentsMargins(10, 8, 10, 8)
        acc_layout.setSpacing(8)
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("平台用户名")
        self.username_edit.setMaximumWidth(180)
        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText("密码")
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_edit.setMaximumWidth(180)
        self.login_button = QPushButton("登录")
        self.login_button.setProperty("role", "accent")
        self.login_button.clicked.connect(self.login_platform)
        self.logout_button = QPushButton("登出")
        self.logout_button.clicked.connect(self.logout_platform)
        self.devices_button = QPushButton("刷新设备")
        self.devices_button.clicked.connect(self.refresh_devices)
        self.account_status = QLabel("未登录平台；登录后可上传实验与同步云端记录。")
        self.account_status.setProperty("role", "caption")
        self.account_status.setWordWrap(True)
        for widget in (
            self.username_edit,
            self.password_edit,
            self.login_button,
            self.logout_button,
            self.devices_button,
        ):
            acc_layout.addWidget(widget)
        acc_layout.addWidget(self.account_status, 1)
        self.account_panel.hide()
        self.account_toggle.toggled.connect(self.account_panel.setVisible)
        tb_layout.addWidget(self.account_panel)
        root.addWidget(toolbar)

        # Master-Detail Split Area
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)

        # Left: Experiment List
        list_card = QFrame()
        list_card.setProperty("role", "surface")
        list_layout = QVBoxLayout(list_card)
        list_layout.setContentsMargins(10, 10, 10, 10)
        list_layout.setSpacing(6)
        list_header = QHBoxLayout()
        list_title = QLabel("本地实验列表")
        list_title.setProperty("role", "monitorTitle")
        self.list_count_label = QLabel("0 条记录")
        self.list_count_label.setProperty("role", "muted")
        list_header.addWidget(list_title)
        list_header.addStretch(1)
        list_header.addWidget(self.list_count_label)
        list_layout.addLayout(list_header)

        self.table = QTableWidget(0, 7)
        self.table.setMinimumHeight(140)
        self.table.setHorizontalHeaderLabels(
            ("时间", "会话", "模式", "受试者", "质量", "大小", "上传")
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        tbl_header = self.table.horizontalHeader()
        tbl_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tbl_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5, 6):
            tbl_header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._show_selected)
        list_layout.addWidget(self.table, 1)

        self.empty_label = QLabel("暂无本地实验记录；完成采集或调整上方筛选条件后显示。")
        self.empty_label.setProperty("role", "muted")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.hide()
        list_layout.addWidget(self.empty_label)
        self.splitter.addWidget(list_card)

        # Right: Scrollable inspector (prevents overlap at 960x600 / 1380x840)
        inspector_scroll = QScrollArea()
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setMinimumWidth(330)
        inspector_host = QWidget()
        inspector_layout = QVBoxLayout(inspector_host)
        inspector_layout.setContentsMargins(0, 0, 8, 0)
        inspector_layout.setSpacing(10)

        # Summary card: left-aligned inline-editable metadata with auto-save
        summary_card = QFrame()
        summary_card.setProperty("role", "surface")
        summary_box = QVBoxLayout(summary_card)
        summary_box.setContentsMargins(12, 10, 12, 10)
        summary_box.setSpacing(8)
        summary_hdr = QHBoxLayout()
        self.summary_title_label = QLabel("实验摘要（可编辑）")
        self.summary_title_label.setProperty("role", "monitorTitle")
        self.selected_quality_pill = StatusPill("未选择")
        summary_hdr.addWidget(self.summary_title_label)
        summary_hdr.addStretch(1)
        summary_hdr.addWidget(self.selected_quality_pill)
        summary_box.addLayout(summary_hdr)

        self.summary_grid_widget = QWidget()
        self.summary_grid = QGridLayout(self.summary_grid_widget)
        self.summary_grid.setContentsMargins(0, 0, 0, 0)
        self.summary_grid.setHorizontalSpacing(12)
        self.summary_grid.setVerticalSpacing(6)
        self.summary_grid.setColumnMinimumWidth(0, 86)
        self.summary_grid.setColumnStretch(1, 1)

        def _add_summary_row(
            row_idx: int, label_text: str, field_widget: QWidget, *, top_align: bool = False
        ) -> None:
            lbl = QLabel(label_text, self.summary_grid_widget)
            lbl.setProperty("role", "caption")
            align = Qt.AlignmentFlag.AlignLeft | (
                Qt.AlignmentFlag.AlignTop if top_align else Qt.AlignmentFlag.AlignVCenter
            )
            lbl.setAlignment(align)
            self.summary_grid.addWidget(lbl, row_idx, 0)
            self.summary_grid.addWidget(field_widget, row_idx, 1)

        def _ro_value(default_text: str) -> QLabel:
            lbl = QLabel(default_text, self.summary_grid_widget)
            lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            lbl.setWordWrap(True)
            return lbl

        self.summary_session_label = _ro_value("未选择实验")
        self.summary_session_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.summary_mode_label = _ro_value("—")

        self.meta_subject_edit = QLineEdit(self.summary_grid_widget)
        self.meta_subject_edit.setPlaceholderText("输入受试者 ID（回车或失焦自动保存）")
        self.meta_subject_edit.setAccessibleName("受试者 ID")
        self.meta_subject_edit.editingFinished.connect(self._flush_pending_metadata_save)

        self.meta_hand_combo = QComboBox(self.summary_grid_widget)
        self.meta_hand_combo.setAccessibleName("采集手别")
        self.meta_hand_combo.addItem("右手", "right")
        self.meta_hand_combo.addItem("左手", "left")
        self.meta_hand_combo.addItem("未指定", "unknown")
        self.meta_hand_combo.currentIndexChanged.connect(self._flush_pending_metadata_save)

        self.meta_task_edit = QLineEdit(self.summary_grid_widget)
        self.meta_task_edit.setPlaceholderText("如 Pinch / Fist（留空为 free）")
        self.meta_task_edit.setAccessibleName("实验任务")
        self.meta_task_edit.editingFinished.connect(self._flush_pending_metadata_save)

        self.meta_notes_edit = _AutoSavePlainTextEdit(self.summary_grid_widget)
        self.meta_notes_edit.setPlaceholderText("输入实验备注（停顿、失焦或切换实验自动保存）")
        self.meta_notes_edit.setAccessibleName("实验备注")
        self.meta_notes_edit.setTabChangesFocus(True)
        self.meta_notes_edit.setFixedHeight(64)
        self.meta_notes_edit.editing_committed.connect(self._flush_pending_metadata_save)
        self.meta_notes_edit.textChanged.connect(self._on_notes_text_changed)

        self.summary_source_label = _ro_value("—")
        self.summary_size_label = _ro_value("—")

        _add_summary_row(0, "会话 ID", self.summary_session_label)
        _add_summary_row(1, "采集模式", self.summary_mode_label)
        _add_summary_row(2, "受试者 ID", self.meta_subject_edit)
        _add_summary_row(3, "采集手别", self.meta_hand_combo)
        _add_summary_row(4, "实验任务", self.meta_task_edit)
        _add_summary_row(5, "实验备注", self.meta_notes_edit, top_align=True)
        _add_summary_row(6, "来源与采样", self.summary_source_label)
        _add_summary_row(7, "文件大小", self.summary_size_label)
        summary_box.addWidget(self.summary_grid_widget)

        self.meta_status_label = QLabel(
            "修改受试者、手别、任务或备注后将自动保存至本地 ZIP 与台账。"
        )
        self.meta_status_label.setProperty("role", "caption")
        self.meta_status_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.meta_status_label.setWordWrap(True)
        summary_box.addWidget(self.meta_status_label)
        inspector_layout.addWidget(summary_card)

        # Upload & Cloud Playback Card
        upload_card = QFrame()
        upload_card.setProperty("role", "surface")
        up_box = QVBoxLayout(upload_card)
        up_box.setContentsMargins(12, 10, 12, 10)
        up_box.setSpacing(8)
        up_hdr = QHBoxLayout()
        up_title = QLabel("平台上传与回放")
        up_title.setProperty("role", "sectionTitle")
        self.upload_progress_label = QLabel("")
        self.upload_progress_label.setProperty("role", "muted")
        self.upload_state_pill = StatusPill("未上传")
        up_hdr.addWidget(up_title)
        up_hdr.addStretch(1)
        up_hdr.addWidget(self.upload_progress_label)
        up_hdr.addWidget(self.upload_state_pill)
        up_box.addLayout(up_hdr)

        self.upload_progress_bar = QProgressBar()
        self.upload_progress_bar.setRange(0, 100)
        self.upload_progress_bar.setFixedHeight(8)
        self.upload_progress_bar.setTextVisible(False)
        self.upload_progress_bar.hide()
        up_box.addWidget(self.upload_progress_bar)

        self.upload_status = QLabel("选择实验后可上传至 EMG 数据管理平台。")
        self.upload_status.setProperty("role", "caption")
        self.upload_status.setWordWrap(True)
        up_box.addWidget(self.upload_status)

        up_buttons = QHBoxLayout()
        up_buttons.setSpacing(8)
        self.upload_button = QPushButton("上传到平台")
        self.upload_button.setProperty("role", "accent")
        self.upload_button.clicked.connect(self.upload_selected)
        self.replay_button = QPushButton("打开平台回放")
        self.replay_button.clicked.connect(self.open_replay)
        self.sync_meta_button = QPushButton("同步到平台")
        self.sync_meta_button.setProperty("role", "compactGhost")
        self.sync_meta_button.setToolTip("将列表修改的任务/备注与标签同步更新至已上传的平台记录")
        self.sync_meta_button.clicked.connect(self.sync_selected_metadata_cloud)
        up_buttons.addWidget(self.upload_button, 1)
        up_buttons.addWidget(self.replay_button, 1)
        up_buttons.addWidget(self.sync_meta_button)
        up_box.addLayout(up_buttons)
        inspector_layout.addWidget(upload_card)

        # Tags & Local File Actions Card
        local_card = QFrame()
        local_card.setProperty("role", "surface")
        loc_box = QVBoxLayout(local_card)
        loc_box.setContentsMargins(12, 10, 12, 10)
        loc_box.setSpacing(8)
        loc_title = QLabel("标签与本地文件")
        loc_title.setProperty("role", "sectionTitle")
        loc_box.addWidget(loc_title)

        tag_row = QHBoxLayout()
        tag_row.setSpacing(6)
        self.tag_name = QLineEdit()
        self.tag_name.setPlaceholderText("标签名 (如 task_group)")
        self.tag_value = QLineEdit()
        self.tag_value.setPlaceholderText("标签值 (如 baseline)")
        self.save_tag_button = QPushButton("保存标签")
        self.save_tag_button.clicked.connect(self._save_tag)
        tag_row.addWidget(self.tag_name, 1)
        tag_row.addWidget(self.tag_value, 1)
        tag_row.addWidget(self.save_tag_button)
        loc_box.addLayout(tag_row)

        self.tags_container = QWidget()
        self.tags_chip_row = QHBoxLayout(self.tags_container)
        self.tags_chip_row.setContentsMargins(0, 0, 0, 0)
        self.tags_chip_row.setSpacing(6)
        self.empty_tags_label = QLabel("暂无标签")
        self.empty_tags_label.setProperty("role", "caption")
        self.tags_chip_row.addWidget(self.empty_tags_label)
        self.tags_chip_row.addStretch(1)
        loc_box.addWidget(self.tags_container)

        file_buttons = QHBoxLayout()
        file_buttons.setSpacing(6)
        self.open_button = QPushButton("打开所在目录")
        self.open_button.clicked.connect(self.open_selected)
        self.export_button = QPushButton("导出 ZIP")
        self.export_button.clicked.connect(self.export_selected)
        self.delete_button = QPushButton("删除本地实验")
        self.delete_button.setProperty("role", "danger")
        self.delete_button.clicked.connect(self.delete_selected)
        file_buttons.addWidget(self.open_button, 1)
        file_buttons.addWidget(self.export_button, 1)
        file_buttons.addWidget(self.delete_button, 1)
        loc_box.addLayout(file_buttons)
        inspector_layout.addWidget(local_card)

        # Collapsible Diagnostic Details (keeps raw quality JSON & SHA-256 tucked away)
        self.diagnostic_section = CollapsibleSectionCard(
            "质量诊断与原始信息", expanded=False, subtle=True
        )
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(130)
        self.diagnostic_section.body_layout.addWidget(self.details)
        inspector_layout.addWidget(self.diagnostic_section)
        inspector_layout.addStretch(1)

        inspector_scroll.setWidget(inspector_host)
        self.splitter.addWidget(inspector_scroll)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        root.addWidget(self.splitter, 1)

        # Bottom Collapsible Storage & GC Bar
        storage_card = QFrame()
        storage_card.setProperty("role", "surface")
        storage_layout = QVBoxLayout(storage_card)
        storage_layout.setContentsMargins(12, 8, 12, 8)
        storage_layout.setSpacing(6)

        storage_top = QHBoxLayout()
        storage_top.setSpacing(10)
        self.storage_summary = QLabel("尚未扫描存储")
        self.storage_summary.setProperty("role", "caption")
        self.storage_summary.setWordWrap(True)
        self.quota_bar = QProgressBar()
        self.quota_bar.setRange(0, 100)
        self.quota_bar.setFixedHeight(10)
        self.quota_bar.setMinimumWidth(140)
        self.quota_bar.setMaximumWidth(200)
        self.quota_bar.setTextVisible(False)
        self.quota_text = QLabel("0% · 0 B / 50.0 GiB")
        self.quota_text.setProperty("role", "muted")
        self.gc_toggle = QPushButton("存储清理")
        self.gc_toggle.setProperty("role", "ghost")
        self.gc_toggle.setCheckable(True)
        storage_top.addWidget(self.storage_summary, 1)
        storage_top.addWidget(self.quota_bar)
        storage_top.addWidget(self.quota_text)
        storage_top.addWidget(self.gc_toggle)
        storage_layout.addLayout(storage_top)

        self.gc_drawer = QFrame()
        self.gc_drawer.setProperty("role", "subtleCard")
        gc_row = QHBoxLayout(self.gc_drawer)
        gc_row.setContentsMargins(10, 6, 10, 6)
        gc_row.setSpacing(10)
        self.cleanup_uploaded = QCheckBox("清理已上传 ZIP 缓存")
        self.cleanup_videos = QCheckBox("清理原始视频")
        self.auto_uploaded = QCheckBox("启动自动清已上传缓存")
        self.auto_uploaded.setChecked(self.config.gc.auto_clean_uploaded_cache)
        self.auto_video = QCheckBox("按天自动清原始视频")
        self.auto_video.setChecked(self.config.gc.auto_clean_raw_video_days is not None)
        self.video_days = QSpinBox()
        self.video_days.setRange(1, 3650)
        self.video_days.setSuffix(" 天")
        self.video_days.setValue(self.config.gc.auto_clean_raw_video_days or 30)
        self.cleanup_button = QPushButton("立即执行清理")
        self.cleanup_button.setProperty("role", "danger")
        self.cleanup_button.clicked.connect(self.run_cleanup)
        self.auto_uploaded.toggled.connect(self._update_gc_config)
        self.auto_video.toggled.connect(self._update_gc_config)
        self.video_days.valueChanged.connect(self._update_gc_config)
        for widget in (
            self.cleanup_uploaded,
            self.cleanup_videos,
            self.auto_uploaded,
            self.auto_video,
            self.video_days,
        ):
            gc_row.addWidget(widget)
        gc_row.addStretch(1)
        gc_row.addWidget(self.cleanup_button)
        self.gc_drawer.hide()
        self.gc_toggle.toggled.connect(self.gc_drawer.setVisible)
        storage_layout.addWidget(self.gc_drawer)
        root.addWidget(storage_card)

        self.cloud_poll = QTimer(self)
        self.cloud_poll.setInterval(120)
        self.cloud_poll.timeout.connect(self._poll_cloud_action)
        self._net_poll = QTimer(self)
        self._net_poll.setInterval(60)
        self._net_poll.timeout.connect(self._poll_net_action)
        self._notes_save_timer = QTimer(self)
        self._notes_save_timer.setSingleShot(True)
        self._notes_save_timer.setInterval(800)
        self._notes_save_timer.timeout.connect(self._flush_pending_metadata_save)

        self._set_action_state(False)
        self._sync_account_badge()
        for control in (self.mode_filter, self.upload_filter, self.quality_filter):
            control.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)

    def is_cloud_busy(self) -> bool:
        return self._net_future is not None

    def shutdown(self) -> None:
        if self._closed:
            return
        self._notes_save_timer.stop()
        self._flush_pending_metadata_save()
        self._closed = True
        self.cloud_poll.stop()
        self._net_poll.stop()
        self._net_executor.shutdown(wait=False, cancel_futures=True)
        future = self._net_future
        if future is None:
            self.ledger.close()
        else:
            ledger = self.ledger
            future.add_done_callback(lambda _future: ledger.close())

    def _sync_account_badge(self) -> None:
        logged_in = (
            self.upload_manager is not None and self.upload_manager.client.access_token is not None
        )
        if logged_in:
            self.account_pill.set_status("已登录平台", "positive")
        else:
            self.account_pill.set_status("未登录", "neutral")

    def _set_action_state(self, enabled: bool) -> None:
        for button in (
            self.open_button,
            self.export_button,
            self.delete_button,
            self.save_tag_button,
        ):
            button.setEnabled(enabled)
        self._update_cloud_buttons()

    def _update_cloud_buttons(self) -> None:
        available = self.upload_manager is not None
        record = self._selected_record()
        mirror = self.ledger.get_cloud_mirror(record.session_id) if record else None
        exp_id = mirror.get("experiment_id") if mirror else None
        job = (
            self.ledger.get_upload_job_for_session(record.session_id, file_hash=record.sha256)
            if record else None
        )
        already_completed = bool(record and record.uploaded and exp_id is not None)
        active_job = bool(job and job.get("status") in {"queued", "uploading", "ingesting"})
        uploading_this = bool(self._cloud_future is not None and active_job)
        if hasattr(self, "meta_subject_edit"):
            editable = record is not None and not active_job
            for widget in (
                self.meta_subject_edit,
                self.meta_hand_combo,
                self.meta_task_edit,
                self.meta_notes_edit,
            ):
                widget.setEnabled(editable)
        if hasattr(self, "sync_meta_button"):
            self.sync_meta_button.setEnabled(
                available
                and record is not None
                and exp_id is not None
                and not self.is_cloud_busy()
            )
        if hasattr(self, "upload_button"):
            self.upload_button.setEnabled(
                available and record is not None and not already_completed and not uploading_this
            )
            self.upload_button.setText("已上传" if already_completed else "上传到平台")
            self.replay_button.setEnabled(available and record is not None and exp_id is not None)
        if hasattr(self, "sync_button"):
            busy = self.is_cloud_busy()
            self.sync_button.setEnabled(available and not busy)
            self.login_button.setEnabled(available and not busy)
            self.logout_button.setEnabled(available and not busy)
            self.devices_button.setEnabled(available and not busy)

    def _selected_id(self) -> str | None:
        selected = self.table.selectedItems()
        if not selected:
            return None
        return str(selected[0].data(Qt.ItemDataRole.UserRole))

    def _selected_record(self) -> LocalSessionRecord | None:
        session_id = self._selected_id()
        return self._records.get(session_id) if session_id else None

    def refresh(self) -> None:
        self._flush_pending_metadata_save()
        previous_id = self._selected_id()
        self.ledger.discover_bundles()
        records = self.ledger.list_sessions(
            search=self.search.text(),
            mode=self.mode_filter.currentData(),
            uploaded=self.upload_filter.currentData(),
            quality_state=self.quality_filter.currentData(),
        )
        self._records = {record.session_id: record for record in records}
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
            reselect_row = -1
            for record in records:
                row = self.table.rowCount()
                self.table.insertRow(row)
                if previous_id and record.session_id == previous_id:
                    reselect_row = row
                values = self._record_row_values(record)
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    item.setData(Qt.ItemDataRole.UserRole, record.session_id)
                    item.setToolTip(str(value))
                    if column == 5:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    self.table.setItem(row, column, item)
            if records:
                self.table.selectRow(reselect_row if reselect_row >= 0 else 0)
        self.list_count_label.setText(f"{len(records)} 条记录")
        self.empty_label.setVisible(not records)
        self._show_selected()
        self._refresh_usage()

    @staticmethod
    def _record_row_values(record: LocalSessionRecord) -> tuple[str, ...]:
        return (
            record.created_utc or record.finalized_utc or "未知",
            record.session_id,
            "离散" if record.mode == "discrete" else "连续",
            record.subject_id or "—",
            record.quality_state,
            _format_bytes(record.size_bytes),
            "已上传" if record.uploaded else "未上传",
        )

    def _refresh_usage(self) -> None:
        usage = self.gc.inspect_usage()
        percent = min(100, int(round(usage.usage_ratio * 100)))
        self.quota_bar.setValue(percent)
        self.quota_text.setText(
            f"{percent}% · {_format_bytes(usage.total_used_bytes)} / "
            f"{_format_bytes(usage.quota_bytes)}"
        )
        self.storage_summary.setText(
            f"未上传正式包 {usage.unuploaded_zip_count} 个 · "
            f"已上传缓存 {usage.uploaded_cache_zip_count} 个 · "
            f"原始视频 {_format_bytes(usage.raw_video_bytes)} · "
            f"可用磁盘 {_format_bytes(usage.disk_free_bytes)}"
            + ("（已超配额）" if usage.quota_exceeded else "")
        )

    def _show_selected(self) -> None:
        current_id = self._selected_id()
        if (
            self._active_session_id is not None
            and self._active_session_id != current_id
            and not self._populating_summary
        ):
            self._flush_pending_metadata_save()

        record = self._selected_record()
        same_session = record is not None and record.session_id == self._active_session_id
        self._active_session_id = record.session_id if record is not None else None
        self._populating_summary = True
        try:
            self._notes_save_timer.stop()
            if record is None:
                self.selected_quality_pill.set_status("未选择", "neutral")
                self.summary_session_label.setText("未选择实验")
                self.summary_mode_label.setText("—")
                self.meta_subject_edit.clear()
                self.meta_hand_combo.setCurrentIndex(2)
                self.meta_task_edit.clear()
                self.meta_notes_edit.clear()
                self.summary_source_label.setText("—")
                self.summary_size_label.setText("—")
                self.meta_status_label.setText("请在左侧列表选择一条实验记录。")
                self._rebuild_tag_chips(None)
                self.upload_state_pill.set_status("未选择", "neutral")
                self.upload_progress_bar.hide()
                self.upload_status.setText("请在左侧列表选择一条实验记录。")
                self.details.clear()
                self.tag_name.clear()
                self.tag_value.clear()
                return

            q_tone = {
                "TRACKED": "positive",
                "WEAK": "warning",
                "NO_HAND": "danger",
            }.get(record.quality_state, "neutral")
            self.selected_quality_pill.set_status(record.quality_state, q_tone)
            mode_text = "离散手势" if record.mode == "discrete" else "连续采集"
            source_text = "Mock 模拟" if record.source_kind == "mock" else record.source_kind
            self.summary_session_label.setText(record.session_id)
            self.summary_mode_label.setText(mode_text)
            self.meta_subject_edit.setText(record.subject_id or "")
            hand_idx = self.meta_hand_combo.findData(record.hand_side)
            self.meta_hand_combo.setCurrentIndex(hand_idx if hand_idx >= 0 else 2)
            self.meta_task_edit.setText("" if record.task == "free" else (record.task or ""))
            self.meta_notes_edit.setPlainText(record.notes or "")
            self.summary_source_label.setText(
                f"{source_text} · EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS"
            )
            self.summary_size_label.setText(_format_bytes(record.size_bytes))
            if record.metadata_error:
                self.meta_status_label.setText(
                    f"本地编辑已保存，ZIP 同步失败：{record.metadata_error}；导出或上传时会重试。"
                )
            elif record.metadata_pending:
                self.meta_status_label.setText("本地编辑已保存，ZIP 正在后台同步。")
            elif not same_session:
                self.meta_status_label.setText(
                    "修改受试者、手别、任务或备注后将自动保存至本地 ZIP 与台账。"
                )
        finally:
            self._populating_summary = False
            self._set_action_state(record is not None)

        self._rebuild_tag_chips(record)
        self._render_upload_state(record)
        self._update_details_view(record)

        if record.tags:
            name, value = next(iter(record.tags.items()))
            self.tag_name.setText(name)
            self.tag_value.setText(value)
        else:
            self.tag_name.clear()
            self.tag_value.clear()

    def _update_details_view(self, record: LocalSessionRecord) -> None:
        quality = json.dumps(record.quality, ensure_ascii=False, indent=2, sort_keys=True)
        self.details.setPlainText(
            f"会话 {record.session_id}\n"
            f"路径 {record.bundle_path}\n"
            f"模式 {record.mode} · 任务 {record.task} · 手 {record.hand_side}\n"
            f"受试者 {record.subject_id or '未填'} · 备注 {record.notes or '无'}\n"
            f"EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS · "
            f"来源 {record.source_kind}\n"
            f"SHA-256 {record.sha256}\n\n质量诊断\n{quality}"
        )

    def _rebuild_tag_chips(self, record: LocalSessionRecord | None) -> None:
        while self.tags_chip_row.count():
            item = self.tags_chip_row.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.empty_tags_label:
                widget.setParent(None)
                widget.deleteLater()
        if record is None or not record.tags:
            self.empty_tags_label.show()
            self.tags_chip_row.addWidget(self.empty_tags_label)
            self.tags_chip_row.addStretch(1)
            return
        self.empty_tags_label.hide()
        for name, value in sorted(record.tags.items()):
            text = f"{name}={value}  ×" if value else f"{name}  ×"
            chip = QPushButton(text, self.tags_container)
            chip.setProperty("role", "chipToggle")
            chip.setProperty("tag_name", name)
            chip.setToolTip(f"点击移除标签「{name}」")
            chip.clicked.connect(self._on_tag_chip_clicked)
            self.tags_chip_row.addWidget(chip)
        self.tags_chip_row.addStretch(1)

    def _on_tag_chip_clicked(self) -> None:
        btn = self.sender()
        if btn is not None:
            tag = btn.property("tag_name")
            if tag:
                self.remove_session_tag(str(tag))

    def _set_list_feedback(self, message: str) -> None:
        self.list_status_label.setText(message)
        self.list_status_label.setVisible(bool(message))

    def _render_upload_state(self, record: LocalSessionRecord) -> None:
        job = self.ledger.get_upload_job_for_session(record.session_id, file_hash=record.sha256)
        mirror = self.ledger.get_cloud_mirror(record.session_id)
        exp_id = mirror.get("experiment_id") if mirror else None
        frozen = bool(self.upload_manager and self.upload_manager.gate.frozen)
        status = str(job.get("status")) if job else ""

        if frozen and status in {"queued", "uploading", "ingesting", "paused"}:
            self.upload_state_pill.set_status("因采集暂停", "warning")
            self.upload_progress_bar.setRange(0, 100)
            total = max(1, int(job.get("total_bytes") or record.size_bytes or 1))
            sent = min(total, int(job.get("bytes_sent") or 0))
            pct = int(round(sent * 100 / total))
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(
                f"{pct}% · {_format_bytes(sent)} / {_format_bytes(total)}"
            )
            self.upload_status.setText("采集进行中已自动冻结上传；停止采集后可恢复续传。")
            return

        if status == "queued":
            self.upload_state_pill.set_status("排队中", "warning")
            self.upload_progress_bar.setRange(0, 0)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText("排队等待")
            self.upload_status.setText("上传任务已排队等待后台执行…")
        elif status == "uploading":
            total = max(1, int(job.get("total_bytes") or record.size_bytes or 1))
            sent = min(total, int(job.get("bytes_sent") or 0))
            pct = min(99, int(round(sent * 100 / total)))
            self.upload_state_pill.set_status("分片上传中", "accent")
            self.upload_progress_bar.setRange(0, 100)
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(
                f"{pct}% · {_format_bytes(sent)} / {_format_bytes(total)}"
            )
            self.upload_status.setText("正在按 5 MiB 分片断点上传…")
        elif status == "ingesting":
            self.upload_state_pill.set_status("平台处理中", "warning")
            self.upload_progress_bar.setRange(0, 0)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText("服务端转换中")
            self.upload_status.setText("文件已传完，正在等待平台完成入库与实验生成…")
        elif status == "paused":
            total = max(1, int(job.get("total_bytes") or record.size_bytes or 1))
            sent = min(total, int(job.get("bytes_sent") or 0))
            pct = int(round(sent * 100 / total))
            self.upload_state_pill.set_status("已暂停(可续传)", "warning")
            self.upload_progress_bar.setRange(0, 100)
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(f"{pct}% · {_format_bytes(sent)}")
            self.upload_status.setText(
                f"已传输 {_format_bytes(sent)}，点击“上传到平台”可断点续传。"
            )
        elif status == "failed":
            self.upload_state_pill.set_status("上传失败", "danger")
            self.upload_progress_bar.hide()
            self.upload_progress_label.setText("")
            err = str((job or {}).get("error") or "未知错误")
            self.upload_status.setText(f"上传失败：{err}（可点击“上传到平台”重试或续传）")
        elif record.uploaded:
            self.upload_state_pill.set_status("已上传", "positive")
            self.upload_progress_bar.hide()
            self.upload_progress_label.setText("")
            if exp_id is not None:
                self.upload_status.setText(
                    f"已完成上传与入库 · 平台实验 #{exp_id}，可打开 Web 回放。"
                )
            else:
                self.upload_status.setText(
                    "已上传至平台；等待平台返回实验 ID 或点击“同步云端实验”。"
                )
        else:
            self.upload_state_pill.set_status("未上传", "neutral")
            self.upload_progress_bar.hide()
            self.upload_progress_label.setText("")
            self.upload_status.setText("尚未上传；点击“上传到平台”开始分片上传。")

    def _run_net_task(self, op: str, busy_text: str, fn: Any) -> None:
        if self._closed or self.upload_manager is None or self.is_cloud_busy():
            return
        self._net_op = op
        self.account_status.setText(busy_text)
        self._net_future = self._net_executor.submit(fn)
        self._update_cloud_buttons()
        self._net_poll.start()

    def _poll_net_action(self) -> None:
        if self._net_future is None or not self._net_future.done():
            return
        self._net_poll.stop()
        future, self._net_future = self._net_future, None
        op = self._net_op
        self._net_op = ""
        try:
            result = future.result()
        except Exception as exc:
            if op == "login":
                self.account_status.setText(f"登录失败：{exc}")
            elif op == "logout":
                self.account_status.setText(f"登出失败：{exc}")
            elif op == "devices":
                self.account_status.setText(f"设备列表失败：{exc}")
            elif op == "sync":
                self.account_status.setText(f"同步失败：{exc}")
            elif op == "meta_sync":
                self.upload_status.setText(f"平台元数据同步失败：{exc}")
                self.meta_status_label.setText(f"平台元数据同步失败：{exc}")
            self._sync_account_badge()
            self._update_cloud_buttons()
            return

        if op == "login":
            self.password_edit.clear()
            self.account_status.setText("已登录平台，可手动上传选中实验或同步云端记录。")
        elif op == "logout":
            self.account_status.setText("已登出平台账号。")
        elif op == "devices":
            devices = result or []
            current = next((item for item in devices if item.get("isCurrent")), None)
            self.account_status.setText(
                f"已登记设备 {len(devices)} 台"
                + (f"，当前设备 {current.get('deviceLabel')}" if current else "")
            )
        elif op == "sync":
            results = result or []
            applied = sum(item.applied for item in results)
            purged = sum(item.purged for item in results)
            self.account_status.setText(f"云端同步完成：更新 {applied} 条，清理 {purged} 条。")
            self.refresh()
        elif op == "meta_sync":
            if isinstance(result, MetadataConflict):
                msg = (
                    f"云端记录已发生版本冲突（当前版本 {result.current_change_seq}），"
                    "请先点击“同步云端实验”后再重试。"
                )
                self.upload_status.setText(msg)
                self.meta_status_label.setText(msg)
            else:
                self.upload_status.setText("云端实验描述与标签已同步更新。")
                self.meta_status_label.setText("云端实验描述与标签已同步更新。")
                self.refresh()

        self._sync_account_badge()
        self._update_cloud_buttons()

    def login_platform(self) -> None:
        if self.upload_manager is None:
            return
        username = self.username_edit.text().strip()
        password = self.password_edit.text()
        if not username or not password:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请输入用户名和密码")
            return
        client = self.upload_manager.client
        self._run_net_task(
            "login",
            "正在登录平台…",
            lambda: client.login(username, password),
        )

    def logout_platform(self) -> None:
        if self.upload_manager is None:
            return
        client = self.upload_manager.client
        self._run_net_task("logout", "正在登出平台…", client.logout)

    def refresh_devices(self) -> None:
        if self.upload_manager is None:
            return
        client = self.upload_manager.client
        self._run_net_task("devices", "正在查询已登记设备…", client.list_devices)

    def upload_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if record is None or self.upload_manager is None:
            return
        if self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台；登录成功后请再次点击“上传到平台”。")
            self.upload_status.setText("尚未登录平台，请先在上方登录（当前选中实验已保留）。")
            self.username_edit.setFocus()
            return
        try:
            self._cloud_future = self.upload_manager.submit_bundle(record)
        except (UploadFrozen, OSError, ValueError) as exc:
            self.upload_state_pill.set_status("暂不可上传", "warning")
            self.upload_status.setText(f"上传暂不可用：{exc}")
            return
        self._cloud_action = "upload"
        self.upload_state_pill.set_status("排队中", "warning")
        self.upload_progress_label.setText("排队等待")
        self.upload_progress_bar.setRange(0, 0)
        self.upload_progress_bar.show()
        self.upload_status.setText("上传任务已排队…")
        self._update_cloud_buttons()
        self.cloud_poll.start()

    def open_replay(self) -> None:
        record = self._selected_record()
        if record is None or self.upload_manager is None:
            return
        mirror = self.ledger.get_cloud_mirror(record.session_id)
        experiment_id = mirror.get("experiment_id") if mirror else None
        if experiment_id is None:
            self.upload_status.setText("尚未获得平台实验 ID，请等待平台处理完成或同步云端状态。")
            return
        QDesktopServices.openUrl(QUrl(self.upload_manager.replay_url(experiment_id)))

    def sync_cloud(self) -> None:
        if self.upload_manager is None or self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台后再同步云端实验。")
            return
        client = self.upload_manager.client
        ledger = self.ledger
        self._run_net_task(
            "sync",
            "正在同步云端实验镜像…",
            lambda: MirrorSyncClient(client, ledger).sync_all(),
        )

    def _poll_cloud_action(self) -> None:
        if self._cloud_future is None:
            self.cloud_poll.stop()
            return
        if not self._cloud_future.done():
            record = self._selected_record()
            if record is not None:
                self._render_upload_state(record)
            return
        self.cloud_poll.stop()
        future, self._cloud_future = self._cloud_future, None
        try:
            result = future.result()
        except Exception as exc:
            self.upload_state_pill.set_status("上传失败", "danger")
            self.upload_progress_label.setText("")
            self.upload_progress_bar.hide()
            self.upload_status.setText(f"上传失败：{exc}")
            self._update_cloud_buttons()
            return
        self.upload_state_pill.set_status(
            "已上传" if result.experiment_id else "平台处理中",
            "positive" if result.experiment_id else "warning",
        )
        self.upload_progress_label.setText("")
        self.upload_progress_bar.hide()
        self.upload_status.setText(
            f"上传完成，平台实验 #{result.experiment_id}"
            if result.experiment_id
            else "上传完成，平台正在处理中，请稍后刷新。"
        )
        self.refresh()

    def _on_notes_text_changed(self) -> None:
        if self._populating_summary or self._active_session_id is None:
            return
        self._notes_save_timer.start()

    def _flush_pending_metadata_save(self, *_args: object) -> None:
        self._notes_save_timer.stop()
        session_id = self._active_session_id
        if self._populating_summary or not session_id:
            return
        record = self._records.get(session_id)
        if record is None:
            return

        new_subject = self.meta_subject_edit.text().strip() or None
        new_hand = str(self.meta_hand_combo.currentData() or "unknown")
        raw_task = self.meta_task_edit.text().strip()
        new_task = raw_task or "free"
        new_notes = self.meta_notes_edit.toPlainText().strip() or None

        if (
            new_subject == record.subject_id
            and new_hand == record.hand_side
            and new_task == (record.task or "free")
            and new_notes == record.notes
        ):
            return

        try:
            updated = self.ledger.update_session_metadata(
                session_id,
                subject_id=new_subject,
                hand_side=new_hand,
                task=raw_task or None,
                notes=new_notes,
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            self.meta_status_label.setText(f"自动保存失败：{exc}")
            self._populating_summary = True
            try:
                self.meta_subject_edit.setText(record.subject_id or "")
                hand_idx = self.meta_hand_combo.findData(record.hand_side)
                self.meta_hand_combo.setCurrentIndex(hand_idx if hand_idx >= 0 else 2)
                self.meta_task_edit.setText("" if record.task == "free" else (record.task or ""))
                self.meta_notes_edit.setPlainText(record.notes or "")
            finally:
                self._populating_summary = False
            return

        self._records[session_id] = updated
        new_values = self._record_row_values(updated)
        with QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                first = self.table.item(row, 0)
                if first is not None and str(first.data(Qt.ItemDataRole.UserRole)) == session_id:
                    for c_idx in (3, 5):
                        cell = self.table.item(row, c_idx)
                        if cell is not None:
                            cell.setText(new_values[c_idx])
                            cell.setToolTip(new_values[c_idx])
                    break
        if self._selected_id() == session_id:
            self.summary_size_label.setText(_format_bytes(updated.size_bytes))
            self._update_details_view(updated)

        mirror = self.ledger.get_cloud_mirror(session_id)
        if mirror and mirror.get("experiment_id") is not None:
            self.meta_status_label.setText(
                "本地编辑已保存，ZIP 将在后台同步；云端描述与标签可点下方“同步到平台”。"
            )
        else:
            self.meta_status_label.setText(
                "本地编辑已保存，ZIP 将在后台同步；导出与上传会等待同步完成。"
            )
        self._render_upload_state(updated)
        self._update_cloud_buttons()

    def sync_selected_metadata_cloud(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if record is None or self.upload_manager is None:
            return
        mirror = self.ledger.get_cloud_mirror(record.session_id)
        experiment_id = mirror.get("experiment_id") if mirror else None
        if experiment_id is None:
            self.upload_status.setText("当前实验尚未关联云端实验 ID，请先上传后再同步。")
            return
        if self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台后再同步实验元数据。")
            return

        desc_parts = [record.task] if record.task else []
        if record.notes:
            desc_parts.append(record.notes)
        description = " | ".join(desc_parts)
        platform_tags = [
            f"{k}:{v}" if v else k for k, v in sorted(record.tags.items())
        ]
        expected_seq = mirror.get("version") if mirror else None
        client = self.upload_manager.client
        ledger = self.ledger
        self._run_net_task(
            "meta_sync",
            f"正在同步实验 #{experiment_id} 元数据…",
            lambda: MirrorSyncClient(client, ledger).update_metadata(
                experiment_id,
                description=description,
                tags=platform_tags,
                expected_change_seq=expected_seq,
            ),
        )

    def remove_session_tag(self, name: str) -> None:
        record = self._selected_record()
        if record is None or not name:
            return
        self.ledger.remove_tag(record.session_id, name)
        self.refresh()

    def _save_tag(self) -> None:
        record = self._selected_record()
        name = self.tag_name.text().strip()
        if record is None or not name:
            return
        tags = dict(record.tags)
        tags[name] = self.tag_value.text().strip()
        self.ledger.set_tags(record.session_id, tags)
        self.refresh()

    def open_selected(self) -> None:
        record = self._selected_record()
        if record:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(record.bundle_path).parent)))

    def export_selected(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "导出实验 ZIP", record.session_id + ".zip", "ZIP (*.zip)"
        )
        if destination:
            try:
                self.ledger.export_bundle(record.session_id, destination)
            except Exception as exc:
                self.upload_status.setText(f"导出失败，本地编辑仍保留：{exc}")
                return
            self.upload_status.setText(f"已导出本地副本至 {destination}")

    def delete_selected(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        answer = QMessageBox.question(
            self,
            "删除本地实验",
            f"确定永久删除本地实验「{record.session_id}」（{_format_bytes(record.size_bytes)}）"
            f"及其本地 ZIP 文件？此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.ledger.delete_session(record.session_id)
        except (RuntimeError, OSError) as exc:
            self._set_list_feedback(str(exc))
            return
        self.session_deleted.emit(record.session_id)
        self.refresh()

    def _update_gc_config(self) -> None:
        self.config.gc.auto_clean_uploaded_cache = self.auto_uploaded.isChecked()
        self.config.gc.auto_clean_raw_video_days = (
            self.video_days.value() if self.auto_video.isChecked() else None
        )
        self.gc.update_config(self.config.gc)

    def run_cleanup(self) -> None:
        if (
            self.cleanup_uploaded.isChecked()
            or self.cleanup_videos.isChecked()
            or self.auto_video.isChecked()
        ):
            usage = self.gc.inspect_usage()
            targets = []
            if self.cleanup_uploaded.isChecked():
                targets.append(f"已上传缓存 ZIP（{usage.uploaded_cache_zip_count} 个）")
            if self.cleanup_videos.isChecked():
                targets.append(f"全部原始视频（{_format_bytes(usage.raw_video_bytes)}）")
            elif self.auto_video.isChecked():
                targets.append(f"超过 {self.video_days.value()} 天的原始视频")
            answer = QMessageBox.question(
                self,
                "确认存储清理",
                "即将清理："
                + "、".join(targets)
                + "。\n未上传正式实验 ZIP 仍受保护不会被删除，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        result = self.gc.run_one_click_cleanup(
            clean_uploaded_cache=self.cleanup_uploaded.isChecked(),
            clean_all_raw_videos=self.cleanup_videos.isChecked(),
            clean_raw_videos_older_than_days=(
                self.video_days.value() if self.auto_video.isChecked() else None
            ),
        )
        self.refresh()
        self.storage_summary.setText(
            f"已释放 {_format_bytes(result.total_freed_bytes)} · "
            f"保护未上传正式包 {len(result.protected_unuploaded_zip_paths)} 个。"
        )


__all__ = ["ApiError", "SessionManagementPanel"]
