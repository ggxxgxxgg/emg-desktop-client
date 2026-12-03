"""Signal-driven local experiment management with versioned editor drafts."""

from __future__ import annotations

import copy
import json
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from emg_client.cloud.auth_client import ApiError
from emg_client.cloud.mirror_sync import MetadataConflict, MirrorSyncClient
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig
from emg_client.gui.components import CollapsibleSectionCard, StatusPill
from emg_client.gui.session_inspector import SessionInspector
from emg_client.gui.session_model import SessionTableModel
from emg_client.gui.session_model import format_bytes as _format_bytes
from emg_client.gui.session_tasks import SessionBackend
from emg_client.gui.task_coordinator import TaskMailbox, TaskSignals
from emg_client.storage.naming import format_local_datetime_tooltip
from emg_client.storage.sqlite_repo import LocalSessionRecord


class SessionManagementPanel(QWidget):
    session_deleted = Signal(str)
    query_applied = Signal(int)
    task_finished = Signal(str)
    task_failed = Signal(str, str)

    def __init__(self, config: AppConfig, parent: QWidget | None = None,
                 upload_manager: CloudUploadManager | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.upload_manager = upload_manager
        self._closed = False
        self._signals = TaskSignals(self)
        self._mailbox = TaskMailbox(self._signals)
        self.backend = SessionBackend(config, self._mailbox)
        self.ledger = self.backend.ledger
        self._signals.completed.connect(self._task_completed, Qt.ConnectionType.QueuedConnection)
        self._signals.failed.connect(self._task_failed, Qt.ConnectionType.QueuedConnection)
        self._signals.changed.connect(self._ledger_changed, Qt.ConnectionType.QueuedConnection)
        self.destroyed.connect(self.backend.shutdown)
        if upload_manager:
            self.backend.unsubscribers.append(
                upload_manager.ledger.subscribe_changes(self._mailbox.changed),
            )
        self._records: dict[str, LocalSessionRecord] = {}
        self._cloud_state: dict[str, dict] = {}
        self._details_text = ""
        self._tag_chips_key = None
        self._query_version = 0
        self._query_running = False
        self._query_again = False
        self._sort_column = 0
        self._sort_order = Qt.SortOrder.DescendingOrder
        self._metadata_tokens: dict[int, tuple[str, int]] = {}
        self._operation_sessions: dict[tuple[str, int], str] = {}
        self._snapshot_pending: set[str] = set()
        self._snapshot_again: set[str] = set()
        self._changed_ids: set[str] = set()
        self._upload_session_id: str | None = None
        self._cloud_future: Future | None = None
        self._net_future: Future | None = None
        self._net_session_id: str | None = None
        self._storage_busy: set[str] = set()
        self._discovery_pending = False
        self._last_usage = None
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._dispatch_query)
        self._change_timer = QTimer(self)
        self._change_timer.setSingleShot(True)
        self._change_timer.setInterval(50)
        self._change_timer.timeout.connect(self._drain_changes)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Top Toolbar: Filters + Account Drawer Toggle + Cloud Sync
        toolbar = QFrame(self)
        toolbar.setProperty("role", "surface")
        tb_layout = QVBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 10, 12, 10)
        tb_layout.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索实验名称、会话 ID、受试者、任务或备注…")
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
        self.account_panel = QFrame(toolbar)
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
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)

        # Left: Experiment List
        list_card = QFrame(self.splitter)
        self.splitter.addWidget(list_card)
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

        self.table_model = SessionTableModel(self)
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.setMinimumHeight(140)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        tbl_header = self.table.horizontalHeader()
        tbl_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        tbl_header.resizeSection(
            0, self.table.fontMetrics().horizontalAdvance("2026-12-03 14:03") + 32,
        )
        tbl_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        tbl_header.resizeSection(
            1, self.table.fontMetrics().horizontalAdvance("2026-12-03 14:03:18 连续采集") + 36,
        )
        for col, width in ((2, 50), (3, 84), (4, 84), (5, 78), (6, 66)):
            tbl_header.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            tbl_header.resizeSection(col, width)
        self.table_model.sort_requested.connect(self._sort_requested)
        self.table.sortByColumn(0, Qt.SortOrder.DescendingOrder)
        self.table.setSortingEnabled(True)
        self.table.selectionModel().selectionChanged.connect(self._show_selected)
        list_layout.addWidget(self.table, 1)

        self.empty_label = QLabel("暂无本地实验记录；完成采集或调整上方筛选条件后显示。")
        self.empty_label.setProperty("role", "muted")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.hide()
        list_layout.addWidget(self.empty_label)
        self.list_status_label = QLabel()
        self.list_status_label.setWordWrap(True)
        self.list_status_label.hide()
        list_layout.addWidget(self.list_status_label)

        # Right: Scrollable inspector (prevents overlap at 960x600 / 1380x840)
        inspector_scroll = QScrollArea(self.splitter)
        self.splitter.addWidget(inspector_scroll)
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setMinimumWidth(330)
        inspector_host = QWidget()
        inspector_layout = QVBoxLayout(inspector_host)
        inspector_layout.setContentsMargins(0, 0, 8, 0)
        inspector_layout.setSpacing(10)
        # Establish the styled ancestry before populating the subtree; attaching
        # a completed inspector makes Qt repolish every descendant synchronously.
        inspector_scroll.setWidget(inspector_host)

        self.inspector = SessionInspector(inspector_host)
        self.inspector.commit_requested.connect(self._flush_pending_metadata_save)
        self.inspector.notes_changed.connect(self._on_notes_text_changed)
        self.inspector.draft_changed.connect(self._update_cloud_buttons)
        inspector_layout.addWidget(self.inspector)
        # Existing integrations address these controls; ownership stays in the inspector.
        for name in (
            "summary_title_label", "summary_session_label", "summary_mode_label",
            "summary_source_label", "summary_size_label", "selected_quality_pill",
            "meta_name_edit", "meta_subject_edit", "meta_hand_combo", "meta_task_edit",
            "meta_notes_edit",
            "meta_status_label", "summary_grid", "summary_grid_widget",
        ):
            setattr(self, name, getattr(self.inspector, name))
        self.retry_metadata_button = QPushButton("重试 ZIP 同步")
        self.retry_metadata_button.clicked.connect(self.retry_metadata)
        self.retry_metadata_button.hide()
        inspector_layout.addWidget(self.retry_metadata_button)

        # Upload & Cloud Playback Card
        upload_card = QFrame(inspector_host)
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
        self.sync_meta_button.setToolTip("将实验名称、任务/备注与标签同步更新至已上传的平台记录")
        self.sync_meta_button.clicked.connect(self.sync_selected_metadata_cloud)
        up_buttons.addWidget(self.upload_button, 1)
        up_buttons.addWidget(self.replay_button, 1)
        up_buttons.addWidget(self.sync_meta_button)
        up_box.addLayout(up_buttons)
        inspector_layout.addWidget(upload_card)

        # Tags & Local File Actions Card
        local_card = QFrame(inspector_host)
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

        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        root.addWidget(self.splitter, 1)

        # Bottom Collapsible Storage & GC Bar
        storage_card = QFrame(self)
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

        self._notes_save_timer = QTimer(self)
        self._notes_save_timer.setSingleShot(True)
        self._notes_save_timer.setInterval(800)
        self._notes_save_timer.timeout.connect(self._flush_pending_metadata_save)

        self._set_action_state(False)
        self._sync_account_badge()
        for control in (self.mode_filter, self.upload_filter, self.quality_filter):
            control.currentIndexChanged.connect(self._schedule_query)
        self.search.textChanged.connect(self._start_search_debounce)


    def is_cloud_busy(self) -> bool:
        return self._net_future is not None

    def shutdown(self) -> None:
        if self._closed:
            return
        self._flush_pending_metadata_save()
        self._closed = True
        self._notes_save_timer.stop()
        self._search_timer.stop()
        self._change_timer.stop()
        self.backend.shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._flush_pending_metadata_save()
        super().hideEvent(event)

    def _selected_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].data(Qt.ItemDataRole.UserRole) if rows else None

    def _selected_record(self) -> LocalSessionRecord | None:
        return self._records.get(self._selected_id())

    def _filter_snapshot(self) -> dict[str, Any]:
        return {
            "search": self.search.text(), "mode": self.mode_filter.currentData(),
            "uploaded": self.upload_filter.currentData(),
            "quality_state": self.quality_filter.currentData(),
            "sort_by": SessionTableModel.SORT_FIELDS[self._sort_column],
            "descending": self._sort_order == Qt.SortOrder.DescendingOrder,
        }

    def _start_search_debounce(self, *_args) -> None:
        # Invalidate immediately, including results arriving during the debounce.
        self._query_version += 1
        self._search_timer.start()

    def _sort_requested(self, column: int, order) -> None:
        self._sort_column, self._sort_order = column, order
        if hasattr(self, "inspector"):
            self._schedule_query()

    def _schedule_query(self, *_args) -> None:
        if self._closed:
            return
        self._query_version += 1
        self._search_timer.stop()
        self._dispatch_query()

    def _dispatch_query(self) -> None:
        if self._closed:
            return
        if self._query_running:
            self._query_again = True
            return
        self._query_running = True
        self._query_again = False
        self.backend.reads.submit(
            "query", partial(self.backend.query, self._query_version, self._filter_snapshot()),
        )

    def refresh(self, *_args, discover: bool = True) -> None:
        if self._closed:
            return
        self._flush_pending_metadata_save()
        if not discover:
            self._schedule_query()
            return
        if self._discovery_pending:
            return
        self._discovery_pending = True
        self.refresh_button.setEnabled(False)
        self._set_list_feedback("正在后台发现实验…")
        self.backend.storage.submit("discover", self.backend.discover)
        self._schedule_query()

    def accept_bundle_summary(self, summary: dict) -> None:
        if not self._closed:
            self.backend.storage.submit(
                "summary", partial(self.backend.register_summary, copy.deepcopy(summary)),
            )

    def _request_snapshot(self, sid: str) -> None:
        if self._closed:
            return
        if sid in self._snapshot_pending:
            self._snapshot_again.add(sid)
            return
        self._snapshot_pending.add(sid)
        token, _ = self.backend.reads.submit("snapshot", partial(self.backend.snapshot, sid))
        self._operation_sessions[("snapshot", token)] = sid

    @Slot(object)
    def _ledger_changed(self, session_id) -> None:
        if self._closed:
            return
        if session_id:
            self._changed_ids.add(str(session_id))
        elif self._selected_id():
            self._changed_ids.add(self._selected_id())
        self._update_cloud_buttons()
        record = self._selected_record()
        if record:
            self._render_upload_state(record)
        if not self._change_timer.isActive():
            self._change_timer.start()

    def _drain_changes(self) -> None:
        ids, self._changed_ids = self._changed_ids, set()
        for sid in ids:
            self._request_snapshot(sid)

    def _replace_records(self, records: list[LocalSessionRecord]) -> None:
        sid = self._selected_id()
        # A read begun before an edit/publication cannot roll a row backwards.
        for index, record in enumerate(records):
            current = self._records.get(record.session_id)
            if current and (
                current.metadata_revision, current.metadata_synced_revision
            ) > (record.metadata_revision, record.metadata_synced_revision):
                records[index] = current
        self._records = {record.session_id: record for record in records}
        with QSignalBlocker(self.table.selectionModel()):
            self.table_model.set_records(records)
            row = self.table_model.row_for_session(sid)
            if row < 0 and records:
                row = 0
            if row >= 0 and self._selected_id() != records[row].session_id:
                self.table.selectRow(row)
        self.list_count_label.setText(f"{len(records)} 条记录")
        self.empty_label.setVisible(not records)
        previous_inspector = self.inspector.session_id
        self._show_selected()
        selected = self._selected_id()
        if selected and selected == previous_inspector:
            self._request_snapshot(selected)

    def _merge_record(self, record: LocalSessionRecord | None) -> None:
        if record is None:
            return
        old = self._records.get(record.session_id)
        if old and (old.metadata_revision, old.metadata_synced_revision) > (
            record.metadata_revision, record.metadata_synced_revision,
        ):
            return
        if record.session_id in self._records:
            self._records[record.session_id] = record
            self.table_model.update_record(record)
        if self.inspector.session_id == record.session_id:
            self.inspector.show_record(record)
            self._update_details_view(record)
        self._update_cloud_buttons()

    def _apply_snapshot(self, result: dict) -> None:
        sid = result["session_id"]
        self._cloud_state[sid] = result
        self._merge_record(result["record"])
        if sid == self._selected_id() and (record := self._selected_record()):
            self._render_upload_state(record)
            self._rebuild_tag_chips(record)

    @Slot(int, str, object)
    def _task_completed(self, token: int, operation: str, result: Any) -> None:
        if self._closed:
            return
        if operation == "query":
            self._query_running = False
            if result["version"] == self._query_version:
                self._replace_records(result["records"])
                self.query_applied.emit(result["version"])
            if (self._query_again or result["version"] != self._query_version
                    ) and not self._search_timer.isActive():
                self._dispatch_query()
        elif operation == "snapshot":
            sid = self._operation_sessions.pop(("snapshot", token))
            self._snapshot_pending.discard(sid)
            self._apply_snapshot(result)
            if sid in self._snapshot_again:
                self._snapshot_again.discard(sid)
                self._request_snapshot(sid)
        elif operation in {"discover", "summary"}:
            self._discovery_pending = False
            self.refresh_button.setEnabled(True)
            self._set_list_feedback("")
            if operation == "summary":
                self._apply_snapshot(result)
            self._schedule_query()
            self._refresh_usage()
        elif operation == "metadata":
            sid, generation = self._metadata_tokens.pop(token)
            self._merge_record(result["record"])
            self.inspector.acknowledge(
                sid, generation, self._records.get(sid, result["record"]),
            )
            self._request_snapshot(sid)
            self._schedule_query()
        elif operation in {"tags", "retry"}:
            self._apply_snapshot(result)
            self._schedule_query()
        elif operation == "usage":
            self._storage_busy.discard("usage")
            self._apply_usage(result)
        elif operation == "export":
            self._storage_busy.discard("export")
            sid = self._operation_sessions.pop(("export", token))
            self._set_list_feedback(f"实验 {sid} 已导出至 {result}")
        elif operation == "delete":
            self._storage_busy.discard("delete")
            self.session_deleted.emit(result)
            self._schedule_query()
            self._refresh_usage()
        elif operation == "gc":
            self._storage_busy.discard("gc")
            if result.usage_after:
                self._apply_usage(result.usage_after)
            self._set_list_feedback(
                f"已释放 {_format_bytes(result.total_freed_bytes)} · "
                f"保护未上传正式包 {len(result.protected_unuploaded_zip_paths)} 个。"
                + (" 清理错误：" + "；".join(result.errors) if result.errors else ""),
            )
            self._schedule_query()
        elif operation == "upload_start":
            sid = self._upload_session_id
            self._cloud_future = result
            mailbox = self._mailbox

            def finished(done: Future) -> None:
                try:
                    outcome = done.result()
                except Exception as exc:
                    mailbox.emit("failed", 0, "upload", (sid, exc))
                else:
                    mailbox.emit("completed", 0, "upload", (sid, outcome))

            result.add_done_callback(finished)
        elif operation == "upload":
            sid, outcome = result
            self._cloud_future = None
            self._upload_session_id = None
            self._request_snapshot(sid)
            self._schedule_query()
            if outcome.ingest_status in {"succeeded", "completed"}:
                self._set_list_feedback(
                    f"实验 {sid} 上传完成，平台实验 #{outcome.experiment_id}",
                )
            else:
                self._set_list_feedback(f"实验 {sid} 平台入库失败，请查看上传状态后重试。")
        elif operation.startswith("net:"):
            self._complete_network(operation[4:], result)
        self._update_cloud_buttons()
        self.task_finished.emit(operation)

    @Slot(int, str, object)
    def _task_failed(self, token: int, operation: str, error: Any) -> None:
        if self._closed:
            return
        if operation == "query":
            self._query_running = False
            if self._query_again and not self._search_timer.isActive():
                self._dispatch_query()
        elif operation == "snapshot":
            sid = self._operation_sessions.pop(("snapshot", token))
            self._snapshot_pending.discard(sid)
            self._snapshot_again.discard(sid)
        elif operation == "metadata":
            sid, generation = self._metadata_tokens.pop(token)
            self.inspector.fail(sid, generation, str(error))
        elif operation in {"discover", "summary"}:
            self._discovery_pending = False
            self.refresh_button.setEnabled(True)
        elif operation in {"upload_start", "upload"}:
            if operation == "upload":
                sid, error = error
            else:
                sid = self._upload_session_id
            self._cloud_future = None
            self._upload_session_id = None
            if sid == self._selected_id():
                self.upload_status.setText(f"上传失败：{error}")
            if sid:
                self._request_snapshot(sid)
        elif operation.startswith("net:"):
            self._net_future = None
            action = {
                "net:login": "登录", "net:logout": "登出", "net:devices": "设备列表",
                "net:sync": "同步", "net:meta_sync": "平台元数据同步",
            }.get(operation, "平台操作")
            self.account_status.setText(f"{action}失败：{error}")
        self._storage_busy.discard(operation)
        self._operation_sessions.pop((operation, token), None)
        labels = {
            "metadata": "自动保存", "query": "查询实验", "snapshot": "读取实验状态",
            "discover": "发现实验", "summary": "登记新实验", "usage": "统计存储",
            "export": "导出实验", "delete": "删除实验", "gc": "存储清理",
            "tags": "保存标签", "retry": "重试 ZIP 同步",
            "upload": "上传", "upload_start": "开始上传",
        }
        self._set_list_feedback(f"{labels.get(operation, '平台操作')}失败：{error}")
        self._update_cloud_buttons()
        self.task_failed.emit(operation, str(error))

    def _apply_usage(self, usage) -> None:
        self._last_usage = usage
        percent = min(100, int(round(usage.usage_ratio * 100)))
        self.quota_bar.setValue(percent)
        self.quota_text.setText(
            f"{percent}% · {_format_bytes(usage.total_used_bytes)} / "
            f"{_format_bytes(usage.quota_bytes)}",
        )
        self.storage_summary.setText(
            f"未上传正式包 {usage.unuploaded_zip_count} 个 · "
            f"已上传缓存 {usage.uploaded_cache_zip_count} 个 · "
            f"原始视频 {_format_bytes(usage.raw_video_bytes)} · "
            f"可用磁盘 {_format_bytes(usage.disk_free_bytes)}"
            + ("（已超配额）" if usage.quota_exceeded else ""),
        )

    def _refresh_usage(self) -> None:
        if "usage" not in self._storage_busy:
            self._storage_busy.add("usage")
            self.backend.storage.submit("usage", self.backend.usage)

    def _show_selected(self, *_args: object) -> None:
        if self._closed:
            return
        record = self._selected_record()
        sid = record.session_id if record else None
        changed = sid != self.inspector.session_id
        if changed:
            self._flush_pending_metadata_save()
            self._notes_save_timer.stop()
        self.inspector.show_record(record)
        self._set_action_state(record is not None)
        self._rebuild_tag_chips(record)
        if record:
            self._render_upload_state(record)
            self._update_details_view(record)
            if changed:
                self._request_snapshot(sid)
                name, value = next(iter(record.tags.items()), ("", ""))
                self.tag_name.setText(name)
                self.tag_value.setText(value)
        else:
            self.details.clear()
            self._details_text = ""
            self.upload_state_pill.set_status("未选择", "neutral")
            self.upload_progress_bar.hide()
            self.upload_status.setText("请在左侧列表选择一条实验记录。")

    def _sync_account_badge(self) -> None:
        logged_in = self.upload_manager and self.upload_manager.client.access_token is not None
        self.account_pill.set_status(
            "已登录平台" if logged_in else "未登录", "positive" if logged_in else "neutral",
        )

    def _set_action_state(self, enabled: bool) -> None:
        for button in (self.open_button, self.export_button, self.delete_button,
                       self.save_tag_button):
            button.setEnabled(enabled)
        self._update_cloud_buttons()

    def _update_cloud_buttons(self) -> None:
        if not hasattr(self, "upload_button"):
            return
        record = self._selected_record()
        state = self._cloud_state.get(record.session_id, {}) if record else {}
        job, mirror = state.get("job") or {}, state.get("mirror") or {}
        exp_id = mirror.get("experiment_id")
        active = bool(record and (record.session_id == self._upload_session_id or
                      job.get("status") in {"queued", "uploading", "ingesting"}))
        complete = bool(record and record.uploaded and exp_id is not None)
        available = self.upload_manager is not None
        self.inspector.set_editable(bool(record and not active))
        self.retry_metadata_button.setEnabled(bool(record and record.metadata_error))
        self.retry_metadata_button.setVisible(bool(record and record.metadata_error))
        self.upload_button.setEnabled(bool(
            available and record and not complete and self._upload_session_id is None,
        ))
        self.upload_button.setText("已上传" if complete else "上传到平台")
        self.replay_button.setEnabled(bool(available and record and exp_id is not None))
        self.sync_meta_button.setEnabled(bool(
            available and record and exp_id is not None and not self.is_cloud_busy(),
        ))
        for button in (
            self.sync_button, self.login_button, self.logout_button, self.devices_button,
        ):
            button.setEnabled(available and not self.is_cloud_busy())
        self.export_button.setEnabled(bool(record and "export" not in self._storage_busy))
        self.delete_button.setEnabled(bool(record and not active and
                                          "delete" not in self._storage_busy))
        self.cleanup_button.setEnabled("gc" not in self._storage_busy)

    def _on_notes_text_changed(self) -> None:
        if not self._closed and self.inspector.session_id:
            self._notes_save_timer.start()

    def _flush_pending_metadata_save(self, *_args: object) -> None:
        if self._closed:
            return
        self._notes_save_timer.stop()
        pending = self.inspector.pending()
        if pending is None:
            return
        sid, generation, values = pending
        self.meta_status_label.setText("正在保存本地编辑…")
        token, _ = self.backend.storage.submit(
            "metadata", partial(self.backend.save_metadata, sid, generation, values),
        )
        self._metadata_tokens[token] = sid, generation

    def retry_metadata(self) -> None:
        record = self._selected_record()
        if record:
            ledger, backend, sid = self.ledger, self.backend, record.session_id

            def retry():
                ledger.sync_metadata(sid)
                return backend.snapshot(sid)

            self.backend.storage.submit("retry", retry)

    def _run_net_task(self, op: str, busy_text: str, fn, *, sid=None) -> None:
        if self._closed or self.upload_manager is None or self.is_cloud_busy():
            return
        self._net_session_id = sid
        self.account_status.setText(busy_text)
        if op == "meta_sync":
            # Only metadata upload depends on local edits. Authentication does not
            # wait behind ZIP discovery/export/GC.
            _, barrier = self.backend.storage.submit("barrier", lambda: None)

            def after_commits():
                barrier.result()
                return fn()

            work = after_commits
        else:
            work = fn
        _, self._net_future = self.backend.network.submit("net:" + op, work)
        self._update_cloud_buttons()

    def _complete_network(self, op: str, result) -> None:
        self._net_future = None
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
                + (f"，当前设备 {current.get('deviceLabel')}" if current else ""),
            )
        elif op == "sync":
            self.account_status.setText(
                f"云端同步完成：更新 {sum(item.applied for item in result)} 条，"
                f"清理 {sum(item.purged for item in result)} 条。",
            )
            self._schedule_query()
        elif op == "meta_sync":
            message = (
                f"云端记录版本冲突（当前版本 {result.current_change_seq}），请先同步云端实验。"
                if isinstance(result, MetadataConflict) else "云端实验名称、描述与标签已同步更新。"
            )
            self._set_list_feedback(message)
            if self._net_session_id == self._selected_id():
                self.upload_status.setText(message)
            if self._net_session_id:
                self._request_snapshot(self._net_session_id)
        self._sync_account_badge()

    def login_platform(self) -> None:
        if not self.upload_manager:
            return
        username, password = self.username_edit.text().strip(), self.password_edit.text()
        if not username or not password:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请输入用户名和密码")
            return
        self._run_net_task("login", "正在登录平台…",
                           partial(self.upload_manager.client.login, username, password))

    def logout_platform(self) -> None:
        if self.upload_manager:
            self._run_net_task("logout", "正在登出平台…", self.upload_manager.client.logout)

    def refresh_devices(self) -> None:
        if self.upload_manager:
            self._run_net_task("devices", "正在查询已登记设备…",
                               self.upload_manager.client.list_devices)

    def upload_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or not self.upload_manager or self._upload_session_id is not None:
            return
        if self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台；登录成功后请再次点击“上传到平台”。")
            self.upload_status.setText("尚未登录平台，请先在上方登录（当前选中实验已保留）。")
            self.username_edit.setFocus()
            return
        if self.upload_manager.gate.frozen:
            self.upload_status.setText("采集进行中，暂不可开始上传。")
            return
        sid, ledger, manager = record.session_id, self.ledger, self.upload_manager
        backend = self.backend
        self._upload_session_id = sid

        def start():
            backend.require_saved(sid)
            current = ledger.get_session(sid)
            if current is None:
                raise KeyError(sid)
            return manager.submit_bundle(current)

        self.backend.storage.submit("upload_start", start)
        self.upload_state_pill.set_status("排队中", "warning")
        self.upload_progress_bar.setRange(0, 0)
        self.upload_progress_bar.show()
        self.upload_status.setText("上传任务已排队…")
        self._update_cloud_buttons()

    def open_replay(self) -> None:
        sid = self._selected_id()
        mirror = self._cloud_state.get(sid, {}).get("mirror") or {}
        if self.upload_manager and (experiment_id := mirror.get("experiment_id")) is not None:
            QDesktopServices.openUrl(QUrl(self.upload_manager.replay_url(experiment_id)))

    def sync_cloud(self) -> None:
        if not self.upload_manager or self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台后再同步云端实验。")
            return
        mirror = MirrorSyncClient(self.upload_manager.client, self.ledger)
        self._run_net_task("sync", "正在同步云端实验镜像…", mirror.sync_all)

    def sync_selected_metadata_cloud(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or not self.upload_manager:
            return
        if self.upload_manager.client.access_token is None:
            self.account_toggle.setChecked(True)
            self.account_status.setText("请先登录平台后再同步实验元数据。")
            return
        sid, ledger, client = record.session_id, self.ledger, self.upload_manager.client
        backend = self.backend

        def sync():
            backend.require_saved(sid)
            current = ledger.get_session(sid)
            mirror = ledger.get_cloud_mirror(sid) or {}
            exp_id = mirror.get("experiment_id")
            if current is None or exp_id is None:
                raise ValueError("当前实验尚未关联云端实验 ID")
            description = " | ".join(part for part in (current.task, current.notes) if part)
            tags = [f"{k}:{v}" if v else k for k, v in sorted(current.tags.items())]
            return MirrorSyncClient(client, ledger).update_metadata(
                exp_id, name=current.display_name, description=description, tags=tags,
                expected_change_seq=mirror.get("version"),
            )

        self._run_net_task("meta_sync", "正在同步实验元数据…", sync, sid=sid)

    def remove_session_tag(self, name: str) -> None:
        if (sid := self._selected_id()) and name:
            self.backend.storage.submit("tags", partial(self.backend.tag, sid, name, None))

    def _save_tag(self) -> None:
        sid, name = self._selected_id(), self.tag_name.text().strip()
        if sid and name:
            self.backend.storage.submit(
                "tags", partial(self.backend.tag, sid, name, self.tag_value.text().strip()),
            )

    def open_selected(self) -> None:
        if record := self._selected_record():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(record.bundle_path).parent)))

    def export_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or "export" in self._storage_busy:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "导出实验 ZIP", record.session_id + ".zip", "ZIP (*.zip)",
        )
        if destination:
            self._storage_busy.add("export")
            token, _ = self.backend.storage.submit(
                "export", partial(self.backend.export, record.session_id, destination),
            )
            self._operation_sessions[("export", token)] = record.session_id
            self._set_list_feedback("正在后台导出实验 ZIP…")
            self._update_cloud_buttons()

    def delete_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or "delete" in self._storage_busy:
            return
        answer = QMessageBox.question(
            self, "删除本地实验",
            f"确定永久删除本地实验「{record.display_name}」（{_format_bytes(record.size_bytes)}）"
            f"及其本地 ZIP 文件？\n会话 ID：{record.session_id}\n此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._storage_busy.add("delete")
            self.backend.storage.submit("delete", partial(self.backend.delete, record.session_id))
            self._update_cloud_buttons()

    def _update_gc_config(self) -> None:
        self.config.gc.auto_clean_uploaded_cache = self.auto_uploaded.isChecked()
        self.config.gc.auto_clean_raw_video_days = (
            self.video_days.value() if self.auto_video.isChecked() else None
        )

    def run_cleanup(self) -> None:
        if "gc" in self._storage_busy:
            return
        options = {
            "clean_uploaded_cache": self.cleanup_uploaded.isChecked(),
            "clean_all_raw_videos": self.cleanup_videos.isChecked(),
            "clean_raw_videos_older_than_days": (
                self.video_days.value() if self.auto_video.isChecked() else None
            ),
        }
        if any(options.values()):
            targets = []
            if options["clean_uploaded_cache"]:
                targets.append("已上传缓存 ZIP")
            if options["clean_all_raw_videos"]:
                targets.append("全部原始视频")
            elif options["clean_raw_videos_older_than_days"]:
                targets.append(f"超过 {self.video_days.value()} 天的原始视频")
            if QMessageBox.question(
                self, "确认存储清理",
                "即将清理：" + "、".join(targets) + "。未上传正式实验 ZIP 受保护，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return
        self._flush_pending_metadata_save()
        self._storage_busy.add("gc")
        self.backend.storage.submit(
            "gc", partial(self.backend.cleanup, options, copy.deepcopy(self.config.gc)),
        )
        self._update_cloud_buttons()

    def _update_details_view(self, record: LocalSessionRecord) -> None:
        quality = json.dumps(record.quality, ensure_ascii=False, indent=2, sort_keys=True)
        local_time = format_local_datetime_tooltip(record.created_utc or record.finalized_utc)
        text = (
            f"实验名称 {record.display_name}\n"
            f"会话 {record.session_id}\n"
            f"采集时间 {local_time}\n"
            f"路径 {record.bundle_path}\n"
            f"模式 {record.mode} · 任务 {record.task} · 手 {record.hand_side}\n"
            f"受试者 {record.subject_id or '未填'} · 备注 {record.notes or '无'}\n"
            f"EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS · "
            f"来源 {record.source_kind}\n"
            f"SHA-256 {record.sha256}\n\n质量诊断\n{quality}"
        )
        if text != self._details_text:
            self.details.setPlainText(text)
            self._details_text = text

    def _rebuild_tag_chips(self, record: LocalSessionRecord | None) -> None:
        key = (record.session_id, tuple(sorted(record.tags.items()))) if record else None
        if key == self._tag_chips_key:
            return
        self._tag_chips_key = key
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
        state = self._cloud_state.get(record.session_id, {})
        job, mirror = state.get("job"), state.get("mirror")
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



__all__ = ["ApiError", "SessionManagementPanel"]
