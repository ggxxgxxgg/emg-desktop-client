"""Local experiment ledger and storage management page (S012)."""

from __future__ import annotations

import json
from concurrent.futures import Future
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from emg_client.cloud.auth_client import ApiError
from emg_client.cloud.mirror_sync import MirrorSyncClient
from emg_client.cloud.upload_worker import CloudUploadManager, UploadFrozen
from emg_client.config.models import AppConfig
from emg_client.storage.garbage_collector import StorageGarbageCollector
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger


def _format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    amount = float(max(0, value))
    for unit in units:
        if amount < 1024.0 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    return "0 B"


class SessionManagementPanel(QWidget):
    """Manage finalized local bundles without touching acquisition workers."""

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
        self.gc = StorageGarbageCollector(config.data_root_dir, config.gc)
        self.upload_manager = upload_manager
        self._cloud_future: Future | None = None
        self._cloud_action = ""
        self._records: dict[str, LocalSessionRecord] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        self.upload_help = QLabel(
            "上传顺序：① 在右侧登录平台  →  ② 点击表格中的一行  →  "
            "③ 点击“上传到平台”，等待完成  →  ④ 点击“打开平台回放”。\n"
            "多份数据请逐行上传。受试者和标签可暂不填写；上传不需要启动采集。"
        )
        self.upload_help.setWordWrap(True)
        root.addWidget(self.upload_help)

        filters = QGroupBox("筛选实验")
        filter_layout = QGridLayout(filters)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索会话 ID、受试者或任务")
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
        filter_layout.addWidget(QLabel("关键词"), 0, 0)
        filter_layout.addWidget(self.search, 0, 1, 1, 3)
        filter_layout.addWidget(QLabel("模式"), 1, 0)
        filter_layout.addWidget(self.mode_filter, 1, 1)
        filter_layout.addWidget(QLabel("上传"), 1, 2)
        filter_layout.addWidget(self.upload_filter, 1, 3)
        filter_layout.addWidget(QLabel("质量"), 2, 0)
        filter_layout.addWidget(self.quality_filter, 2, 1)
        filter_layout.addWidget(self.refresh_button, 2, 3)
        root.addWidget(filters)

        self.table = QTableWidget(0, 7)
        self.table.setMinimumHeight(120)
        self.table.setHorizontalHeaderLabels(
            ("时间", "会话", "模式", "受试者", "质量", "大小", "上传")
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._show_selected)
        root.addWidget(self.table, 1)

        lower = QHBoxLayout()
        details_box = QGroupBox("实验详情与质量诊断")
        details_layout = QVBoxLayout(details_box)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(150)
        details_layout.addWidget(self.details)
        tag_form = QFormLayout()
        self.tag_name = QLineEdit()
        self.tag_name.setPlaceholderText("例如 task_group")
        self.tag_value = QLineEdit()
        self.tag_value.setPlaceholderText("例如 baseline")
        self.save_tag_button = QPushButton("保存标签")
        self.save_tag_button.clicked.connect(self._save_tag)
        tag_form.addRow("标签名", self.tag_name)
        tag_form.addRow("标签值", self.tag_value)
        tag_form.addRow("", self.save_tag_button)
        details_layout.addLayout(tag_form)
        lower.addWidget(details_box, 3)

        actions_box = QGroupBox("本地文件")
        actions = QVBoxLayout(actions_box)
        self.open_button = QPushButton("打开所在目录")
        self.open_button.clicked.connect(self.open_selected)
        self.export_button = QPushButton("导出 ZIP")
        self.export_button.clicked.connect(self.export_selected)
        self.delete_button = QPushButton("删除本地实验")
        self.delete_button.setProperty("role", "danger")
        self.delete_button.clicked.connect(self.delete_selected)
        self.upload_button = QPushButton("上传到平台")
        self.upload_button.clicked.connect(self.upload_selected)
        self.replay_button = QPushButton("打开平台回放")
        self.replay_button.clicked.connect(self.open_replay)
        self.sync_button = QPushButton("同步云端实验")
        self.sync_button.clicked.connect(self.sync_cloud)
        for button in (self.open_button, self.export_button, self.delete_button):
            actions.addWidget(button)
        actions.addWidget(self.upload_button)
        actions.addWidget(self.replay_button)
        actions.addWidget(self.sync_button)
        account = QGroupBox("平台账号")
        account_layout = QFormLayout(account)
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("用户名")
        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText("密码")
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.login_button = QPushButton("登录")
        self.login_button.clicked.connect(self.login_platform)
        self.logout_button = QPushButton("登出")
        self.logout_button.clicked.connect(self.logout_platform)
        self.devices_button = QPushButton("刷新设备")
        self.devices_button.clicked.connect(self.refresh_devices)
        self.account_status = QLabel("未登录")
        self.account_status.setWordWrap(True)
        account_layout.addRow("用户名", self.username_edit)
        account_layout.addRow("密码", self.password_edit)
        account_layout.addRow(self.login_button, self.logout_button)
        account_layout.addRow(self.devices_button)
        account_layout.addRow(self.account_status)
        actions.addWidget(account)
        self.cloud_poll = QTimer(self)
        self.cloud_poll.setInterval(100)
        self.cloud_poll.timeout.connect(self._poll_cloud_action)
        self._update_cloud_buttons()
        actions.addStretch(1)
        lower.addWidget(actions_box, 1)
        root.addLayout(lower)

        storage_box = QGroupBox("存储配额与垃圾回收")
        storage_layout = QGridLayout(storage_box)
        self.storage_summary = QLabel("尚未扫描存储")
        self.storage_summary.setWordWrap(True)
        self.quota_bar = QProgressBar()
        self.quota_bar.setRange(0, 100)
        self.quota_bar.setTextVisible(True)
        self.cleanup_uploaded = QCheckBox("清理已上传 ZIP 缓存")
        self.cleanup_videos = QCheckBox("清理原始视频")
        self.auto_uploaded = QCheckBox("启动时自动清理已上传 ZIP")
        self.auto_uploaded.setChecked(self.config.gc.auto_clean_uploaded_cache)
        self.auto_video = QCheckBox("按保留天数自动清理原始视频")
        self.auto_video.setChecked(self.config.gc.auto_clean_raw_video_days is not None)
        self.video_days = QSpinBox()
        self.video_days.setRange(1, 3650)
        self.video_days.setValue(self.config.gc.auto_clean_raw_video_days or 30)
        self.cleanup_button = QPushButton("立即执行清理")
        self.cleanup_button.clicked.connect(self.run_cleanup)
        self.auto_uploaded.toggled.connect(self._update_gc_config)
        self.auto_video.toggled.connect(self._update_gc_config)
        self.video_days.valueChanged.connect(self._update_gc_config)
        storage_layout.addWidget(self.storage_summary, 0, 0, 1, 4)
        storage_layout.addWidget(self.quota_bar, 1, 0, 1, 4)
        storage_layout.addWidget(self.cleanup_uploaded, 2, 0)
        storage_layout.addWidget(self.cleanup_videos, 2, 1)
        storage_layout.addWidget(self.auto_uploaded, 3, 0, 1, 2)
        storage_layout.addWidget(self.auto_video, 3, 2)
        storage_layout.addWidget(self.video_days, 3, 3)
        storage_layout.addWidget(self.cleanup_button, 4, 3)
        root.addWidget(storage_box)
        self._set_action_state(False)
        for control in (self.mode_filter, self.upload_filter, self.quality_filter):
            control.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)

    def _set_action_state(self, enabled: bool) -> None:
        buttons = (
            self.open_button, self.export_button, self.delete_button, self.save_tag_button,
            self.upload_button, self.replay_button, self.sync_button,
        )
        for button in buttons:
            button.setEnabled(enabled)
        self._update_cloud_buttons()

    def _update_cloud_buttons(self) -> None:
        available = self.upload_manager is not None
        if hasattr(self, "upload_button"):
            self.upload_button.setEnabled(available and bool(self._selected_record()))
            self.replay_button.setEnabled(available and bool(self._selected_record()))
            self.sync_button.setEnabled(available)

    def _selected_id(self) -> str | None:
        selected = self.table.selectedItems()
        if not selected:
            return None
        return str(selected[0].data(Qt.ItemDataRole.UserRole))

    def _selected_record(self) -> LocalSessionRecord | None:
        session_id = self._selected_id()
        return self._records.get(session_id) if session_id else None

    def refresh(self) -> None:
        self.ledger.discover_bundles()
        records = self.ledger.list_sessions(
            search=self.search.text(),
            mode=self.mode_filter.currentData(),
            uploaded=self.upload_filter.currentData(),
            quality_state=self.quality_filter.currentData(),
        )
        self._records = {record.session_id: record for record in records}
        self.table.setRowCount(0)
        for record in records:
            row = self.table.rowCount()
            self.table.insertRow(row)
            values = (
                record.created_utc or record.finalized_utc or "未知",
                record.session_id,
                "离散" if record.mode == "discrete" else "连续",
                record.subject_id or "—",
                record.quality_state,
                _format_bytes(record.size_bytes),
                "已上传" if record.uploaded else "未上传",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setData(Qt.ItemDataRole.UserRole, record.session_id)
                self.table.setItem(row, column, item)
        if records:
            self.table.selectRow(0)
        self._show_selected()
        self._refresh_usage()

    def _refresh_usage(self) -> None:
        usage = self.gc.inspect_usage()
        percent = min(100, int(round(usage.usage_ratio * 100)))
        self.quota_bar.setValue(percent)
        self.quota_bar.setFormat(
            f"{percent}% · {_format_bytes(usage.total_used_bytes)} / "
            f"{_format_bytes(usage.quota_bytes)}"
        )
        self.storage_summary.setText(
            f"未上传正式包 {usage.unuploaded_zip_count} 个，"
            f"已上传缓存 {usage.uploaded_cache_zip_count} 个，"
            f"原始视频 {_format_bytes(usage.raw_video_bytes)}，"
            f"可用磁盘 {_format_bytes(usage.disk_free_bytes)}"
            + ("。已超过配额。" if usage.quota_exceeded else "")
        )

    def _show_selected(self) -> None:
        record = self._selected_record()
        self._set_action_state(record is not None)
        if record is None:
            self.details.clear()
            self.tag_name.clear()
            self.tag_value.clear()
            return
        quality = json.dumps(record.quality, ensure_ascii=False, indent=2, sort_keys=True)
        self.details.setPlainText(
            f"会话 {record.session_id}\n"
            f"模式 {record.mode} · 任务 {record.task} · 手 {record.hand_side}\n"
            f"EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS · "
            f"来源 {record.source_kind}\n"
            f"SHA-256 {record.sha256}\n\n质量诊断\n{quality}"
        )
        if record.tags:
            name, value = next(iter(record.tags.items()))
            self.tag_name.setText(name)
            self.tag_value.setText(value)
        else:
            self.tag_name.clear()
            self.tag_value.clear()

    def login_platform(self) -> None:
        if self.upload_manager is None:
            return
        username = self.username_edit.text().strip()
        password = self.password_edit.text()
        if not username or not password:
            self.account_status.setText("请输入用户名和密码")
            return
        try:
            tokens = self.upload_manager.client.login(username, password)
        except (ApiError, OSError, ValueError) as exc:
            self.account_status.setText(f"登录失败：{exc}")
            return
        self.account_status.setText(f"已登录，令牌有效期 {tokens.expires_in}s")

    def logout_platform(self) -> None:
        if self.upload_manager is None:
            return
        self.upload_manager.client.logout()
        self.account_status.setText("已登出")

    def refresh_devices(self) -> None:
        if self.upload_manager is None:
            return
        try:
            devices = self.upload_manager.client.list_devices()
        except ApiError as exc:
            self.account_status.setText(f"设备列表失败：{exc}")
            return
        current = next((item for item in devices if item.get("isCurrent")), None)
        self.account_status.setText(
            f"设备 {len(devices)} 个" + (f"，当前 {current.get('deviceLabel')}" if current else "")
        )

    def upload_selected(self) -> None:
        record = self._selected_record()
        if record is None or self.upload_manager is None:
            return
        if self.upload_manager.client.access_token is None:
            self.account_status.setText("请先登录平台")
            return
        try:
            self._cloud_future = self.upload_manager.submit_bundle(record)
        except (UploadFrozen, OSError, ValueError) as exc:
            self.account_status.setText(f"上传暂不可用：{exc}")
            return
        self._cloud_action = "upload"
        self.account_status.setText("上传任务已排队")
        self.cloud_poll.start()

    def open_replay(self) -> None:
        record = self._selected_record()
        if record is None or self.upload_manager is None:
            return
        mirror = self.ledger.get_cloud_mirror(record.session_id)
        experiment_id = mirror.get("experiment_id") if mirror else None
        if experiment_id is None:
            self.account_status.setText("尚未获得平台实验 ID")
            return
        QDesktopServices.openUrl(QUrl(self.upload_manager.replay_url(experiment_id)))

    def sync_cloud(self) -> None:
        if self.upload_manager is None or self.upload_manager.client.access_token is None:
            self.account_status.setText("请先登录平台")
            return
        try:
            results = MirrorSyncClient(self.upload_manager.client, self.ledger).sync_all()
        except ApiError as exc:
            self.account_status.setText(f"同步失败：{exc}")
            return
        applied = sum(item.applied for item in results)
        purged = sum(item.purged for item in results)
        self.account_status.setText(f"同步完成，更新 {applied} 个，清理 {purged} 个")

    def _poll_cloud_action(self) -> None:
        if self._cloud_future is None or not self._cloud_future.done():
            return
        self.cloud_poll.stop()
        future, self._cloud_future = self._cloud_future, None
        try:
            result = future.result()
        except Exception as exc:
            self.account_status.setText(f"上传失败：{exc}")
            return
        self.account_status.setText(f"上传完成，平台实验 {result.experiment_id or '处理中'}")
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
            self.ledger.export_bundle(record.session_id, destination)
            self.storage_summary.setText(f"已导出至 {destination}")

    def delete_selected(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        answer = QMessageBox.question(
            self, "删除本地实验", f"删除 {record.session_id} 及其 ZIP？此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.ledger.delete_session(record.session_id)
        self.session_deleted.emit(record.session_id)
        self.refresh()

    def _update_gc_config(self) -> None:
        self.config.gc.auto_clean_uploaded_cache = self.auto_uploaded.isChecked()
        self.config.gc.auto_clean_raw_video_days = (
            self.video_days.value() if self.auto_video.isChecked() else None
        )
        self.gc.update_config(self.config.gc)

    def run_cleanup(self) -> None:
        result = self.gc.run_one_click_cleanup(
            clean_uploaded_cache=self.cleanup_uploaded.isChecked(),
            clean_all_raw_videos=self.cleanup_videos.isChecked(),
            clean_raw_videos_older_than_days=(
                self.video_days.value() if self.auto_video.isChecked() else None
            ),
        )
        self.refresh()
        self.storage_summary.setText(
            f"已释放 {_format_bytes(result.total_freed_bytes)}。"
            f"保护未上传正式包 {len(result.protected_unuploaded_zip_paths)} 个。"
        )


__all__ = ["SessionManagementPanel"]
