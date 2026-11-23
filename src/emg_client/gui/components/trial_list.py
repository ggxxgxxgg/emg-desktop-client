"""Trial list with exchange semantics backed by DiscreteTrialPlan."""

from __future__ import annotations

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDrag, QDragEnterEvent, QDragMoveEvent, QDropEvent, QKeyEvent
from PySide6.QtWidgets import QListWidget, QListWidgetItem

from emg_client.vision.discrete_gesture import DiscreteTrialPlan

_TRIAL_ROW_MIME = "application/x-emg-trial-row"


class DraggableTrialListWidget(QListWidget):
    """Exchange two trial positions without relying on the Qt model's insert semantics."""

    order_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._plan: DiscreteTrialPlan | None = None
        self.setAccessibleName("采集试次")
        self.setToolTip("拖动两个试次交换位置。也可用 Alt + ↑ 或 Alt + ↓。")
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setUniformItemSizes(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    @property
    def plan(self) -> DiscreteTrialPlan | None:
        return self._plan

    def set_plan(self, plan: DiscreteTrialPlan | None) -> None:
        self._plan = plan
        self.clear()
        if plan is None:
            return
        for trial in plan:
            row = QListWidgetItem(f"{trial.trial_no:02d}  {trial.gesture_name}")
            row.setData(Qt.ItemDataRole.UserRole, trial.gesture_code)
            if trial.asset_path:
                row.setToolTip(trial.asset_path)
            self.addItem(row)

    def swap_rows(self, source: int, target: int) -> bool:
        if self._plan is None or source == target:
            return False
        if not (0 <= source < len(self._plan) and 0 <= target < len(self._plan)):
            return False
        self._plan.swap_items(source, target)
        self.set_plan(self._plan)
        self.setCurrentRow(target)
        self.order_changed.emit()
        return True

    def startDrag(self, _supported_actions: Qt.DropAction) -> None:
        item = self.currentItem()
        if item is None:
            return
        mime_data = QMimeData()
        mime_data.setData(_TRIAL_ROW_MIME, str(self.currentRow()).encode("ascii"))
        drag = QDrag(self)
        drag.setMimeData(mime_data)
        item_rect = self.visualItemRect(item)
        drag.setPixmap(self.viewport().grab(item_rect))
        drag.exec(Qt.DropAction.MoveAction)
        self.stopAutoScroll()

    def _is_trial_drag(self, event: QDropEvent) -> bool:
        return event.source() is self and event.mimeData().hasFormat(_TRIAL_ROW_MIME)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._is_trial_drag(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if not self._is_trial_drag(event):
            event.ignore()
            return
        position = event.position().toPoint()
        target = self.itemAt(position)
        margin = self.autoScrollMargin()
        if position.y() < margin or position.y() >= self.viewport().height() - margin:
            self.startAutoScroll()
        else:
            self.stopAutoScroll()
        if target is not None:
            self.setCurrentItem(target)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        self.stopAutoScroll()
        if not self._is_trial_drag(event):
            event.ignore()
            return
        source = int(bytes(event.mimeData().data(_TRIAL_ROW_MIME)))
        target = self.row(self.itemAt(event.position().toPoint()))
        if self.swap_rows(source, target):
            event.acceptProposedAction()
        else:
            event.ignore()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.modifiers() == Qt.KeyboardModifier.AltModifier:
            direction = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(event.key())
            if direction is not None and self.swap_rows(
                self.currentRow(), self.currentRow() + direction
            ):
                event.accept()
                return
        super().keyPressEvent(event)
