"""Reusable Qt widgets for the workbench control panels."""

from collections.abc import Iterable

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class StatusPill(QLabel):
    def __init__(self, text: str = "", tone: str = "neutral", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setProperty("role", "metric")
        self.setProperty("tone", tone)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_status(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        if self.property("tone") != tone:
            self.setProperty("tone", tone)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()


class MetricBadge(StatusPill):
    def __init__(self, label: str, value: str = "—", parent: QWidget | None = None):
        self.metric_label = label
        super().__init__(f"{label} {value}", parent=parent)

    def set_value(self, value: str, tone: str = "neutral") -> None:
        self.set_status(f"{self.metric_label} {value}", tone)


class CollapsibleSectionCard(QFrame):
    def __init__(
        self, title: str, summary: str = "", *, expanded: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setProperty("role", "surface")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 9)
        layout.setSpacing(8)
        header = QHBoxLayout()
        self.toggle = QToolButton(self)
        self.toggle.setProperty("role", "section")
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.summary = StatusPill(summary, parent=self)
        self.summary.setVisible(bool(summary))
        header.addWidget(self.toggle, 1)
        header.addWidget(self.summary)
        layout.addLayout(header)
        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 0, 2, 2)
        self.body_layout.setSpacing(8)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self.set_expanded)
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        with QSignalBlocker(self.toggle):
            self.toggle.setChecked(expanded)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)

    @property
    def expanded(self) -> bool:
        return self.toggle.isChecked()


class LabeledSliderSpin(QWidget):
    value_changed = Signal(float)

    def __init__(
        self, label: str, minimum: float, maximum: float, value: float, *,
        decimals: int = 0, suffix: str = "", parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._scale = 10**decimals
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setAccessibleName(label)
        if decimals:
            self.spinbox = QDoubleSpinBox(self)
            self.spinbox.setDecimals(decimals)
            self.spinbox.setSingleStep(1 / self._scale)
        else:
            self.spinbox = QSpinBox(self)
        self.spinbox.setSuffix(suffix)
        self.spinbox.setKeyboardTracking(False)
        self.spinbox.setAccessibleName(label)
        caption = QLabel(label, self)
        caption.setBuddy(self.spinbox)
        controls = QHBoxLayout()
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.spinbox)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(caption)
        layout.addLayout(controls)
        self.set_range(minimum, maximum)
        self.set_value(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spinbox.valueChanged.connect(self._from_spinbox)

    def value(self) -> int | float:
        return self.spinbox.value()

    def set_range(self, minimum: float, maximum: float) -> None:
        under = round(minimum * self._scale)
        over = round(maximum * self._scale)
        with QSignalBlocker(self.slider), QSignalBlocker(self.spinbox):
            self.slider.setRange(under, over)
            self.spinbox.setRange(
                self._numeric_value(under), self._numeric_value(over)
            )
            self.slider.setValue(round(self.value() * self._scale))

    def set_value(self, value: float) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spinbox):
            steps = round(value * self._scale)
            self.spinbox.setValue(self._numeric_value(steps))
            self.slider.setValue(round(self.value() * self._scale))

    def _numeric_value(self, steps: int) -> float | int:
        return steps if self._scale == 1 else steps / self._scale

    def _from_slider(self, steps: int) -> None:
        self.spinbox.setValue(self._numeric_value(steps))

    def _from_spinbox(self, value: float) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(value * self._scale))
        self.value_changed.emit(value)


class DeviceSelectorRow(QWidget):
    refresh_requested = Signal()

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.device = QComboBox(self)
        self.device.setAccessibleName(label)
        self.device.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.device.setMinimumContentsLength(12)
        self.refresh = QPushButton("刷新", self)
        self.refresh.setAccessibleName(f"刷新{label}")
        self.refresh.clicked.connect(self.refresh_requested)
        self.status = StatusPill("待选择", parent=self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.device, 1)
        layout.addWidget(self.refresh)
        layout.addWidget(self.status)

    def set_options(self, choices: Iterable[tuple[str, object]], selected: object) -> None:
        with QSignalBlocker(self.device):
            self.device.clear()
            selected_index = -1
            for index, (label, value) in enumerate(choices):
                self.device.addItem(label, value)
                if value == selected:
                    selected_index = index
            self.device.setCurrentIndex(selected_index)
