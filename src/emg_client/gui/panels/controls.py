"""Shared helpers for typed choices in control panels."""

from collections.abc import Iterable

from PySide6.QtWidgets import QComboBox


def combo(label: str, options: Iterable[tuple[str, object]], value: object) -> QComboBox:
    control = QComboBox()
    control.setAccessibleName(label)
    selected_index = -1
    for index, (text, data) in enumerate(options):
        control.addItem(text, data)
        if data == value:
            selected_index = index
    control.setCurrentIndex(selected_index)
    return control
