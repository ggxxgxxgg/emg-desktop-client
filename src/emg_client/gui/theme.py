"""Theme tokens shared by the workbench, controls, and monitor widgets."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QWidget

_PALETTES = {
    "light": {
        "canvas": "#F6F8FA", "surface": "#FFFFFF", "inset": "#F8FAFC",
        "border": "#D6DEE8", "text": "#17253A", "muted": "#475970",
        "accent": "#225D79", "selected": "#E2F0F5", "focus": "#217290",
        "positive": "#166534", "positive_bg": "#DCFCE7",
        "warning": "#92400E", "warning_bg": "#FFF1DA",
        "danger": "#B91C1C", "danger_bg": "#FEE2E2",
        "mock": "#4338CA", "mock_bg": "#EDE9FE",
    },
    "dark": {
        "canvas": "#111923", "surface": "#192431", "inset": "#131E2B",
        "border": "#38495E", "text": "#E7EEF7", "muted": "#A9BACF",
        "accent": "#225D79", "selected": "#243F51", "focus": "#78BCD6",
        "positive": "#86EFAC", "positive_bg": "#173B31",
        "warning": "#FCD38A", "warning_bg": "#42331D",
        "danger": "#FCA5A5", "danger_bg": "#49272C",
        "mock": "#C7BFFF", "mock_bg": "#322A58",
    },
}


def _stylesheet(tokens: dict[str, str]) -> str:
    rules = f"""
    QWidget {{ color: {tokens['text']}; font-size: 13px; }}
    QMainWindow, QWidget#workspace {{ background: {tokens['canvas']}; }}
    QFrame[role="surface"], QFrame#workbenchHeader, QFrame#navigation {{
        background: {tokens['surface']}; border: 1px solid {tokens['border']}; border-radius: 6px;
    }}
    QFrame#workbenchHeader, QFrame#navigation {{ border-radius: 0; }}
    QLabel[role="muted"] {{ color: {tokens['muted']}; }}
    QLabel[role="danger"] {{ color: {tokens['danger']}; }}
    QLabel[role="heading"] {{ font-size: 18px; font-weight: 700; }}
    QLabel[role="monitorTitle"] {{ font-size: 15px; font-weight: 650; }}
    QLabel[role="metric"] {{
        padding: 3px 8px; border-radius: 8px; background: {tokens['selected']};
        color: {tokens['text']}; font-size: 12px;
    }}
    QFrame[role="inset"] {{ background: {tokens['inset']}; border: 1px solid {tokens['border']}; }}
    QPushButton, QToolButton {{
        background: {tokens['surface']}; border: 1px solid {tokens['border']}; border-radius: 4px;
        min-height: 24px; padding: 3px 8px;
    }}
    QPushButton:hover, QToolButton:hover, QPushButton:checked {{
        background: {tokens['selected']};
    }}
    QPushButton[role="accent"] {{
        background: {tokens['accent']}; color: white;
        border-color: {tokens['accent']}; font-weight: 650;
    }}
    QPushButton[role="accent"]:hover {{ background: #276F8D; }}
    QPushButton:disabled, QToolButton:disabled {{
        background: {tokens['inset']}; color: {tokens['muted']}; border-color: {tokens['border']};
    }}
    QToolButton[role="section"] {{
        font-weight: 650; border-color: transparent; text-align: left;
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {{
        background: {tokens['inset']}; border: 1px solid {tokens['border']}; border-radius: 4px;
        min-height: 25px; padding: 2px 5px; selection-background-color: {tokens['selected']};
        selection-color: {tokens['text']};
    }}
    QComboBox QAbstractItemView {{
        background: {tokens['surface']}; color: {tokens['text']};
        selection-background-color: {tokens['selected']}; selection-color: {tokens['text']};
    }}
    QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus, QListWidget:focus {{
        border-color: {tokens['focus']};
    }}
    QScrollArea {{ background: transparent; border: 0; }}
    QSplitter::handle {{ background: {tokens['border']}; }}
    QSplitter::handle:hover {{ background: {tokens['focus']}; }}
    QDialog {{ background: {tokens['surface']}; }}
    """
    for tone in ("positive", "warning", "danger", "mock"):
        rules += (
            f'QLabel[role="metric"][tone="{tone}"] {{'
            f'color: {tokens[tone]}; background: {tokens[tone + "_bg"]}; }}\n'
        )
    return rules


LIGHT_THEME_QSS = _stylesheet(_PALETTES["light"])
DARK_THEME_QSS = _stylesheet(_PALETTES["dark"])


def apply_widget_theme(widget: QWidget, theme: str) -> None:
    tokens = _PALETTES[theme]
    palette = QPalette()
    for role, token in (
        (QPalette.ColorRole.Window, "canvas"),
        (QPalette.ColorRole.Base, "inset"),
        (QPalette.ColorRole.Button, "surface"),
        (QPalette.ColorRole.WindowText, "text"),
        (QPalette.ColorRole.ButtonText, "text"),
        (QPalette.ColorRole.Text, "text"),
        (QPalette.ColorRole.Highlight, "selected"),
        (QPalette.ColorRole.HighlightedText, "text"),
    ):
        palette.setColor(role, QColor(tokens[token]))
    widget.setPalette(palette)
    widget.setStyleSheet(DARK_THEME_QSS if theme == "dark" else LIGHT_THEME_QSS)
