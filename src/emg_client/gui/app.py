"""PySide6 main window skeleton and offscreen smoke verifier (P1 GUI process)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget

from emg_client import __version__
from emg_client.config.models import AppConfig
from emg_client.gui.components import DARK_THEME_QSS, LIGHT_THEME_QSS


class EmgMainWindow(QMainWindow):
    """Minimal P1 main window shell defaulting to clean light theme (DEC-004)."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.setWindowTitle(f"EMG Desktop Acquisition Client v{__version__}")
        self.setMinimumSize(960, 600)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        self.header_label = QLabel(
            f"EMG Desktop Client v{__version__} "
            f"[{self.config.emg.sample_rate_hz}Hz EMG | {self.config.vision.target_fps}Hz Vision]",
            central,
        )
        self.header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.header_label)
        self.setCentralWidget(central)
        self.apply_theme(self.config.gui.theme)

    def apply_theme(self, theme: str) -> None:
        self.config.gui.theme = theme
        qss = DARK_THEME_QSS if theme == "dark" else LIGHT_THEME_QSS
        self.setStyleSheet(qss)


def run_offscreen_smoke(config: AppConfig | None = None) -> dict[str, object]:
    """Create a QApplication and EmgMainWindow, render once, and close cleanly."""
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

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
    app.processEvents()
    if created_app:
        app.quit()
    return snapshot
