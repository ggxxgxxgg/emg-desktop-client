"""Offscreen PySide6 GUI smoke tests."""

from __future__ import annotations

import os

from emg_client.__main__ import main
from emg_client.config import AppConfig
from emg_client.gui import run_offscreen_smoke


def test_pyside6_offscreen_window_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    cfg = AppConfig()
    result = run_offscreen_smoke(config=cfg)
    assert "EMG Desktop Acquisition Client" in str(result["window_title"])
    assert result["theme"] == "light"
    assert result["is_visible"] is True


def test_cli_headless_smoke_entrypoint() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    rc = main(["--headless-smoke"])
    assert rc == 0
