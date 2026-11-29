"""Check native widget lifetime and the actual interpreter exit status."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("mounted", [False, True], ids=["standalone-panel", "workbench"])
def test_collection_surfaces_are_released_with_their_owner(tmp_path: Path, mounted: bool) -> None:
    script = tmp_path / "check_widget_lifetime.py"
    script.write_text('''
import sys
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid
from emg_client.config.models import AppConfig, DiscreteCollectionConfig
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.panels.collection import CollectionTaskPanel

app = QApplication([])
if sys.argv[1] == 'mounted':
    owner = EmgMainWindow(AppConfig(data_root_dir=sys.argv[2]))
    panel = owner.task_panel
    owner.show()
    app.processEvents()
    assert panel.task_bar.isVisible()
    owner.open_drawer_section('motion')
    app.processEvents()
    assert panel.motion_section.isVisible()
    owner.cloud_upload_manager.shutdown()
else:
    owner = panel = CollectionTaskPanel(DiscreteCollectionConfig())
surfaces = (panel.task_bar, panel.motion_section)
owner.close()
owner.deleteLater()
QCoreApplication.sendPostedEvents(owner, QEvent.Type.DeferredDelete)
assert not isValid(owner)
assert not any(isValid(widget) for widget in surfaces), 'collection surfaces outlived owner'
assert not QApplication.topLevelWidgets(), 'widgets left for interpreter shutdown'
print('WIDGETS_RELEASED', flush=True)
''', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script), "mounted" if mounted else "standalone", str(tmp_path)],
        env={
            **os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONFAULTHANDLER": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WIDGETS_RELEASED" in result.stdout
    assert "shared QObject was deleted directly" not in result.stderr


def test_unmounted_collection_panel_interpreter_exit(tmp_path: Path) -> None:
    # Reproduce the old S015 test lifetime: only close(), then let Python exit.
    # A success marker alone misses a subsequent crash in PySide's atexit cleanup.
    script = tmp_path / "check_interpreter_exit.py"
    script.write_text('''
from PySide6.QtWidgets import QApplication
from emg_client.config.models import DiscreteCollectionConfig
from emg_client.gui.panels.collection import CollectionTaskPanel

def use_panel():
    panel = CollectionTaskPanel(DiscreteCollectionConfig())
    panel.motion_mode.setCurrentIndex(panel.motion_mode.findData('whole_hand'))
    panel.sub_mode.setCurrentIndex(panel.sub_mode.findData('fixed_window'))
    panel.set_active(True)
    panel.close()

app = QApplication([])
use_panel()
print('PANEL_RETURNED', flush=True)
''', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)],
        env={
            **os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONFAULTHANDLER": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PANEL_RETURNED" in result.stdout
    assert "shared QObject was deleted directly" not in result.stderr
