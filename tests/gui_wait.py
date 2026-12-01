"""Wait for observable async GUI conditions while servicing Qt's event queue."""

import time

from PySide6.QtWidgets import QApplication


def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    assert predicate(), "GUI condition did not complete before deadline"


def wait_panel(panel) -> None:
    wait_until(lambda: not panel._discovery_pending and not panel._query_running
               and not panel._snapshot_pending and "usage" not in panel._storage_busy)
