"""Ordered background work and a detachable Qt notification boundary."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from PySide6.QtCore import QObject, Signal

_LOG = logging.getLogger(__name__)


class TaskSignals(QObject):
    completed = Signal(int, str, object)
    failed = Signal(int, str, object)
    changed = Signal(object)


class TaskMailbox:
    """Workers own this Python object, never the page or its widgets.

    detach() and emit are serialized. Already queued signals are also rejected by
    the receiver's closed flag; deleting the QObject disconnects its named slots.
    """

    def __init__(self, signals: TaskSignals) -> None:
        self._signals: TaskSignals | None = signals
        self._lock = threading.RLock()

    def detach(self) -> None:
        with self._lock:
            self._signals = None

    def emit(self, name: str, *args: Any) -> None:
        with self._lock:
            if self._signals is not None:
                try:
                    getattr(self._signals, name).emit(*args)
                except RuntimeError:
                    self._signals = None  # The owning QWidget was deleted directly.

    def changed(self, session_id: str | None) -> None:
        self.emit("changed", session_id)


class TaskCoordinator:
    """One ordered executor. Shutdown drains accepted writes before its finalizer."""

    def __init__(self, mailbox: TaskMailbox, *, thread_name: str) -> None:
        self.mailbox = mailbox
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name)
        self._next_token = 0
        self._closed = False
        self._futures: set[Future] = set()
        self._lock = threading.RLock()

    def submit(self, operation: str, fn: Callable[[], Any]) -> tuple[int, Future]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Task coordinator is closed")
            self._next_token += 1
            token = self._next_token
            future = self._executor.submit(fn)
            self._futures.add(future)
            mailbox = self.mailbox

            def finished(done: Future) -> None:
                with self._lock:
                    self._futures.discard(done)
                if done.cancelled():
                    return
                try:
                    result = done.result()
                except Exception as exc:
                    _LOG.error("Background %s failed: %s", operation, exc)
                    mailbox.emit("failed", token, operation, exc)
                else:
                    mailbox.emit("completed", token, operation, result)

            future.add_done_callback(finished)
            return token, future

    def shutdown(self, *, cancel_pending: bool = False) -> Future:
        with self._lock:
            self._closed = True
            if cancel_pending:
                for future in tuple(self._futures):
                    future.cancel()
            drained = self._executor.submit(lambda: None)
            self._executor.shutdown(wait=False)
            return drained
