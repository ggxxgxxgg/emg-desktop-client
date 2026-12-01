"""Bounded wakeup for the latest frame published in shared memory."""

from multiprocessing.context import BaseContext


class PreviewFrameSignal:
    """Wake the preview reader without waiting for it to acknowledge a frame."""

    def __init__(self, context: BaseContext) -> None:
        self._space = context.Semaphore(1)
        self._ready = context.Semaphore(0)

    def set(self) -> None:
        if self._space.acquire(False):
            self._ready.release()

    def wait(self, timeout: float | None = None) -> bool:
        if not self._ready.acquire(timeout=timeout):
            return False
        # Return the capacity before the reader checks shared memory. Frames
        # published before this point are visible in the same latest-slot read.
        self._space.release()
        return True
