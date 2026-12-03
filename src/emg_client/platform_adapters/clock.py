"""High-resolution monotonic host time shared by acquisition processes."""

import time


def host_monotonic_ns() -> int:
    """Return one host-wide clock, including QPC on older Windows Python builds."""
    return time.perf_counter_ns()
