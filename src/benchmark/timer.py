"""
High-Resolution Timer
=======================
Context manager for precise wall-clock timing of algorithm execution.

Uses `time.perf_counter_ns()` for nanosecond resolution, which is
the highest precision timer available in Python's standard library.

Usage:
    >>> with Timer() as t:
    ...     result = solver.solve(instance)
    >>> print(f"Elapsed: {t.elapsed_s:.6f} seconds")

Note:
    - Measures wall-clock time, not CPU time.
    - Includes any I/O and system overhead.
    - For CPU-only measurement, consider `time.process_time()`.
"""

import time
from typing import Optional


class Timer:
    """
    High-resolution wall-clock timer using context manager protocol.

    Attributes:
        elapsed_ns: Elapsed time in nanoseconds.
        elapsed_ms: Elapsed time in milliseconds.
        elapsed_s:  Elapsed time in seconds.
    """

    def __init__(self) -> None:
        self._start_ns: Optional[int] = None
        self._end_ns: Optional[int] = None

    def __enter__(self) -> "Timer":
        """Start the timer."""
        self._start_ns = time.perf_counter_ns()
        return self

    def __exit__(self, *args) -> None:
        """Stop the timer."""
        self._end_ns = time.perf_counter_ns()

    @property
    def elapsed_ns(self) -> int:
        """Elapsed time in nanoseconds."""
        if self._start_ns is None:
            raise RuntimeError("Timer has not been started")
        end = self._end_ns or time.perf_counter_ns()
        return end - self._start_ns

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed_ns / 1_000_000

    @property
    def elapsed_s(self) -> float:
        """Elapsed time in seconds."""
        return self.elapsed_ns / 1_000_000_000

    def __repr__(self) -> str:
        if self._start_ns is None:
            return "Timer(not started)"
        return f"Timer(elapsed={self.elapsed_s:.6f}s)"
