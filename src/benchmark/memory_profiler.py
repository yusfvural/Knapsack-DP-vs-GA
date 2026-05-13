"""
Memory Usage Profiler
=======================
Context manager for tracking peak memory consumption during
algorithm execution.

Uses Python's built-in `tracemalloc` module, which tracks every
memory allocation made by the Python interpreter. This provides
accurate peak memory measurement without external dependencies.

Usage:
    >>> with MemoryTracker() as mem:
    ...     result = solver.solve(instance)
    >>> print(f"Peak memory: {mem.peak_mb:.2f} MB")

Note:
    - tracemalloc adds ~10% overhead to execution time.
    - Measures only Python heap allocations, not C-level allocations
      from native libraries (NumPy arrays are tracked).
"""

import tracemalloc
from typing import Optional


class MemoryTracker:
    """
    Peak memory usage tracker using tracemalloc.

    Attributes:
        peak_bytes: Peak memory usage in bytes.
        peak_kb:    Peak memory usage in kilobytes.
        peak_mb:    Peak memory usage in megabytes.
        current_mb: Current memory usage in megabytes at exit.
    """

    def __init__(self) -> None:
        self._peak_bytes: int = 0
        self._current_bytes: int = 0
        self._was_tracing: bool = False

    def __enter__(self) -> "MemoryTracker":
        """Start memory tracking."""
        self._was_tracing = tracemalloc.is_tracing()
        if not self._was_tracing:
            tracemalloc.start()
        # Reset peak to measure only within this block
        tracemalloc.reset_peak()
        return self

    def __exit__(self, *args) -> None:
        """Stop tracking and record peak usage."""
        self._current_bytes, self._peak_bytes = tracemalloc.get_traced_memory()
        if not self._was_tracing:
            tracemalloc.stop()

    @property
    def peak_bytes(self) -> int:
        """Peak memory usage in bytes."""
        return self._peak_bytes

    @property
    def peak_kb(self) -> float:
        """Peak memory usage in kilobytes."""
        return self._peak_bytes / 1024

    @property
    def peak_mb(self) -> float:
        """Peak memory usage in megabytes."""
        return self._peak_bytes / (1024 * 1024)

    @property
    def current_mb(self) -> float:
        """Current memory usage at measurement time in megabytes."""
        return self._current_bytes / (1024 * 1024)

    def __repr__(self) -> str:
        return f"MemoryTracker(peak={self.peak_mb:.2f} MB)"
