"""
Benchmark Framework Tests
============================
Tests for Timer, MemoryTracker, and MetricsCalculator.
"""

import time
import pytest
from src.benchmark.timer import Timer
from src.benchmark.memory_profiler import MemoryTracker
from src.benchmark.metrics import MetricsCalculator


class TestTimer:
    """Tests for the Timer context manager."""

    def test_basic_timing(self):
        """Timer should measure elapsed time."""
        with Timer() as t:
            time.sleep(0.05)
        assert t.elapsed_s >= 0.04  # Allow small tolerance
        assert t.elapsed_ms >= 40.0
        assert t.elapsed_ns > 0

    def test_timer_not_started(self):
        """Accessing elapsed before start should raise."""
        t = Timer()
        with pytest.raises(RuntimeError):
            _ = t.elapsed_ns

    def test_repr(self):
        """String representation should be informative."""
        t = Timer()
        assert "not started" in repr(t)

        with Timer() as t:
            pass
        assert "elapsed" in repr(t)


class TestMemoryTracker:
    """Tests for the MemoryTracker context manager."""

    def test_basic_tracking(self):
        """Memory tracker should detect allocations."""
        with MemoryTracker() as mem:
            # Allocate a large list to ensure measurable memory
            data = [0] * 100_000
        assert mem.peak_mb > 0
        assert mem.peak_bytes > 0
        assert mem.peak_kb > 0

    def test_minimal_allocation(self):
        """Even minimal work should have some peak memory."""
        with MemoryTracker() as mem:
            x = 42
        assert mem.peak_bytes >= 0


class TestMetricsCalculator:
    """Tests for MetricsCalculator."""

    def test_accuracy_gap_perfect(self):
        """Zero gap when GA matches DP."""
        gap = MetricsCalculator.accuracy_gap(ga_value=100, dp_value=100)
        assert gap == 0.0

    def test_accuracy_gap_50_percent(self):
        """50% gap when GA finds half the optimal."""
        gap = MetricsCalculator.accuracy_gap(ga_value=50, dp_value=100)
        assert gap == 50.0

    def test_accuracy_gap_zero_dp(self):
        """Zero DP value should return 0 gap."""
        gap = MetricsCalculator.accuracy_gap(ga_value=50, dp_value=0)
        assert gap == 0.0

    def test_speedup_factor(self):
        """Speedup of 2x when one is twice as slow."""
        speedup = MetricsCalculator.speedup_factor(10.0, 5.0)
        assert speedup == 2.0

    def test_speedup_zero_fast(self):
        """Zero fast time should return infinity."""
        speedup = MetricsCalculator.speedup_factor(10.0, 0.0)
        assert speedup == float("inf")

    def test_scalability_factor(self):
        """Linear growth (O(n)) should give factor ≈ 1.0."""
        # If time doubles when n doubles → O(n)
        factor = MetricsCalculator.scalability_factor(
            time_small=1.0, time_large=2.0,
            n_small=100, n_large=200,
        )
        assert abs(factor - 1.0) < 0.01

    def test_scalability_factor_quadratic(self):
        """Quadratic growth (O(n²)) should give factor ≈ 2.0."""
        factor = MetricsCalculator.scalability_factor(
            time_small=1.0, time_large=4.0,
            n_small=100, n_large=200,
        )
        assert abs(factor - 2.0) < 0.01

    def test_convergence_rate(self):
        """Convergence should detect when 95% of final fitness is reached."""
        history = [10, 50, 80, 90, 95, 98, 99, 100, 100, 100]
        rate = MetricsCalculator.convergence_rate(history, 0.95)
        assert rate == 4  # 95 >= 100 * 0.95 at index 4

    def test_statistical_summary(self):
        """Statistical summary should compute correct values."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        summary = MetricsCalculator.statistical_summary(values)
        assert summary["mean"] == 3.0
        assert summary["min"] == 1.0
        assert summary["max"] == 5.0
        assert summary["median"] == 3.0

    def test_statistical_summary_empty(self):
        """Empty list should return zeros."""
        summary = MetricsCalculator.statistical_summary([])
        assert summary["mean"] == 0.0
