"""
Metrics Calculator
====================
Computes derived performance metrics from raw experiment results.

Metrics Computed:
    - Accuracy Gap:       Percentage deviation from optimal solution
    - Speedup Factor:     Runtime ratio between algorithms
    - Scalability Factor: Runtime growth ratio between problem sizes
    - Convergence Rate:   Generations to reach X% of final fitness
    - Statistical Summary: Mean, std, min, max across trials
"""

from typing import List, Dict, Any, Optional
import numpy as np

from src.models.solution import Solution


class MetricsCalculator:
    """
    Computes performance comparison metrics between algorithm solutions.

    All methods are stateless and can be used as utility functions.
    """

    @staticmethod
    def accuracy_gap(ga_value: int, dp_value: int) -> float:
        """
        Calculate accuracy gap between GA and DP solutions.

        Formula:
            gap = ((dp_value - ga_value) / dp_value) × 100

        Args:
            ga_value: Value achieved by Genetic Algorithm.
            dp_value: Optimal value from Dynamic Programming.

        Returns:
            Accuracy gap as percentage (0.0 = perfect match).
        """
        if dp_value <= 0:
            return 0.0
        return ((dp_value - ga_value) / dp_value) * 100.0

    @staticmethod
    def speedup_factor(time_slow: float, time_fast: float) -> float:
        """
        Calculate speedup factor.

        Formula:
            speedup = time_slow / time_fast

        A speedup > 1 means time_fast is faster.

        Args:
            time_slow: Runtime of the slower algorithm (seconds).
            time_fast: Runtime of the faster algorithm (seconds).

        Returns:
            Speedup ratio (e.g., 10.5x means 10.5 times faster).
        """
        if time_fast <= 0:
            return float("inf")
        return time_slow / time_fast

    @staticmethod
    def scalability_factor(
        time_small: float, time_large: float,
        n_small: int, n_large: int,
    ) -> float:
        """
        Estimate empirical time complexity growth rate.

        For O(n^k), the scalability factor approximates k:
            k ≈ log(time_large / time_small) / log(n_large / n_small)

        Args:
            time_small: Runtime on smaller problem size.
            time_large: Runtime on larger problem size.
            n_small:    Smaller problem size.
            n_large:    Larger problem size.

        Returns:
            Estimated growth exponent k.
        """
        if time_small <= 0 or n_small <= 0:
            return 0.0
        time_ratio = time_large / time_small
        size_ratio = n_large / n_small
        if time_ratio <= 0 or size_ratio <= 1:
            return 0.0
        return np.log(time_ratio) / np.log(size_ratio)

    @staticmethod
    def convergence_rate(
        history: List[float], threshold_pct: float = 0.95
    ) -> int:
        """
        Calculate the generation at which GA reaches a percentage
        of its final best fitness.

        Args:
            history:       List of best fitness values per generation.
            threshold_pct: Fraction of final fitness to consider
                           "converged" (default: 95%).

        Returns:
            Generation number at which threshold is reached.
            Returns len(history) if never reached.
        """
        if not history:
            return 0

        final_fitness = history[-1]
        if final_fitness <= 0:
            return len(history)

        target = final_fitness * threshold_pct
        for gen, fitness in enumerate(history):
            if fitness >= target:
                return gen

        return len(history)

    @staticmethod
    def statistical_summary(values: List[float]) -> Dict[str, float]:
        """
        Compute descriptive statistics across multiple trials.

        Args:
            values: List of measured values (e.g., runtimes from 5 trials).

        Returns:
            Dictionary with mean, std, min, max, median.
        """
        if not values:
            return {
                "mean": 0.0, "std": 0.0,
                "min": 0.0, "max": 0.0, "median": 0.0,
            }
        arr = np.array(values)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
        }

    @staticmethod
    def compare_solutions(
        dp_solution: Solution,
        ga_solution: Solution,
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive comparison between DP and GA solutions.

        Args:
            dp_solution: The DP (exact) solution.
            ga_solution: The GA (heuristic) solution.

        Returns:
            Dictionary with all comparison metrics.
        """
        gap = MetricsCalculator.accuracy_gap(
            ga_solution.total_value, dp_solution.total_value
        )
        speedup = MetricsCalculator.speedup_factor(
            dp_solution.execution_time_s, ga_solution.execution_time_s
        )

        return {
            "dp_value": dp_solution.total_value,
            "ga_value": ga_solution.total_value,
            "accuracy_gap_pct": round(gap, 4),
            "dp_time_s": round(dp_solution.execution_time_s, 6),
            "ga_time_s": round(ga_solution.execution_time_s, 6),
            "speedup_factor": round(speedup, 2),
            "dp_memory_mb": round(dp_solution.peak_memory_mb, 4),
            "ga_memory_mb": round(ga_solution.peak_memory_mb, 4),
            "dp_items_selected": dp_solution.item_count,
            "ga_items_selected": ga_solution.item_count,
        }
