"""
Solution Domain Model
=======================
Represents the result of solving a Knapsack problem instance.

A Solution contains both the decision (which items were selected) and
associated performance metrics (runtime, memory, optimality status).
This model serves as the standard output contract for all solver
implementations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class Solution:
    """
    Result container for a Knapsack solver execution.

    Attributes:
        selected_items:    List of selected item IDs (indices).
        total_value:       Total value of the selected items.
        total_weight:      Total weight of the selected items.
        is_optimal:        True if the solution is provably optimal (e.g., DP).
        algorithm:         Name of the algorithm that produced this solution.
        execution_time_s:  Wall-clock execution time in seconds.
        peak_memory_mb:    Peak memory usage in megabytes.
        metadata:          Additional algorithm-specific data
                           (e.g., GA convergence history, generations used).

    Example:
        >>> sol = Solution(
        ...     selected_items=[0, 2],
        ...     total_value=180,
        ...     total_weight=40,
        ...     is_optimal=True,
        ...     algorithm="DynamicProgramming"
        ... )
        >>> sol.item_count
        2
    """

    selected_items: List[int]
    total_value: int
    total_weight: int
    is_optimal: bool
    algorithm: str
    execution_time_s: float = 0.0
    peak_memory_mb: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def item_count(self) -> int:
        """Number of items selected in this solution."""
        return len(self.selected_items)

    def accuracy_gap(self, optimal_value: int) -> float:
        """
        Calculate the percentage deviation from the known optimal solution.

        Formula:
            gap = ((optimal - achieved) / optimal) × 100

        Args:
            optimal_value: The proven optimal solution value (from DP).

        Returns:
            Accuracy gap as a percentage (0.0 = perfect, higher = worse).

        Raises:
            ValueError: If optimal_value is zero or negative.
        """
        if optimal_value <= 0:
            raise ValueError(
                f"Optimal value must be positive, got {optimal_value}"
            )
        return ((optimal_value - self.total_value) / optimal_value) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the solution to a dictionary for export.

        Returns:
            Dictionary containing all solution fields.
        """
        return {
            "algorithm": self.algorithm,
            "total_value": self.total_value,
            "total_weight": self.total_weight,
            "item_count": self.item_count,
            "is_optimal": self.is_optimal,
            "execution_time_s": round(self.execution_time_s, 6),
            "peak_memory_mb": round(self.peak_memory_mb, 4),
            "selected_items": self.selected_items,
            "metadata": self.metadata,
        }

    def summary(self) -> str:
        """Generate a human-readable summary string."""
        return (
            f"Solution[{self.algorithm}](\n"
            f"  value={self.total_value}, weight={self.total_weight},\n"
            f"  items={self.item_count}, optimal={self.is_optimal},\n"
            f"  time={self.execution_time_s:.4f}s, "
            f"memory={self.peak_memory_mb:.2f}MB\n"
            f")"
        )

    def __repr__(self) -> str:
        return (
            f"Solution(alg={self.algorithm}, val={self.total_value}, "
            f"wt={self.total_weight}, optimal={self.is_optimal})"
        )
