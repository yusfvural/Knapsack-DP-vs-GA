"""
Dynamic Programming Solver
=============================
Exact solver for the 0/1 Knapsack problem using bottom-up tabulation.

Time Complexity:  O(n × W) — pseudo-polynomial
Space Complexity: O(n × W) standard, O(W) with space optimization

The DP approach guarantees an optimal solution by constructing a table
dp[i][w] representing the maximum value achievable using items 0..i-1
with capacity w.

Recurrence Relation:
    dp[i][w] = max(
        dp[i-1][w],                          # exclude item i
        dp[i-1][w - w_i] + v_i               # include item i (if w_i ≤ w)
    )

Base Case:
    dp[0][w] = 0  for all w

This implementation provides two modes:
    1. Standard:        Full table with item backtracking
    2. Space-optimized: Rolling 2-row array (value only, no backtracking)

References:
    - Bellman, R. (1957). Dynamic Programming.
    - Martello, S. & Toth, P. (1990). Knapsack Problems.
"""

from typing import List, Optional
import numpy as np

from src.solvers.base_solver import BaseSolver
from src.models.knapsack import KnapsackInstance
from src.models.solution import Solution
from config.settings import DP_SPACE_OPTIMIZED_THRESHOLD


class DPSolver(BaseSolver):
    """
    Bottom-up Dynamic Programming solver for 0/1 Knapsack.

    Attributes:
        space_optimized:   If True, use O(W) rolling array instead of O(n×W).
        auto_optimize:     If True, automatically switch to space-optimized
                           mode when n exceeds the threshold.

    Example:
        >>> solver = DPSolver()
        >>> solution = solver.solve(instance)
        >>> solution.is_optimal
        True
    """

    def __init__(
        self,
        space_optimized: bool = False,
        auto_optimize: bool = True,
    ):
        """
        Initialize the DP solver.

        Args:
            space_optimized: Force space-optimized mode (no item backtracking).
            auto_optimize:   Automatically enable space optimization for
                             large instances (n > threshold).
        """
        self._space_optimized = space_optimized
        self._auto_optimize = auto_optimize

    @property
    def name(self) -> str:
        return "DynamicProgramming"

    @property
    def short_name(self) -> str:
        return "DP"

    def solve(self, instance: KnapsackInstance) -> Solution:
        """
        Solve the Knapsack instance using Dynamic Programming.

        Automatically selects between standard and space-optimized
        implementations based on problem size.

        Args:
            instance: The Knapsack problem instance.

        Returns:
            An optimal Solution with is_optimal=True.
        """
        n = instance.n
        W = instance.capacity
        weights = instance.weights
        values = instance.values

        # Decide whether to use space optimization
        use_space_opt = self._space_optimized or (
            self._auto_optimize and n > DP_SPACE_OPTIMIZED_THRESHOLD
        )

        if use_space_opt:
            return self._solve_space_optimized(n, W, weights, values)
        else:
            return self._solve_standard(n, W, weights, values)

    def _solve_standard(
        self, n: int, W: int, weights: List[int], values: List[int]
    ) -> Solution:
        """
        Standard DP with full table and item backtracking.

        Constructs an (n+1) × (W+1) table and backtracks to find
        the selected items.

        Space: O(n × W)
        Time:  O(n × W)
        """
        # ---- Build DP table ----
        # dp[i][w] = max value using items 0..i-1 with capacity w
        dp = np.zeros((n + 1, W + 1), dtype=np.int64)

        for i in range(1, n + 1):
            wi = weights[i - 1]
            vi = values[i - 1]
            for w in range(W + 1):
                # Option 1: Don't include item i
                dp[i][w] = dp[i - 1][w]
                # Option 2: Include item i (if it fits)
                if wi <= w and dp[i - 1][w - wi] + vi > dp[i][w]:
                    dp[i][w] = dp[i - 1][w - wi] + vi

        optimal_value = int(dp[n][W])

        # ---- Backtrack to find selected items ----
        selected = self._backtrack(dp, n, W, weights, values)

        total_weight = sum(weights[i] for i in selected)

        return Solution(
            selected_items=sorted(selected),
            total_value=optimal_value,
            total_weight=total_weight,
            is_optimal=True,
            algorithm=self.name,
            metadata={"method": "standard", "table_shape": [n + 1, W + 1]},
        )

    def _solve_space_optimized(
        self, n: int, W: int, weights: List[int], values: List[int]
    ) -> Solution:
        """
        Space-optimized DP using a single 1D array.

        Processes items in reverse weight order to avoid using
        the same item twice (standard 0/1 knapsack trick).

        Space: O(W)
        Time:  O(n × W)

        Note: This variant does NOT support item backtracking —
        only the optimal value is returned. Selected items list
        will be empty.
        """
        dp = np.zeros(W + 1, dtype=np.int64)

        for i in range(n):
            wi = weights[i]
            vi = values[i]
            # Traverse in reverse to prevent using item i more than once
            for w in range(W, wi - 1, -1):
                if dp[w - wi] + vi > dp[w]:
                    dp[w] = dp[w - wi] + vi

        optimal_value = int(dp[W])

        return Solution(
            selected_items=[],  # Cannot backtrack with 1D array
            total_value=optimal_value,
            total_weight=0,  # Unknown without backtracking
            is_optimal=True,
            algorithm=self.name,
            metadata={"method": "space_optimized", "array_size": W + 1},
        )

    @staticmethod
    def _backtrack(
        dp: np.ndarray,
        n: int,
        W: int,
        weights: List[int],
        values: List[int],
    ) -> List[int]:
        """
        Backtrack through the DP table to identify selected items.

        Starting from dp[n][W], traces back to determine which items
        were included in the optimal solution.

        Args:
            dp:      The filled DP table of shape (n+1, W+1).
            n:       Number of items.
            W:       Knapsack capacity.
            weights: List of item weights.
            values:  List of item values.

        Returns:
            List of 0-indexed item IDs that are in the optimal solution.
        """
        selected = []
        w = W

        for i in range(n, 0, -1):
            # If value changed from row i-1 to i, item i was included
            if dp[i][w] != dp[i - 1][w]:
                selected.append(i - 1)  # Convert to 0-indexed
                w -= weights[i - 1]

        return selected
