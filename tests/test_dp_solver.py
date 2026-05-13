"""
Dynamic Programming Solver Tests
====================================
Verifies the correctness of the DP solver against known instances.

Tests:
    - Known small instances with hand-computed optimal solutions
    - Standard mode vs space-optimized mode
    - Edge cases (single item, zero capacity, all items fit)
    - Optimal value correctness
"""

import pytest
from src.models import Item, KnapsackInstance, Solution
from src.solvers import DPSolver


class TestDPSolver:
    """Test suite for DPSolver."""

    def setup_method(self):
        """Create a solver instance for each test."""
        self.solver = DPSolver(space_optimized=False, auto_optimize=False)

    def _make_instance(self, items, capacity):
        """Helper to create a KnapsackInstance from (weight, value) tuples."""
        item_objs = [
            Item(id=i, weight=w, value=v)
            for i, (w, v) in enumerate(items)
        ]
        return KnapsackInstance(items=item_objs, capacity=capacity)

    def test_known_instance_1(self):
        """
        Classic textbook example:
            Items: [(2,3), (3,4), (4,5), (5,6)]
            Capacity: 8
            Optimal: items 1,2 → value=9, weight=7
            Or items 0,2 → value=8, weight=6
            Actually optimal: items 0,1,2 if fits? 2+3+4=9>8, no.
            Best: items 1,3 → 3+5=8, value=4+6=10
        """
        items = [(2, 3), (3, 4), (4, 5), (5, 6)]
        instance = self._make_instance(items, capacity=8)
        solution = self.solver.solve(instance)

        assert solution.is_optimal is True
        assert solution.total_value == 10  # Best possible
        assert solution.total_weight <= 8

    def test_known_instance_2(self):
        """
        Items: [(10,60), (20,100), (30,120)]
        Capacity: 50
        Optimal: items 0,1 → weight=30, value=160
               or items 1,2 → weight=50, value=220 ← this
        """
        items = [(10, 60), (20, 100), (30, 120)]
        instance = self._make_instance(items, capacity=50)
        solution = self.solver.solve(instance)

        assert solution.is_optimal is True
        assert solution.total_value == 220
        assert solution.total_weight <= 50

    def test_single_item_fits(self):
        """Single item that fits in the knapsack."""
        instance = self._make_instance([(5, 10)], capacity=10)
        solution = self.solver.solve(instance)

        assert solution.total_value == 10
        assert solution.total_weight == 5
        assert 0 in solution.selected_items

    def test_single_item_too_heavy(self):
        """Single item that doesn't fit."""
        instance = self._make_instance([(15, 10)], capacity=10)
        solution = self.solver.solve(instance)

        assert solution.total_value == 0
        assert solution.total_weight == 0
        assert len(solution.selected_items) == 0

    def test_all_items_fit(self):
        """All items fit — optimal is to take all."""
        items = [(1, 5), (2, 10), (3, 15)]
        instance = self._make_instance(items, capacity=100)
        solution = self.solver.solve(instance)

        assert solution.total_value == 30
        assert solution.total_weight == 6

    def test_zero_value_items(self):
        """Items with zero value should not be selected."""
        items = [(5, 0), (5, 0), (5, 10)]
        instance = self._make_instance(items, capacity=10)
        solution = self.solver.solve(instance)

        assert solution.total_value == 10
        assert 2 in solution.selected_items

    def test_solution_is_feasible(self):
        """Solution weight must never exceed capacity."""
        from src.generators import RandomGenerator

        generator = RandomGenerator()
        instance = generator.generate(n=50, seed=42)
        solution = self.solver.solve(instance)

        assert solution.total_weight <= instance.capacity

    def test_space_optimized_gives_same_value(self):
        """Space-optimized DP should give the same optimal value."""
        items = [(10, 60), (20, 100), (30, 120)]
        instance = self._make_instance(items, capacity=50)

        std_solver = DPSolver(space_optimized=False, auto_optimize=False)
        opt_solver = DPSolver(space_optimized=True, auto_optimize=False)

        std_sol = std_solver.solve(instance)
        opt_sol = opt_solver.solve(instance)

        assert std_sol.total_value == opt_sol.total_value

    def test_algorithm_name(self):
        """Verify solver identification."""
        assert self.solver.name == "DynamicProgramming"
        assert self.solver.short_name == "DP"
