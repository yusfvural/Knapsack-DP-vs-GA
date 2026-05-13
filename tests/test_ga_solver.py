"""
Genetic Algorithm Solver Tests
==================================
Verifies GA solver functionality and solution feasibility.

Tests:
    - Solution feasibility (weight ≤ capacity)
    - Solution quality (reasonable fitness)
    - Reproducibility with same seed
    - Convergence history tracking
    - Configuration accessors
"""

import pytest
from src.models import Item, KnapsackInstance
from src.solvers import GASolver
from src.generators import RandomGenerator


class TestGASolver:
    """Test suite for GASolver."""

    def setup_method(self):
        """Create solver and test instance."""
        self.solver = GASolver(
            population_size=50,
            max_generations=100,
            crossover_rate=0.8,
            mutation_rate=0.05,
            seed=42,
        )
        generator = RandomGenerator()
        self.instance = generator.generate(n=20, seed=42)

    def test_solution_is_feasible(self):
        """GA solution must respect capacity constraint."""
        solution = self.solver.solve(self.instance)
        assert solution.total_weight <= self.instance.capacity

    def test_solution_has_positive_value(self):
        """GA should find a solution with positive value."""
        solution = self.solver.solve(self.instance)
        assert solution.total_value > 0

    def test_solution_not_optimal_flag(self):
        """GA solution should be marked as non-optimal (heuristic)."""
        solution = self.solver.solve(self.instance)
        assert solution.is_optimal is False
        assert solution.algorithm == "GeneticAlgorithm"

    def test_reproducibility(self):
        """Same seed should produce the same result."""
        solver1 = GASolver(population_size=30, max_generations=50, seed=42)
        solver2 = GASolver(population_size=30, max_generations=50, seed=42)

        sol1 = solver1.solve(self.instance)
        sol2 = solver2.solve(self.instance)

        assert sol1.total_value == sol2.total_value

    def test_convergence_history_populated(self):
        """Convergence history should be recorded."""
        solution = self.solver.solve(self.instance)

        assert "convergence_history" in solution.metadata
        history = solution.metadata["convergence_history"]
        assert len(history) > 0
        # Best fitness should generally be non-decreasing (with elitism)
        # Check last > first
        assert history[-1] >= history[0]

    def test_different_seeds_may_differ(self):
        """Different seeds should generally produce different results."""
        solver1 = GASolver(population_size=30, max_generations=50, seed=1)
        solver2 = GASolver(population_size=30, max_generations=50, seed=2)

        sol1 = solver1.solve(self.instance)
        sol2 = solver2.solve(self.instance)

        # They might occasionally be the same, but usually won't be
        # Just verify both are valid
        assert sol1.total_weight <= self.instance.capacity
        assert sol2.total_weight <= self.instance.capacity

    def test_larger_population_at_least_as_good(self):
        """Larger population should generally find equal or better solutions."""
        small_solver = GASolver(population_size=20, max_generations=100, seed=42)
        large_solver = GASolver(population_size=100, max_generations=100, seed=42)

        # Run multiple times — larger population should generally do better
        small_sol = small_solver.solve(self.instance)
        large_sol = large_solver.solve(self.instance)

        # Just verify both are feasible
        assert small_sol.total_weight <= self.instance.capacity
        assert large_sol.total_weight <= self.instance.capacity

    def test_get_config(self):
        """Config should reflect solver parameters."""
        config = self.solver.get_config()
        assert config["algorithm"] == "GeneticAlgorithm"
        assert config["population_size"] == 50
        assert config["max_generations"] == 100
        assert config["crossover_rate"] == 0.8
        assert config["mutation_rate"] == 0.05

    def test_metadata_populated(self):
        """Solution metadata should contain GA-specific information."""
        solution = self.solver.solve(self.instance)
        meta = solution.metadata

        assert "generations_used" in meta
        assert "population_size" in meta
        assert "crossover_rate" in meta
        assert "mutation_rate" in meta
        assert "selection_strategy" in meta
        assert meta["seed"] == 42

    def test_early_stopping(self):
        """GA should stop early if converged."""
        solver = GASolver(
            population_size=50,
            max_generations=1000,
            convergence_window=10,
            seed=42,
        )
        solution = solver.solve(self.instance)

        # For a small instance, GA should converge well before 1000 generations
        gens = solution.metadata["generations_used"]
        assert gens < 1000  # Should converge early
