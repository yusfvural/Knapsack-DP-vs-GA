"""
Fitness Evaluation
====================
Evaluates the quality (fitness) of chromosomes against
the Knapsack problem constraints.

Fitness Function Design:
    - Valid solutions (weight ≤ capacity): fitness = total value
    - Invalid solutions (weight > capacity): penalized fitness

Penalty strategies:
    1. Death penalty:  fitness = 0 (infeasible solutions get zero fitness)
    2. Linear penalty:  fitness = value - α × max(0, weight - capacity)

The penalty approach is configurable. Death penalty is stricter but
can lose genetic material; linear penalty allows slight overweight
solutions to contribute to evolution.

Reference:
    Michalewicz, Z. (1996). Genetic Algorithms + Data Structures = Evolution Programs.
"""

from typing import List
import numpy as np

from src.ga.chromosome import Chromosome
from src.models.knapsack import KnapsackInstance


class FitnessEvaluator:
    """
    Evaluates chromosome fitness for the 0/1 Knapsack problem.

    Attributes:
        instance:        The Knapsack problem instance.
        penalty_method:  'death' or 'linear' penalty for constraint violations.
        penalty_factor:  Multiplier for linear penalty (default: 1.0).
    """

    def __init__(
        self,
        instance: KnapsackInstance,
        penalty_method: str = "death",
        penalty_factor: float = 1.0,
    ):
        """
        Initialize the fitness evaluator.

        Args:
            instance:       KnapsackInstance defining items and capacity.
            penalty_method: 'death' (zero fitness) or 'linear' (proportional).
            penalty_factor: Weight of linear penalty term.
        """
        if penalty_method not in ("death", "linear"):
            raise ValueError(
                f"Unknown penalty method: {penalty_method}. "
                f"Use 'death' or 'linear'."
            )

        self.instance = instance
        self.penalty_method = penalty_method
        self.penalty_factor = penalty_factor

        # Pre-compute arrays for vectorized evaluation
        self._weights = np.array(instance.weights, dtype=np.int64)
        self._values = np.array(instance.values, dtype=np.int64)
        self._capacity = instance.capacity

    def evaluate(self, chromosome: Chromosome) -> float:
        """
        Evaluate a single chromosome's fitness.

        Args:
            chromosome: The chromosome to evaluate.

        Returns:
            Fitness value (higher is better).
        """
        total_weight = int(np.dot(chromosome.genes, self._weights))
        total_value = int(np.dot(chromosome.genes, self._values))

        if total_weight <= self._capacity:
            fitness = float(total_value)
        elif self.penalty_method == "death":
            fitness = 0.0
        else:  # linear penalty
            excess = total_weight - self._capacity
            fitness = max(0.0, total_value - self.penalty_factor * excess)

        chromosome.fitness = fitness
        return fitness

    def evaluate_population(self, chromosomes: List[Chromosome]) -> List[float]:
        """
        Evaluate fitness for an entire population (batch).

        Args:
            chromosomes: List of chromosomes to evaluate.

        Returns:
            List of fitness values in the same order.
        """
        return [self.evaluate(c) for c in chromosomes]

    def decode(self, chromosome: Chromosome) -> dict:
        """
        Decode a chromosome into a human-readable solution representation.

        Args:
            chromosome: The chromosome to decode.

        Returns:
            Dictionary with total_value, total_weight, feasible flag.
        """
        total_weight = int(np.dot(chromosome.genes, self._weights))
        total_value = int(np.dot(chromosome.genes, self._values))

        return {
            "total_value": total_value,
            "total_weight": total_weight,
            "feasible": total_weight <= self._capacity,
            "selected_items": chromosome.selected_indices,
            "num_selected": chromosome.num_selected,
        }
