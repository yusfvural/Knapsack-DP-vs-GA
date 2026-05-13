"""
Base Dataset Generator
========================
Abstract interface for Knapsack problem instance generators.

All concrete generators must implement the `generate()` method,
ensuring a consistent API across different generation strategies
(random, correlated, benchmark-based, etc.).
"""

from abc import ABC, abstractmethod
from typing import Tuple

from src.models.knapsack import KnapsackInstance


class BaseGenerator(ABC):
    """
    Abstract base class for Knapsack instance generators.

    Subclasses must implement the `generate` method to produce
    KnapsackInstance objects with specific characteristics.

    Design Pattern: Template Method — subclasses define the
    generation strategy while the interface remains uniform.
    """

    @abstractmethod
    def generate(
        self,
        n: int,
        capacity_ratio: float = 0.5,
        weight_range: Tuple[int, int] = (1, 100),
        value_range: Tuple[int, int] = (1, 100),
        seed: int = 42,
    ) -> KnapsackInstance:
        """
        Generate a Knapsack problem instance.

        Args:
            n:              Number of items to generate.
            capacity_ratio: Knapsack capacity as a fraction of total item weight.
                            capacity = floor(sum(weights) * capacity_ratio).
            weight_range:   (min, max) uniform range for item weights.
            value_range:    (min, max) uniform range for item values.
            seed:           Random seed for reproducibility.

        Returns:
            A fully constructed KnapsackInstance.

        Raises:
            ValueError: If parameters are invalid.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this generator."""
        pass
