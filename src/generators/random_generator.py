"""
Random Dataset Generator
==========================
Generates random 0/1 Knapsack problem instances with configurable
parameters and reproducible random seeds.

Items are generated with independently uniformly distributed weights
and values. The knapsack capacity is computed as a fraction of the
total weight to ensure non-trivial problem instances.

This follows the standard random instance generation methodology
used in computational experiments for knapsack problems
(Martello & Toth, 1990; Pisinger, 2005).
"""

from typing import Tuple
import numpy as np

from src.generators.base_generator import BaseGenerator
from src.models.item import Item
from src.models.knapsack import KnapsackInstance


class RandomGenerator(BaseGenerator):
    """
    Generates random Knapsack instances using NumPy's random number generator.

    Uses `numpy.random.Generator` with explicit seeding for full
    reproducibility across platforms and Python versions.

    Typical usage:
        >>> generator = RandomGenerator()
        >>> instance = generator.generate(n=100, seed=42)
        >>> instance.n
        100
        >>> instance2 = generator.generate(n=100, seed=42)
        >>> instance.capacity == instance2.capacity  # Reproducible
        True
    """

    @property
    def name(self) -> str:
        return "RandomGenerator"

    def generate(
        self,
        n: int,
        capacity_ratio: float = 0.5,
        weight_range: Tuple[int, int] = (1, 100),
        value_range: Tuple[int, int] = (1, 100),
        seed: int = 42,
    ) -> KnapsackInstance:
        """
        Generate a random Knapsack instance.

        Algorithm:
            1. Initialize a seeded NumPy RNG.
            2. Sample n weights uniformly from weight_range.
            3. Sample n values uniformly from value_range.
            4. Compute capacity = floor(sum(weights) * capacity_ratio).
            5. Construct and return KnapsackInstance.

        Args:
            n:              Number of items (must be >= 1).
            capacity_ratio: Fraction of total weight for capacity (0.0, 1.0).
            weight_range:   (min_weight, max_weight) inclusive range.
            value_range:    (min_value, max_value) inclusive range.
            seed:           Random seed for reproducibility.

        Returns:
            A KnapsackInstance with n items and computed capacity.

        Raises:
            ValueError: If parameters are out of valid ranges.
        """
        # ---- Input validation ----
        if n < 1:
            raise ValueError(f"Number of items must be >= 1, got {n}")
        if not (0.0 < capacity_ratio < 1.0):
            raise ValueError(
                f"Capacity ratio must be in (0, 1), got {capacity_ratio}"
            )
        if weight_range[0] < 1 or weight_range[0] > weight_range[1]:
            raise ValueError(f"Invalid weight range: {weight_range}")
        if value_range[0] < 1 or value_range[0] > value_range[1]:
            raise ValueError(f"Invalid value range: {value_range}")

        # ---- Generate items ----
        rng = np.random.default_rng(seed)

        weights = rng.integers(
            low=weight_range[0],
            high=weight_range[1] + 1,  # +1 because high is exclusive
            size=n,
        )
        values = rng.integers(
            low=value_range[0],
            high=value_range[1] + 1,
            size=n,
        )

        items = [
            Item(id=i, weight=int(weights[i]), value=int(values[i]))
            for i in range(n)
        ]

        # ---- Compute capacity ----
        total_weight = int(np.sum(weights))
        capacity = int(total_weight * capacity_ratio)

        # ---- Construct instance with metadata ----
        metadata = {
            "generator": self.name,
            "n": n,
            "seed": seed,
            "weight_range": list(weight_range),
            "value_range": list(value_range),
            "capacity_ratio": capacity_ratio,
            "total_weight": total_weight,
            "computed_capacity": capacity,
        }

        return KnapsackInstance(
            items=items,
            capacity=capacity,
            metadata=metadata,
        )
