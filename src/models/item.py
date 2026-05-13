"""
Item Domain Model
==================
Represents a single item in the 0/1 Knapsack problem.

Each item has an identifier, a weight (resource cost), and a value (profit).
Items are immutable (frozen dataclass) to ensure data integrity during
algorithm execution.

Mathematical Notation:
    - w_i : weight of item i
    - v_i : value (profit) of item i
    - x_i ∈ {0, 1} : decision variable (include or exclude)
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Item:
    """
    Immutable representation of a Knapsack item.

    Attributes:
        id:     Unique identifier for the item (0-indexed).
        weight: Non-negative integer weight (resource consumption).
        value:  Non-negative integer value (profit/benefit).

    Invariants:
        - weight >= 0
        - value  >= 0
        - id     >= 0

    Example:
        >>> item = Item(id=0, weight=10, value=60)
        >>> item.weight
        10
        >>> item.value
        60
    """

    id: int
    weight: int
    value: int

    def __post_init__(self) -> None:
        """Validate item constraints after initialization."""
        if self.id < 0:
            raise ValueError(f"Item id must be non-negative, got {self.id}")
        if self.weight < 0:
            raise ValueError(f"Item weight must be non-negative, got {self.weight}")
        if self.value < 0:
            raise ValueError(f"Item value must be non-negative, got {self.value}")

    @property
    def density(self) -> float:
        """
        Value-to-weight ratio (value density).

        Used as a greedy heuristic indicator. Items with higher density
        are generally more "efficient" for the knapsack.

        Returns:
            float: value / weight, or infinity if weight is 0.
        """
        if self.weight == 0:
            return float("inf")
        return self.value / self.weight

    def __repr__(self) -> str:
        return f"Item(id={self.id}, w={self.weight}, v={self.value})"
