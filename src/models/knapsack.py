"""
Knapsack Instance Domain Model
================================
Represents a complete 0/1 Knapsack problem instance.

A KnapsackInstance encapsulates a list of items and a knapsack capacity,
forming a self-contained problem definition that can be passed to any solver.

Mathematical Formulation:
    maximize    Σ v_i · x_i     (i = 1..n)
    subject to  Σ w_i · x_i ≤ W
                x_i ∈ {0, 1}

Where:
    - n : number of items
    - W : knapsack capacity
    - v_i, w_i : value and weight of item i
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Any

from src.models.item import Item


@dataclass(frozen=True)
class KnapsackInstance:
    """
    Immutable representation of a 0/1 Knapsack problem instance.

    Attributes:
        items:    List of Item objects available for selection.
        capacity: Maximum weight capacity of the knapsack (W).
        metadata: Optional dictionary for experiment tracking
                  (e.g., seed, generation parameters, dataset name).

    Invariants:
        - capacity >= 0
        - len(items) >= 1
        - All items have unique IDs

    Example:
        >>> items = [Item(0, 10, 60), Item(1, 20, 100), Item(2, 30, 120)]
        >>> instance = KnapsackInstance(items=items, capacity=50)
        >>> instance.n
        3
        >>> instance.total_weight
        60
    """

    items: List[Item]
    capacity: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate instance constraints."""
        if self.capacity < 0:
            raise ValueError(
                f"Knapsack capacity must be non-negative, got {self.capacity}"
            )
        if len(self.items) == 0:
            raise ValueError("Knapsack instance must contain at least one item")

        # Check for unique item IDs
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("All items must have unique IDs")

    @property
    def n(self) -> int:
        """Number of items in the problem instance."""
        return len(self.items)

    @property
    def total_weight(self) -> int:
        """Sum of all item weights (useful for capacity ratio calculations)."""
        return sum(item.weight for item in self.items)

    @property
    def total_value(self) -> int:
        """Sum of all item values (theoretical upper bound)."""
        return sum(item.value for item in self.items)

    @property
    def weights(self) -> List[int]:
        """List of all item weights, ordered by item ID."""
        return [item.weight for item in self.items]

    @property
    def values(self) -> List[int]:
        """List of all item values, ordered by item ID."""
        return [item.value for item in self.items]

    def get_item_by_id(self, item_id: int) -> Item:
        """
        Retrieve an item by its unique identifier.

        Args:
            item_id: The unique ID of the desired item.

        Returns:
            The Item with the matching ID.

        Raises:
            KeyError: If no item with the given ID exists.
        """
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(f"No item found with id={item_id}")

    def summary(self) -> str:
        """
        Generate a human-readable summary of the instance.

        Returns:
            Formatted string with key instance statistics.
        """
        return (
            f"KnapsackInstance(\n"
            f"  n={self.n},\n"
            f"  capacity={self.capacity},\n"
            f"  total_weight={self.total_weight},\n"
            f"  total_value={self.total_value},\n"
            f"  capacity_ratio={self.capacity / self.total_weight:.4f},\n"
            f"  metadata={self.metadata}\n"
            f")"
        )

    def __repr__(self) -> str:
        return f"KnapsackInstance(n={self.n}, W={self.capacity})"
