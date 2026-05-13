"""
Chromosome Representation
===========================
Defines the chromosome encoding for the 0/1 Knapsack Genetic Algorithm.

Encoding: Binary string representation where each gene corresponds to
an item in the knapsack. A gene value of 1 means the item is selected,
and 0 means it is excluded.

    chromosome = [1, 0, 1, 1, 0, ..., 0, 1]
                  ^  ^  ^  ^  ^       ^  ^
                  i₀ i₁ i₂ i₃ i₄    iₙ₋₂ iₙ₋₁

This is the most natural and widely used encoding for the binary
knapsack problem (Goldberg, 1989; Michalewicz, 1996).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Chromosome:
    """
    Binary chromosome for the 0/1 Knapsack problem.

    Attributes:
        genes:   Binary array of length n (0 = exclude, 1 = include).
        fitness: Evaluated fitness value (None if not yet evaluated).

    Example:
        >>> genes = np.array([1, 0, 1, 1, 0])
        >>> chrom = Chromosome(genes=genes)
        >>> chrom.size
        5
    """

    genes: np.ndarray
    fitness: Optional[float] = field(default=None, compare=False)

    @property
    def size(self) -> int:
        """Number of genes (equal to the number of items)."""
        return len(self.genes)

    @property
    def selected_indices(self) -> List[int]:
        """List of item indices where gene == 1 (selected items)."""
        return list(np.where(self.genes == 1)[0])

    @property
    def num_selected(self) -> int:
        """Number of items currently selected."""
        return int(np.sum(self.genes))

    def copy(self) -> Chromosome:
        """Create a deep copy of this chromosome."""
        return Chromosome(
            genes=self.genes.copy(),
            fitness=self.fitness,
        )

    @classmethod
    def random(cls, size: int, rng: np.random.Generator) -> Chromosome:
        """
        Create a random chromosome with uniform random binary genes.

        Args:
            size: Number of genes (number of items).
            rng:  NumPy random generator for reproducibility.

        Returns:
            A new Chromosome with random binary genes.
        """
        genes = rng.integers(0, 2, size=size).astype(np.int8)
        return cls(genes=genes)

    @classmethod
    def from_list(cls, gene_list: List[int]) -> Chromosome:
        """Create a chromosome from a Python list of 0/1 values."""
        return cls(genes=np.array(gene_list, dtype=np.int8))

    def __repr__(self) -> str:
        return (
            f"Chromosome(size={self.size}, selected={self.num_selected}, "
            f"fitness={self.fitness})"
        )
