"""
Crossover Operators
=====================
Implements recombination strategies for the Genetic Algorithm.

Crossover combines genetic material from two parent chromosomes
to produce offspring, enabling the search to explore new regions
of the solution space by mixing good building blocks.

Implemented strategies:
    1. Single-Point Crossover — one random cut point
    2. Uniform Crossover — each gene independently from either parent

References:
    - De Jong, K.A. (1975). Analysis of the behavior of a class
      of genetic adaptive systems.
    - Syswerda, G. (1989). Uniform crossover in genetic algorithms.
"""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

from src.ga.chromosome import Chromosome


class CrossoverStrategy(ABC):
    """Abstract interface for crossover operators."""

    @abstractmethod
    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> Tuple[Chromosome, Chromosome]:
        """
        Perform crossover between two parents to produce two offspring.

        Args:
            parent1: First parent chromosome.
            parent2: Second parent chromosome.
            rng:     Random number generator.

        Returns:
            Tuple of two offspring chromosomes.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the crossover strategy."""
        pass


class SinglePointCrossover(CrossoverStrategy):
    """
    Single-Point Crossover.

    A random crossover point is selected. Genes before the point
    come from parent 1, genes after come from parent 2 (and vice versa).

    Example (point=3):
        Parent 1: [1, 0, 1, | 1, 0, 0]
        Parent 2: [0, 1, 0, | 0, 1, 1]
        Child 1:  [1, 0, 1, | 0, 1, 1]
        Child 2:  [0, 1, 0, | 1, 0, 0]
    """

    @property
    def name(self) -> str:
        return "SinglePoint"

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> Tuple[Chromosome, Chromosome]:
        """
        Perform single-point crossover.

        The crossover point is chosen uniformly from [1, n-1] to ensure
        both parents contribute at least one gene.
        """
        n = parent1.size
        if n < 2:
            return parent1.copy(), parent2.copy()

        # Random crossover point (between 1 and n-1)
        point = int(rng.integers(1, n))

        child1_genes = np.concatenate([
            parent1.genes[:point],
            parent2.genes[point:],
        ])
        child2_genes = np.concatenate([
            parent2.genes[:point],
            parent1.genes[point:],
        ])

        return (
            Chromosome(genes=child1_genes),
            Chromosome(genes=child2_genes),
        )


class UniformCrossover(CrossoverStrategy):
    """
    Uniform Crossover.

    Each gene position is independently assigned from either parent
    with probability `swap_probability` (default: 0.5).

    This operator provides higher mixing than single-point crossover
    and is less sensitive to gene ordering.

    Args:
        swap_probability: Probability of taking gene from parent 2
                          instead of parent 1 (default: 0.5).
    """

    def __init__(self, swap_probability: float = 0.5):
        if not (0.0 < swap_probability < 1.0):
            raise ValueError(
                f"Swap probability must be in (0, 1), got {swap_probability}"
            )
        self.swap_probability = swap_probability

    @property
    def name(self) -> str:
        return f"Uniform(p={self.swap_probability})"

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> Tuple[Chromosome, Chromosome]:
        """
        Perform uniform crossover.

        A binary mask is generated; where mask[i]=1, genes are swapped
        between parents.
        """
        n = parent1.size
        mask = rng.random(n) < self.swap_probability

        child1_genes = np.where(mask, parent2.genes, parent1.genes)
        child2_genes = np.where(mask, parent1.genes, parent2.genes)

        return (
            Chromosome(genes=child1_genes.copy()),
            Chromosome(genes=child2_genes.copy()),
        )
