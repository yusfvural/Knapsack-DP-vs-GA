"""
Mutation Operators
====================
Implements mutation strategies for the Genetic Algorithm.

Mutation introduces random perturbations to chromosomes, preventing
premature convergence and maintaining population diversity. It is the
primary mechanism for introducing new genetic material that may not
exist in the current population.

Implemented strategies:
    1. Bit-Flip Mutation — each gene independently flipped with probability p_m

For the binary knapsack encoding, bit-flip is the standard mutation
operator. The mutation rate (p_m) is typically set low (0.01–0.05)
to avoid destroying good solutions.

References:
    - Bäck, T. (1996). Evolutionary Algorithms in Theory and Practice.
    - Eiben, A.E. & Smith, J.E. (2015). Introduction to Evolutionary Computing.
"""

from abc import ABC, abstractmethod
import numpy as np

from src.ga.chromosome import Chromosome


class MutationStrategy(ABC):
    """Abstract interface for mutation operators."""

    @abstractmethod
    def mutate(
        self,
        chromosome: Chromosome,
        mutation_rate: float,
        rng: np.random.Generator,
    ) -> Chromosome:
        """
        Apply mutation to a chromosome.

        Args:
            chromosome:    The chromosome to mutate (will be modified in-place).
            mutation_rate: Probability of mutating each gene.
            rng:           Random number generator.

        Returns:
            The mutated chromosome (same object, modified in-place).
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the mutation strategy."""
        pass


class BitFlipMutation(MutationStrategy):
    """
    Bit-Flip Mutation.

    Each gene in the chromosome is independently flipped (0→1 or 1→0)
    with probability `mutation_rate`.

    Expected number of mutations per chromosome: n × mutation_rate

    Example (mutation_rate=0.2):
        Before: [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
        Flip:   [-, -, -, *, -, -, -, *, -, -]  (* = flipped)
        After:  [1, 0, 1, 0, 0, 0, 1, 1, 1, 0]
    """

    @property
    def name(self) -> str:
        return "BitFlip"

    def mutate(
        self,
        chromosome: Chromosome,
        mutation_rate: float,
        rng: np.random.Generator,
    ) -> Chromosome:
        """
        Apply bit-flip mutation.

        Uses vectorized NumPy operations for efficiency on
        large chromosomes (N=10,000+).
        """
        if mutation_rate <= 0.0:
            return chromosome

        # Generate mutation mask: True where mutation occurs
        mask = rng.random(chromosome.size) < mutation_rate

        # XOR with mask to flip selected bits (0→1, 1→0)
        chromosome.genes = np.bitwise_xor(
            chromosome.genes, mask.astype(np.int8)
        )

        # Invalidate fitness (needs re-evaluation)
        chromosome.fitness = None

        return chromosome
