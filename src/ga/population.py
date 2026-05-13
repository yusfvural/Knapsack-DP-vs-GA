"""
Population Management
=======================
Manages a collection of chromosomes with population-level operations
such as initialization, statistics tracking, and individual access.

The population serves as the primary data structure for the GA,
maintaining the current generation of candidate solutions.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from src.ga.chromosome import Chromosome


class Population:
    """
    Population of chromosomes for the Genetic Algorithm.

    Maintains a list of individuals and provides utility methods
    for accessing the best/worst individuals and computing statistics.

    Attributes:
        individuals: List of Chromosome objects.
        generation:  Current generation number.
    """

    def __init__(
        self,
        individuals: Optional[List[Chromosome]] = None,
        generation: int = 0,
    ):
        """
        Initialize population.

        Args:
            individuals: Pre-existing chromosomes (or None for empty).
            generation:  Current generation counter.
        """
        self.individuals: List[Chromosome] = individuals or []
        self.generation = generation

    @property
    def size(self) -> int:
        """Number of individuals in the population."""
        return len(self.individuals)

    @property
    def best(self) -> Chromosome:
        """
        Individual with the highest fitness.

        Raises:
            ValueError: If population is empty or no fitness evaluated.
        """
        if not self.individuals:
            raise ValueError("Population is empty")
        evaluated = [c for c in self.individuals if c.fitness is not None]
        if not evaluated:
            raise ValueError("No individuals have been evaluated")
        return max(evaluated, key=lambda c: c.fitness)  # type: ignore

    @property
    def worst(self) -> Chromosome:
        """Individual with the lowest fitness."""
        if not self.individuals:
            raise ValueError("Population is empty")
        evaluated = [c for c in self.individuals if c.fitness is not None]
        if not evaluated:
            raise ValueError("No individuals have been evaluated")
        return min(evaluated, key=lambda c: c.fitness)  # type: ignore

    @property
    def average_fitness(self) -> float:
        """Mean fitness across all evaluated individuals."""
        evaluated = [c.fitness for c in self.individuals if c.fitness is not None]
        if not evaluated:
            return 0.0
        return float(np.mean(evaluated))

    @property
    def fitness_std(self) -> float:
        """Standard deviation of fitness values."""
        evaluated = [c.fitness for c in self.individuals if c.fitness is not None]
        if not evaluated:
            return 0.0
        return float(np.std(evaluated))

    @property
    def diversity(self) -> float:
        """
        Population diversity measured as average Hamming distance
        between all pairs of individuals.

        Returns a value in [0, 1] where 1 means maximum diversity.
        """
        if self.size < 2:
            return 0.0

        genes_matrix = np.array([c.genes for c in self.individuals])
        n_pairs = 0
        total_distance = 0.0
        n_genes = genes_matrix.shape[1]

        for i in range(self.size):
            for j in range(i + 1, self.size):
                hamming = np.sum(genes_matrix[i] != genes_matrix[j])
                total_distance += hamming / n_genes
                n_pairs += 1

        return total_distance / n_pairs if n_pairs > 0 else 0.0

    @classmethod
    def initialize_random(
        cls,
        pop_size: int,
        chromosome_size: int,
        rng: np.random.Generator,
    ) -> Population:
        """
        Create a random initial population.

        Args:
            pop_size:         Number of individuals to create.
            chromosome_size:  Number of genes per chromosome (= n items).
            rng:              Seeded random generator.

        Returns:
            A new Population with randomly initialized chromosomes.
        """
        individuals = [
            Chromosome.random(chromosome_size, rng)
            for _ in range(pop_size)
        ]
        return cls(individuals=individuals, generation=0)

    def add(self, chromosome: Chromosome) -> None:
        """Add a chromosome to the population."""
        self.individuals.append(chromosome)

    def replace(self, new_individuals: List[Chromosome]) -> None:
        """Replace all individuals with a new set."""
        self.individuals = new_individuals
        self.generation += 1

    def get_statistics(self) -> dict:
        """
        Compute and return population statistics.

        Returns:
            Dictionary with best, worst, average, std fitness and diversity.
        """
        evaluated = [c.fitness for c in self.individuals if c.fitness is not None]
        if not evaluated:
            return {
                "generation": self.generation,
                "best_fitness": 0.0,
                "worst_fitness": 0.0,
                "avg_fitness": 0.0,
                "std_fitness": 0.0,
                "population_size": self.size,
            }

        return {
            "generation": self.generation,
            "best_fitness": float(max(evaluated)),
            "worst_fitness": float(min(evaluated)),
            "avg_fitness": float(np.mean(evaluated)),
            "std_fitness": float(np.std(evaluated)),
            "population_size": self.size,
        }

    def __repr__(self) -> str:
        return (
            f"Population(size={self.size}, gen={self.generation}, "
            f"avg_fitness={self.average_fitness:.2f})"
        )
