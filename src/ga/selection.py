"""
Selection Operators
=====================
Implements parent selection strategies for the Genetic Algorithm.

Selection determines which individuals from the current population
are chosen as parents for creating offspring. Good selection pressure
balances exploitation (selecting fit individuals) with exploration
(maintaining diversity).

Implemented strategies:
    1. Tournament Selection — picks the best from a random subset
    2. Roulette Wheel (Fitness Proportionate) — probability ∝ fitness

Design Pattern: Strategy Pattern — all operators share the
SelectionStrategy interface for plug-and-play usage.

References:
    - Goldberg, D.E. & Deb, K. (1991). A comparative analysis
      of selection schemes used in genetic algorithms.
    - Blickle, T. & Thiele, L. (1996). A comparison of selection
      schemes used in evolutionary algorithms.
"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np

from src.ga.chromosome import Chromosome


class SelectionStrategy(ABC):
    """Abstract interface for selection operators."""

    @abstractmethod
    def select(
        self,
        population: List[Chromosome],
        k: int,
        rng: np.random.Generator,
    ) -> List[Chromosome]:
        """
        Select k individuals from the population.

        Args:
            population: List of evaluated chromosomes.
            k:          Number of individuals to select.
            rng:        Random number generator.

        Returns:
            List of k selected chromosomes (copies).
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the selection strategy."""
        pass


class TournamentSelection(SelectionStrategy):
    """
    Tournament Selection.

    Selects parents by running small tournaments: randomly pick
    `tournament_size` individuals, and the fittest wins.

    Advantages:
        - Selection pressure is easily controlled via tournament size.
        - Does not require fitness scaling or sorting.
        - Works well with negative fitness values.

    Args:
        tournament_size: Number of competitors per tournament (default: 5).
    """

    def __init__(self, tournament_size: int = 5):
        if tournament_size < 2:
            raise ValueError(
                f"Tournament size must be >= 2, got {tournament_size}"
            )
        self.tournament_size = tournament_size

    @property
    def name(self) -> str:
        return f"Tournament(k={self.tournament_size})"

    def select(
        self,
        population: List[Chromosome],
        k: int,
        rng: np.random.Generator,
    ) -> List[Chromosome]:
        """
        Run k tournaments, each selecting one winner.

        For each tournament:
            1. Randomly sample `tournament_size` individuals.
            2. Select the one with the highest fitness.
            3. Return a copy of the winner.
        """
        selected = []
        pop_size = len(population)
        t_size = min(self.tournament_size, pop_size)

        for _ in range(k):
            # Random tournament participants
            indices = rng.choice(pop_size, size=t_size, replace=False)
            competitors = [population[i] for i in indices]

            # Winner = highest fitness
            winner = max(competitors, key=lambda c: c.fitness or 0.0)
            selected.append(winner.copy())

        return selected


class RouletteWheelSelection(SelectionStrategy):
    """
    Roulette Wheel (Fitness Proportionate) Selection.

    Each individual's selection probability is proportional to its fitness:
        P(i) = f(i) / Σ f(j)

    Advantages:
        - Classic, well-understood approach.
        - Naturally biases toward fitter individuals.

    Limitations:
        - Sensitive to fitness scaling.
        - Can lead to premature convergence if one individual dominates.
        - Requires non-negative fitness values.
    """

    @property
    def name(self) -> str:
        return "RouletteWheel"

    def select(
        self,
        population: List[Chromosome],
        k: int,
        rng: np.random.Generator,
    ) -> List[Chromosome]:
        """
        Select k individuals with probability proportional to fitness.

        Handles edge case where all fitness values are zero by
        falling back to uniform random selection.
        """
        fitnesses = np.array(
            [c.fitness if c.fitness is not None else 0.0 for c in population],
            dtype=np.float64,
        )

        # Handle all-zero fitness (uniform selection fallback)
        total = fitnesses.sum()
        if total <= 0:
            probabilities = np.ones(len(population)) / len(population)
        else:
            probabilities = fitnesses / total

        indices = rng.choice(
            len(population), size=k, replace=True, p=probabilities
        )

        return [population[i].copy() for i in indices]
