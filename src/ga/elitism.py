"""
Elitism Strategy
==================
Implements elitism for the Genetic Algorithm.

Elitism preserves the top-k fittest individuals from the current
generation, copying them directly into the next generation without
modification. This guarantees that the best solution found so far
is never lost due to stochastic selection, crossover, or mutation.

Elitism is widely regarded as essential for GA convergence:
    "A GA with elitism is guaranteed to converge, while one
     without elitism is not." — De Jong (1975)

References:
    - De Jong, K.A. (1975). Analysis of the behavior of a class
      of genetic adaptive systems.
    - Rudolph, G. (1994). Convergence analysis of canonical
      genetic algorithms. IEEE Trans. on Neural Networks.
"""

from typing import List

from src.ga.chromosome import Chromosome


class ElitismStrategy:
    """
    Preserves the top-k fittest individuals across generations.

    Attributes:
        elite_count: Number of elite individuals to preserve.

    Example:
        >>> elitism = ElitismStrategy(elite_count=2)
        >>> elites = elitism.select_elites(population)
        >>> len(elites)
        2
    """

    def __init__(self, elite_count: int = 2):
        """
        Initialize elitism strategy.

        Args:
            elite_count: Number of best individuals to carry over.
                         Must be >= 0. If 0, elitism is disabled.
        """
        if elite_count < 0:
            raise ValueError(
                f"Elite count must be non-negative, got {elite_count}"
            )
        self.elite_count = elite_count

    def select_elites(self, population: List[Chromosome]) -> List[Chromosome]:
        """
        Select the top-k fittest individuals from the population.

        Returns deep copies to prevent mutation of elite individuals.

        Args:
            population: List of evaluated chromosomes.

        Returns:
            List of k elite chromosome copies, sorted by descending fitness.
        """
        if self.elite_count == 0 or not population:
            return []

        # Sort by fitness (descending) — handle None fitness
        evaluated = [c for c in population if c.fitness is not None]
        sorted_pop = sorted(
            evaluated, key=lambda c: c.fitness, reverse=True  # type: ignore
        )

        # Take top-k and return deep copies
        k = min(self.elite_count, len(sorted_pop))
        return [c.copy() for c in sorted_pop[:k]]

    def inject_elites(
        self,
        new_population: List[Chromosome],
        elites: List[Chromosome],
    ) -> List[Chromosome]:
        """
        Inject elite individuals into the new population.

        Replaces the worst individuals in the new population with elites
        to maintain population size.

        Args:
            new_population: The newly created generation.
            elites:         Elite chromosomes from the previous generation.

        Returns:
            Modified population with elites injected.
        """
        if not elites:
            return new_population

        # Sort new population by fitness (ascending) to find worst
        evaluated = [(i, c) for i, c in enumerate(new_population)
                     if c.fitness is not None]

        if evaluated:
            evaluated.sort(key=lambda x: x[1].fitness)  # type: ignore
            # Replace worst individuals with elites
            for idx, elite in enumerate(elites):
                if idx < len(evaluated):
                    replace_idx = evaluated[idx][0]
                    new_population[replace_idx] = elite
        else:
            # No evaluated individuals — just append elites at the end
            for idx, elite in enumerate(elites):
                if idx < len(new_population):
                    new_population[idx] = elite

        return new_population

    @property
    def name(self) -> str:
        return f"Elitism(k={self.elite_count})"
