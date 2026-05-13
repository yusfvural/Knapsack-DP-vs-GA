"""
Genetic Algorithm Solver
==========================
Complete GA solver for the 0/1 Knapsack problem with pluggable operators.

Architecture:
    The GASolver follows the Strategy Pattern for all genetic operators:
    selection, crossover, mutation, and elitism are injected as dependencies,
    allowing any combination to be used without modifying this class.

Algorithm Flow (per generation):
    1. Evaluate fitness of all individuals
    2. Select elites (preserve best)
    3. Select parents via selection strategy
    4. Apply crossover to create offspring
    5. Apply mutation to offspring
    6. Evaluate offspring fitness
    7. Inject elites into new population
    8. Record convergence statistics
    9. Check termination criteria

Termination Criteria:
    - Maximum generations reached
    - Convergence detected (no improvement for K generations)

References:
    - Holland, J.H. (1975). Adaptation in Natural and Artificial Systems.
    - Goldberg, D.E. (1989). Genetic Algorithms in Search,
      Optimization, and Machine Learning.
    - Michalewicz, Z. (1996). Genetic Algorithms + Data Structures
      = Evolution Programs.
"""

from typing import List, Optional, Dict, Any
import logging
import numpy as np

from src.solvers.base_solver import BaseSolver
from src.models.knapsack import KnapsackInstance
from src.models.solution import Solution
from src.ga.chromosome import Chromosome
from src.ga.population import Population
from src.ga.fitness import FitnessEvaluator
from src.ga.selection import SelectionStrategy, TournamentSelection
from src.ga.crossover import CrossoverStrategy, SinglePointCrossover
from src.ga.mutation import MutationStrategy, BitFlipMutation
from src.ga.elitism import ElitismStrategy

logger = logging.getLogger(__name__)


class GASolver(BaseSolver):
    """
    Genetic Algorithm solver for the 0/1 Knapsack problem.

    Provides a highly configurable GA with dependency-injected operators.
    All default operators can be overridden via constructor parameters.

    Attributes:
        population_size:    Number of individuals per generation.
        max_generations:    Maximum number of generations.
        crossover_rate:     Probability of applying crossover (0.0–1.0).
        mutation_rate:      Probability of mutating each gene (0.0–1.0).
        convergence_window: Generations without improvement before early stop.
        seed:               Random seed for reproducibility.
        selection:          Selection strategy instance.
        crossover:          Crossover strategy instance.
        mutation:           Mutation strategy instance.
        elitism:            Elitism strategy instance.
        convergence_history: List of best fitness per generation.

    Example:
        >>> solver = GASolver(population_size=100, max_generations=200)
        >>> solution = solver.solve(instance)
        >>> solution.algorithm
        'GeneticAlgorithm'
    """

    def __init__(
        self,
        population_size: int = 200,
        max_generations: int = 500,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.02,
        convergence_window: int = 50,
        seed: int = 42,
        selection: Optional[SelectionStrategy] = None,
        crossover: Optional[CrossoverStrategy] = None,
        mutation: Optional[MutationStrategy] = None,
        elitism: Optional[ElitismStrategy] = None,
    ):
        """
        Initialize the GA solver with configurable parameters and operators.

        Args:
            population_size:    Number of individuals (default: 200).
            max_generations:    Max generations (default: 500).
            crossover_rate:     Crossover probability (default: 0.85).
            mutation_rate:      Per-gene mutation probability (default: 0.02).
            convergence_window: Early stop window (default: 50).
            seed:               Random seed (default: 42).
            selection:          Selection strategy (default: Tournament(k=5)).
            crossover:          Crossover strategy (default: SinglePoint).
            mutation:           Mutation strategy (default: BitFlip).
            elitism:            Elitism strategy (default: Elitism(k=2)).
        """
        # ---- Parameters ----
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.convergence_window = convergence_window
        self.seed = seed

        # ---- Pluggable operators (defaults if not provided) ----
        self.selection = selection or TournamentSelection(tournament_size=5)
        self.crossover = crossover or SinglePointCrossover()
        self.mutation = mutation or BitFlipMutation()
        self.elitism = elitism or ElitismStrategy(elite_count=2)

        # ---- Tracking ----
        self.convergence_history: List[float] = []
        self.generation_stats: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "GeneticAlgorithm"

    @property
    def short_name(self) -> str:
        return "GA"

    def solve(self, instance: KnapsackInstance) -> Solution:
        """
        Solve the Knapsack instance using the Genetic Algorithm.

        Full algorithm:
            1. Initialize random population
            2. Evaluate initial fitness
            3. For each generation:
                a. Select elites
                b. Select parents
                c. Apply crossover
                d. Apply mutation
                e. Evaluate offspring
                f. Inject elites
                g. Record statistics
                h. Check convergence
            4. Return best solution found

        Args:
            instance: The Knapsack problem instance.

        Returns:
            A Solution with the best value found (is_optimal=False).
        """
        # Reset tracking
        self.convergence_history = []
        self.generation_stats = []

        # Initialize RNG
        rng = np.random.default_rng(self.seed)

        # Create fitness evaluator
        fitness_eval = FitnessEvaluator(instance, penalty_method="death")

        # ---- Step 1: Initialize population ----
        population = Population.initialize_random(
            pop_size=self.population_size,
            chromosome_size=instance.n,
            rng=rng,
        )

        # ---- Step 2: Evaluate initial fitness ----
        fitness_eval.evaluate_population(population.individuals)

        # Track best solution across all generations
        global_best = population.best.copy()
        generations_without_improvement = 0

        logger.info(
            f"GA initialized: pop_size={self.population_size}, "
            f"n={instance.n}, W={instance.capacity}"
        )

        # ---- Step 3: Evolution loop ----
        for gen in range(self.max_generations):
            # 3a: Select elites
            elites = self.elitism.select_elites(population.individuals)

            # 3b: Select parents
            parents = self.selection.select(
                population.individuals,
                k=self.population_size,
                rng=rng,
            )

            # 3c: Apply crossover
            offspring = self._apply_crossover(parents, rng)

            # 3d: Apply mutation
            self._apply_mutation(offspring, rng)

            # 3e: Evaluate offspring fitness
            fitness_eval.evaluate_population(offspring)

            # 3f: Inject elites
            offspring = self.elitism.inject_elites(offspring, elites)

            # Update population
            population.replace(offspring)

            # 3g: Record statistics
            current_best = population.best
            stats = population.get_statistics()
            self.generation_stats.append(stats)
            self.convergence_history.append(stats["best_fitness"])

            # Update global best
            if (current_best.fitness or 0.0) > (global_best.fitness or 0.0):
                global_best = current_best.copy()
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

            # Log progress periodically
            if gen % 50 == 0 or gen == self.max_generations - 1:
                logger.info(
                    f"Gen {gen:4d} | Best: {stats['best_fitness']:.0f} | "
                    f"Avg: {stats['avg_fitness']:.0f} | "
                    f"Std: {stats['std_fitness']:.0f}"
                )

            # 3h: Check convergence (early stopping)
            if generations_without_improvement >= self.convergence_window:
                logger.info(
                    f"Converged at generation {gen} "
                    f"(no improvement for {self.convergence_window} generations)"
                )
                break

        # ---- Step 4: Extract best solution ----
        decoded = fitness_eval.decode(global_best)

        return Solution(
            selected_items=decoded["selected_items"],
            total_value=decoded["total_value"],
            total_weight=decoded["total_weight"],
            is_optimal=False,  # GA is heuristic, not provably optimal
            algorithm=self.name,
            metadata={
                "generations_used": len(self.convergence_history),
                "final_best_fitness": global_best.fitness,
                "convergence_history": self.convergence_history,
                "population_size": self.population_size,
                "crossover_rate": self.crossover_rate,
                "mutation_rate": self.mutation_rate,
                "selection_strategy": self.selection.name,
                "crossover_strategy": self.crossover.name,
                "mutation_strategy": self.mutation.name,
                "elitism": self.elitism.name,
                "seed": self.seed,
            },
        )

    def _apply_crossover(
        self, parents: List[Chromosome], rng: np.random.Generator
    ) -> List[Chromosome]:
        """
        Apply crossover to pairs of parents.

        Parents are paired sequentially: (0,1), (2,3), (4,5), ...
        Each pair undergoes crossover with probability `crossover_rate`.

        Returns:
            List of offspring chromosomes.
        """
        offspring = []

        for i in range(0, len(parents) - 1, 2):
            parent1 = parents[i]
            parent2 = parents[i + 1]

            if rng.random() < self.crossover_rate:
                child1, child2 = self.crossover.crossover(
                    parent1, parent2, rng
                )
            else:
                child1 = parent1.copy()
                child2 = parent2.copy()

            offspring.extend([child1, child2])

        # If odd number of parents, carry the last one over
        if len(parents) % 2 == 1:
            offspring.append(parents[-1].copy())

        return offspring

    def _apply_mutation(
        self, chromosomes: List[Chromosome], rng: np.random.Generator
    ) -> None:
        """
        Apply mutation to all chromosomes in-place.

        Args:
            chromosomes: List of chromosomes to mutate.
            rng:         Random number generator.
        """
        for chrom in chromosomes:
            self.mutation.mutate(chrom, self.mutation_rate, rng)

    def get_config(self) -> Dict[str, Any]:
        """
        Return the complete configuration of this GA solver.

        Useful for experiment logging and reproducibility.
        """
        return {
            "algorithm": self.name,
            "population_size": self.population_size,
            "max_generations": self.max_generations,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "convergence_window": self.convergence_window,
            "seed": self.seed,
            "selection": self.selection.name,
            "crossover": self.crossover.name,
            "mutation": self.mutation.name,
            "elitism": self.elitism.name,
        }
