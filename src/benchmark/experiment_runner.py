"""
Experiment Runner
===================
Orchestrates the full experiment pipeline:
    Generate -> Solve -> Measure -> Record -> Export

This is the central component that ties together all modules:
dataset generators, solvers, benchmarking tools, and exporters.

The ExperimentRunner manages:
    - Multi-configuration experiment batches
    - Multiple independent trial runs
    - Profiled solver execution (time + memory)
    - Result aggregation and comparison
    - Structured logging of all experiment metadata
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime

from src.models.knapsack import KnapsackInstance
from src.models.solution import Solution
from src.solvers.base_solver import BaseSolver
from src.generators.base_generator import BaseGenerator
from src.benchmark.timer import Timer
from src.benchmark.memory_profiler import MemoryTracker
from src.benchmark.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """
    Configuration for a single experiment run.

    Attributes:
        name:           Descriptive name (e.g., "N=1000_trial_3").
        n:              Number of items.
        capacity_ratio: Knapsack capacity as fraction of total weight.
        weight_range:   (min, max) for random item weights.
        value_range:    (min, max) for random item values.
        seed:           Random seed for this specific run.
    """
    name: str
    n: int
    capacity_ratio: float = 0.5
    weight_range: tuple = (1, 100)
    value_range: tuple = (1, 100)
    seed: int = 42


@dataclass
class ExperimentResult:
    """
    Container for results of a single experiment run.

    Stores solutions from all solvers, comparison metrics,
    and experiment metadata.
    """
    config: ExperimentConfig
    instance: KnapsackInstance
    solutions: Dict[str, Solution] = field(default_factory=dict)
    comparison: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for export."""
        return {
            "config": {
                "name": self.config.name,
                "n": self.config.n,
                "seed": self.config.seed,
                "capacity_ratio": self.config.capacity_ratio,
            },
            "instance": {
                "n": self.instance.n,
                "capacity": self.instance.capacity,
                "total_weight": self.instance.total_weight,
            },
            "solutions": {
                name: sol.to_dict() for name, sol in self.solutions.items()
            },
            "comparison": self.comparison,
            "timestamp": self.timestamp,
        }


class ExperimentRunner:
    """
    Orchestrates the complete experiment pipeline.

    Manages:
        - Dataset generation with specified parameters
        - Solver execution with timing and memory profiling
        - Metric computation and comparison
        - Result collection across multiple trials

    Example:
        >>> runner = ExperimentRunner(
        ...     generator=RandomGenerator(),
        ...     solvers=[DPSolver(), GASolver()],
        ... )
        >>> results = runner.run_batch(configs)
    """

    def __init__(
        self,
        generator: BaseGenerator,
        solvers: List[BaseSolver],
        metrics: Optional[MetricsCalculator] = None,
    ):
        """
        Initialize the experiment runner.

        Args:
            generator: Dataset generator instance.
            solvers:   List of solver instances to benchmark.
            metrics:   Metrics calculator (default: creates new instance).
        """
        self.generator = generator
        self.solvers = solvers
        self.metrics = metrics or MetricsCalculator()
        self._results: List[ExperimentResult] = []

    def run(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Execute a single experiment configuration.

        Pipeline:
            1. Generate dataset
            2. Run each solver with profiling
            3. Compute comparison metrics
            4. Package and return results

        Args:
            config: Experiment configuration.

        Returns:
            ExperimentResult with all solutions and metrics.
        """
        logger.info(f"{'='*60}")
        logger.info(f"Running experiment: {config.name}")
        logger.info(f"  N={config.n}, seed={config.seed}")
        logger.info(f"{'='*60}")

        # ---- Step 1: Generate dataset ----
        instance = self.generator.generate(
            n=config.n,
            capacity_ratio=config.capacity_ratio,
            weight_range=config.weight_range,
            value_range=config.value_range,
            seed=config.seed,
        )

        logger.info(
            f"Dataset generated: {instance.n} items, "
            f"capacity={instance.capacity}"
        )

        # ---- Step 2: Run each solver ----
        result = ExperimentResult(config=config, instance=instance)

        for solver in self.solvers:
            logger.info(f"Running solver: {solver.name}")

            try:
                solution = self._run_solver_profiled(solver, instance)
                result.solutions[solver.name] = solution

                logger.info(
                    f"  -> Value={solution.total_value}, "
                    f"Time={solution.execution_time_s:.4f}s, "
                    f"Memory={solution.peak_memory_mb:.2f}MB"
                )

            except MemoryError:
                logger.error(
                    f"  -> {solver.name} ran out of memory for N={config.n}"
                )
                result.solutions[solver.name] = Solution(
                    selected_items=[], total_value=0, total_weight=0,
                    is_optimal=False, algorithm=solver.name,
                    metadata={"error": "MemoryError"},
                )
            except Exception as e:
                logger.error(f"  -> {solver.name} failed: {e}")
                result.solutions[solver.name] = Solution(
                    selected_items=[], total_value=0, total_weight=0,
                    is_optimal=False, algorithm=solver.name,
                    metadata={"error": str(e)},
                )

        # ---- Step 3: Compute comparison metrics ----
        if "DynamicProgramming" in result.solutions and \
           "GeneticAlgorithm" in result.solutions:
            dp_sol = result.solutions["DynamicProgramming"]
            ga_sol = result.solutions["GeneticAlgorithm"]

            if dp_sol.total_value > 0:
                result.comparison = self.metrics.compare_solutions(
                    dp_sol, ga_sol
                )
                logger.info(
                    f"Comparison: Gap={result.comparison['accuracy_gap_pct']:.2f}%, "
                    f"Speedup={result.comparison['speedup_factor']:.1f}x"
                )

        self._results.append(result)
        return result

    def run_batch(
        self, configs: List[ExperimentConfig]
    ) -> List[ExperimentResult]:
        """
        Execute a batch of experiment configurations.

        Args:
            configs: List of experiment configurations.

        Returns:
            List of ExperimentResult objects.
        """
        logger.info(f"Starting batch run: {len(configs)} experiments")
        results = []

        for i, config in enumerate(configs, 1):
            logger.info(f"\n[{i}/{len(configs)}] {config.name}")
            result = self.run(config)
            results.append(result)

        logger.info(f"\nBatch complete: {len(results)} experiments finished")
        return results

    @staticmethod
    def _run_solver_profiled(
        solver: BaseSolver, instance: KnapsackInstance
    ) -> Solution:
        """
        Run a solver with timing and memory profiling.

        Wraps the solver.solve() call in Timer and MemoryTracker
        context managers to measure performance.

        Args:
            solver:   The solver to run.
            instance: The problem instance.

        Returns:
            Solution with execution_time_s and peak_memory_mb populated.
        """
        with Timer() as timer, MemoryTracker() as memory:
            solution = solver.solve(instance)

        solution.execution_time_s = timer.elapsed_s
        solution.peak_memory_mb = memory.peak_mb

        return solution

    def generate_configs(
        self,
        dataset_sizes: List[int],
        trials: int = 5,
        base_seed: int = 42,
        capacity_ratio: float = 0.5,
        weight_range: tuple = (1, 100),
        value_range: tuple = (1, 100),
    ) -> List[ExperimentConfig]:
        """
        Generate a full set of experiment configurations.

        Creates `len(dataset_sizes) × trials` configurations with
        incrementing seeds for each trial.

        Args:
            dataset_sizes:  List of N values (e.g., [100, 1000, 10000]).
            trials:         Number of independent trials per size.
            base_seed:      Starting seed (incremented per trial).
            capacity_ratio: Capacity fraction.
            weight_range:   Item weight range.
            value_range:    Item value range.

        Returns:
            List of ExperimentConfig objects.
        """
        configs = []
        for n in dataset_sizes:
            for trial in range(trials):
                seed = base_seed + trial
                config = ExperimentConfig(
                    name=f"N={n}_trial_{trial + 1}",
                    n=n,
                    capacity_ratio=capacity_ratio,
                    weight_range=weight_range,
                    value_range=value_range,
                    seed=seed,
                )
                configs.append(config)

        return configs

    @property
    def results(self) -> List[ExperimentResult]:
        """All accumulated experiment results."""
        return self._results

    def clear_results(self) -> None:
        """Clear all stored results."""
        self._results = []
