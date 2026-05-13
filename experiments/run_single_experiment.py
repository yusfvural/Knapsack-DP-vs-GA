#!/usr/bin/env python3
"""
Single Experiment Runner
==========================
Run a single experiment with specific N, seed, and solver configuration.

Usage:
    python experiments/run_single_experiment.py --n 100 --seed 42
    python experiments/run_single_experiment.py --n 1000 --no-dp
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import ensure_directories, LOG_FORMAT, LOG_DATE_FORMAT
from src.generators import RandomGenerator
from src.solvers import DPSolver, GASolver
from src.benchmark import ExperimentRunner
from src.benchmark.experiment_runner import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single Knapsack experiment")
    parser.add_argument("--n", type=int, required=True, help="Number of items")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-dp", action="store_true", help="Skip DP solver")
    parser.add_argument("--pop-size", type=int, default=200, help="GA population size")
    parser.add_argument("--generations", type=int, default=500, help="GA max generations")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    ensure_directories()

    logger = logging.getLogger(__name__)
    logger.info(f"Running single experiment: N={args.n}, seed={args.seed}")

    # Setup
    generator = RandomGenerator()
    solvers = []
    if not args.no_dp:
        solvers.append(DPSolver())
    solvers.append(GASolver(
        population_size=args.pop_size,
        max_generations=args.generations,
        seed=args.seed,
    ))

    runner = ExperimentRunner(generator=generator, solvers=solvers)
    config = ExperimentConfig(
        name=f"single_N={args.n}", n=args.n, seed=args.seed,
    )

    result = runner.run(config)

    # Print detailed results
    print("\n" + "=" * 50)
    print("EXPERIMENT RESULTS")
    print("=" * 50)

    for alg_name, solution in result.solutions.items():
        print(f"\n  {alg_name}:")
        print(f"    Value:   {solution.total_value}")
        print(f"    Weight:  {solution.total_weight}")
        print(f"    Items:   {solution.item_count}")
        print(f"    Time:    {solution.execution_time_s:.6f}s")
        print(f"    Memory:  {solution.peak_memory_mb:.4f} MB")
        print(f"    Optimal: {solution.is_optimal}")

    if result.comparison:
        print(f"\n  Comparison:")
        print(f"    Accuracy Gap: {result.comparison['accuracy_gap_pct']:.4f}%")
        print(f"    Speedup:      {result.comparison['speedup_factor']:.2f}x")


if __name__ == "__main__":
    main()
