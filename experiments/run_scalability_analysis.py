#!/usr/bin/env python3
"""
Scalability Analysis Runner
==============================
Specialized experiment runner focused on scalability analysis.

Tests increasingly large N values to identify the DP breakpoint
and measure GA scaling behavior.

Usage:
    python experiments/run_scalability_analysis.py
    python experiments/run_scalability_analysis.py --max-n 50000
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    ensure_directories, PLOTS_DIR, DATA_DIR,
    LOG_FORMAT, LOG_DATE_FORMAT,
)
from src.generators import RandomGenerator
from src.solvers import DPSolver, GASolver
from src.benchmark import ExperimentRunner
from src.benchmark.experiment_runner import ExperimentConfig
from src.visualization import ScalabilityPlotter, RuntimePlotter
from src.exporters import CSVExporter


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalability Analysis")
    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=[50, 100, 250, 500, 1000, 2500, 5000, 10000],
        help="N values to test",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--skip-dp-above", type=int, default=10000,
        help="Skip DP for N above this value",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    ensure_directories()
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("SCALABILITY ANALYSIS")
    logger.info(f"  Sizes: {args.sizes}")
    logger.info(f"  Skip DP above N={args.skip_dp_above}")
    logger.info("=" * 60)

    generator = RandomGenerator()
    dp_solver = DPSolver(auto_optimize=True)
    ga_solver = GASolver(seed=args.seed)

    dp_times, ga_times = [], []
    dp_memory, ga_memory = [], []
    tested_sizes = []

    for n in args.sizes:
        logger.info(f"\n--- N = {n} ---")

        instance = generator.generate(n=n, seed=args.seed)

        # GA always runs
        solvers = [ga_solver]
        if n <= args.skip_dp_above:
            solvers.insert(0, dp_solver)

        runner = ExperimentRunner(generator=generator, solvers=solvers)
        config = ExperimentConfig(name=f"scale_N={n}", n=n, seed=args.seed)
        result = runner.run(config)

        tested_sizes.append(n)

        if "DynamicProgramming" in result.solutions:
            dp_sol = result.solutions["DynamicProgramming"]
            dp_times.append(dp_sol.execution_time_s)
            dp_memory.append(dp_sol.peak_memory_mb)
        else:
            dp_times.append(None)
            dp_memory.append(None)

        ga_sol = result.solutions["GeneticAlgorithm"]
        ga_times.append(ga_sol.execution_time_s)
        ga_memory.append(ga_sol.peak_memory_mb)

    # ---- Generate scalability plots ----
    # Filter only sizes where DP was also run
    valid_sizes = [s for i, s in enumerate(tested_sizes) if dp_times[i] is not None]
    valid_dp_times = [t for t in dp_times if t is not None]
    valid_ga_times = [ga_times[i] for i, t in enumerate(dp_times) if t is not None]
    valid_dp_mem = [m for m in dp_memory if m is not None]
    valid_ga_mem = [ga_memory[i] for i, m in enumerate(dp_memory) if m is not None]

    if valid_sizes:
        sc_plotter = ScalabilityPlotter(PLOTS_DIR)
        sc_plotter.plot_scalability(valid_sizes, valid_dp_times, valid_ga_times,
                                     filename="scalability_detailed")
        sc_plotter.plot_combined_scalability(
            valid_sizes, valid_dp_times, valid_ga_times,
            valid_dp_mem, valid_ga_mem,
            filename="combined_scalability_detailed",
        )

        rt_plotter = RuntimePlotter(PLOTS_DIR)
        rt_plotter.plot_runtime_log_scale(
            valid_sizes, valid_dp_times, valid_ga_times,
            filename="scalability_log_detailed",
        )

    logger.info("\n" + "=" * 60)
    logger.info("SCALABILITY ANALYSIS COMPLETE")
    logger.info("=" * 60)

    # Print summary table
    print(f"\n{'N':>8} | {'DP Time':>12} | {'GA Time':>12} | {'Speedup':>8}")
    print("-" * 50)
    for i, n in enumerate(tested_sizes):
        dp_t = f"{dp_times[i]:.4f}s" if dp_times[i] is not None else "SKIPPED"
        ga_t = f"{ga_times[i]:.4f}s"
        if dp_times[i] is not None:
            speedup = f"{dp_times[i] / ga_times[i]:.1f}x"
        else:
            speedup = "—"
        print(f"{n:>8} | {dp_t:>12} | {ga_t:>12} | {speedup:>8}")


if __name__ == "__main__":
    main()
