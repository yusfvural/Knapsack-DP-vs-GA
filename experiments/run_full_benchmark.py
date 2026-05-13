#!/usr/bin/env python3
"""
Full Benchmark Runner
=======================
CLI entry point for running the complete DP vs GA benchmark suite.

Usage:
    python experiments/run_full_benchmark.py
    python experiments/run_full_benchmark.py --trials 3 --sizes 100 1000
    python experiments/run_full_benchmark.py --sizes 100 1000 10000 --seed 42

This script:
    1. Generates experiment configurations
    2. Runs all solvers on all configurations
    3. Computes comparison metrics
    4. Exports results to CSV, JSON, and LaTeX
    5. Generates all publication plots
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    ensure_directories, DATA_DIR, PLOTS_DIR, LOGS_DIR, TABLES_DIR,
    DATASET_SIZES, DEFAULT_TRIAL_COUNT, DEFAULT_RANDOM_SEED,
    GA_POPULATION_SIZE, GA_MAX_GENERATIONS, GA_CROSSOVER_RATE,
    GA_MUTATION_RATE, GA_TOURNAMENT_SIZE, GA_ELITISM_COUNT,
    LOG_FORMAT, LOG_DATE_FORMAT,
)
from src.generators import RandomGenerator
from src.solvers import DPSolver, GASolver
from src.ga import TournamentSelection, SinglePointCrossover, BitFlipMutation, ElitismStrategy
from src.benchmark import ExperimentRunner, MetricsCalculator
from src.benchmark.experiment_runner import ExperimentConfig
from src.exporters import CSVExporter, JSONExporter, LaTeXTableExporter
from src.visualization import (
    RuntimePlotter, MemoryPlotter, ScalabilityPlotter,
    ConvergencePlotter, AccuracyPlotter,
)


def setup_logging() -> None:
    """Configure structured logging."""
    ensure_directories()
    log_file = LOGS_DIR / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.log"

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Knapsack DP vs GA Full Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/run_full_benchmark.py
  python experiments/run_full_benchmark.py --trials 3 --sizes 100 1000
  python experiments/run_full_benchmark.py --sizes 100 1000 10000 --seed 123
        """,
    )

    parser.add_argument(
        "--sizes", nargs="+", type=int, default=DATASET_SIZES,
        help=f"Dataset sizes to benchmark (default: {DATASET_SIZES})",
    )
    parser.add_argument(
        "--trials", type=int, default=DEFAULT_TRIAL_COUNT,
        help=f"Number of trials per size (default: {DEFAULT_TRIAL_COUNT})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_RANDOM_SEED,
        help=f"Base random seed (default: {DEFAULT_RANDOM_SEED})",
    )
    parser.add_argument(
        "--pop-size", type=int, default=GA_POPULATION_SIZE,
        help=f"GA population size (default: {GA_POPULATION_SIZE})",
    )
    parser.add_argument(
        "--generations", type=int, default=GA_MAX_GENERATIONS,
        help=f"GA max generations (default: {GA_MAX_GENERATIONS})",
    )
    parser.add_argument(
        "--no-dp", action="store_true",
        help="Skip DP solver (useful for very large N)",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip plot generation",
    )

    return parser.parse_args()


def aggregate_results(
    results: list, sizes: List[int], trials: int
) -> Dict[str, Any]:
    """
    Aggregate results across trials for each problem size.

    Returns:
        Dictionary mapping each N to aggregated metrics.
    """
    metrics = MetricsCalculator()
    aggregated = {}

    for n in sizes:
        # Filter results for this N
        n_results = [r for r in results if r.config.n == n]

        dp_times = []
        ga_times = []
        dp_values = []
        ga_values = []
        dp_memory = []
        ga_memory = []
        gaps = []

        for r in n_results:
            if "DynamicProgramming" in r.solutions:
                dp_sol = r.solutions["DynamicProgramming"]
                dp_times.append(dp_sol.execution_time_s)
                dp_values.append(dp_sol.total_value)
                dp_memory.append(dp_sol.peak_memory_mb)

            if "GeneticAlgorithm" in r.solutions:
                ga_sol = r.solutions["GeneticAlgorithm"]
                ga_times.append(ga_sol.execution_time_s)
                ga_values.append(ga_sol.total_value)
                ga_memory.append(ga_sol.peak_memory_mb)

            if r.comparison:
                gaps.append(r.comparison.get("accuracy_gap_pct", 0))

        aggregated[n] = {
            "n": n,
            "dp_time": metrics.statistical_summary(dp_times),
            "ga_time": metrics.statistical_summary(ga_times),
            "dp_value": metrics.statistical_summary([float(v) for v in dp_values]),
            "ga_value": metrics.statistical_summary([float(v) for v in ga_values]),
            "dp_memory": metrics.statistical_summary(dp_memory),
            "ga_memory": metrics.statistical_summary(ga_memory),
            "accuracy_gap": metrics.statistical_summary(gaps),
        }

    return aggregated


def generate_all_plots(
    aggregated: Dict[str, Any],
    results: list,
    sizes: List[int],
) -> None:
    """Generate all publication plots."""
    logger = logging.getLogger(__name__)
    logger.info("Generating publication plots...")

    # Extract mean values for plots
    n_values = sizes
    dp_times = [aggregated[n]["dp_time"]["mean"] for n in sizes]
    ga_times = [aggregated[n]["ga_time"]["mean"] for n in sizes]
    dp_memory = [aggregated[n]["dp_memory"]["mean"] for n in sizes]
    ga_memory = [aggregated[n]["ga_memory"]["mean"] for n in sizes]
    gaps = [aggregated[n]["accuracy_gap"]["mean"] for n in sizes]

    # Runtime plots
    rt_plotter = RuntimePlotter(PLOTS_DIR)
    rt_plotter.plot_grouped_bar(n_values, dp_times, ga_times)
    rt_plotter.plot_runtime_lines(n_values, dp_times, ga_times)
    rt_plotter.plot_runtime_log_scale(n_values, dp_times, ga_times)
    logger.info("  [OK] Runtime plots generated")

    # Memory plots
    mem_plotter = MemoryPlotter(PLOTS_DIR)
    mem_plotter.plot_memory_comparison(n_values, dp_memory, ga_memory)
    mem_plotter.plot_memory_growth(n_values, dp_memory, ga_memory)
    logger.info("  [OK] Memory plots generated")

    # Scalability plots
    sc_plotter = ScalabilityPlotter(PLOTS_DIR)
    sc_plotter.plot_scalability(n_values, dp_times, ga_times)
    sc_plotter.plot_combined_scalability(
        n_values, dp_times, ga_times, dp_memory, ga_memory
    )
    logger.info("  [OK] Scalability plots generated")

    # Accuracy plots
    acc_plotter = AccuracyPlotter(PLOTS_DIR)
    acc_plotter.plot_accuracy_gap(n_values, gaps)

    # Box plot from individual trial gaps
    gap_trials = []
    for n in sizes:
        n_results = [r for r in results if r.config.n == n]
        trial_gaps = [
            r.comparison.get("accuracy_gap_pct", 0)
            for r in n_results if r.comparison
        ]
        gap_trials.append(trial_gaps)
    if all(len(g) > 0 for g in gap_trials):
        acc_plotter.plot_accuracy_boxplot(n_values, gap_trials)

    # Value comparison
    dp_values = [int(aggregated[n]["dp_value"]["mean"]) for n in sizes]
    ga_values = [int(aggregated[n]["ga_value"]["mean"]) for n in sizes]
    acc_plotter.plot_value_comparison(n_values, dp_values, ga_values)
    logger.info("  [OK] Accuracy plots generated")

    # Convergence plots (from first trial of each size)
    conv_plotter = ConvergencePlotter(PLOTS_DIR)
    histories = {}
    for n in sizes:
        n_results = [r for r in results if r.config.n == n]
        if n_results and "GeneticAlgorithm" in n_results[0].solutions:
            ga_meta = n_results[0].solutions["GeneticAlgorithm"].metadata
            history = ga_meta.get("convergence_history", [])
            if history:
                histories[f"N={n}"] = history

                # Individual convergence plot
                dp_opt = None
                if "DynamicProgramming" in n_results[0].solutions:
                    dp_opt = n_results[0].solutions["DynamicProgramming"].total_value
                conv_plotter.plot_convergence(
                    history, optimal_value=dp_opt,
                    filename=f"ga_convergence_N{n}"
                )

    if histories:
        conv_plotter.plot_multi_convergence(histories)
    logger.info("  [OK] Convergence plots generated")


def export_all_results(
    aggregated: Dict[str, Any],
    results: list,
    sizes: List[int],
) -> None:
    """Export results in all formats."""
    logger = logging.getLogger(__name__)

    # Prepare comparison data
    comparison_rows = []
    for n in sizes:
        agg = aggregated[n]
        comparison_rows.append({
            "n": n,
            "dp_value": int(agg["dp_value"]["mean"]),
            "ga_value": int(agg["ga_value"]["mean"]),
            "accuracy_gap_pct": round(agg["accuracy_gap"]["mean"], 4),
            "dp_time_s": round(agg["dp_time"]["mean"], 6),
            "ga_time_s": round(agg["ga_time"]["mean"], 6),
            "speedup_factor": round(
                agg["dp_time"]["mean"] / agg["ga_time"]["mean"], 2
            ) if agg["ga_time"]["mean"] > 0 else 0,
            "dp_memory_mb": round(agg["dp_memory"]["mean"], 4),
            "ga_memory_mb": round(agg["ga_memory"]["mean"], 4),
        })

    # CSV export
    csv_exp = CSVExporter()
    csv_exp.export_comparison_table(comparison_rows, DATA_DIR / "comparison")
    logger.info("  [OK] CSV exported")

    # JSON export
    json_exp = JSONExporter()
    all_results_dicts = [r.to_dict() for r in results]
    json_exp.export(all_results_dicts, DATA_DIR / "full_results")
    json_exp.export(comparison_rows, DATA_DIR / "comparison_summary")
    logger.info("  [OK] JSON exported")

    # LaTeX tables
    latex_exp = LaTeXTableExporter()
    latex_exp.export(comparison_rows, TABLES_DIR / "comparison_table")
    latex_exp.export_memory_table(comparison_rows, TABLES_DIR / "memory_table")
    logger.info("  [OK] LaTeX tables exported")


def main() -> None:
    """Main entry point for the full benchmark."""
    args = parse_args()
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("=" * 70)
    logger.info("KNAPSACK DP vs GA - FULL BENCHMARK SUITE")
    logger.info("=" * 70)
    logger.info(f"  Dataset sizes: {args.sizes}")
    logger.info(f"  Trials per size: {args.trials}")
    logger.info(f"  Base seed: {args.seed}")
    logger.info(f"  GA pop size: {args.pop_size}")
    logger.info(f"  GA generations: {args.generations}")
    logger.info(f"  DP enabled: {not args.no_dp}")
    logger.info("=" * 70)

    # ---- Setup components ----
    generator = RandomGenerator()

    solvers = []
    if not args.no_dp:
        solvers.append(DPSolver(auto_optimize=True))

    solvers.append(GASolver(
        population_size=args.pop_size,
        max_generations=args.generations,
        crossover_rate=GA_CROSSOVER_RATE,
        mutation_rate=GA_MUTATION_RATE,
        selection=TournamentSelection(GA_TOURNAMENT_SIZE),
        crossover=SinglePointCrossover(),
        mutation=BitFlipMutation(),
        elitism=ElitismStrategy(GA_ELITISM_COUNT),
    ))

    runner = ExperimentRunner(generator=generator, solvers=solvers)

    # ---- Generate configurations ----
    configs = runner.generate_configs(
        dataset_sizes=args.sizes,
        trials=args.trials,
        base_seed=args.seed,
    )
    logger.info(f"Generated {len(configs)} experiment configurations")

    # ---- Run experiments ----
    results = runner.run_batch(configs)

    # ---- Aggregate results ----
    aggregated = aggregate_results(results, args.sizes, args.trials)

    # ---- Print summary ----
    logger.info("\n" + "=" * 70)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 70)

    for n in args.sizes:
        agg = aggregated[n]
        logger.info(f"\n  N = {n}")
        logger.info(f"    DP Time:  {agg['dp_time']['mean']:.4f}s "
                     f"(±{agg['dp_time']['std']:.4f})")
        logger.info(f"    GA Time:  {agg['ga_time']['mean']:.4f}s "
                     f"(±{agg['ga_time']['std']:.4f})")
        logger.info(f"    DP Value: {agg['dp_value']['mean']:.0f}")
        logger.info(f"    GA Value: {agg['ga_value']['mean']:.0f}")
        logger.info(f"    Gap:      {agg['accuracy_gap']['mean']:.2f}%")
        logger.info(f"    DP Mem:   {agg['dp_memory']['mean']:.2f} MB")
        logger.info(f"    GA Mem:   {agg['ga_memory']['mean']:.2f} MB")

    # ---- Export results ----
    logger.info("\nExporting results...")
    export_all_results(aggregated, results, args.sizes)

    # ---- Generate plots ----
    if not args.no_plots:
        logger.info("\nGenerating plots...")
        try:
            generate_all_plots(aggregated, results, args.sizes)
        except Exception as e:
            logger.warning(f"Plot generation failed: {e}")

    logger.info("\n" + "=" * 70)
    logger.info("BENCHMARK COMPLETE")
    logger.info(f"  Results:  {DATA_DIR}")
    logger.info(f"  Plots:    {PLOTS_DIR}")
    logger.info(f"  Tables:   {TABLES_DIR}")
    logger.info(f"  Logs:     {LOGS_DIR}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
