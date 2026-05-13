# Experiment Guide

## Overview

This guide explains how to run experiments, customize parameters, and interpret results.

---

## Experiment Types

### 1. Single Experiment

Tests one specific configuration:

```bash
python experiments/run_single_experiment.py --n 100 --seed 42
python experiments/run_single_experiment.py --n 1000 --seed 42 --no-dp
python experiments/run_single_experiment.py --n 500 --pop-size 300 --generations 1000
```

### 2. Full Benchmark

Runs the complete comparison suite with multiple trials:

```bash
# Default: N=100,1000,10000 × 5 trials
python experiments/run_full_benchmark.py

# Custom sizes and trials
python experiments/run_full_benchmark.py --sizes 100 500 1000 5000 --trials 3

# Skip DP (for very large N)
python experiments/run_full_benchmark.py --sizes 10000 50000 --no-dp --trials 5
```

### 3. Scalability Analysis

Tests progressively larger N to find the DP breakpoint:

```bash
python experiments/run_scalability_analysis.py
python experiments/run_scalability_analysis.py --sizes 50 100 500 1000 5000 10000
python experiments/run_scalability_analysis.py --skip-dp-above 5000
```

---

## Configuration

### Via Command Line

All experiment scripts accept CLI arguments. Use `--help` for options:

```bash
python experiments/run_full_benchmark.py --help
```

### Via YAML

Edit `config/experiment_configs.yaml` for persistent configuration changes.

### Via Python Constants

Edit `config/settings.py` for global defaults.

---

## Interpreting Results

### CSV Output (`results/data/`)

- `comparison.csv` — Summary table with one row per N
- `full_results.json` — Complete data for all trials

### Plots (`results/plots/`)

| Plot | What it Shows |
|---|---|
| `runtime_bar_comparison.png` | Side-by-side runtime bars |
| `runtime_log_scale.png` | Log-scale runtime growth |
| `memory_comparison.png` | Peak memory usage comparison |
| `scalability_analysis.png` | Log-log plot for complexity estimation |
| `combined_scalability.png` | Runtime + memory side-by-side |
| `accuracy_gap.png` | GA deviation from optimal |
| `accuracy_gap_boxplot.png` | Gap distribution across trials |
| `ga_convergence_N*.png` | GA fitness evolution per N |
| `ga_multi_convergence.png` | All N convergence curves overlaid |

### LaTeX Tables (`results/tables/`)

Copy-paste directly into your IEEE paper:
- `comparison_table.tex`
- `memory_table.tex`

---

## Reproducibility

All experiments use seeded random number generators:

- Base seed is set via `--seed` (default: 42)
- Each trial increments: seed, seed+1, seed+2, ...
- NumPy's `default_rng(seed)` ensures cross-platform reproducibility

To reproduce a specific result, use the same seed and parameters.

---

## Troubleshooting

### DP runs out of memory for large N

The DP table size is O(N × W). For N=10,000 with large weights, this can exceed RAM.

**Solutions:**
- Use `--no-dp` to skip DP for large instances
- The solver automatically switches to space-optimized mode for N > 5000
- Reduce weight_range to decrease W

### GA takes too long

**Solutions:**
- Reduce `--pop-size` (e.g., 100 instead of 200)
- Reduce `--generations` (e.g., 200 instead of 500)
- The GA will auto-stop on convergence (no improvement for 50 generations)
