# Knapsack DP vs GA Benchmark

> **Performance Comparison of Dynamic Programming and Genetic Algorithm on Large-Scale 0/1 Knapsack Problems**

A research-oriented benchmark framework for experimentally comparing exact (Dynamic Programming) and heuristic (Genetic Algorithm) approaches to the NP-Hard 0/1 Knapsack problem across varying problem sizes.

---

## 🎯 Project Overview

This project implements a complete experimental pipeline for:

1. **Generating** configurable, reproducible Knapsack problem instances
2. **Solving** instances using Dynamic Programming (exact) and Genetic Algorithm (heuristic)
3. **Benchmarking** runtime, memory usage, and solution quality
4. **Visualizing** results with IEEE publication-quality plots
5. **Exporting** data in CSV, JSON, and LaTeX table formats

### Key Research Questions

- At what problem size (N) does DP become computationally infeasible?
- How much faster is GA compared to DP at scale?
- What is the accuracy trade-off (gap from optimal) when using GA?

---

## 📁 Project Structure

```
Knapsack/
├── config/                  # Configuration files
│   ├── settings.py          # Global constants
│   └── experiment_configs.yaml
├── src/
│   ├── models/              # Domain models (Item, KnapsackInstance, Solution)
│   ├── generators/          # Dataset generators
│   ├── solvers/             # Algorithm implementations (DP, GA)
│   ├── ga/                  # Modular GA components
│   ├── benchmark/           # Benchmarking framework
│   ├── visualization/       # IEEE-quality plot generation
│   └── exporters/           # CSV, JSON, LaTeX exporters
├── tests/                   # Unit test suite
├── experiments/             # CLI experiment runners
├── results/                 # Generated outputs (data, plots, logs, tables)
├── paper/                   # IEEE LaTeX paper
└── docs/                    # Additional documentation
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/knapsack-benchmark.git
cd knapsack-benchmark

# Create virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Run a Single Experiment

```bash
python experiments/run_single_experiment.py --n 100 --seed 42
```

### Run the Full Benchmark

```bash
python experiments/run_full_benchmark.py --sizes 100 1000 10000 --trials 5
```

### Run Scalability Analysis

```bash
python experiments/run_scalability_analysis.py --sizes 100 500 1000 5000 10000
```

### Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Output

After running experiments, results are organized in:

| Directory | Contents |
|---|---|
| `results/data/` | CSV and JSON experiment data |
| `results/plots/` | PNG publication-quality charts |
| `results/tables/` | LaTeX table code for the paper |
| `results/logs/` | Timestamped experiment logs |

---

## 🧬 Algorithms

### Dynamic Programming (DP)

- **Type**: Exact (optimal solution guaranteed)
- **Time Complexity**: O(n × W) — pseudo-polynomial
- **Space**: O(n × W) standard, O(W) space-optimized
- **Limitation**: Memory explodes for large N × W

### Genetic Algorithm (GA)

- **Type**: Heuristic (approximate solution)
- **Encoding**: Binary chromosome (1 gene per item)
- **Operators**: Tournament selection, single-point crossover, bit-flip mutation
- **Elitism**: Preserves top-k individuals per generation
- **Termination**: Max generations or convergence detection

---

## ⚙️ Configuration

Edit `config/experiment_configs.yaml` to customize:

- Dataset sizes and parameters
- GA population size, mutation rate, etc.
- Number of independent trials
- Output format preferences

---

## 📝 Academic Paper

The `paper/` directory contains the IEEE Conference LaTeX template.
Generated figures and tables can be directly included in the paper.

---

## 🏗️ Architecture

The project follows clean architecture principles:

- **Strategy Pattern** for solver and GA operator interchangeability
- **Dependency Injection** for decoupled, testable components
- **Context Managers** for safe resource measurement (timing, memory)
- **Immutable Domain Models** for data integrity

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design decisions.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
