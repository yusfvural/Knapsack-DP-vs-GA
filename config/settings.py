"""
Global Configuration Settings
==============================
Centralized configuration constants for the Knapsack Benchmark System.
All tunable parameters are defined here to ensure consistency and
easy modification across the entire project.
"""

from pathlib import Path


# ============================================================================
# Project Paths
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = RESULTS_DIR / "data"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "logs"
TABLES_DIR = RESULTS_DIR / "tables"
PAPER_DIR = PROJECT_ROOT / "paper"


# ============================================================================
# Default Dataset Parameters
# ============================================================================

DEFAULT_WEIGHT_RANGE = (1, 100)      # Uniform random weight range
DEFAULT_VALUE_RANGE = (1, 100)       # Uniform random value range
DEFAULT_CAPACITY_RATIO = 0.5         # Capacity = sum(weights) * ratio
DEFAULT_RANDOM_SEED = 42             # Base seed for reproducibility


# ============================================================================
# Default DP Solver Parameters
# ============================================================================

DP_TIMEOUT_SECONDS = 300             # Max execution time before abort
DP_SPACE_OPTIMIZED_THRESHOLD = 5000  # Use rolling array when N > this


# ============================================================================
# Default GA Solver Parameters
# ============================================================================

GA_POPULATION_SIZE = 200             # Number of individuals
GA_MAX_GENERATIONS = 500             # Maximum generation count
GA_CROSSOVER_RATE = 0.85             # Probability of crossover
GA_MUTATION_RATE = 0.02              # Probability of bit-flip mutation
GA_TOURNAMENT_SIZE = 5               # Tournament selection participants
GA_ELITISM_COUNT = 2                 # Preserved elite individuals


# ============================================================================
# Experiment Parameters
# ============================================================================

DEFAULT_TRIAL_COUNT = 5              # Independent runs per configuration
DATASET_SIZES = [100, 1000, 10000]   # N values for experiments


# ============================================================================
# Visualization Parameters
# ============================================================================

FIGURE_DPI = 300                     # Publication-quality DPI
FIGURE_FORMAT = "png"                # Output format (png, pdf, svg)
IEEE_COLUMN_WIDTH = 3.5              # IEEE single column width (inches)
IEEE_DOUBLE_COLUMN_WIDTH = 7.16      # IEEE double column width (inches)
IEEE_FONT_SIZE = 8                   # IEEE standard font size


# ============================================================================
# Logging Configuration
# ============================================================================

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL = "INFO"


def ensure_directories() -> None:
    """Create all required output directories if they don't exist."""
    for directory in [DATA_DIR, PLOTS_DIR, LOGS_DIR, TABLES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
