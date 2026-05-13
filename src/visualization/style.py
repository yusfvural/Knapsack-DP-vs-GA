"""
IEEE Publication Plot Styling
================================
Configures Matplotlib for IEEE-quality publication figures.

IEEE Conference papers require specific formatting:
    - Column width: 3.5 inches (single) or 7.16 inches (double)
    - Font: Times New Roman or similar serif font
    - Font size: 8pt for figure text
    - DPI: 300+ for print quality
    - Grid: Light, non-intrusive

This module applies a consistent style across all visualization
modules to ensure uniform, publication-ready output.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl


# IEEE-compatible color palette (colorblind-friendly)
COLORS = {
    "dp": "#2E86AB",       # Steel blue — for DP
    "ga": "#E84855",       # Coral red — for GA
    "accent": "#F9A620",   # Amber — for highlights
    "grid": "#E0E0E0",     # Light gray
    "text": "#333333",     # Dark gray
    "bg": "#FFFFFF",       # White background
}

# Marker styles
MARKERS = {
    "dp": "s",   # Square
    "ga": "o",   # Circle
}

# Line styles
LINE_STYLES = {
    "dp": "-",   # Solid
    "ga": "--",  # Dashed
}


def apply_ieee_style() -> None:
    """
    Apply IEEE-compatible Matplotlib style globally.

    Call this once at the beginning of your visualization script
    to set all subsequent plots to IEEE formatting.
    """
    plt.rcParams.update({
        # ---- Figure ----
        "figure.figsize": (3.5, 2.5),
        "figure.dpi": 300,
        "figure.facecolor": "white",
        "figure.autolayout": True,

        # ---- Font ----
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,

        # ---- Axes ----
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",

        # ---- Grid ----
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "grid.color": "#E0E0E0",

        # ---- Lines ----
        "lines.linewidth": 1.5,
        "lines.markersize": 5,

        # ---- Ticks ----
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,

        # ---- Legend ----
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC",

        # ---- Saving ----
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def get_algorithm_style(algorithm: str) -> dict:
    """
    Get consistent plotting style for a given algorithm.

    Args:
        algorithm: Algorithm name ('DynamicProgramming' or 'GeneticAlgorithm').

    Returns:
        Dictionary of matplotlib plotting kwargs.
    """
    if "dynamic" in algorithm.lower() or "dp" in algorithm.lower():
        return {
            "color": COLORS["dp"],
            "marker": MARKERS["dp"],
            "linestyle": LINE_STYLES["dp"],
            "label": "Dynamic Programming (DP)",
        }
    elif "genetic" in algorithm.lower() or "ga" in algorithm.lower():
        return {
            "color": COLORS["ga"],
            "marker": MARKERS["ga"],
            "linestyle": LINE_STYLES["ga"],
            "label": "Genetic Algorithm (GA)",
        }
    else:
        return {
            "color": COLORS["accent"],
            "marker": "^",
            "linestyle": "-.",
            "label": algorithm,
        }
