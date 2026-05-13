"""
Memory Usage Plots
====================
Generates publication-quality memory consumption comparison charts.
"""

from typing import List, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import apply_ieee_style, COLORS


class MemoryPlotter:
    """Generates memory usage comparison visualizations."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("results/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        apply_ieee_style()

    def plot_memory_comparison(
        self,
        n_values: List[int],
        dp_memory: List[float],
        ga_memory: List[float],
        title: str = "Peak Memory Usage: DP vs GA",
        filename: str = "memory_comparison",
    ) -> Path:
        """
        Create a grouped bar chart comparing memory usage.

        Args:
            n_values:   Problem sizes.
            dp_memory:  DP peak memory in MB.
            ga_memory:  GA peak memory in MB.
            title:      Chart title.
            filename:   Output filename.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        x = np.arange(len(n_values))
        width = 0.35

        ax.bar(
            x - width / 2, dp_memory, width,
            label="DP", color=COLORS["dp"], edgecolor="white", linewidth=0.5
        )
        ax.bar(
            x + width / 2, ga_memory, width,
            label="GA", color=COLORS["ga"], edgecolor="white", linewidth=0.5
        )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Peak Memory (MB)")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in n_values])
        ax.legend()

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_memory_growth(
        self,
        n_values: List[int],
        dp_memory: List[float],
        ga_memory: List[float],
        title: str = "Memory Growth: DP vs GA",
        filename: str = "memory_growth",
    ) -> Path:
        """
        Line plot showing memory usage growth as N increases.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        ax.plot(
            n_values, dp_memory,
            color=COLORS["dp"], marker="s", linestyle="-",
            label="DP", linewidth=1.5
        )
        ax.plot(
            n_values, ga_memory,
            color=COLORS["ga"], marker="o", linestyle="--",
            label="GA", linewidth=1.5
        )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Peak Memory (MB)")
        ax.set_title(title, fontweight="bold")
        ax.legend()
        ax.set_yscale("log")

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath
