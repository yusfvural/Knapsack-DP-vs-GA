"""
Scalability Analysis Plots
=============================
Visualizes how algorithm performance scales with problem size.

Key plots:
    - Runtime growth rate (linear vs polynomial vs exponential)
    - Scalability factor comparison
    - Theoretical vs empirical complexity curves
"""

from typing import List, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import apply_ieee_style, COLORS


class ScalabilityPlotter:
    """Generates scalability analysis visualizations."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("results/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        apply_ieee_style()

    def plot_scalability(
        self,
        n_values: List[int],
        dp_times: List[float],
        ga_times: List[float],
        title: str = "Scalability Analysis",
        filename: str = "scalability_analysis",
    ) -> Path:
        """
        Log-log plot showing empirical time complexity.

        In a log-log plot, O(n^k) appears as a straight line
        with slope k. This allows visual comparison of growth rates.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        ax.loglog(
            n_values, dp_times,
            color=COLORS["dp"], marker="s", linestyle="-",
            label="DP", linewidth=1.5
        )
        ax.loglog(
            n_values, ga_times,
            color=COLORS["ga"], marker="o", linestyle="--",
            label="GA", linewidth=1.5
        )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title(title, fontweight="bold")
        ax.legend()

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_growth_factor(
        self,
        n_values: List[int],
        dp_factors: List[float],
        ga_factors: List[float],
        title: str = "Runtime Growth Factor",
        filename: str = "growth_factor",
    ) -> Path:
        """
        Bar chart showing how runtime multiplies as N increases.

        Growth factor = time(N_k) / time(N_{k-1})
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        x = np.arange(len(n_values))
        width = 0.35

        ax.bar(
            x - width / 2, dp_factors, width,
            label="DP", color=COLORS["dp"], edgecolor="white"
        )
        ax.bar(
            x + width / 2, ga_factors, width,
            label="GA", color=COLORS["ga"], edgecolor="white"
        )

        ax.set_xlabel("Problem Size Transition")
        ax.set_ylabel("Growth Factor (×)")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        labels = [
            f"{n_values[i]}->{n_values[i+1]}"
            for i in range(len(n_values) - 1)
        ]
        if labels:
            ax.set_xticklabels(labels)
        ax.legend()

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_combined_scalability(
        self,
        n_values: List[int],
        dp_times: List[float],
        ga_times: List[float],
        dp_memory: List[float],
        ga_memory: List[float],
        filename: str = "combined_scalability",
    ) -> Path:
        """
        Combined figure with runtime and memory subplots.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))

        # Runtime subplot
        ax1.semilogy(
            n_values, dp_times,
            color=COLORS["dp"], marker="s", linestyle="-",
            label="DP", linewidth=1.5
        )
        ax1.semilogy(
            n_values, ga_times,
            color=COLORS["ga"], marker="o", linestyle="--",
            label="GA", linewidth=1.5
        )
        ax1.set_xlabel("Number of Items (N)")
        ax1.set_ylabel("Runtime (seconds)")
        ax1.set_title("(a) Runtime Scalability", fontweight="bold")
        ax1.legend()

        # Memory subplot
        ax2.semilogy(
            n_values, dp_memory,
            color=COLORS["dp"], marker="s", linestyle="-",
            label="DP", linewidth=1.5
        )
        ax2.semilogy(
            n_values, ga_memory,
            color=COLORS["ga"], marker="o", linestyle="--",
            label="GA", linewidth=1.5
        )
        ax2.set_xlabel("Number of Items (N)")
        ax2.set_ylabel("Peak Memory (MB)")
        ax2.set_title("(b) Memory Scalability", fontweight="bold")
        ax2.legend()

        plt.tight_layout()

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath
