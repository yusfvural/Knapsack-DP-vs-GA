"""
Accuracy Gap Plots
====================
Visualizes the accuracy gap between GA heuristic solutions
and DP optimal solutions across problem sizes.
"""

from typing import List, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import apply_ieee_style, COLORS


class AccuracyPlotter:
    """Generates accuracy gap visualizations."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("results/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        apply_ieee_style()

    def plot_accuracy_gap(
        self,
        n_values: List[int],
        gaps: List[float],
        title: str = "Accuracy Gap: GA vs DP Optimal",
        filename: str = "accuracy_gap",
    ) -> Path:
        """
        Bar chart showing accuracy gap (%) for each problem size.

        Args:
            n_values: Problem sizes.
            gaps:     Accuracy gap percentages per N.
            title:    Chart title.
            filename: Output filename.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        x = np.arange(len(n_values))
        bars = ax.bar(
            x, gaps, 0.5,
            color=COLORS["accent"], edgecolor="white", linewidth=0.5
        )

        # Add value labels
        for bar, gap in zip(bars, gaps):
            ax.annotate(
                f"{gap:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=7, fontweight="bold",
            )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Accuracy Gap (%)")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in n_values])

        # Add reference line at 0%
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_accuracy_boxplot(
        self,
        n_values: List[int],
        gap_trials: List[List[float]],
        title: str = "Accuracy Gap Distribution Across Trials",
        filename: str = "accuracy_gap_boxplot",
    ) -> Path:
        """
        Box plot showing accuracy gap distribution across trials.

        Args:
            n_values:    Problem sizes.
            gap_trials:  List of lists: gap_trials[i] = gaps for n_values[i].
            title:       Chart title.
            filename:    Output filename.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        bp = ax.boxplot(
            gap_trials,
            labels=[f"N={n}" for n in n_values],
            patch_artist=True,
            boxprops=dict(facecolor=COLORS["accent"], alpha=0.7),
            medianprops=dict(color=COLORS["text"], linewidth=1.5),
            whiskerprops=dict(color=COLORS["text"]),
            capprops=dict(color=COLORS["text"]),
            flierprops=dict(marker="o", markersize=3, alpha=0.5),
        )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Accuracy Gap (%)")
        ax.set_title(title, fontweight="bold")

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_value_comparison(
        self,
        n_values: List[int],
        dp_values: List[int],
        ga_values: List[int],
        title: str = "Solution Value Comparison",
        filename: str = "value_comparison",
    ) -> Path:
        """
        Grouped bar chart comparing DP optimal vs GA achieved values.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        x = np.arange(len(n_values))
        width = 0.35

        ax.bar(
            x - width / 2, dp_values, width,
            label="DP (Optimal)", color=COLORS["dp"], edgecolor="white"
        )
        ax.bar(
            x + width / 2, ga_values, width,
            label="GA (Heuristic)", color=COLORS["ga"], edgecolor="white"
        )

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Total Value")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in n_values])
        ax.legend(fontsize=6)

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath
