"""
GA Convergence Plots
======================
Visualizes the convergence behavior of the Genetic Algorithm
over generations, showing fitness evolution and diversity.
"""

from typing import List, Optional, Dict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import apply_ieee_style, COLORS


class ConvergencePlotter:
    """Generates GA convergence visualizations."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("results/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        apply_ieee_style()

    def plot_convergence(
        self,
        history: List[float],
        optimal_value: Optional[float] = None,
        title: str = "GA Convergence Curve",
        filename: str = "ga_convergence",
    ) -> Path:
        """
        Plot GA best fitness over generations.

        Args:
            history:       Best fitness per generation.
            optimal_value: DP optimal value (shown as horizontal line).
            title:         Chart title.
            filename:      Output filename.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        generations = list(range(len(history)))

        ax.plot(
            generations, history,
            color=COLORS["ga"], linewidth=1.5,
            label="GA Best Fitness"
        )

        if optimal_value is not None:
            ax.axhline(
                y=optimal_value,
                color=COLORS["dp"], linestyle=":",
                linewidth=1.0, alpha=0.8,
                label=f"DP Optimal ({optimal_value})"
            )

        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Fitness Value")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right")

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_multi_convergence(
        self,
        histories: Dict[str, List[float]],
        optimal_value: Optional[float] = None,
        title: str = "GA Convergence Across Problem Sizes",
        filename: str = "ga_multi_convergence",
    ) -> Path:
        """
        Plot multiple convergence curves (e.g., for different N values).

        Args:
            histories:     Dict mapping label → fitness history.
            optimal_value: Optional reference line.
            title:         Chart title.
            filename:      Output filename.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        colors_cycle = ["#E84855", "#2E86AB", "#F9A620", "#44BBA4", "#E76F51"]

        for idx, (label, history) in enumerate(histories.items()):
            color = colors_cycle[idx % len(colors_cycle)]
            ax.plot(
                range(len(history)), history,
                color=color, linewidth=1.2,
                label=label, alpha=0.85
            )

        if optimal_value is not None:
            ax.axhline(
                y=optimal_value,
                color="gray", linestyle=":", linewidth=0.8, alpha=0.6,
                label="DP Optimal"
            )

        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Fitness Value")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=6, loc="lower right")

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_convergence_with_stats(
        self,
        best_history: List[float],
        avg_history: List[float],
        worst_history: List[float],
        optimal_value: Optional[float] = None,
        title: str = "GA Population Statistics",
        filename: str = "ga_population_stats",
    ) -> Path:
        """
        Plot best, average, and worst fitness per generation.

        Shows the evolution of the entire population's fitness
        distribution, not just the best individual.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        gens = list(range(len(best_history)))

        ax.plot(gens, best_history, color=COLORS["ga"],
                linewidth=1.5, label="Best")
        ax.plot(gens, avg_history, color=COLORS["accent"],
                linewidth=1.0, linestyle="--", label="Average")
        ax.fill_between(
            gens, worst_history, best_history,
            alpha=0.1, color=COLORS["ga"]
        )

        if optimal_value is not None:
            ax.axhline(
                y=optimal_value, color=COLORS["dp"],
                linestyle=":", linewidth=0.8, label="Optimal"
            )

        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness Value")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=6)

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath
