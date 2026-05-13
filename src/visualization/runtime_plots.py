"""
Runtime Comparison Plots
==========================
Generates publication-quality runtime comparison charts
between DP and GA across different problem sizes.

Plot Types:
    1. Grouped Bar Chart — side-by-side runtime bars for each N
    2. Line Plot — runtime trend lines across N values
    3. Log-Scale Plot — log10 runtime for exponential growth visualization
"""

from typing import Dict, List, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import apply_ieee_style, COLORS, get_algorithm_style


class RuntimePlotter:
    """
    Generates runtime comparison visualizations.

    All methods produce matplotlib figures that can be saved to disk.
    """

    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize plotter.

        Args:
            output_dir: Directory to save plots (created if needed).
        """
        self.output_dir = output_dir or Path("results/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        apply_ieee_style()

    def plot_grouped_bar(
        self,
        n_values: List[int],
        dp_times: List[float],
        ga_times: List[float],
        title: str = "Runtime Comparison: DP vs GA",
        filename: str = "runtime_bar_comparison",
    ) -> Path:
        """
        Create a grouped bar chart comparing DP and GA runtimes.

        Args:
            n_values:  Problem sizes (x-axis).
            dp_times:  DP runtimes in seconds.
            ga_times:  GA runtimes in seconds.
            title:     Chart title.
            filename:  Output filename (without extension).

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        x = np.arange(len(n_values))
        width = 0.35

        bars_dp = ax.bar(
            x - width / 2, dp_times, width,
            label="DP", color=COLORS["dp"], edgecolor="white", linewidth=0.5
        )
        bars_ga = ax.bar(
            x + width / 2, ga_times, width,
            label="GA", color=COLORS["ga"], edgecolor="white", linewidth=0.5
        )

        # Labels and formatting
        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in n_values])
        ax.legend()

        # Add value labels on bars
        for bars in [bars_dp, bars_ga]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(
                        f"{height:.2f}s",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=6,
                    )

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_runtime_lines(
        self,
        n_values: List[int],
        dp_times: List[float],
        ga_times: List[float],
        title: str = "Runtime Scaling: DP vs GA",
        filename: str = "runtime_line_comparison",
        log_scale: bool = False,
    ) -> Path:
        """
        Create a line plot showing runtime trends across N.

        Args:
            n_values:  Problem sizes.
            dp_times:  DP runtimes.
            ga_times:  GA runtimes.
            title:     Chart title.
            filename:  Output filename.
            log_scale: If True, use log scale on y-axis.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(3.5, 2.5))

        dp_style = get_algorithm_style("dp")
        ga_style = get_algorithm_style("ga")

        ax.plot(n_values, dp_times, **dp_style)
        ax.plot(n_values, ga_times, **ga_style)

        ax.set_xlabel("Number of Items (N)")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title(title, fontweight="bold")
        ax.legend()

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("Runtime (seconds, log scale)")

        filepath = self.output_dir / f"{filename}.png"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_runtime_log_scale(
        self,
        n_values: List[int],
        dp_times: List[float],
        ga_times: List[float],
        filename: str = "runtime_log_scale",
    ) -> Path:
        """Convenience method for log-scale runtime plot."""
        return self.plot_runtime_lines(
            n_values, dp_times, ga_times,
            title="Runtime Comparison (Log Scale)",
            filename=filename,
            log_scale=True,
        )
