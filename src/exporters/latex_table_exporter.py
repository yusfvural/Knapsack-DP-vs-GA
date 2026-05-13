"""
LaTeX Table Exporter
======================
Generates LaTeX table code for direct inclusion in IEEE papers.

Produces properly formatted `\\begin{table}` environments with
captions, labels, and `tabular` content compatible with the
IEEE Conference template.
"""

from pathlib import Path
from typing import List

from src.exporters.base_exporter import BaseExporter


class LaTeXTableExporter(BaseExporter):
    """
    Generates LaTeX table code from experiment results.

    Output is ready to copy-paste into an IEEE LaTeX paper.
    """

    @property
    def name(self) -> str:
        return "LaTeXTableExporter"

    @property
    def extension(self) -> str:
        return ".tex"

    def export(self, data: List[dict], filepath: Path) -> Path:
        """
        Export results as a LaTeX comparison table.

        Args:
            data:     List of result dictionaries with comparison metrics.
            filepath: Output .tex file path.

        Returns:
            Path to created .tex file.
        """
        filepath = filepath.with_suffix(".tex")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        latex = self._generate_comparison_table(data)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(latex)

        return filepath

    def _generate_comparison_table(self, data: List[dict]) -> str:
        """
        Generate a formatted LaTeX comparison table.

        Columns: N | DP Value | GA Value | Gap(%) | DP Time | GA Time | Speedup
        """
        lines = [
            r"\begin{table}[htbp]",
            r"\caption{Performance Comparison of DP and GA on 0/1 Knapsack}",
            r"\label{tab:comparison}",
            r"\centering",
            r"\begin{tabular}{r|rr|c|rr|c}",
            r"\hline",
            r"\textbf{N} & \textbf{DP Val} & \textbf{GA Val} & "
            r"\textbf{Gap(\%)} & \textbf{DP Time} & "
            r"\textbf{GA Time} & \textbf{Speedup} \\",
            r"\hline",
        ]

        for row in data:
            n = row.get("n", "—")
            dp_val = row.get("dp_value", "—")
            ga_val = row.get("ga_value", "—")
            gap = row.get("accuracy_gap_pct", 0)
            dp_time = row.get("dp_time_s", 0)
            ga_time = row.get("ga_time_s", 0)
            speedup = row.get("speedup_factor", 0)

            line = (
                f"{n} & {dp_val} & {ga_val} & {gap:.2f}\\% & "
                f"{dp_time:.4f}s & {ga_time:.4f}s & {speedup:.1f}$\\times$ \\\\"
            )
            lines.append(line)

        lines.extend([
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ])

        return "\n".join(lines)

    def export_memory_table(
        self, data: List[dict], filepath: Path
    ) -> Path:
        """
        Generate a LaTeX table for memory usage comparison.
        """
        filepath = filepath.with_suffix(".tex")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            r"\begin{table}[htbp]",
            r"\caption{Memory Usage Comparison of DP and GA}",
            r"\label{tab:memory}",
            r"\centering",
            r"\begin{tabular}{r|rr|c}",
            r"\hline",
            r"\textbf{N} & \textbf{DP (MB)} & \textbf{GA (MB)} & "
            r"\textbf{Ratio} \\",
            r"\hline",
        ]

        for row in data:
            n = row.get("n", "—")
            dp_mem = row.get("dp_memory_mb", 0)
            ga_mem = row.get("ga_memory_mb", 0)
            ratio = dp_mem / ga_mem if ga_mem > 0 else 0

            line = (
                f"{n} & {dp_mem:.2f} & {ga_mem:.2f} & "
                f"{ratio:.1f}$\\times$ \\\\"
            )
            lines.append(line)

        lines.extend([
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ])

        latex = "\n".join(lines)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(latex)

        return filepath

    def export_statistical_table(
        self, data: List[dict], filepath: Path
    ) -> Path:
        """
        Generate a LaTeX table with statistical summary (mean, std, etc.).
        """
        filepath = filepath.with_suffix(".tex")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            r"\begin{table}[htbp]",
            r"\caption{Statistical Summary Across Independent Trials}",
            r"\label{tab:statistics}",
            r"\centering",
            r"\begin{tabular}{r|l|cccc}",
            r"\hline",
            r"\textbf{N} & \textbf{Metric} & \textbf{Mean} & "
            r"\textbf{Std} & \textbf{Min} & \textbf{Max} \\",
            r"\hline",
        ]

        for row in data:
            n = row.get("n", "—")
            metric = row.get("metric", "—")
            mean = row.get("mean", 0)
            std = row.get("std", 0)
            min_val = row.get("min", 0)
            max_val = row.get("max", 0)

            line = (
                f"{n} & {metric} & {mean:.4f} & {std:.4f} & "
                f"{min_val:.4f} & {max_val:.4f} \\\\"
            )
            lines.append(line)

        lines.extend([
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ])

        latex = "\n".join(lines)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(latex)

        return filepath
