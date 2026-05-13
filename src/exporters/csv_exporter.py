"""
CSV Exporter
===============
Exports experiment results to CSV format using pandas.
"""

from pathlib import Path
from typing import List
import pandas as pd

from src.exporters.base_exporter import BaseExporter


class CSVExporter(BaseExporter):
    """
    Exports experiment results to CSV files.

    Creates structured CSV with headers suitable for
    further analysis in Excel, R, or statistical tools.
    """

    @property
    def name(self) -> str:
        return "CSVExporter"

    @property
    def extension(self) -> str:
        return ".csv"

    def export(self, data: List[dict], filepath: Path) -> Path:
        """
        Export results to CSV.

        Args:
            data:     List of flat result dictionaries.
            filepath: Output CSV path.

        Returns:
            Path to created CSV file.
        """
        filepath = filepath.with_suffix(".csv")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False, encoding="utf-8")

        return filepath

    def export_comparison_table(
        self,
        results: List[dict],
        filepath: Path,
    ) -> Path:
        """
        Export a formatted comparison table.

        Creates a clean table with columns:
        N | DP_Value | GA_Value | Gap(%) | DP_Time | GA_Time | Speedup | DP_Mem | GA_Mem
        """
        rows = []
        for r in results:
            row = {
                "N": r.get("n", ""),
                "DP_Value": r.get("dp_value", ""),
                "GA_Value": r.get("ga_value", ""),
                "Accuracy_Gap_%": r.get("accuracy_gap_pct", ""),
                "DP_Time_s": r.get("dp_time_s", ""),
                "GA_Time_s": r.get("ga_time_s", ""),
                "Speedup": r.get("speedup_factor", ""),
                "DP_Memory_MB": r.get("dp_memory_mb", ""),
                "GA_Memory_MB": r.get("ga_memory_mb", ""),
            }
            rows.append(row)

        filepath = filepath.with_suffix(".csv")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False, encoding="utf-8")

        return filepath
