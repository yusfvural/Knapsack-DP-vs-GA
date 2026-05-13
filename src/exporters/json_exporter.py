"""
JSON Exporter
================
Exports experiment results to structured JSON format.
"""

import json
from pathlib import Path
from typing import List, Any
from datetime import datetime

from src.exporters.base_exporter import BaseExporter


class JSONExporter(BaseExporter):
    """
    Exports experiment results to JSON files.

    Produces human-readable, indented JSON with full experiment
    metadata for reproducibility and archival purposes.
    """

    @property
    def name(self) -> str:
        return "JSONExporter"

    @property
    def extension(self) -> str:
        return ".json"

    def export(self, data: List[dict], filepath: Path) -> Path:
        """
        Export results to JSON.

        Args:
            data:     List of result dictionaries.
            filepath: Output JSON path.

        Returns:
            Path to created JSON file.
        """
        filepath = filepath.with_suffix(".json")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "experiment": {
                "exported_at": datetime.now().isoformat(),
                "total_experiments": len(data),
            },
            "results": data,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)

        return filepath

    def export_full_report(
        self,
        results: List[dict],
        experiment_config: dict,
        filepath: Path,
    ) -> Path:
        """
        Export a full experiment report with configuration and results.

        Args:
            results:           List of result dictionaries.
            experiment_config: Full experiment configuration used.
            filepath:          Output JSON path.

        Returns:
            Path to created JSON file.
        """
        filepath = filepath.with_suffix(".json")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "metadata": {
                "title": "Knapsack DP vs GA Benchmark Report",
                "exported_at": datetime.now().isoformat(),
                "total_experiments": len(results),
            },
            "configuration": experiment_config,
            "results": results,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)

        return filepath
