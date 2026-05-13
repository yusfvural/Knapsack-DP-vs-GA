"""
Exporter Tests
================
Tests for CSV, JSON, and LaTeX exporters.
"""

import json
import pytest
from pathlib import Path
from src.exporters import CSVExporter, JSONExporter, LaTeXTableExporter


@pytest.fixture
def tmp_dir(tmp_path):
    """Provide a temporary directory for test outputs."""
    return tmp_path


@pytest.fixture
def sample_data():
    """Sample comparison data for testing."""
    return [
        {
            "n": 100,
            "dp_value": 2543,
            "ga_value": 2480,
            "accuracy_gap_pct": 2.48,
            "dp_time_s": 0.0234,
            "ga_time_s": 0.1567,
            "speedup_factor": 0.15,
            "dp_memory_mb": 0.52,
            "ga_memory_mb": 0.31,
        },
        {
            "n": 1000,
            "dp_value": 25431,
            "ga_value": 24812,
            "accuracy_gap_pct": 2.43,
            "dp_time_s": 2.345,
            "ga_time_s": 1.234,
            "speedup_factor": 1.9,
            "dp_memory_mb": 45.2,
            "ga_memory_mb": 3.1,
        },
    ]


class TestCSVExporter:
    """Tests for CSVExporter."""

    def test_export_creates_file(self, tmp_dir, sample_data):
        exporter = CSVExporter()
        path = exporter.export(sample_data, tmp_dir / "test")
        assert path.exists()
        assert path.suffix == ".csv"

    def test_export_content(self, tmp_dir, sample_data):
        exporter = CSVExporter()
        path = exporter.export(sample_data, tmp_dir / "test")
        content = path.read_text(encoding="utf-8")
        assert "n" in content
        assert "100" in content
        assert "1000" in content

    def test_comparison_table(self, tmp_dir, sample_data):
        exporter = CSVExporter()
        path = exporter.export_comparison_table(sample_data, tmp_dir / "comp")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "DP_Value" in content
        assert "GA_Value" in content


class TestJSONExporter:
    """Tests for JSONExporter."""

    def test_export_creates_valid_json(self, tmp_dir, sample_data):
        exporter = JSONExporter()
        path = exporter.export(sample_data, tmp_dir / "test")
        assert path.exists()

        with open(path, "r") as f:
            data = json.load(f)
        assert "results" in data
        assert len(data["results"]) == 2

    def test_full_report(self, tmp_dir, sample_data):
        exporter = JSONExporter()
        config = {"experiment_name": "test"}
        path = exporter.export_full_report(sample_data, config, tmp_dir / "report")
        assert path.exists()

        with open(path, "r") as f:
            data = json.load(f)
        assert "configuration" in data
        assert "metadata" in data


class TestLaTeXExporter:
    """Tests for LaTeXTableExporter."""

    def test_export_creates_tex(self, tmp_dir, sample_data):
        exporter = LaTeXTableExporter()
        path = exporter.export(sample_data, tmp_dir / "table")
        assert path.exists()
        assert path.suffix == ".tex"

    def test_tex_contains_table_env(self, tmp_dir, sample_data):
        exporter = LaTeXTableExporter()
        path = exporter.export(sample_data, tmp_dir / "table")
        content = path.read_text(encoding="utf-8")
        assert r"\begin{table}" in content
        assert r"\end{table}" in content
        assert r"\begin{tabular}" in content

    def test_memory_table(self, tmp_dir, sample_data):
        exporter = LaTeXTableExporter()
        path = exporter.export_memory_table(sample_data, tmp_dir / "mem_table")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Memory" in content
