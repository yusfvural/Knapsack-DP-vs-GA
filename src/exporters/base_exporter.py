"""
Base Exporter Interface
=========================
Abstract interface for all result export implementations.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Any


class BaseExporter(ABC):
    """
    Abstract base class for experiment result exporters.

    All exporters must implement the `export()` method to serialize
    experiment results to a specific format.
    """

    @abstractmethod
    def export(self, data: List[dict], filepath: Path) -> Path:
        """
        Export experiment results to file.

        Args:
            data:     List of result dictionaries.
            filepath: Output file path.

        Returns:
            Path to the created file.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable exporter name."""
        pass

    @property
    @abstractmethod
    def extension(self) -> str:
        """File extension (e.g., '.csv', '.json')."""
        pass
