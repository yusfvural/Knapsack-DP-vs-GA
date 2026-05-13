"""
Base Solver Interface
=======================
Abstract interface for all Knapsack solver implementations.

Design Pattern: Strategy Pattern — each solver provides a different
algorithm for the same problem interface, allowing the benchmark
framework to treat all solvers uniformly.
"""

from abc import ABC, abstractmethod

from src.models.knapsack import KnapsackInstance
from src.models.solution import Solution


class BaseSolver(ABC):
    """
    Abstract base class for Knapsack solvers.

    All solver implementations must:
    1. Implement the `solve()` method.
    2. Provide a `name` property for identification.
    3. Return a valid Solution object.

    The solve() method should NOT include timing or memory measurement —
    those concerns are handled by the benchmark framework wrapper.
    """

    @abstractmethod
    def solve(self, instance: KnapsackInstance) -> Solution:
        """
        Solve the given Knapsack instance.

        Args:
            instance: A KnapsackInstance containing items and capacity.

        Returns:
            A Solution object with selected items and total value/weight.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Human-readable identifier for this solver.

        Used in result tables, plots, and log messages.
        Examples: 'DynamicProgramming', 'GeneticAlgorithm'
        """
        pass

    @property
    def short_name(self) -> str:
        """
        Abbreviated name for plots and compact output.

        Override in subclasses if desired. Defaults to first 2 chars.
        """
        return self.name[:2].upper()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
