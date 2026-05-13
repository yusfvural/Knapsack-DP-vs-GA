"""
Dataset Generator Tests
=========================
Unit tests for the RandomGenerator class.

Tests:
    - Basic generation with various N values
    - Reproducibility (same seed → same instance)
    - Parameter validation
    - Capacity ratio correctness
    - Metadata accuracy
"""

import pytest
from src.generators import RandomGenerator
from src.models import Item, KnapsackInstance


class TestRandomGenerator:
    """Test suite for RandomGenerator."""

    def setup_method(self):
        """Create a generator instance for each test."""
        self.generator = RandomGenerator()

    def test_generate_basic(self):
        """Test basic generation with default parameters."""
        instance = self.generator.generate(n=10, seed=42)
        assert isinstance(instance, KnapsackInstance)
        assert instance.n == 10
        assert instance.capacity > 0
        assert all(isinstance(item, Item) for item in instance.items)

    def test_generate_various_sizes(self):
        """Test generation at different scales."""
        for n in [1, 10, 100, 1000]:
            instance = self.generator.generate(n=n, seed=42)
            assert instance.n == n

    def test_reproducibility(self):
        """Same seed must produce identical instances."""
        inst1 = self.generator.generate(n=50, seed=123)
        inst2 = self.generator.generate(n=50, seed=123)

        assert inst1.capacity == inst2.capacity
        assert inst1.n == inst2.n
        for i in range(inst1.n):
            assert inst1.items[i].weight == inst2.items[i].weight
            assert inst1.items[i].value == inst2.items[i].value

    def test_different_seeds_produce_different_instances(self):
        """Different seeds should (almost certainly) produce different data."""
        inst1 = self.generator.generate(n=50, seed=1)
        inst2 = self.generator.generate(n=50, seed=2)

        # Extremely unlikely that two random instances are identical
        weights1 = [item.weight for item in inst1.items]
        weights2 = [item.weight for item in inst2.items]
        assert weights1 != weights2

    def test_capacity_ratio(self):
        """Capacity should be approximately capacity_ratio × total_weight."""
        instance = self.generator.generate(n=100, capacity_ratio=0.5, seed=42)
        expected_capacity = int(instance.total_weight * 0.5)
        assert instance.capacity == expected_capacity

    def test_weight_range(self):
        """All weights should be within the specified range."""
        w_range = (10, 50)
        instance = self.generator.generate(
            n=100, weight_range=w_range, seed=42
        )
        for item in instance.items:
            assert w_range[0] <= item.weight <= w_range[1]

    def test_value_range(self):
        """All values should be within the specified range."""
        v_range = (5, 200)
        instance = self.generator.generate(
            n=100, value_range=v_range, seed=42
        )
        for item in instance.items:
            assert v_range[0] <= item.value <= v_range[1]

    def test_unique_item_ids(self):
        """All item IDs should be unique and sequential."""
        instance = self.generator.generate(n=100, seed=42)
        ids = [item.id for item in instance.items]
        assert ids == list(range(100))

    def test_metadata_populated(self):
        """Metadata should contain generation parameters."""
        instance = self.generator.generate(n=50, seed=99)
        assert instance.metadata["generator"] == "RandomGenerator"
        assert instance.metadata["n"] == 50
        assert instance.metadata["seed"] == 99

    def test_invalid_n(self):
        """N < 1 should raise ValueError."""
        with pytest.raises(ValueError):
            self.generator.generate(n=0, seed=42)

    def test_invalid_capacity_ratio(self):
        """Capacity ratio outside (0, 1) should raise ValueError."""
        with pytest.raises(ValueError):
            self.generator.generate(n=10, capacity_ratio=0.0, seed=42)
        with pytest.raises(ValueError):
            self.generator.generate(n=10, capacity_ratio=1.0, seed=42)

    def test_invalid_weight_range(self):
        """Invalid weight range should raise ValueError."""
        with pytest.raises(ValueError):
            self.generator.generate(n=10, weight_range=(0, 10), seed=42)
        with pytest.raises(ValueError):
            self.generator.generate(n=10, weight_range=(50, 10), seed=42)
