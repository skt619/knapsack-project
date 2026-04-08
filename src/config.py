"""Shared dataclasses and configuration objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Item:
    """Single knapsack item."""

    weight: int
    value: int


@dataclass(frozen=True)
class KnapsackInstance:
    """Complete 0/1 knapsack instance."""

    items: tuple[Item, ...]
    capacity: int
    family: str
    trial: int
    seed: int | None = None

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def total_item_weight(self) -> int:
        return sum(item.weight for item in self.items)


@dataclass(frozen=True)
class GenerationConfig:
    """Parameters controlling synthetic instance generation."""

    family: str
    n_items: int
    n_instances: int = 1
    weight_range: tuple[int, int] = (1, 50)
    value_range: tuple[int, int] = (1, 100)
    capacity_ratio: float = 0.4
    seed: int = 42
    correlation_noise: int = 10


@dataclass
class SolverResult:
    """Unified solver output used across all baselines."""

    solver: str
    selected_indices: list[int]
    total_value: int
    total_weight: int
    feasible: bool
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a full experiment run."""

    n_values: tuple[int, ...] = (20, 50, 100)
    trials: int = 10
    families: tuple[str, ...] = (
        "uniform",
        "correlated",
        "weakly_correlated",
        "adversarial",
    )
    train_families: tuple[str, ...] = ("uniform", "correlated")
    test_families: tuple[str, ...] = (
        "uniform",
        "correlated",
        "weakly_correlated",
        "adversarial",
    )
    train_instances: int = 250
    ml_models: tuple[str, ...] = ("logistic_regression", "random_forest")
    seed: int = 42
    output_dir: Path = Path("results")
    weight_range: tuple[int, int] = (1, 50)
    value_range: tuple[int, int] = (1, 100)
    capacity_ratio: float = 0.4
    correlation_noise: int = 10


@dataclass(frozen=True)
class SummaryConfig:
    """Configuration for summary aggregation."""

    groupby_columns: tuple[str, ...] = ("solver", "family", "n_items")
