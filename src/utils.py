"""Utility helpers for reproducible experiments."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.config import KnapsackInstance, SolverResult

T = TypeVar("T")


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs."""
    random.seed(seed)
    np.random.seed(seed)


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a NumPy generator."""
    return np.random.default_rng(seed)


def ensure_dir(path: Path) -> Path:
    """Create a directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def timed_call(fn: Callable[..., T], *args: Any, **kwargs: Any) -> tuple[T, float]:
    """Execute a callable and return result with elapsed seconds."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def dense_ranks_desc(values: list[float]) -> list[int]:
    """Return 1-based dense descending ranks."""
    unique_sorted = sorted(set(values), reverse=True)
    rank_map = {value: index + 1 for index, value in enumerate(unique_sorted)}
    return [rank_map[value] for value in values]


def validate_instance(instance: KnapsackInstance) -> None:
    """Validate basic knapsack instance invariants."""
    if instance.capacity <= 0:
        raise ValueError("Capacity must be positive.")
    if instance.n_items <= 0:
        raise ValueError("Instance must contain at least one item.")
    for item in instance.items:
        if item.weight <= 0 or item.value <= 0:
            raise ValueError("Weights and values must be positive integers.")


def compute_solution_stats(instance: KnapsackInstance, selected_indices: list[int]) -> tuple[int, int, bool]:
    """Return total value, weight, and feasibility for selected indices."""
    selected = [instance.items[index] for index in selected_indices]
    total_weight = sum(item.weight for item in selected)
    total_value = sum(item.value for item in selected)
    feasible = total_weight <= instance.capacity
    return total_value, total_weight, feasible


def serialize_dataclass(value: Any) -> dict[str, Any]:
    """Serialize a dataclass-like object into a dictionary."""
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, SolverResult):
        return {
            "solver": value.solver,
            "selected_indices": value.selected_indices,
            "total_value": value.total_value,
            "total_weight": value.total_weight,
            "feasible": value.feasible,
            "runtime_seconds": value.runtime_seconds,
            "metadata": value.metadata,
        }
    raise TypeError(f"Unsupported serialization type: {type(value)!r}")
