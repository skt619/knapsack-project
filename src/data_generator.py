"""Synthetic knapsack instance generators."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from src.config import GenerationConfig, Item, KnapsackInstance
from src.utils import make_rng, validate_instance


def _compute_capacity(weights: np.ndarray, capacity_ratio: float) -> int:
    capacity = max(1, int(round(weights.sum() * capacity_ratio)))
    return min(capacity, int(weights.sum()))


def _generate_uniform(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
    rng = make_rng(seed)
    low_w, high_w = config.weight_range
    low_v, high_v = config.value_range
    weights = rng.integers(low_w, high_w + 1, size=config.n_items)
    values = rng.integers(low_v, high_v + 1, size=config.n_items)
    items = tuple(Item(int(w), int(v)) for w, v in zip(weights, values, strict=True))
    instance = KnapsackInstance(
        items=items,
        capacity=_compute_capacity(weights, config.capacity_ratio),
        family=config.family,
        trial=trial,
        seed=seed,
    )
    validate_instance(instance)
    return instance


def _generate_correlated_like(
    config: GenerationConfig,
    trial: int,
    seed: int,
    noise_scale: int,
) -> KnapsackInstance:
    rng = make_rng(seed)
    low_w, high_w = config.weight_range
    weights = rng.integers(low_w, high_w + 1, size=config.n_items)
    noise = rng.integers(-noise_scale, noise_scale + 1, size=config.n_items)
    values = np.maximum(1, weights + noise)
    items = tuple(Item(int(w), int(v)) for w, v in zip(weights, values, strict=True))
    instance = KnapsackInstance(
        items=items,
        capacity=_compute_capacity(weights, config.capacity_ratio),
        family=config.family,
        trial=trial,
        seed=seed,
    )
    validate_instance(instance)
    return instance


def _generate_correlated(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
    return _generate_correlated_like(config, trial, seed, noise_scale=max(6, config.correlation_noise))


def _generate_weakly_correlated(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
    return _generate_correlated_like(config, trial, seed, noise_scale=max(2, config.correlation_noise // 3))


def _generate_adversarial(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
    """Generate interpretable greedy traps.

    Construction:
    - A high-ratio bait item that ratio-greedy chooses first.
    - Two medium "synergy" items whose combined value beats the bait.
    - Tiny filler items that tempt weight-greedy.
    - One flashy high-value heavy item that can mislead value-greedy.
    """

    rng = make_rng(seed)
    low_w, high_w = config.weight_range
    avg_weight = max(2, (low_w + high_w) // 2)
    target_capacity = max(12, int(round(config.n_items * avg_weight * config.capacity_ratio)))

    pair_weight = max(2, target_capacity // 2)
    capacity = pair_weight * 2
    bait_weight = min(capacity - 1, pair_weight + 1)
    pair_value = max(3, int(round(1.25 * pair_weight)))
    bait_value = int(np.floor(1.30 * bait_weight))

    items: list[Item] = [
        Item(bait_weight, bait_value),
        Item(pair_weight, pair_value),
        Item(pair_weight, pair_value),
    ]

    remaining = max(0, config.n_items - len(items))
    if remaining >= 1:
        heavy_weight = min(max(pair_weight + 2, int(capacity * 0.9)), capacity + max(2, pair_weight // 3))
        heavy_value = max(pair_value + 1, int(round(1.55 * pair_weight)))
        items.append(Item(heavy_weight, heavy_value))
        remaining -= 1

    filler_count = max(0, remaining // 2)
    for _ in range(filler_count):
        weight = int(rng.integers(low_w, max(low_w + 1, min(high_w, max(2, pair_weight // 6)) + 1)))
        value = max(1, weight)
        items.append(Item(weight, value))

    while len(items) < config.n_items:
        weight = int(rng.integers(max(low_w, max(2, pair_weight // 5)), min(high_w, pair_weight) + 1))
        value = max(1, int(round(weight * rng.uniform(0.85, 1.05))))
        items.append(Item(weight, value))

    instance = KnapsackInstance(
        items=tuple(items[: config.n_items]),
        capacity=capacity,
        family=config.family,
        trial=trial,
        seed=seed,
    )
    validate_instance(instance)
    return instance


def generate_instance(config: GenerationConfig, trial: int = 0, seed: int | None = None) -> KnapsackInstance:
    """Generate a single knapsack instance."""
    actual_seed = config.seed + trial if seed is None else seed
    family_map = {
        "uniform": _generate_uniform,
        "correlated": _generate_correlated,
        "weakly_correlated": _generate_weakly_correlated,
        "adversarial": _generate_adversarial,
    }
    try:
        generator = family_map[config.family]
    except KeyError as exc:
        raise ValueError(f"Unsupported family: {config.family}") from exc
    return generator(config, trial, actual_seed)


def generate_instances(config: GenerationConfig) -> list[KnapsackInstance]:
    """Generate many instances deterministically."""
    return [generate_instance(config, trial=trial) for trial in range(config.n_instances)]


def generate_family_grid(configs: Iterable[GenerationConfig]) -> list[KnapsackInstance]:
    """Generate instances for a collection of configs."""
    instances: list[KnapsackInstance] = []
    for config in configs:
        instances.extend(generate_instances(config))
    return instances
