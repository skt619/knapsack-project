from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Sequence
import random

import numpy as np


@dataclass(frozen=True)
class Item:
    """Single knapsack item."""
    weight: int
    value: int


@dataclass
class KnapsackInstance:
    """A generated 0/1 knapsack instance."""
    items: List[Item]
    capacity: int
    family: str
    trial: int = 0
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return len(self.items)


def _get_attr(config: Any, name: str, default: Any = None) -> Any:
    """Safely read either an attribute or dict key from config."""
    if hasattr(config, name):
        return getattr(config, name)
    if isinstance(config, dict) and name in config:
        return config[name]
    return default


def _get_int(config: Any, name: str, default: int) -> int:
    value = _get_attr(config, name, default)
    return int(value)


def _get_float(config: Any, name: str, default: float) -> float:
    value = _get_attr(config, name, default)
    return float(value)


def _get_range(config: Any, name: str, default: tuple[int, int]) -> tuple[int, int]:
    value = _get_attr(config, name, default)
    if isinstance(value, Sequence) and len(value) == 2:
        low, high = value
        low = int(low)
        high = int(high)
        if low > high:
            low, high = high, low
        return low, high
    return default


def _get_seed(config: Any) -> int | None:
    seed = _get_attr(config, "seed", None)
    return None if seed is None else int(seed)


def _get_n_instances(config: Any) -> int:
    value = _get_attr(config, "n_instances", None)
    if value is None:
        value = _get_attr(config, "num_instances", 1)
    return int(value)


def _rng_from_seed(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _safe_randint_inclusive(rng: np.random.Generator, low: int, high: int) -> int:
    """
    Return an integer in [low, high], but never crash if the bounds are reversed.
    This is the key safeguard for the adversarial generator.
    """
    low = int(low)
    high = int(high)
    if low > high:
        low, high = high, low
    if low == high:
        return low
    return int(rng.integers(low, high + 1))


def _clamp(value: int, low: int, high: int) -> int:
    return int(max(low, min(high, value)))


def _shuffle_items(rng: np.random.Generator, items: list[Item]) -> list[Item]:
    indices = np.arange(len(items))
    rng.shuffle(indices)
    return [items[i] for i in indices]


def _uniform_items(
    rng: np.random.Generator,
    n_items: int,
    weight_range: tuple[int, int],
    value_range: tuple[int, int],
) -> list[Item]:
    low_w, high_w = weight_range
    low_v, high_v = value_range
    items: list[Item] = []

    for _ in range(n_items):
        w = _safe_randint_inclusive(rng, low_w, high_w)
        v = _safe_randint_inclusive(rng, low_v, high_v)
        items.append(Item(weight=w, value=v))

    return items


def _compute_capacity_from_ratio(
    items: Sequence[Item],
    capacity_ratio: float,
    low_w: int,
    high_w: int,
) -> int:
    total_weight = sum(item.weight for item in items)
    raw_capacity = int(round(total_weight * capacity_ratio))
    min_capacity = max(1, low_w)
    max_capacity = max(min_capacity, total_weight - 1 if total_weight > 1 else total_weight)
    if max_capacity <= 0:
        max_capacity = max(1, high_w)
    return _clamp(raw_capacity, min_capacity, max_capacity)


def _generate_uniform(config: Any, trial: int, seed: int | None) -> KnapsackInstance:
    rng = _rng_from_seed(seed)
    family = "uniform"
    n_items = _get_int(config, "n_items", 50)
    weight_range = _get_range(config, "weight_range", (1, 50))
    value_range = _get_range(config, "value_range", (1, 100))
    capacity_ratio = _get_float(config, "capacity_ratio", 0.4)

    items = _uniform_items(rng, n_items, weight_range, value_range)
    low_w, high_w = weight_range
    capacity = _compute_capacity_from_ratio(items, capacity_ratio, low_w, high_w)

    return KnapsackInstance(
        items=items,
        capacity=capacity,
        family=family,
        trial=trial,
        seed=seed,
        metadata={},
    )


def _generate_correlated(config: Any, trial: int, seed: int | None) -> KnapsackInstance:
    rng = _rng_from_seed(seed)
    family = "correlated"
    n_items = _get_int(config, "n_items", 50)
    weight_range = _get_range(config, "weight_range", (1, 50))
    value_range = _get_range(config, "value_range", (1, 100))
    capacity_ratio = _get_float(config, "capacity_ratio", 0.4)

    low_w, high_w = weight_range
    low_v, high_v = value_range
    items: list[Item] = []

    for _ in range(n_items):
        w = _safe_randint_inclusive(rng, low_w, high_w)
        noise = _safe_randint_inclusive(rng, -(high_w // 3 + 1), high_w // 3 + 1)
        v = _clamp(w * 2 + noise, low_v, high_v)
        items.append(Item(weight=w, value=v))

    capacity = _compute_capacity_from_ratio(items, capacity_ratio, low_w, high_w)

    return KnapsackInstance(
        items=items,
        capacity=capacity,
        family=family,
        trial=trial,
        seed=seed,
        metadata={},
    )


def _generate_weakly_correlated(config: Any, trial: int, seed: int | None) -> KnapsackInstance:
    rng = _rng_from_seed(seed)
    family = "weakly_correlated"
    n_items = _get_int(config, "n_items", 50)
    weight_range = _get_range(config, "weight_range", (1, 50))
    value_range = _get_range(config, "value_range", (1, 100))
    capacity_ratio = _get_float(config, "capacity_ratio", 0.4)

    low_w, high_w = weight_range
    low_v, high_v = value_range
    items: list[Item] = []

    for _ in range(n_items):
        w = _safe_randint_inclusive(rng, low_w, high_w)
        noise = _safe_randint_inclusive(rng, -5, 5)
        v = _clamp(w + noise, low_v, high_v)
        items.append(Item(weight=w, value=v))

    capacity = _compute_capacity_from_ratio(items, capacity_ratio, low_w, high_w)

    return KnapsackInstance(
        items=items,
        capacity=capacity,
        family=family,
        trial=trial,
        seed=seed,
        metadata={},
    )


def _generate_adversarial(config: Any, trial: int, seed: int | None) -> KnapsackInstance:
    """
    Construct a trap for ratio-based greedy methods.

    Idea:
    - Two "synergy" items together form the optimal solution.
    - Four "bait" items have slightly better value/weight ratio individually,
      so ratio greedy tends to choose them first.
    - But the four bait items together give slightly less total value than the
      two synergy items.

    This implementation is designed to be robust: if the requested ranges are too
    restrictive to build a valid trap, it falls back to a safe uniform instance
    rather than crashing.
    """
    rng = _rng_from_seed(seed)
    family = "adversarial"
    n_items = _get_int(config, "n_items", 50)
    weight_range = _get_range(config, "weight_range", (1, 50))
    value_range = _get_range(config, "value_range", (1, 100))

    low_w, high_w = weight_range
    low_v, high_v = value_range

    # Need enough items to build the trap structure.
    if n_items < 6:
        fallback = _generate_uniform(config, trial, seed)
        fallback.family = family
        fallback.metadata["fallback_reason"] = "n_items_too_small"
        return fallback

    # Need enough weight range room so bait items can be smaller than pair items.
    min_pair_weight = max(low_w + 2, 2 * (low_w + 1), 6)
    if high_w < min_pair_weight:
        fallback = _generate_uniform(config, trial, seed)
        fallback.family = family
        fallback.metadata["fallback_reason"] = "weight_range_too_tight"
        return fallback

    pair_weight = _safe_randint_inclusive(rng, min_pair_weight, high_w)

    # Make bait items a bit smaller so that 4 of them fit inside capacity = 2 * pair_weight.
    bait_weight = max(low_w, min(high_w, pair_weight // 2 - 1))

    # If still invalid, safely fall back.
    if bait_weight < low_w or bait_weight > high_w or bait_weight <= 0:
        fallback = _generate_uniform(config, trial, seed)
        fallback.family = family
        fallback.metadata["fallback_reason"] = "invalid_bait_weight"
        return fallback

    capacity = 2 * pair_weight

    # Search for values that create the greedy trap:
    # 4 * bait_value < 2 * pair_value   (optimal pair beats 4 bait items)
    # pair_value / pair_weight < bait_value / bait_weight  (bait ratio is higher)
    candidate_pairs: list[tuple[int, int]] = []
    for bait_value in range(low_v, high_v + 1):
        pair_value = 2 * bait_value + 1
        if pair_value > high_v:
            break
        if (pair_value / pair_weight) < (bait_value / bait_weight):
            candidate_pairs.append((bait_value, pair_value))

    if not candidate_pairs:
        fallback = _generate_uniform(config, trial, seed)
        fallback.family = family
        fallback.metadata["fallback_reason"] = "no_valid_value_trap"
        return fallback

    bait_value, pair_value = candidate_pairs[-1]

    items: list[Item] = []

    # Two globally better items
    items.append(Item(weight=pair_weight, value=pair_value))
    items.append(Item(weight=pair_weight, value=pair_value))

    # Four locally attractive bait items
    for _ in range(4):
        items.append(Item(weight=bait_weight, value=bait_value))

    # Fill the rest with weaker distractors
    remaining = n_items - len(items)
    for _ in range(remaining):
        w = _safe_randint_inclusive(rng, low_w, high_w)

        # Keep distractor ratios modest so they do not dominate the trap.
        max_reasonable_value = int((bait_value / max(1, bait_weight)) * w * 0.75)
        max_reasonable_value = max(low_v, min(high_v, max_reasonable_value))

        if max_reasonable_value < low_v:
            max_reasonable_value = low_v

        v = _safe_randint_inclusive(rng, low_v, max_reasonable_value)
        items.append(Item(weight=w, value=v))

    items = _shuffle_items(rng, items)

    return KnapsackInstance(
        items=items,
        capacity=capacity,
        family=family,
        trial=trial,
        seed=seed,
        metadata={
            "pair_weight": pair_weight,
            "pair_value": pair_value,
            "bait_weight": bait_weight,
            "bait_value": bait_value,
        },
    )


def generate_instance(config: Any, trial: int = 0) -> KnapsackInstance:
    family = str(_get_attr(config, "family", "uniform")).lower()
    base_seed = _get_seed(config)
    actual_seed = None if base_seed is None else base_seed + int(trial)

    generators = {
        "uniform": _generate_uniform,
        "correlated": _generate_correlated,
        "weakly_correlated": _generate_weakly_correlated,
        "adversarial": _generate_adversarial,
    }

    if family not in generators:
        raise ValueError(f"Unknown family '{family}'. Expected one of: {sorted(generators)}")

    generator = generators[family]
    return generator(config, trial, actual_seed)


def generate_instances(config: Any) -> list[KnapsackInstance]:
    n_instances = _get_n_instances(config)
    return [generate_instance(config, trial=trial) for trial in range(n_instances)]


def generate_family_grid(configs: Iterable[Any]) -> list[KnapsackInstance]:
    instances: list[KnapsackInstance] = []
    for config in configs:
        instances.extend(generate_instances(config))
    return instances






# """Synthetic knapsack instance generators."""

# from __future__ import annotations

# from typing import Iterable

# import numpy as np

# from src.config import GenerationConfig, Item, KnapsackInstance
# from src.utils import make_rng, validate_instance


# def _compute_capacity(weights: np.ndarray, capacity_ratio: float) -> int:
#     capacity = max(1, int(round(weights.sum() * capacity_ratio)))
#     return min(capacity, int(weights.sum()))


# def _generate_uniform(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
#     rng = make_rng(seed)
#     low_w, high_w = config.weight_range
#     low_v, high_v = config.value_range
#     weights = rng.integers(low_w, high_w + 1, size=config.n_items)
#     values = rng.integers(low_v, high_v + 1, size=config.n_items)
#     items = tuple(Item(int(w), int(v)) for w, v in zip(weights, values, strict=True))
#     instance = KnapsackInstance(
#         items=items,
#         capacity=_compute_capacity(weights, config.capacity_ratio),
#         family=config.family,
#         trial=trial,
#         seed=seed,
#     )
#     validate_instance(instance)
#     return instance


# def _generate_correlated_like(
#     config: GenerationConfig,
#     trial: int,
#     seed: int,
#     noise_scale: int,
# ) -> KnapsackInstance:
#     rng = make_rng(seed)
#     low_w, high_w = config.weight_range
#     weights = rng.integers(low_w, high_w + 1, size=config.n_items)
#     noise = rng.integers(-noise_scale, noise_scale + 1, size=config.n_items)
#     values = np.maximum(1, weights + noise)
#     items = tuple(Item(int(w), int(v)) for w, v in zip(weights, values, strict=True))
#     instance = KnapsackInstance(
#         items=items,
#         capacity=_compute_capacity(weights, config.capacity_ratio),
#         family=config.family,
#         trial=trial,
#         seed=seed,
#     )
#     validate_instance(instance)
#     return instance


# def _generate_correlated(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
#     return _generate_correlated_like(config, trial, seed, noise_scale=max(6, config.correlation_noise))


# def _generate_weakly_correlated(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
#     return _generate_correlated_like(config, trial, seed, noise_scale=max(2, config.correlation_noise // 3))


# def _generate_adversarial(config: GenerationConfig, trial: int, seed: int) -> KnapsackInstance:
#     """Generate interpretable greedy traps.

#     Construction:
#     - A high-ratio bait item that ratio-greedy chooses first.
#     - Two medium "synergy" items whose combined value beats the bait.
#     - Tiny filler items that tempt weight-greedy.
#     - One flashy high-value heavy item that can mislead value-greedy.
#     """

#     rng = make_rng(seed)
#     low_w, high_w = config.weight_range
#     avg_weight = max(2, (low_w + high_w) // 2)
#     target_capacity = max(12, int(round(config.n_items * avg_weight * config.capacity_ratio)))

#     pair_weight = max(2, target_capacity // 2)
#     capacity = pair_weight * 2
#     bait_weight = min(capacity - 1, pair_weight + 1)
#     pair_value = max(3, int(round(1.25 * pair_weight)))
#     bait_value = int(np.floor(1.30 * bait_weight))

#     items: list[Item] = [
#         Item(bait_weight, bait_value),
#         Item(pair_weight, pair_value),
#         Item(pair_weight, pair_value),
#     ]

#     remaining = max(0, config.n_items - len(items))
#     if remaining >= 1:
#         heavy_weight = min(max(pair_weight + 2, int(capacity * 0.9)), capacity + max(2, pair_weight // 3))
#         heavy_value = max(pair_value + 1, int(round(1.55 * pair_weight)))
#         items.append(Item(heavy_weight, heavy_value))
#         remaining -= 1

#     filler_count = max(0, remaining // 2)
#     for _ in range(filler_count):
#         weight = int(rng.integers(low_w, max(low_w + 1, min(high_w, max(2, pair_weight // 6)) + 1)))
#         value = max(1, weight)
#         items.append(Item(weight, value))

#     while len(items) < config.n_items:
#         weight = int(rng.integers(max(low_w, max(2, pair_weight // 5)), min(high_w, pair_weight) + 1))
#         value = max(1, int(round(weight * rng.uniform(0.85, 1.05))))
#         items.append(Item(weight, value))

#     instance = KnapsackInstance(
#         items=tuple(items[: config.n_items]),
#         capacity=capacity,
#         family=config.family,
#         trial=trial,
#         seed=seed,
#     )
#     validate_instance(instance)
#     return instance


# def generate_instance(config: GenerationConfig, trial: int = 0, seed: int | None = None) -> KnapsackInstance:
#     """Generate a single knapsack instance."""
#     actual_seed = config.seed + trial if seed is None else seed
#     family_map = {
#         "uniform": _generate_uniform,
#         "correlated": _generate_correlated,
#         "weakly_correlated": _generate_weakly_correlated,
#         "adversarial": _generate_adversarial,
#     }
#     try:
#         generator = family_map[config.family]
#     except KeyError as exc:
#         raise ValueError(f"Unsupported family: {config.family}") from exc
#     return generator(config, trial, actual_seed)


# def generate_instances(config: GenerationConfig) -> list[KnapsackInstance]:
#     """Generate many instances deterministically."""
#     return [generate_instance(config, trial=trial) for trial in range(config.n_instances)]


# def generate_family_grid(configs: Iterable[GenerationConfig]) -> list[KnapsackInstance]:
#     """Generate instances for a collection of configs."""
#     instances: list[KnapsackInstance] = []
#     for config in configs:
#         instances.extend(generate_instances(config))
#     return instances
