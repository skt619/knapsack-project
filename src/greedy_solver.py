"""Greedy knapsack baselines."""

from __future__ import annotations

from collections.abc import Callable

from src.config import KnapsackInstance, SolverResult
from src.utils import compute_solution_stats, timed_call, validate_instance


def _sorted_indices(instance: KnapsackInstance, key_fn: Callable[[int], tuple[float, float]]) -> list[int]:
    return sorted(range(instance.n_items), key=key_fn, reverse=True)


def _ratio_key(instance: KnapsackInstance, index: int) -> tuple[float, float]:
    item = instance.items[index]
    return (item.value / item.weight, float(item.value))


def _value_key(instance: KnapsackInstance, index: int) -> tuple[float, float]:
    item = instance.items[index]
    return (float(item.value), -float(item.weight))


def _weight_key(instance: KnapsackInstance, index: int) -> tuple[float, float]:
    item = instance.items[index]
    return (-float(item.weight), float(item.value))


def _construct_from_order(instance: KnapsackInstance, ordered_indices: list[int]) -> list[int]:
    selected_indices: list[int] = []
    remaining_capacity = instance.capacity
    for index in ordered_indices:
        item = instance.items[index]
        if item.weight <= remaining_capacity:
            selected_indices.append(index)
            remaining_capacity -= item.weight
    return selected_indices


def _solve_ordered(instance: KnapsackInstance, solver_name: str, ordered_indices: list[int]) -> SolverResult:
    selected_indices, runtime_seconds = timed_call(_construct_from_order, instance, ordered_indices)
    total_value, total_weight, feasible = compute_solution_stats(instance, selected_indices)
    return SolverResult(
        solver=solver_name,
        selected_indices=selected_indices,
        total_value=total_value,
        total_weight=total_weight,
        feasible=feasible,
        runtime_seconds=runtime_seconds,
        metadata={},
    )


def solve_ratio_greedy(instance: KnapsackInstance) -> SolverResult:
    validate_instance(instance)
    ordered_indices = _sorted_indices(instance, lambda index: _ratio_key(instance, index))
    return _solve_ordered(instance, "ratio_greedy", ordered_indices)


def solve_value_greedy(instance: KnapsackInstance) -> SolverResult:
    validate_instance(instance)
    ordered_indices = _sorted_indices(instance, lambda index: _value_key(instance, index))
    return _solve_ordered(instance, "value_greedy", ordered_indices)


def solve_weight_greedy(instance: KnapsackInstance) -> SolverResult:
    validate_instance(instance)
    ordered_indices = _sorted_indices(instance, lambda index: _weight_key(instance, index))
    return _solve_ordered(instance, "weight_greedy", ordered_indices)


def _repair_ratio_solution(instance: KnapsackInstance) -> tuple[list[int], dict[str, int | bool]]:
    """Perform a simple add-or-swap local improvement from ratio greedy."""
    current = solve_ratio_greedy(instance).selected_indices
    selected = set(current)
    current_value, current_weight, _ = compute_solution_stats(instance, sorted(selected))

    improved = True
    swaps_applied = 0
    additions_applied = 0
    while improved:
        improved = False
        omitted = [index for index in range(instance.n_items) if index not in selected]
        for candidate in sorted(omitted, key=lambda idx: _ratio_key(instance, idx), reverse=True):
            candidate_item = instance.items[candidate]
            if current_weight + candidate_item.weight <= instance.capacity:
                selected.add(candidate)
                current_value += candidate_item.value
                current_weight += candidate_item.weight
                additions_applied += 1
                improved = True
                break

            best_swap: tuple[int, int] | None = None
            for chosen in list(selected):
                chosen_item = instance.items[chosen]
                swapped_weight = current_weight - chosen_item.weight + candidate_item.weight
                swapped_value = current_value - chosen_item.value + candidate_item.value
                if swapped_weight <= instance.capacity and swapped_value > current_value:
                    gain = swapped_value - current_value
                    if best_swap is None or gain > best_swap[1]:
                        best_swap = (chosen, gain)

            if best_swap is not None:
                selected.remove(best_swap[0])
                selected.add(candidate)
                current_value, current_weight, _ = compute_solution_stats(instance, sorted(selected))
                swaps_applied += 1
                improved = True
                break

    best_single = max(
        (
            (index, item.value)
            for index, item in enumerate(instance.items)
            if item.weight <= instance.capacity
        ),
        default=None,
        key=lambda pair: pair[1],
    )
    if best_single is not None and best_single[1] > current_value:
        selected = {best_single[0]}

    return sorted(selected), {
        "repair_used": swaps_applied > 0 or additions_applied > 0,
        "swaps_applied": swaps_applied,
        "additions_applied": additions_applied,
    }


def solve_ratio_greedy_repair(instance: KnapsackInstance) -> SolverResult:
    validate_instance(instance)
    (selected_indices, metadata), runtime_seconds = timed_call(_repair_ratio_solution, instance)
    total_value, total_weight, feasible = compute_solution_stats(instance, selected_indices)
    return SolverResult(
        solver="ratio_greedy_repair",
        selected_indices=selected_indices,
        total_value=total_value,
        total_weight=total_weight,
        feasible=feasible,
        runtime_seconds=runtime_seconds,
        metadata=metadata,
    )


def get_greedy_solvers() -> dict[str, Callable[[KnapsackInstance], SolverResult]]:
    return {
        "ratio_greedy": solve_ratio_greedy,
        "value_greedy": solve_value_greedy,
        "weight_greedy": solve_weight_greedy,
        "ratio_greedy_repair": solve_ratio_greedy_repair,
    }
