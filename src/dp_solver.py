"""Exact dynamic-programming knapsack solvers."""

from __future__ import annotations

from src.config import KnapsackInstance, SolverResult
from src.utils import compute_solution_stats, timed_call, validate_instance


def _tabulation_dp(instance: KnapsackInstance) -> tuple[list[int], int, int]:
    """Solve knapsack exactly with classic tabulation and reconstruction.

    Recurrence:
    dp[i][c] = max(dp[i-1][c], dp[i-1][c-w_i] + v_i) for c >= w_i

    Complexity:
    - Time: O(n * C)
    - Memory: O(n * C)
    """

    validate_instance(instance)
    n_items = instance.n_items
    capacity = instance.capacity
    dp = [[0] * (capacity + 1) for _ in range(n_items + 1)]

    for i in range(1, n_items + 1):
        item = instance.items[i - 1]
        for current_capacity in range(capacity + 1):
            without_item = dp[i - 1][current_capacity]
            with_item = without_item
            if item.weight <= current_capacity:
                with_item = dp[i - 1][current_capacity - item.weight] + item.value
            dp[i][current_capacity] = max(without_item, with_item)

    selected_indices: list[int] = []
    current_capacity = capacity
    for i in range(n_items, 0, -1):
        if dp[i][current_capacity] != dp[i - 1][current_capacity]:
            selected_indices.append(i - 1)
            current_capacity -= instance.items[i - 1].weight

    selected_indices.reverse()
    total_value, total_weight, _ = compute_solution_stats(instance, selected_indices)
    return selected_indices, total_value, total_weight


def _memory_optimized_dp(instance: KnapsackInstance) -> tuple[int, int]:
    """Return optimal value and used weight with O(C) memory."""
    validate_instance(instance)
    capacity = instance.capacity
    best_values = [0] * (capacity + 1)

    for item in instance.items:
        for current_capacity in range(capacity, item.weight - 1, -1):
            best_values[current_capacity] = max(
                best_values[current_capacity],
                best_values[current_capacity - item.weight] + item.value,
            )

    optimal_value = best_values[capacity]
    best_weight = next(
        current_capacity
        for current_capacity, value in enumerate(best_values)
        if value == optimal_value
    )
    return optimal_value, best_weight


def solve_dp(instance: KnapsackInstance, use_memory_optimized: bool = False) -> SolverResult:
    """Solve an instance with exact DP."""
    if use_memory_optimized:
        (optimal_value, optimal_weight), runtime_seconds = timed_call(_memory_optimized_dp, instance)
        return SolverResult(
            solver="dp_memory_optimized",
            selected_indices=[],
            total_value=optimal_value,
            total_weight=optimal_weight,
            feasible=optimal_weight <= instance.capacity,
            runtime_seconds=runtime_seconds,
            metadata={"reconstruction_available": False},
        )

    (selected_indices, total_value, total_weight), runtime_seconds = timed_call(_tabulation_dp, instance)
    return SolverResult(
        solver="dp_optimal",
        selected_indices=selected_indices,
        total_value=total_value,
        total_weight=total_weight,
        feasible=total_weight <= instance.capacity,
        runtime_seconds=runtime_seconds,
        metadata={"reconstruction_available": True},
    )
