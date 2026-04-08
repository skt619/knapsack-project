from itertools import combinations

from src.config import Item, KnapsackInstance
from src.dp_solver import solve_dp


def brute_force_optimal(instance: KnapsackInstance) -> int:
    best = 0
    for r in range(instance.n_items + 1):
        for combo in combinations(range(instance.n_items), r):
            weight = sum(instance.items[i].weight for i in combo)
            value = sum(instance.items[i].value for i in combo)
            if weight <= instance.capacity:
                best = max(best, value)
    return best


def test_dp_returns_known_optimum() -> None:
    instance = KnapsackInstance(
        items=(Item(2, 3), Item(3, 4), Item(4, 8), Item(5, 8), Item(9, 10)),
        capacity=9,
        family="manual",
        trial=0,
    )
    result = solve_dp(instance)
    assert result.total_value == 16
    assert result.total_weight == 9
    assert result.selected_indices == [2, 3]


def test_dp_matches_bruteforce_on_small_instance() -> None:
    instance = KnapsackInstance(
        items=(Item(1, 1), Item(2, 6), Item(3, 10), Item(5, 16), Item(6, 18)),
        capacity=8,
        family="manual",
        trial=1,
    )
    result = solve_dp(instance)
    assert result.total_value == brute_force_optimal(instance)


def test_memory_optimized_dp_matches_optimal_value() -> None:
    instance = KnapsackInstance(
        items=(Item(2, 6), Item(2, 10), Item(3, 12), Item(1, 7)),
        capacity=5,
        family="manual",
        trial=2,
    )
    full = solve_dp(instance)
    compact = solve_dp(instance, use_memory_optimized=True)
    assert compact.total_value == full.total_value


def test_dp_matches_bruteforce_on_second_small_instance() -> None:
    instance = KnapsackInstance(
        items=(Item(3, 4), Item(4, 5), Item(7, 10), Item(8, 11), Item(9, 13), Item(2, 3)),
        capacity=13,
        family="manual",
        trial=3,
    )
    result = solve_dp(instance)
    assert result.total_value == brute_force_optimal(instance)
