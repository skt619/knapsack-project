from src.config import Item, KnapsackInstance
from src.utils import compute_solution_stats, dense_ranks_desc


def test_dense_ranks_desc_handles_ties() -> None:
    assert dense_ranks_desc([5.0, 7.0, 7.0, 1.0]) == [2, 1, 1, 3]


def test_compute_solution_stats() -> None:
    instance = KnapsackInstance(
        items=(Item(2, 3), Item(4, 7), Item(3, 5)),
        capacity=6,
        family="manual",
        trial=0,
    )
    total_value, total_weight, feasible = compute_solution_stats(instance, [0, 2])
    assert (total_value, total_weight, feasible) == (8, 5, True)
