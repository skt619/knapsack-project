from src.config import GenerationConfig
from src.data_generator import generate_instance
from src.dp_solver import solve_dp
from src.greedy_solver import get_greedy_solvers, solve_ratio_greedy, solve_ratio_greedy_repair


def test_all_greedy_solvers_return_feasible_solutions() -> None:
    instance = generate_instance(GenerationConfig(family="uniform", n_items=12, seed=5))
    for solver in get_greedy_solvers().values():
        result = solver(instance)
        assert result.feasible
        assert result.total_weight <= instance.capacity


def test_repair_is_not_worse_than_ratio_greedy_on_adversarial_instance() -> None:
    instance = generate_instance(GenerationConfig(family="adversarial", n_items=10, seed=4))
    base = solve_ratio_greedy(instance)
    repaired = solve_ratio_greedy_repair(instance)
    assert repaired.total_value >= base.total_value


def test_adversarial_instance_causes_ratio_greedy_gap() -> None:
    instance = generate_instance(GenerationConfig(family="adversarial", n_items=10, seed=4))
    greedy = solve_ratio_greedy(instance)
    optimal = solve_dp(instance)
    assert greedy.total_value < optimal.total_value
