from src.config import GenerationConfig
from src.data_generator import generate_family_grid
from src.ml_solver import build_labeled_dataset, solve_with_ml, train_ml_models


def test_ml_dataset_contains_expected_columns() -> None:
    configs = [
        GenerationConfig(family="uniform", n_items=8, n_instances=2, seed=3),
        GenerationConfig(family="correlated", n_items=8, n_instances=2, seed=30),
    ]
    instances = generate_family_grid(configs)
    dataset = build_labeled_dataset(instances)
    assert {"weight", "value", "ratio", "label", "family", "trial"}.issubset(dataset.columns)
    assert not dataset.empty


def test_ml_model_trains_and_returns_feasible_solution() -> None:
    train_configs = [GenerationConfig(family="uniform", n_items=8, n_instances=4, seed=12)]
    train_instances = generate_family_grid(train_configs)
    models = train_ml_models(["logistic_regression"], train_instances, train_families=("uniform",))
    test_instance = train_instances[0]
    result = solve_with_ml(test_instance, models["logistic_regression"])
    assert result.feasible
    assert result.total_weight <= test_instance.capacity
