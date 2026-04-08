from src.config import GenerationConfig
from src.data_generator import generate_instance, generate_instances


def test_generation_reproducibility() -> None:
    config = GenerationConfig(family="uniform", n_items=10, n_instances=3, seed=7)
    first = generate_instances(config)
    second = generate_instances(config)
    assert first == second


def test_adversarial_family_is_constructed() -> None:
    config = GenerationConfig(family="adversarial", n_items=8, seed=11)
    instance = generate_instance(config)
    assert instance.family == "adversarial"
    assert instance.capacity > 0
    assert len(instance.items) == 8
