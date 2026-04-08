"""CLI entry point for knapsack experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import ExperimentConfig, GenerationConfig
from src.data_generator import generate_family_grid
from src.evaluate import evaluate_solvers, summarize_distribution_shift, summarize_results
from src.greedy_solver import get_greedy_solvers
from src.ml_solver import solve_with_ml, train_ml_models
from src.plot_results import generate_all_plots
from src.utils import ensure_dir, set_global_seed


def _parse_csv_list(raw: str, cast=str) -> tuple:
    return tuple(cast(part.strip()) for part in raw.split(",") if part.strip())


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Compare knapsack solvers.")
    parser.add_argument("--n-values", default="20,50,100")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--families", default="uniform,correlated,weakly_correlated,adversarial")
    parser.add_argument("--train-families", default="uniform,correlated")
    parser.add_argument("--test-families", default="uniform,correlated,weakly_correlated,adversarial")
    parser.add_argument("--train-instances", type=int, default=250)
    parser.add_argument("--ml-models", default="logistic_regression,random_forest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def _build_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        n_values=_parse_csv_list(args.n_values, int),
        trials=args.trials,
        families=_parse_csv_list(args.families, str),
        train_families=_parse_csv_list(args.train_families, str),
        test_families=_parse_csv_list(args.test_families, str),
        ml_models=_parse_csv_list(args.ml_models, str),
        train_instances=args.train_instances,
        seed=args.seed,
        output_dir=Path(args.output_dir),
    )


def _make_generation_configs(
    families: tuple[str, ...],
    n_values: tuple[int, ...],
    instances_per_setting: int,
    seed: int,
    capacity_ratio: float,
    weight_range: tuple[int, int],
    value_range: tuple[int, int],
    correlation_noise: int,
) -> list[GenerationConfig]:
    configs: list[GenerationConfig] = []
    offset = 0
    for family in families:
        for n_items in n_values:
            configs.append(
                GenerationConfig(
                    family=family,
                    n_items=n_items,
                    n_instances=instances_per_setting,
                    weight_range=weight_range,
                    value_range=value_range,
                    capacity_ratio=capacity_ratio,
                    seed=seed + offset,
                    correlation_noise=correlation_noise,
                )
            )
            offset += 1000
    return configs


def run_experiment(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full train/evaluate/plot pipeline."""
    set_global_seed(config.seed)
    output_dir = ensure_dir(Path(config.output_dir))
    tables_dir = ensure_dir(output_dir / "tables")
    figures_dir = ensure_dir(output_dir / "figures")

    train_configs = _make_generation_configs(
        families=config.train_families,
        n_values=config.n_values,
        instances_per_setting=config.train_instances,
        seed=config.seed,
        capacity_ratio=config.capacity_ratio,
        weight_range=config.weight_range,
        value_range=config.value_range,
        correlation_noise=config.correlation_noise,
    )
    train_instances = generate_family_grid(train_configs)
    trained_models = train_ml_models(config.ml_models, train_instances, config.train_families)

    test_configs = _make_generation_configs(
        families=config.test_families,
        n_values=config.n_values,
        instances_per_setting=config.trials,
        seed=config.seed + 10_000,
        capacity_ratio=config.capacity_ratio,
        weight_range=config.weight_range,
        value_range=config.value_range,
        correlation_noise=config.correlation_noise,
    )
    test_instances = generate_family_grid(test_configs)

    solvers = {"dp_optimal": lambda instance: None}
    solvers.update(get_greedy_solvers())
    solvers.update(
        {
            name: (lambda instance, trained_model=model: solve_with_ml(instance, trained_model))
            for name, model in trained_models.items()
        }
    )

    results = evaluate_solvers(test_instances, solvers)
    summary = summarize_results(results)
    shift_summary = summarize_distribution_shift(results)

    results.to_csv(tables_dir / "experiment_results.csv", index=False)
    summary.to_csv(tables_dir / "summary_results.csv", index=False)
    shift_summary.to_csv(tables_dir / "distribution_shift_summary.csv", index=False)

    generate_all_plots(results, summary, shift_summary, figures_dir)
    return results, summary, shift_summary


def _print_terminal_summary(summary: pd.DataFrame, shift_summary: pd.DataFrame, output_dir: Path) -> None:
    best_by_gap = (
        summary.groupby("solver")["mean_gap"].mean().sort_values().head(3).round(3).to_dict()
        if not summary.empty
        else {}
    )
    print("Top solvers by mean optimality gap:", best_by_gap)
    if not shift_summary.empty:
        print("Distribution shift summary:")
        print(shift_summary.round(3).to_string(index=False))
    print(f"Results written to: {output_dir.resolve()}")


def main() -> None:
    """Run the CLI experiment."""
    args = parse_args()
    config = _build_experiment_config(args)
    _, summary, shift_summary = run_experiment(config)
    _print_terminal_summary(summary, shift_summary, Path(config.output_dir))


if __name__ == "__main__":
    main()
