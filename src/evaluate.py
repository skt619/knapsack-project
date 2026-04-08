"""Experiment evaluation and summarization."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from src.config import KnapsackInstance
from src.dp_solver import solve_dp


SolverCallable = Callable[[KnapsackInstance], Any]


def evaluate_solvers(
    instances: list[KnapsackInstance],
    solvers: dict[str, SolverCallable],
) -> pd.DataFrame:
    """Run all solvers on all instances using DP as the benchmark."""
    rows: list[dict[str, Any]] = []
    for instance in instances:
        optimal_result = solve_dp(instance)
        for solver_name, solver in solvers.items():
            result = optimal_result if solver_name == "dp_optimal" else solver(instance)
            optimality_gap_percent = 0.0
            if optimal_result.total_value > 0:
                optimality_gap_percent = max(
                    0.0,
                    (optimal_result.total_value - result.total_value) / optimal_result.total_value * 100.0,
                )

            train_families = result.metadata.get("train_families") if result.metadata else None
            if train_families:
                distribution_regime = (
                    "in_distribution" if instance.family in train_families else "out_of_distribution"
                )
            else:
                distribution_regime = "not_applicable"

            rows.append(
                {
                    "solver": solver_name,
                    "family": instance.family,
                    "trial": instance.trial,
                    "n_items": instance.n_items,
                    "capacity": instance.capacity,
                    "value": result.total_value,
                    "weight": result.total_weight,
                    "feasible": result.feasible,
                    "runtime_seconds": result.runtime_seconds,
                    "optimal_value": optimal_result.total_value,
                    "optimal_weight": optimal_result.total_weight,
                    "optimality_gap_percent": optimality_gap_percent,
                    "distribution_regime": distribution_regime,
                    "raw_predicted_positives": result.metadata.get("raw_predicted_positives"),
                    "repair_used": result.metadata.get("repair_used", False),
                }
            )
    return pd.DataFrame(rows)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate performance metrics by solver, family, and size."""
    ratio_reference = (
        results[results["solver"] == "ratio_greedy"][
            ["family", "trial", "n_items", "optimality_gap_percent", "value"]
        ]
        .rename(
            columns={
                "optimality_gap_percent": "ratio_gap",
                "value": "ratio_value",
            }
        )
    )
    enriched = results.merge(ratio_reference, on=["family", "trial", "n_items"], how="left")
    enriched["beats_ratio_greedy"] = enriched["value"] > enriched["ratio_value"]

    summary = (
        enriched.groupby(["solver", "family", "n_items", "distribution_regime"], dropna=False)
        .agg(
            mean_gap=("optimality_gap_percent", "mean"),
            median_gap=("optimality_gap_percent", "median"),
            std_gap=("optimality_gap_percent", "std"),
            worst_gap=("optimality_gap_percent", "max"),
            mean_runtime=("runtime_seconds", "mean"),
            feasibility_rate=("feasible", "mean"),
            mean_value=("value", "mean"),
            win_rate_vs_ratio_greedy=("beats_ratio_greedy", "mean"),
            instances=("trial", "count"),
        )
        .reset_index()
        .fillna({"std_gap": 0.0, "win_rate_vs_ratio_greedy": 0.0})
    )
    return summary


def summarize_distribution_shift(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize ML performance in- vs out-of-distribution."""
    ml_results = results[results["distribution_regime"].isin(["in_distribution", "out_of_distribution"])]
    if ml_results.empty:
        return pd.DataFrame(
            columns=[
                "solver",
                "distribution_regime",
                "mean_gap",
                "median_gap",
                "mean_runtime",
                "feasibility_rate",
                "instances",
            ]
        )

    summary = (
        ml_results.groupby(["solver", "distribution_regime"])
        .agg(
            mean_gap=("optimality_gap_percent", "mean"),
            median_gap=("optimality_gap_percent", "median"),
            mean_runtime=("runtime_seconds", "mean"),
            feasibility_rate=("feasible", "mean"),
            instances=("trial", "count"),
        )
        .reset_index()
    )
    return summary
