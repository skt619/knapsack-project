import pandas as pd

from src.config import Item, KnapsackInstance, SolverResult
from src.evaluate import evaluate_solvers, summarize_distribution_shift, summarize_results


def test_evaluation_metrics_are_correct() -> None:
    instance = KnapsackInstance(
        items=(Item(2, 4), Item(3, 5), Item(4, 10)),
        capacity=6,
        family="manual",
        trial=0,
    )

    def weak_solver(_: KnapsackInstance) -> SolverResult:
        return SolverResult(
            solver="weak",
            selected_indices=[0, 1],
            total_value=9,
            total_weight=5,
            feasible=True,
            runtime_seconds=0.001,
            metadata={},
        )

    results = evaluate_solvers(instances=[instance], solvers={"dp_optimal": lambda x: None, "weak": weak_solver})
    weak_row = results[results["solver"] == "weak"].iloc[0]
    assert weak_row["optimal_value"] == 14
    assert round(float(weak_row["optimality_gap_percent"]), 3) == round((14 - 9) / 14 * 100.0, 3)


def test_summary_contains_distribution_shift_metrics() -> None:
    frame = pd.DataFrame(
        [
            {
                "solver": "ratio_greedy",
                "family": "uniform",
                "trial": 0,
                "n_items": 20,
                "capacity": 10,
                "value": 18,
                "weight": 9,
                "feasible": True,
                "runtime_seconds": 0.01,
                "optimal_value": 25,
                "optimal_weight": 10,
                "optimality_gap_percent": 28.0,
                "distribution_regime": "not_applicable",
                "raw_predicted_positives": None,
                "repair_used": False,
            },
            {
                "solver": "logistic_regression",
                "family": "uniform",
                "trial": 0,
                "n_items": 20,
                "capacity": 10,
                "value": 20,
                "weight": 9,
                "feasible": True,
                "runtime_seconds": 0.01,
                "optimal_value": 25,
                "optimal_weight": 10,
                "optimality_gap_percent": 20.0,
                "distribution_regime": "in_distribution",
                "raw_predicted_positives": 4,
                "repair_used": True,
            },
            {
                "solver": "logistic_regression",
                "family": "adversarial",
                "trial": 1,
                "n_items": 20,
                "capacity": 10,
                "value": 16,
                "weight": 10,
                "feasible": True,
                "runtime_seconds": 0.02,
                "optimal_value": 25,
                "optimal_weight": 10,
                "optimality_gap_percent": 36.0,
                "distribution_regime": "out_of_distribution",
                "raw_predicted_positives": 5,
                "repair_used": True,
            },
        ]
    )
    summary = summarize_results(frame)
    shift = summarize_distribution_shift(frame)
    assert "distribution_regime" in summary.columns
    assert set(shift["distribution_regime"]) == {"in_distribution", "out_of_distribution"}
    ood_gap = shift.loc[shift["distribution_regime"] == "out_of_distribution", "mean_gap"].iloc[0]
    ind_gap = shift.loc[shift["distribution_regime"] == "in_distribution", "mean_gap"].iloc[0]
    assert ood_gap > ind_gap
