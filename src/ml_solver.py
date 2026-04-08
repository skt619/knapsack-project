"""Learning-based knapsack baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import KnapsackInstance, SolverResult
from src.dp_solver import solve_dp
from src.utils import compute_solution_stats, dense_ranks_desc, timed_call, validate_instance

FEATURE_COLUMNS = [
    "weight",
    "value",
    "ratio",
    "capacity",
    "n_items",
    "normalized_weight",
    "normalized_value",
    "rank_ratio",
    "rank_value",
    "weight_vs_mean",
    "value_vs_mean",
]


@dataclass
class TrainedMLModel:
    """Serialized training artifact for a learned solver."""

    name: str
    estimator: Any
    feature_columns: list[str]
    train_families: tuple[str, ...]


def extract_item_features(instance: KnapsackInstance) -> pd.DataFrame:
    """Convert a knapsack instance into item-level features."""
    validate_instance(instance)
    weights = np.array([item.weight for item in instance.items], dtype=float)
    values = np.array([item.value for item in instance.items], dtype=float)
    ratios = values / weights
    ratio_ranks = dense_ranks_desc(ratios.tolist())
    value_ranks = dense_ranks_desc(values.tolist())
    mean_weight = float(weights.mean())
    mean_value = float(values.mean())

    frame = pd.DataFrame(
        {
            "weight": weights,
            "value": values,
            "ratio": ratios,
            "capacity": float(instance.capacity),
            "n_items": float(instance.n_items),
            "normalized_weight": weights / max(1.0, float(instance.capacity)),
            "normalized_value": values / max(1.0, values.max()),
            "rank_ratio": ratio_ranks,
            "rank_value": value_ranks,
            "weight_vs_mean": weights / max(1e-9, mean_weight),
            "value_vs_mean": values / max(1e-9, mean_value),
        }
    )
    return frame[FEATURE_COLUMNS]


def build_labeled_dataset(instances: list[KnapsackInstance]) -> pd.DataFrame:
    """Generate item-level supervised data from DP-optimal labels."""
    rows: list[pd.DataFrame] = []
    for instance in instances:
        optimal = solve_dp(instance)
        labels = np.zeros(instance.n_items, dtype=int)
        labels[optimal.selected_indices] = 1
        features = extract_item_features(instance)
        features["label"] = labels
        features["family"] = instance.family
        features["trial"] = instance.trial
        rows.append(features)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=FEATURE_COLUMNS + ["label"])


def _make_estimator(model_name: str) -> Any:
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=None,
            class_weight="balanced_subsample",
        )
    if model_name == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(max_depth=6, random_state=42, class_weight="balanced")
    raise ValueError(f"Unsupported ML model: {model_name}")


def train_ml_model(model_name: str, instances: list[KnapsackInstance], train_families: tuple[str, ...]) -> TrainedMLModel:
    """Train one supervised item-selection model."""
    dataset = build_labeled_dataset(instances)
    estimator = _make_estimator(model_name)
    estimator.fit(dataset[FEATURE_COLUMNS], dataset["label"])
    return TrainedMLModel(
        name=model_name,
        estimator=estimator,
        feature_columns=list(FEATURE_COLUMNS),
        train_families=train_families,
    )


def train_ml_models(
    model_names: list[str] | tuple[str, ...],
    instances: list[KnapsackInstance],
    train_families: tuple[str, ...],
) -> dict[str, TrainedMLModel]:
    """Train multiple ML solvers."""
    return {
        model_name: train_ml_model(model_name, instances, train_families=train_families)
        for model_name in model_names
    }


def _predict_scores(model: TrainedMLModel, instance: KnapsackInstance) -> np.ndarray:
    features = extract_item_features(instance)
    estimator = model.estimator
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(features)[:, 1]
        return np.asarray(probabilities, dtype=float)
    scores = estimator.decision_function(features)
    return np.asarray(scores, dtype=float)


def solve_with_ml(instance: KnapsackInstance, model: TrainedMLModel) -> SolverResult:
    """Convert predicted inclusion scores into a feasible knapsack solution."""
    validate_instance(instance)

    def _run_inference() -> tuple[list[int], dict[str, Any]]:
        scores = _predict_scores(model, instance)
        raw_predicted_positives = int((scores >= 0.5).sum())
        ordered_indices = list(np.argsort(-scores))

        selected_indices: list[int] = []
        total_weight = 0
        repair_needed = False
        for index in ordered_indices:
            item = instance.items[int(index)]
            if total_weight + item.weight <= instance.capacity:
                selected_indices.append(int(index))
                total_weight += item.weight
            else:
                repair_needed = True

        return sorted(selected_indices), {
            "raw_predicted_positives": raw_predicted_positives,
            "repair_used": repair_needed,
            "train_families": list(model.train_families),
        }

    (selected_indices, metadata), runtime_seconds = timed_call(_run_inference)
    total_value, total_weight, feasible = compute_solution_stats(instance, selected_indices)
    return SolverResult(
        solver=model.name,
        selected_indices=selected_indices,
        total_value=total_value,
        total_weight=total_weight,
        feasible=feasible,
        runtime_seconds=runtime_seconds,
        metadata=metadata,
    )
