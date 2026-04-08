"""Plot experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils import ensure_dir

PLOT_STYLE = {
    "figure.figsize": (7.0, 4.25),
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
}

SOLVER_COLORS = {
    "dp_optimal": "#1b1f3b",
    "ratio_greedy": "#1f77b4",
    "ratio_greedy_repair": "#17becf",
    "value_greedy": "#ff7f0e",
    "weight_greedy": "#2ca02c",
    "logistic_regression": "#d62728",
    "random_forest": "#9467bd",
    "decision_tree": "#8c564b",
}


def _apply_style() -> None:
    plt.rcParams.update(PLOT_STYLE)


def _save(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    ensure_dir(output_dir)
    fig.tight_layout()
    fig.savefig(output_dir / filename, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_vs_n(summary: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    aggregated = (
        summary.groupby(["solver", "n_items"], as_index=False)["mean_runtime"]
        .mean()
        .sort_values(["solver", "n_items"])
    )
    fig, ax = plt.subplots()
    for solver, group in aggregated.groupby("solver"):
        ax.plot(
            group["n_items"],
            group["mean_runtime"],
            marker="o",
            linewidth=1.8,
            label=solver,
            color=SOLVER_COLORS.get(solver),
        )
    ax.set_title("Runtime vs Number of Items")
    ax.set_xlabel("Number of items")
    ax.set_ylabel("Average runtime (seconds)")
    ax.legend(frameon=False, ncol=2)
    _save(fig, output_dir, "runtime_vs_n.png")


def plot_gap_vs_n(summary: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    aggregated = (
        summary.groupby(["solver", "n_items"], as_index=False)["mean_gap"]
        .mean()
        .sort_values(["solver", "n_items"])
    )
    fig, ax = plt.subplots()
    for solver, group in aggregated.groupby("solver"):
        ax.plot(
            group["n_items"],
            group["mean_gap"],
            marker="o",
            linewidth=1.8,
            label=solver,
            color=SOLVER_COLORS.get(solver),
        )
    ax.set_title("Optimality Gap vs Number of Items")
    ax.set_xlabel("Number of items")
    ax.set_ylabel("Average optimality gap (%)")
    ax.legend(frameon=False, ncol=2)
    _save(fig, output_dir, "gap_vs_n.png")


def plot_gap_boxplot(results: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    solver_order = sorted(results["solver"].unique().tolist())
    data = [results.loc[results["solver"] == solver, "optimality_gap_percent"] for solver in solver_order]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    box = ax.boxplot(data, labels=solver_order, patch_artist=True, showfliers=False)
    for patch, solver in zip(box["boxes"], solver_order, strict=True):
        patch.set_facecolor(SOLVER_COLORS.get(solver, "#cccccc"))
        patch.set_alpha(0.65)
    ax.set_title("Distribution of Optimality Gaps")
    ax.set_ylabel("Optimality gap (%)")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, output_dir, "gap_boxplot.png")


def plot_family_comparison(summary: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    family_summary = (
        summary.groupby(["family", "solver"])["mean_gap"]
        .mean()
        .reset_index()
        .pivot(index="family", columns="solver", values="mean_gap")
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    family_summary.plot(kind="bar", ax=ax, color=[SOLVER_COLORS.get(col) for col in family_summary.columns])
    ax.set_title("Family-wise Optimality Gap Comparison")
    ax.set_xlabel("Instance family")
    ax.set_ylabel("Mean optimality gap (%)")
    ax.legend(frameon=False, ncol=2)
    _save(fig, output_dir, "family_comparison.png")


def plot_distribution_shift(shift_summary: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    if shift_summary.empty:
        return
    pivoted = (
        shift_summary.pivot(index="solver", columns="distribution_regime", values="mean_gap")
        .fillna(0.0)
        .sort_index()
    )
    fig, ax = plt.subplots()
    pivoted.plot(
        kind="bar",
        ax=ax,
        color=["#4c72b0", "#dd8452"],
        width=0.75,
    )
    ax.set_title("ML In-Distribution vs OOD Gap")
    ax.set_xlabel("ML solver")
    ax.set_ylabel("Mean optimality gap (%)")
    ax.legend(frameon=False, title="Regime")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, output_dir, "distribution_shift.png")


def generate_all_plots(results: pd.DataFrame, summary: pd.DataFrame, shift_summary: pd.DataFrame, output_dir: Path) -> None:
    """Generate the complete figure set."""
    ensure_dir(output_dir)
    plot_runtime_vs_n(summary, output_dir)
    plot_gap_vs_n(summary, output_dir)
    plot_gap_boxplot(results, output_dir)
    plot_family_comparison(summary, output_dir)
    plot_distribution_shift(shift_summary, output_dir)
