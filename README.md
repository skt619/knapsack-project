# Dynamic Programming vs Greedy vs Learning-Based Methods for the 0/1 Knapsack Problem

This repository is a compact empirical research codebase for a two-person graduate algorithms/AI project comparing exact optimization, greedy heuristics, and learning-based approximations for the 0/1 Knapsack problem. The implementation is designed to support both reproducible experiments and an IEEE-style project report.

## Project Overview

We study six research questions:

1. How close do greedy and ML methods get to the DP optimum?
2. Which instance families favor greedy heuristics?
3. When do greedy heuristics fail badly?
4. Can ML outperform simple greedy baselines on average?
5. Does ML generalize poorly under distribution shift?
6. How does runtime scale with the number of items?

The codebase includes exact dynamic programming, multiple greedy baselines including a local-improvement repair method, supervised ML baselines trained on DP-optimal labels, synthetic instance families with explicit adversarial cases, and end-to-end evaluation with summary tables and publication-ready plots.

## Problem Statement

Given items with integer weights and values and a knapsack capacity, choose a subset maximizing total value without exceeding capacity. Each item may be selected at most once.

## Repository Structure

```text
knapsack-project/
  data/
  notebooks/
  report/
    METHODS_NOTES.md
    REPORT_OUTLINE.md
  results/
    figures/
    tables/
  scripts/
    sample_experiment.py
  src/
    __init__.py
    config.py
    data_generator.py
    dp_solver.py
    evaluate.py
    greedy_solver.py
    main.py
    ml_solver.py
    plot_results.py
    utils.py
  tests/
    test_data_generator.py
    test_dp_solver.py
    test_evaluate.py
    test_greedy_solver.py
    test_ml_solver.py
    test_utils.py
  README.md
  requirements.txt
```

## Environment Setup

Python 3.11+ is required.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproducibility

- Fixed seeds control Python, NumPy, sklearn, training-data generation, and test-data generation.
- Training and test instances use different seed offsets, so held-out evaluation is separated from training data.
- All tables are written to CSV so reported metrics can be regenerated without rerunning plotting code.
- The CLI commands below are the same commands intended for the report workflow.

Recommended reproducible workflow:

```bash
cd knapsack-project
python -m pip freeze > requirements-lock.txt
pytest
python -m src.main --n-values 20,50,100 --trials 10 --train-instances 250 --seed 42 --output-dir results
```

For repeatable report generation, keep the same seed, store the exact package snapshot in `requirements-lock.txt`, and write each experimental run to its own output directory, for example `results_seed42/`.

## Solver Families

- `dp_optimal`: exact tabulation DP with solution reconstruction
- `ratio_greedy`: sort by value/weight ratio
- `value_greedy`: sort by item value
- `weight_greedy`: sort by ascending weight
- `ratio_greedy_repair`: ratio greedy followed by a simple add/swap local-improvement step
- `logistic_regression`: supervised item-selection prediction with feasible decoding
- `random_forest`: nonlinear supervised baseline with feasible decoding

## Instance Families

- `uniform`: weights and values sampled independently
- `correlated`: values roughly track weights with larger noise
- `weakly_correlated`: values track weights with smaller noise
- `adversarial`: explicit greedy traps with a high-ratio bait item, a better two-item combination, small filler items, and a heavy flashy item

## Running Full Experiments

```bash
python -m src.main ^
  --n-values 20,50,100,200 ^
  --trials 20 ^
  --families uniform,correlated,weakly_correlated,adversarial ^
  --train-families uniform,correlated ^
  --test-families uniform,correlated,weakly_correlated,adversarial ^
  --train-instances 1000 ^
  --ml-models logistic_regression,random_forest ^
  --seed 42 ^
  --output-dir results
```

## Running A Quick Sample Experiment

```bash
python scripts/sample_experiment.py
```

## Running Tests

```bash
pytest
```

## Outputs

After a run, these files are created under `results/`:

- `tables/experiment_results.csv`
- `tables/summary_results.csv`
- `tables/distribution_shift_summary.csv`
- `figures/runtime_vs_n.png`
- `figures/gap_vs_n.png`
- `figures/gap_boxplot.png`
- `figures/family_comparison.png`
- `figures/distribution_shift.png`

## Limitations and Future Extensions

- The ML framing is item-wise imitation of DP decisions rather than end-to-end combinatorial learning.
- DP is exact but scales pseudo-polynomially with capacity.
- The greedy repair baseline is intentionally lightweight rather than a full local-search framework.
- Additional instance families and richer features could deepen the distribution-shift analysis.
