# Dynamic Programming vs Greedy vs Learning-Based Methods for the 0/1 Knapsack Problem

This repository contains the code for a graduate-level project comparing three ways to solve the **0/1 knapsack problem**:

- **Exact optimization** with dynamic programming
- **Greedy heuristics**
- **Learning-based approximations**

The project is designed as a reproducible experimental pipeline. It generates synthetic knapsack instances, trains machine-learning baselines on dynamic-programming-optimal labels, runs all solvers on the same test instances, and produces tables and figures for analysis.

---

## What this project does

The project asks a simple question:

**How do exact, greedy, and learning-based methods compare on the same knapsack problem in terms of solution quality, runtime, scalability, and robustness?**

To answer that, the codebase:

- generates multiple families of knapsack instances
- solves them exactly with dynamic programming
- solves them approximately with several greedy methods
- trains supervised ML models using DP-optimal item labels
- compares all methods using the same metrics
- writes CSV summaries and plots to the `results/` directory

---

## Problem statement

In the **0/1 knapsack problem**, each item has:

- a **weight**
- a **value**

Given a knapsack capacity, the goal is to select a subset of items such that:

- the total weight does **not** exceed the capacity
- the total value is **maximized**

Each item can be chosen **at most once**.

---

## Repository structure

```text
knapsack-project/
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

---

## Main solver families

### Exact solver
- `dp_optimal`
  - exact dynamic programming solver
  - used as the benchmark for optimality gap

### Greedy solvers
- `ratio_greedy`
  - sorts by value-to-weight ratio
- `value_greedy`
  - sorts by value
- `weight_greedy`
  - sorts by weight
- `ratio_greedy_repair`
  - starts from ratio greedy and applies a lightweight repair / local-improvement step

### Learning-based solvers
- `logistic_regression`
- `random_forest`

These models are trained to predict whether an item should belong to the DP-optimal solution.

---

## Instance families

Synthetic knapsack instances are generated from four families:

- `uniform`
  - weights and values sampled independently
- `correlated`
  - values roughly track weights with larger noise
- `weakly_correlated`
  - values track weights with smaller noise
- `adversarial`
  - explicitly designed to create greedy traps and expose failure modes

---

## Environment setup

Python **3.11+** is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the tests

```bash
pytest -q
```

This verifies that:

- dynamic programming is correct on small known instances
- greedy solvers remain feasible
- the ML pipeline can train and predict
- evaluation metrics behave as expected
- data generation is reproducible

---

## Quick sample run

```bash
python scripts/sample_experiment.py
```

This runs a small experiment to confirm that the full pipeline works end to end.

---

## Full experiment run

### Cross-platform single-line version

```bash
python -m src.main --n-values 20,50,100,200 --trials 20 --families uniform,correlated,weakly_correlated,adversarial --train-families uniform,correlated --test-families uniform,correlated,weakly_correlated,adversarial --train-instances 1000 --ml-models logistic_regression,random_forest --seed 42 --output-dir results
```

### Windows PowerShell multiline version

```powershell
python -m src.main `
  --n-values 20,50,100,200 `
  --trials 20 `
  --families uniform,correlated,weakly_correlated,adversarial `
  --train-families uniform,correlated `
  --test-families uniform,correlated,weakly_correlated,adversarial `
  --train-instances 1000 `
  --ml-models logistic_regression,random_forest `
  --seed 42 `
  --output-dir results
```

---

## Useful alternative runs

### Run without adversarial instances

```bash
python -m src.main --families uniform,correlated,weakly_correlated --train-families uniform,correlated --test-families uniform,correlated,weakly_correlated
```

### Small verification run

```bash
python -m src.main --n-values 10,16 --trials 2 --families uniform,correlated,weakly_correlated,adversarial --train-families uniform,correlated --test-families uniform,correlated,weakly_correlated,adversarial --train-instances 8 --seed 321 --output-dir results_fixed_test
```

---

## Output files

After a run, outputs are written to the chosen output directory, usually `results/`.

### Tables

- `tables/experiment_results.csv`
- `tables/summary_results.csv`
- `tables/distribution_shift_summary.csv`

### Figures

- `figures/family_comparison.png`
- `figures/gap_boxplot.png`
- `figures/gap_vs_n.png`
- `figures/runtime_vs_n.png`
- `figures/distribution_shift.png`

---

## Evaluation metrics

### Optimality gap
Measures how far a solver is from the exact DP optimum:

\[
\text{Gap}(\%) = \frac{V^* - V_{\text{method}}}{V^*} \times 100
\]

where:

- `V*` is the optimal value returned by dynamic programming
- `V_method` is the value returned by another solver

### Runtime
Measures how long each solver takes.

### Feasibility
Checks whether the solution respects the knapsack capacity constraint.

### Scalability
Measures how accuracy and runtime change as the number of items increases.

### Distribution shift
For ML methods, compares:
- **in-distribution performance**
- **out-of-distribution performance**

This tests whether a model trained on some families still works well on unseen families.

---

## Learning-based pipeline

The ML solvers are trained from exact dynamic-programming solutions.

### Training process

1. Generate synthetic knapsack instances
2. Solve them exactly with dynamic programming
3. Label each item:
   - `1` if it appears in the optimal solution
   - `0` otherwise
4. Build item-level feature vectors
5. Train the classifier

### Features used

- item weight
- item value
- value-to-weight ratio
- capacity
- number of items
- normalized weight
- normalized value
- rank by ratio
- rank by value
- relative weight and value statistics

### Inference

At test time:

1. the model scores items
2. items are ranked by predicted usefulness
3. feasible items are added greedily until capacity is reached

This guarantees that the final ML solution is always valid.

---

## Reproducibility

The project is set up for repeatable runs:

- seeds are fixed for instance generation and model training
- training and test data are separated
- tables are written to CSV
- plots are regenerated from experiment outputs
- tests check correctness and consistency
- package versions should be pinned for strict cross-machine reproducibility

A recommended reproducible workflow is:

```bash
cd knapsack-project
python -m pip freeze > requirements-lock.txt
pytest -q
python -m src.main --n-values 20,50,100 --trials 10 --train-instances 250 --seed 42 --output-dir results_seed42
```

---

## Main findings from our reported project run

Our reported results support the following conclusions:

- **DP Optimal** always achieves zero optimality gap
- **Ratio Greedy + Repair** is the strongest practical heuristic
- **Ratio Greedy** is also strong, but slightly worse than the repaired version
- **Value Greedy** and especially **Weight Greedy** perform much worse
- **Logistic Regression** and **Random Forest** are competitive on familiar data
- both ML models degrade noticeably under **distribution shift**

In short:

- use **DP** when exact optimality is essential
- use **Ratio Greedy + Repair** when you want a fast and strong approximation
- use **learning-based methods** when fast inference matters and training / test distributions are similar

---

## Key Figures

### Optimality Gap vs Problem Size

![Optimality gap by solver and problem size](results/figures/gap_vs_n.png)

DP maintains zero optimality gap across all sizes. Ratio Greedy + Repair is the strongest practical heuristic, while greedy variants and ML methods show increasing gaps as problems grow larger.

### Runtime vs Problem Size

![Runtime scaling by solver](results/figures/runtime_vs_n.png)

Greedy and learning-based methods are much faster than DP. DP's pseudo-polynomial cost becomes dominant at larger instance sizes, while repair and ML overhead remain modest relative to baseline greedy.

---

## Limitations

- The ML approach is **item-wise imitation** of DP decisions, not end-to-end combinatorial learning
- Dynamic programming is exact but scales **pseudo-polynomially** with capacity
- The greedy repair baseline is intentionally lightweight rather than a full local-search framework
- The experiments use synthetic instance families rather than real operational datasets

---

## Future work

Possible extensions include:

- stronger learning architectures for combinatorial optimization
- hybrid DP + ML or heuristic + ML systems
- stronger repair and local-search heuristics
- larger-scale evaluation
- more realistic application-specific datasets

---

## References

Selected foundational references relevant to this project include:

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, and Clifford Stein, *Introduction to Algorithms*, 3rd ed., MIT Press, 2009.
- Silvano Martello and Paolo Toth, *Knapsack Problems: Algorithms and Computer Implementations*, Wiley, 1990.
- Hans Kellerer, Ulrich Pferschy, and David Pisinger, *Knapsack Problems*, Springer, 2004.
- Irwan Bello, Hieu Pham, Quoc V. Le, Mohammad Norouzi, and Samy Bengio, “Neural Combinatorial Optimization with Reinforcement Learning,” ICLR Workshop, 2017.
- Yoshua Bengio, Andrea Lodi, and Antoine Prouvost, “Machine Learning for Combinatorial Optimization: A Methodological Tour d’Horizon,” *European Journal of Operational Research*, 2021.
