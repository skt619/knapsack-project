# IEEE-Style Report Outline

## Abstract
- Summarize the comparison between dynamic programming, greedy heuristics, and learning-based approximations for 0/1 Knapsack.
- Highlight findings on optimality gap, runtime scaling, adversarial failure modes, and ML distribution shift.

## Introduction
- Introduce 0/1 Knapsack as a canonical NP-hard combinatorial optimization problem.
- Motivate comparing exact, heuristic, and learning-based approaches.

## Importance / Applications
- Resource allocation
- Budgeted selection
- Packing and scheduling analogues
- AI decision-making under constraints

## Problem Statement
- Formalize the item set, capacity constraint, objective, and 0/1 decision variables.
- State the empirical goal: compare exact, greedy, and learned policies across multiple instance families.

## Methodology
- Instance families: uniform, correlated, weakly correlated, adversarial
- Exact solver: tabulation dynamic programming with reconstruction
- Greedy baselines: ratio, value, weight, ratio plus local repair
- ML baselines: logistic regression and random forest trained on DP-optimal item labels
- Feasible decoding from predicted inclusion scores

## Experiments
- Solution quality, optimality gap, runtime, and feasibility
- Scaling study over multiple `n_items` values
- Family-wise comparison across all synthetic distributions
- Failure-mode analysis on adversarial instances
- In-distribution vs out-of-distribution ML evaluation using held-out families

## Results and Discussion
- Compare mean, median, and worst optimality gaps
- Compare runtime scaling relative to DP
- Identify which families favor greedy heuristics
- Analyze when greedy heuristics fail badly
- Evaluate whether ML improves on simple greedy baselines
- Measure OOD degradation for ML solvers

## Conclusion
- Summarize practical tradeoffs between exact, heuristic, and learned methods

## Limitations / Future Work
- Pseudo-polynomial DP scaling
- Item-wise supervised learning limitations
- Opportunities for stronger heuristics, richer features, and learned combinatorial policies
