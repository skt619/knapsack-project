# Methods Notes

## Dynamic Programming

For items `1..n` and capacity `C`, the standard recurrence is:

`dp[i][c] = max(dp[i-1][c], dp[i-1][c-w_i] + v_i)` when `w_i <= c`

Otherwise:

`dp[i][c] = dp[i-1][c]`

This yields exact optimization in `O(nC)` time and `O(nC)` memory for the reconstructed solver, with an `O(C)` memory variant available for value-only computation.

## Greedy Heuristics

- Ratio greedy sorts by `value / weight`
- Value greedy sorts by `value`
- Weight greedy sorts by ascending `weight`
- Ratio greedy with repair starts from ratio greedy and applies a simple add/swap local improvement

Greedy can fail because local ranking criteria ignore combinational interactions. The adversarial family makes this explicit by including a bait item with the best ratio but an inferior total value compared with a feasible two-item combination.

## ML Formulation

The ML approach is supervised policy approximation:

1. Generate many instances
2. Solve them optimally with DP
3. Turn each item into a training sample
4. Label each item as selected or not selected in the optimal solution

Features include raw item attributes, normalized attributes, ranks, and relative-to-instance statistics. At inference time, models output scores or probabilities, then items are ordered by score and added greedily while preserving feasibility.

## Evaluation Metrics

- Solution value
- Optimality gap percentage against DP
- Runtime in seconds
- Feasibility rate
- Worst-case gap
- Win rate versus ratio greedy
- In-distribution vs out-of-distribution ML gap
