# Speed of light per algorithm

"Speed of light" here means the memory-bandwidth floor of an algorithm: the bytes it *must*
move, divided by the achievable bandwidth (597 GB/s on one A40, measured with a 1 GiB
`torch.sum`). Everything is normalized to a **pass over the similarity matrix**, `n·m·4` bytes,
so the algorithms compare directly.

Accumulation is always fp32, so the matrix is the only large object in flight.

## Functions: what one row evaluation costs

| function family | bytes per row evaluation | why |
|---|---|---|
| FacilityLocation, MaxCoverage, SaturatedCoverage, SetCover, ProbabilisticSetCover, FeatureBased, SumRedundancy, private-set variants | `m·4` | the gain scans the whole row against the state |
| GraphCut | `0` for the row (only `d` scalars of state) | its gain is `row_sum_i - state_i`, algebraic in the state |
| LogDeterminant | `k·m·4` per *token* (not per row) | each admission projects the whole matrix onto the new basis vector |
| DisparitySum / DisparityMin | `m·4` per token | the state update reads one row, the gains are scalar |

## Optimizers: total HBM traffic

`E` is the number of exact row evaluations, `R` the number of rounds, `T` the CTA count,
`ssize = (n/k) ln(1/eps)` and `p` the matrix passes.

| optimizer | HBM bytes | passes `p` | measured |
|---|---|---|---|
| Greedy, fused lazy | `2nm + E·n·4 + k·m·4` with `E <= 2TR` | `2 + E/k + 1` | 82% of peak at n=8192, 76.8% at n=10000; `E/k` = 1.4-1.8 rows/token at n=3000 |
| Greedy, native static loop | `k·n·m·4` | `k` | bandwidth-bound, 43% of peak at n=3000 |
| Greedy, sweep (sqrt gain) | `k·n·m·4` | `k` | 73.5% of peak at n=10000 |
| StochasticGreedy | `k·ssize·m·4 + k·m·4 = n·m·4·ln(1/eps)` | `ln(1/eps)` (~2.3) | 56.7% of peak at n=10000, k=128; 16.3% at k=512 (latency-bound) |
| SampleGreedy / two-stage | `k·size·m·4` (+ one full pass when refining) | `k·size/n` | not yet measured per size |
| Sieve / stream | `n·m·4` from HBM (each row touched once per threshold, L2-served after the first) | `1` | 1/2 - eps approximation instead of 1 - 1/e |
| GreeDi | `n·m·4` across the parts + `p·k·m·4` for the merge | `~1 + merge` | merge re-reads only the candidates |
| ModularGreedy / RandomGreedy | `k·m·4` | `~0` | no matrix reads beyond the selected rows |
| PartitionGreedy / CostSensitiveGreedy | `k·n·m·4` | `k` | full recompute per token |
| BidirectionalGreedy (double greedy) | `O(n²·d)` | `O(n)` | evaluates arbitrary growing/shrinking sets |
| LogDeterminant greedy | `n·m·4` init + `k·n·m·4` | `k+1` | each admission is a rank-one update over the whole matrix |

## Reading the table

- **Exact greedy is `k` passes at worst and ~2 passes at best.** The fused lazy kernel is the only
  implementation here that beats `k` passes by a wide margin (2 passes of init plus `E/k` rows per
  token), which is why it wins on every size measured (3.1-4.6x over the native loop).
- **Stochastic greedy is the pass-optimal exact-ish method**: `ln(1/eps)` passes independent of `k`,
  at the price of a `1 - 1/e - eps` guarantee. It is bandwidth-limited at small `k` and
  latency-limited at large `k` (fewer rows to hide the dependent load chain).
- **Streaming is the only one-pass algorithm**, with a `1/2 - eps` guarantee and
  `O(k log k / eps)` memory.
- **Not every algorithm is bandwidth-bound.** GraphCut reads no rows; double greedy is
  compute-bound on set evaluation; the modular and random baselines barely touch the matrix.

## Measured figures

The per-size speedup and speed-of-light curves are produced by
`benchmarks/sweep.py --sizes ... --plot` (JSON plus a two-panel figure: speedup over the native
backend, and % of peak). The n=8192 and n=10000 figures above come from the earlier
`SUBMODULAR_STATS`-instrumented runs recorded in the README and `docs/BENCHMARKS.md`.
