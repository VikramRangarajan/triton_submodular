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

## Measured sweep (Greedy, fused against the compiled native backend)

| n | k | function | native ms | fused ms | speedup | % of peak |
|---|---|---|---|---|---|---|
| 256 | 32 | FacilityLocation | 0.521 | 0.268 | 1.94x | 3.0% |
| 256 | 32 | MaxCoverage | 0.577 | 0.253 | 2.28x | 2.9% |
| 256 | 32 | SaturatedCoverage | 0.588 | 0.285 | 2.07x | 2.7% |
| 256 | 32 | FB.sqrt | 0.513 | 0.325 | 1.58x | 4.5% |
| 256 | 32 | FB.sigmoid | 0.516 | 0.462 | 1.12x | 5.4% |
| 256 | 32 | SetCover | 0.585 | 0.305 | 1.92x | 4.5% |
| 256 | 32 | ProbabilisticSetCover | 0.550 | 0.401 | 1.37x | 5.3% |
| 256 | 32 | FL.condgain | 0.518 | 0.307 | 1.69x | 4.7% |
| 256 | 32 | FL.mutinfo | 0.535 | 0.311 | 1.72x | 4.6% |
| 1024 | 128 | FacilityLocation | 2.944 | 0.802 | 3.67x | 19.0% |
| 1024 | 128 | MaxCoverage | 3.246 | 0.794 | 4.09x | 18.3% |
| 1024 | 128 | SaturatedCoverage | 3.274 | 0.823 | 3.98x | 18.3% |
| 1024 | 128 | FB.sqrt | 3.050 | 1.734 | 1.76x | 52.3% |
| 1024 | 128 | FB.sigmoid | 3.051 | 1.652 | 1.85x | 27.2% |
| 1024 | 128 | SetCover | 3.415 | 1.006 | 3.39x | 25.6% |
| 1024 | 128 | ProbabilisticSetCover | 3.129 | 2.977 | 1.05x | 32.9% |
| 1024 | 128 | FL.condgain | 3.015 | 0.965 | 3.12x | 28.0% |
| 1024 | 128 | FL.mutinfo | 3.037 | 0.967 | 3.14x | 26.6% |
| 4096 | 512 | FacilityLocation | 65.750 | 4.564 | 14.41x | 55.7% |
| 4096 | 512 | MaxCoverage | 68.622 | 4.359 | 15.74x | 56.4% |
| 4096 | 512 | SaturatedCoverage | 69.128 | 4.533 | 15.25x | 56.4% |
| 4096 | 512 | FB.sqrt | 66.501 | 60.776 | 1.09x | 94.9% |
| 4096 | 512 | FB.sigmoid | 66.537 | 11.612 | 5.73x | 67.4% |
| 4096 | 512 | SetCover | 69.193 | 6.641 | 10.42x | 68.9% |
| 4096 | 512 | ProbabilisticSetCover | 66.214 | 59.994 | 1.10x | 79.0% |
| 4096 | 512 | FL.condgain | 65.931 | 6.263 | 10.53x | 75.1% |
| 4096 | 512 | FL.mutinfo | 65.909 | 6.258 | 10.53x | 73.0% |

Figures: `docs/figures/sweep_greedy.png` (speedup and speed of light per function) and `docs/figures/sweep_stoch.png` for stochastic greedy.
