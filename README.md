# Triton Implementation of Greedy Optimization of Submodular Functions

This is a python-only implementation of [submodlib](https://github.com/decile-team/submodlib/) and [apricot](https://github.com/jmschrei/apricot/).

This library provides fused kernels for every (function, optimizer) pair available by dynamically generating them.

## Installation

```bash
pip install triton_submodular
```

or with uv,

As a package dependency:
```bash
uv add triton_submodular
```
For a venv:
```bash
uv pip install triton_submodular
```
For older GPUs (like pascal), you need to specify the cu126 wheel for pytorch:
```bash
uv pip install triton_submodular --torch-backend=cu126
```

## Features
- Functions:
  - Facility Location
  - Graph Cut
  - Feature Based
  - Max Coverage
- Optimizers:
  - Lazy Greedy (identical output to naive greedy, so there is only one deterministic optimizer)
  - Stochastic Greedy

## Example Usage
```python
import torch
from triton_submodular.functions import FacilityLocation

X = torch.randn(100, 10, device="cuda", dtype=torch.float32)

fn = FacilityLocation(X)  # generates euclidean similarity matrix by default

indices, gains = fn.maximize(10, "LazyGreedyTriton")

X_subset = X[indices]
```
This will take the data (100 points, 10 dimensional) and greedy select 10 points using the lazy greedy optimizer
which tries to maximize the facility location function.

## Testing

Clone and run `uv run -p 3.12 pytest -n auto`. Requires a GPU with CUDA support.

Deterministic optimizers are tested to be 1:1 against both apricot and submodlib's implementations.
Random algorithms (currently only stochastic greedy) are only tested against apricot, as submodlib uses
C's `rand()` function, making reproduction difficult.


NOTE: The stochastic greedy optimizer with the graphcut function currently does not match 1:1 to apricot's implementation.

## Benchmarks

`benchmarks/bench.py` compares every backend on real similarity matrices and times each call with
`triton.testing.do_bench` (warmup, L2 flush and repeat handled by Triton). Matrices are generated once
from real data by `benchmarks/data.py` and cached under `benchmarks/data/`:

| suite | source | recipe |
|---|---|---|
| `icl3k`, `icl10k` | MNLI / DBpedia text pools | `paraphrase-mpnet-base-v2` embeddings, mean-centred, cosine similarity mapped to `(cos+1)/2` |
| `vlm1152`, `vlm2304` | CIFAR-10 test images | `openai/clip-vit-large-patch14-336` patch tokens, one sample per image, same similarity recipe |

```bash
python benchmarks/bench.py --datasets icl3k,vlm1152 --repeats 100
```

The table reports wall time per call, the objective `f(S)`, and whether the objective matches the
reference greedy. `flash_greedy` is the ICLR kernel in `iclrpaper_code/` compiled for the local
architecture; `triton_naive`/`triton_lazy` are this library; `torch_naive` is the per-iteration
PyTorch loop used by the token-pruning papers.

### CuteDSL fast path

`src/triton_submodular/backends/cutedsl.py` implements facility location in CuteDSL with a cooperative
launch: one row tile per SM, a grid-wide barrier built from atomics, a per-SM coverage replica, cached
per-row gains, and the reference scheduling of one candidate per SM per round. Each round every tile
re-evaluates its cached-argmax candidate against the exact coverage vector, admits the global best when
its exact gain beats the largest cached bound of every other row, and tightens every candidate's bound
via writeback. It is selected automatically for `FacilityLocation` and `FeatureBased("sqrt")`
with float32 input on `sm86` (A40 / A30) and falls back to Triton everywhere else. Set `SUBMODULAR_NO_CUTEDSL=1` to
force the Triton path.

Measured on a quiet A40 with `triton.testing.do_bench`, real matrices, milliseconds:

| dataset | n | k | CuteDSL | flash_greedy | torch_naive | triton |
|---|---|---|---|---|---|---|
| vlm1152 | 1152 | 128 | **1.24** | 2.26 | 14.5 | 38.9 |
| vlm1152 | 1152 | 512 | **3.88** | 4.73 | 55.7 | 64.2 |
| vlm2304 | 2304 | 128 | **2.05** | 4.11 | 33.8 | 165.7 |
| vlm2304 | 2304 | 512 | **5.39** | 7.87 | 135.1 | 240.7 |
| icl3k | 3000 | 128 | **2.27** | 4.84 | 51.4 | 404.0 |
| icl3k | 3000 | 512 | **5.87** | 9.66 | 206.5 | 549.5 |

The fused kernel is faster than the reference cooperative CUDA kernel on every configuration measured
(0.47x-0.82x of its time) and 20-90x faster than the Triton path. The last two gains came from
replacing the per-thread scan over the per-tile records with a block reduction (a round at n=8192 went
from 185us to 121us), and then from widening the row scans from 4 to 8 floats per lane so each thread
has two loads in flight (a token at n=8192 went from 121us to 94us).

The block reductions that end every round (argmax with index, top-2, sum) now start with a warp
butterfly (`shfl.bfly`) and finish inside a single warp, so each is two `__syncthreads` instead of the
eight-step shared-memory tree. At n=1152 that is 12% off facility location, 15% off
`FeatureBased("sqrt")` and 10% off `MaxCoverage`. The grid barrier was also rewritten as a monotonic
arrive counter (`red.release` + acquire-load spin with `nanosleep` backoff) instead of a phase flag
polled with atomic read-modify-writes; it did not move the in-kernel time measurably, but it is
simpler and the spin no longer serialises the arrivals.

### Where the time goes

`benchmarks/bandwidth.py` measures each phase against achievable peak, and `benchmarks/rounds.py`
reports how many candidate rounds a token costs. On an A40 (597 GB/s measured with a 1 GiB
`torch.sum`):

| phase | measurement | achieved |
|---|---|---|
| init: first token + initial gains (two full sweeps) | 0.91 ms at n=8192 | **~590 GB/s = 99% of peak** |
| steady state | 94 us/token at n=8192, k=257 | ~4 rounds/token |

Init is at speed of light; it reads the matrix twice, once for the row sums and once for the exact
initial gains, so its effective bandwidth is `2*n*m*4 / 0.909 ms`.

Steady state is round-bound, not bandwidth-bound. Against the reference on identical matrices
(`benchmarks/vsref.py`):

| k | rounds/token | flash_greedy rounds/token | time | ratio |
|---|---|---|---|---|
| 128 | 11.5 | 23.0 | 21.8 vs 53.9 ms | 0.40x |
| 256 | 6.8 | 13.4 | 25.8 vs 63.6 ms | 0.40x |
| 512 | 4.1 | 7.6 | 30.7 vs 74.4 ms | 0.41x |

The reference needs about twice as many rounds per token and pays about the same per round, so the
2.4x is round count. A round costs ~9 us: a grid barrier, the block reductions, and one row read per
CTA. Lazy bounds go stale after every admission, so a token needs several rounds before the true
argmax is one of the candidates.

Tried and rejected:

- **More CTAs than SMs, for every function.** T=2*SMs halves rounds/token (11.5 to 5.8) but doubles
  the round cost, so for the bandwidth-bound functions it is a wash at k=512 and ~10% better at
  k=128; they keep T=SMs below n=6144. The round-bound `FeatureBased` modes are the exception and
  now always take 2 blocks per SM when shared memory allows (25-28% faster at both n=1152 and
  n=3000). T=4*SMs cannot be co-scheduled by the cooperative launch.
- **Several admissions per round.** Admitting more than one token per barrier (the reference's inner
  loop, as a single-loop state machine) cut rounds by 10-50% but made `MaxCoverage` and
  `FeatureBased("sigmoid")` diverge from ground truth, so it was reverted rather than shipped.

### Phase profiling (sm86)

NVIDIA's IKET only supports sm90+, so the A40 path carries its own profiler. With
`SUBMODULAR_PROFILE=1` (and `SUBMODULAR_STATS=1`) the round loop timestamps the grid barrier and the
rest of the round with `%globaltimer` and accumulates per-CTA nanoseconds into the statistics
buffer; `cutedsl.STATS` then reports `prof_barrier_ns_per_round` and `prof_rest_ns_per_round`.

At n=1152, k=128:

| function | round | barrier | rest |
|---|---|---|---|
| FacilityLocation (T=84) | 6.5 us | 1.8 | 4.4 |
| FB.sqrt (T=168, lazy schedule) | 7.2 us | 1.8 | 5.0 |
| MaxCoverage (T=84) | 6.9 us | 1.8 | 4.4 |

The barrier is about a quarter of a round. Per-round cost grows only slowly with the CTA count
(5.9 us at T=8 against 7.0 us at T=84 for facility location), so at these sizes a round is dominated
by fixed latency - reductions plus dependent shared-memory work - rather than by the row reads. That
is why the reduction rewrite paid off, why the CTA sweep is flat until the reads dominate at
n>=8192, and why the round-bound `FeatureBased` modes are given twice the SM count of CTAs.

At n=10000 (icl10k), k=128, the bandwidth-bound modes are close to speed of light, measured from the
in-kernel counters and the 597 GB/s peak:

| function | ms | rounds/token | achieved | % of peak |
|---|---|---|---|---|
| FacilityLocation | 9.68 | 4.2 | 459 GB/s | **76.8%** |
| MaxCoverage | 3.17 | 1.0 | 524 GB/s | **87.7%** |
| FB.sigmoid | 29.19 | 14.0 | 440 GB/s | **73.7%** |
| FB.sqrt | 118.56 | 59.6 | 439 GB/s | **73.5%** |
| GraphCut | 2.31 | - | 349 GB/s | (not bandwidth-bound) |

`FB.sqrt` moves its bytes at the same efficiency as the others - it simply needs 60 candidate rounds
per token at this size, because a concave gain with slowly shrinking increments invalidates the lazy
bound on every admission. That gap is now handled by the sweep schedule below, which reads the
matrix once per token instead of twice.

The stochastic kernel has no bound to exploit, so its ceiling is different. At n=10000:

| k | rows sampled per token | us/token | achieved | % of peak |
|---|---|---|---|---|
| 128 | 179 | 21.3 | 339 GB/s | 56.7% |
| 512 | 44 | 18.5 | 97 GB/s | 16.3% |

The per-token cost is nearly independent of `k` because it is latency, not traffic: each sampled row
is streamed by a single warp with two loads in flight, so a row costs ~39 dependent load rounds, and
`ssize` shrinks as `k` grows (`(n/k) ln(1/eps)`), leaving fewer rows to hide that latency. At k=128
the kernel is over half of peak; at k=512 it is a sixth. Closing that needs more independent loads
in flight per row (or a launch path cheap enough to split the token across kernels), which is the
open item for this path.

### Sweep schedule for the sqrt gain

Lazy greedy only pays when the bound is informative. For `FeatureBased("sqrt")` it is not: at
n=10000 the kernel needs 60 candidate rounds per token against 4 for facility location, so it
re-reads the whole matrix twice per token and the round overhead is a third of the time. A plain
full sweep - every CTA scans its own rows, one grid barrier per token, one admission - reads the
matrix exactly once per token, and like the init phase it streams near peak. Measured at k=128:
vlm1152 1.61 ms against 3.14 ms lazy, icl3k 8.74 ms against 13.98 ms. Facility location,
MaxCoverage and the sigmoid gain keep the lazy schedule (the sweep is 1.8-9x slower for them, since
their bounds do work). `SUBMODULAR_SWEEP=0/1` overrides the choice.

### Against optimised PyTorch and flash greedy

`benchmarks/gpu_opt.py` is the strongest PyTorch baseline: the greedy step is compiled with
`torch.compile` and the whole k-step loop is captured into a CUDA graph, so a call is one graph
replay with no launch overhead. `benchmarks/fullbench.py` runs every (function, optimizer) pair
against it, against the Triton path, and against `flash_greedy` and the plain torch loop for
facility location. Speedups are baseline time / CuteDSL time; 1.0 means parity.

Against the optimised PyTorch baseline (higher is better):

| function | optimizer | vlm1152 k=128 | vlm1152 k=512 | icl3k k=128 | icl3k k=512 |
|---|---|---|---|---|---|
| FacilityLocation | lazy | 2.18x | 3.18x | 4.31x | 7.09x |
| FacilityLocation | stochastic | 2.47x | 3.63x | 1.69x | 2.81x |
| GraphCut | lazy | 3.66x | 4.37x | 10.04x | 12.18x |
| GraphCut | stochastic | 3.57x | 4.89x | 3.99x | 6.96x |
| FB.sqrt | lazy | 1.42x | 1.53x | 1.00x | 1.02x |
| FB.sqrt | stochastic | 1.87x | 2.69x | 1.07x | 1.66x |
| FB.sigmoid | lazy | 1.29x | 2.04x | 1.91x | 4.01x |
| FB.sigmoid | stochastic | 1.61x | 2.22x | 0.97x | 1.44x |
| MaxCoverage | lazy | 2.46x | 2.87x | 7.75x | 9.25x |
| MaxCoverage | stochastic | 1.99x | 2.91x | 1.36x | 2.05x |

Against `flash_greedy` (facility location, naive greedy):

| dataset | k | CuteDSL | flash_greedy | speedup |
|---|---|---|---|---|
| vlm1152 | 128 | 1.13 ms | 2.26 ms | 2.01x |
| vlm1152 | 512 | 3.11 ms | 4.70 ms | 1.51x |
| icl3k | 128 | 2.07 ms | 4.85 ms | 2.34x |
| icl3k | 512 | 5.11 ms | 9.56 ms | 1.87x |

The last gap was deterministic `FeatureBased("sqrt")`, and it was closed by changing the schedule
rather than the kernel: lazy bounds are useless for that gain (60 candidate rounds per token at
n=10000 against 4 for facility location), so it now runs a plain full sweep - one grid barrier per
token, each CTA scanning its own rows - which reads the matrix once per token instead of twice and
streams at 65-89% of peak. Stochastic `FB.sigmoid` at icl3k k=128 (0.97x) is the only sub-1.0 entry
left, which is parity within run-to-run noise.

### Against the original GPU loops and the CPU libraries

Same similarity matrices, milliseconds, k=128/512, on one A40 (24 CPU cores for the libraries).
`MMTok (JIT)` and `SCOPE` are the verbatim GPU selection loops shipped by those two token-pruning
papers; `submodlib` and `apricot` are the reference CPU libraries every submodular paper compares to.
A dash means the run was past the time budget.

| dataset | k | CuteDSL | MMTok (JIT) | SCOPE | submodlib lazy | submodlib naive | apricot lazy |
|---|---|---|---|---|---|---|---|
| vlm1152 | 128 | **0.97** | 10.41 | 34.17 | 47.56 | 965.21 | 76.43 |
| vlm1152 | 512 | **3.00** | 41.23 | 137.04 | 90.49 | 8215.98 | 226.29 |
| icl3k | 128 | **1.94** | 45.13 | 95.39 | 852.94 | 7895.60 | 330.51 |
| icl3k | 512 | **5.00** | 180.45 | 381.21 | - | - | - |

That is 10.7-23.2x over MMTok's GPU loop, 35-76x over SCOPE's, 30-439x over submodlib's lazy
greedy, 78-170x over apricot, and roughly 1000-4000x over submodlib's naive greedy. Against the
Flash Greedy reference CUDA kernel (the other real GPU solver) the speedups are in the table above,
1.5-2.3x.

### Correctness without determinism

Sequence equality is the wrong contract here: lazy greedy breaks ties differently from another
implementation, and stochastic greedy samples different rows every call. `tests/test_invariants.py`
checks properties instead, and it applies to every function:

| check | applies to |
|---|---|
| selections distinct, in range, exactly `k` | both |
| gains equal `f(S)` at every step (`sum(gains) == evaluate(idxs)`) | both |
| gains non-increasing | deterministic only (a fresh sample each round can raise them) |
| matches a plain vectorised greedy on the same matrix | deterministic |
| `f(S) >= (1 - 1/e - epsilon) * f(S_lazy)` for every seed | stochastic |
| mean `f(S)` over seeds within 5% of the Triton implementation | stochastic |

These found three real bugs in the stochastic kernel: the pool swap used the sample index where a pool
position was required (duplicate selections), the graph-cut gain had no branch at all (all-equal
scores), and a value assigned inside a staged branch was not visible after it. With those fixed the
stochastic kernel now reproduces the Triton implementation's selections exactly (128/128 and 512/512
for k=128 and k=512 at n=1152) and is faster at k=128.

**Stochastic, CuteDSL against the Triton path.** The Triton stochastic optimizer is a single
persistent CTA that runs the whole budget in one launch, so it has no barrier at all and is very
strong on tiny matrices. The fused CuteDSL kernel overtakes it as the matrix grows (icl3k, k=128/512,
CuteDSL vs Triton in ms): facility location 1.19/4.29 vs 4.03/10.19, graph cut 0.53/2.04 vs
1.33/5.20, FB.sqrt 1.98/7.46 vs 4.83/11.75, FB.sigmoid 2.13/8.40 vs 6.50/13.94, max coverage
1.59/6.14 vs 3.95/10.11. At n=1152 the two trade places (Triton wins graph cut and a few k=512
cases). Both beat the optimised PyTorch baseline everywhere except stochastic FB.sigmoid at
icl3k k=128.

### Function coverage

| function | CuteDSL vs ground truth | auto-dispatch |
|---|---|---|
| `FacilityLocation` | exact | yes |
| `GraphCut` | exact | opt-in |
| `FeatureBased("sqrt")` | exact | yes |
| `MaxCoverage` | exact | opt-in |
| `FeatureBased("sigmoid")` | exact | opt-in |

`GraphCut`, `MaxCoverage` and `FeatureBased("sigmoid")` are exact against ground truth but tie-break
differently from submodlib, which the existing test suite requires for equality, so they are reachable
only with an explicit `backend="cutedsl"`.

Graph cut needed a different loop. Its marginal gain is algebraic (`row_sum_i - state_i`), so no matrix
row is read per evaluation and the cached-bound scheduling had nothing to save. Worse, it livelocked:
a rejected round tightened the best candidate but never the row holding the runner-up bound `u*`, so
once every tile had admitted a row the same rejection repeated forever. Graph cut now evaluates all of
a tile's live rows each round, which costs `O(n)` scalar reads per token and is exact by construction.

### Speed of light

### Byte accounting and speed of light

Both kernels are reductions and elementwise updates, so the traffic is countable. `benchmarks/sol.py`
reads counters the kernel keeps per CTA (`n_cand`, `n_ref`, `n_ru` in `cutedsl.STATS`), so these are
measured bytes, not modelled ones.

**Deterministic (lazy).** Per problem, with `n` rows, `m` targets, `T` tiles, `R` rounds and `k` tokens:

| term | bytes | note |
|---|---|---|
| init | `2*n*m*4` | row sums, then exact gains; the state is read from shared memory, so the matrix is read twice and nothing is written |
| rounds | `2*T*m*4*R` | each CTA evaluates exactly two rows per round - its candidate, plus either a refresh after an admission or the runner-up after a rejection - and tiles are disjoint, so every row is a distinct HBM read |
| admitted rows | `k*m*4` | the row is broadcast to every CTA for the state update; the first read is HBM and the rest are L2 hits |
| writes | `k*4` | only the output indices |

The state (`y` or the running sum) never leaves shared memory, so it contributes no HBM traffic. That is
the whole point of the shared-memory replica: at `m = 8192` putting it in global memory adds `m*4` bytes
per row evaluation, which doubled round traffic and cost 30% (measured, then reverted).

**Stochastic.** Per token it reads `ssize` distinct rows and broadcasts one admitted row:

| term | bytes |
|---|---|
| samples | `ssize*m*4` per token |
| admitted row | `m*4` per token (rest L2) |

At n=8192/k=128 that is 147 rows = 4.7 MB per token across 128 tokens = 604 MB, which at 2.02 ms is
307 GB/s.

Measured, with `T` chosen adaptively (SM count below n=6144, twice that above, capped by the shared
memory budget):

| path | n | k | ms | work per token | achieved | % of peak | vs reference |
|---|---|---|---|---|---|---|---|
| deterministic | 8192 | 128 | 19.1 | 6.3 rounds | 493 GB/s | **82.6%** | 0.36x |
| deterministic | 8192 | 512 | 30.0 | 2.5 rounds | 491 GB/s | **82.3%** | 0.41x |
| stochastic | 8192 | 128 | 2.02 | 147 rows | 307 GB/s | **51.5%** | 0.11x of lazy |
| stochastic | 8192 | 512 | 7.55 | 36 rows | 82 GB/s | **13.8%** | 0.25x of lazy |

Tuning that got here, all measured on n=8192:

| T | k=128 | % peak | k=512 | % peak |
|---|---|---|---|---|
| 84 (SM count) | 20.65 ms | 69.1% | 29.15 ms | 67.9% |
| 126 | 19.44 ms | 76.6% | 28.93 ms | 75.8% |
| 168 (2x SMs) | **18.86 ms** | **82.5%** | 29.27 ms | 83.3% |
| 252, 336, 504 | cannot co-schedule (cudaErrorCooperativeLaunchTooLarge) | | | |

Per-round cost is nearly flat in `T` (10.1 us at 8 CTAs, 14.3 us at 84, 23.7 us at 168) while rounds
scale roughly as `1/T`, so more tiles win until the cooperative-launch co-residency limit. On the small
matrices the optimum is the SM count: at n=1152, T=84 gives 1.13 ms against 1.22 at T=126 and 3.98 at
T=126 for k=512, and at n=3000 T=84 gives 2.13/5.50 ms against 2.09/6.29 at T=168. Hence the adaptive
rule.

**Stochastic: the byte analysis.** Per token the kernel reads `ssize` distinct sampled rows (random, so
cold) and broadcasts one admitted row to every CTA for the state update:

| term | HBM bytes per token |
|---|---|
| sampled rows | `ssize*m*4` |
| admitted row | ~0 extra (it was just sampled, so it is L2-resident; the `T*m*4` of requests are L2 hits) |
| pool, samples, records | `O(T)` ints, negligible |

So total HBM is `k*ssize*m*4`, and `ssize = (n/k)*ln(1/eps)`, which makes `k*ssize*m*4 = n*m*4*ln(1/eps)` -
**independent of k**. Measured at n=8192 with eps=0.1: k=128 moves 128*147 rows = 617 MB in 2.02 ms
(305 GB/s), k=512 moves 512*36 rows = 604 MB in 7.55 ms (82 GB/s). Same bytes, 3.7x the time.

Sweeping `n` at fixed k=512 (so `ssize` scales with `n`) separates the two terms:

| n | rows/token | bytes/token | us/token | marginal bandwidth |
|---|---|---|---|---|
| 1024 | 4 | 20.5 kB | 5.00 | - |
| 2048 | 9 | 81.9 kB | 6.71 | 36 GB/s |
| 4096 | 18 | 311 kB | 9.24 | 91 GB/s |
| 8192 | 36 | 1212 kB | 14.71 | 165 GB/s |

So `time/token ~ 5.9 us + bytes/150 GB/s`: a fixed ~5.9 us of barrier and dependent latency, plus traffic
that streams at only ~150 GB/s, a quarter of peak. The reason is that **each sampled row is streamed by a
single warp** - 32 lanes x 8 floats is 1 kB per iteration with two loads in flight, which is roughly
3 GB/s per warp, so 36 concurrent warps reach ~120 GB/s. Against the pure IO floor:

| n | k | bytes | IO floor at peak | measured | fraction of IO floor |
|---|---|---|---|---|---|
| 8192 | 128 | 617 MB | 1.03 ms | 2.02 ms | 51% |
| 8192 | 512 | 604 MB | 1.01 ms | 7.55 ms | 13% |

Closing that needs either more warps per sampled row (2 or 4, which would raise the per-row streaming
rate; 8 was measured and lost) or a cheaper barrier. With 500 GB/s streaming the k=512 case would go to
roughly 4.2 ms, so ~1.8x is the most available from this direction.

The tile count for stochastic is already at its optimum, and the reason is a cliff rather than a smooth
trade-off - a sampled row is owned by one warp, so the CTA count has to cover `ssize` rows or the warps
start doubling up:

| T | k=128 (ssize=147) | k=512 (ssize=36) |
|---|---|---|
| 4 | 7.09 ms | 11.76 ms |
| 8 | 4.51 ms | 7.56 ms |
| 16 | 3.25 ms | 7.55 ms |
| 19 (current rule: `ceil(ssize/8)`, floor 8) | **2.02 ms** | - |
| 32 | 2.05 ms | 7.67 ms |

At k=128 the jump from 3.25 ms at T=16 to 2.02 ms at T=19 is the point where `T*8` warps first cover all
147 rows. The rule `t = max(8, ceil(ssize/BLOCK*32))` therefore sits on the right side of the cliff.

Attempts to close it, all measured and all slower than the current warp-per-row 8-float scan:

| variant | k=128 | k=512 |
|---|---|---|
| warp per row (current) | **2.02 ms** | **7.55 ms** |
| block-wide row evaluation (256 threads per row) | 3.07 ms | 8.17 ms |
| two warps per row, cross-warp combine per sample | - | 7.55 ms |
| 16 floats/lane, chained accumulator | 5.50 ms | 21.8 ms |
| 16 floats/lane, four independent accumulators | 5.50 ms | 21.8 ms |
| two coalesced 4-float chunks interleaved, 2 accumulators (icl3k) | 1.28 ms | 4.74 ms |

Two warps per row (each row split in half, partial sums combined through shared memory once per sample)
was built and measured: it is correct and exactly break-even at k=512, because the extra two block syncs
per sample cancel the streaming gain. It also makes the trip count diverge between warps, which puts
block syncs inside a non-uniform loop, so it was not kept.

Removing the per-token grid barrier entirely changes nothing (icl3k, FL: 1.193 ms with it against
1.193 ms without at k=128, 4.287 against 4.283 at k=512), so the barrier is *not* what bounds this path -
the cost is the dependent row-scan chain itself: at m=3000 a row is 24 sequential warp iterations, and
`ssize` rows run in parallel, which lands at ~8.4 us per token almost exactly.

The generated PTX shows the row scan lowering to scalar `ld.global.b32` and `ld.shared.b32` (36 and
51 of them, no `v2`/`v4` variants), so each 4-float chunk is four load-use chains rather than one
16-byte transaction. Forcing a 4-wide vector load with `cute.arch.load(..., num_elements=4)` was tried
and is also slower (icl3k 1.27 ms against 1.19 ms at k=128, 4.74 against 4.29 at k=512): four scalar
loads hit the same cache lines, so the extra transactions of one wide load buy nothing while
lengthening the dependency. That is the fourth independent variant to lose to the current shape, so
the warp-per-row scan is treated as the local optimum.

Warp-per-row wins because it keeps many rows in flight; block-wide serializes rows behind block
reductions, and the 16-float variants regress for reasons I did not isolate (the identical timing for the
chained and independent versions suggests it is not the accumulator dependency). The shipped kernel uses
two independent accumulators over eight floats per lane; a 16-float version of the same shape was 2.7x
slower and was reverted.

Because the per-token cost is ~86% synchronization, this is the one path where the multi-kernel idea
rejected above would actually pay: a CUDA-graph launch is 1.23 us against the ~12 us of per-token sync,
which would put k=512 near 1.6 ms instead of 7.55 ms. It does not pay for the deterministic path, where a
round moves 5.4 MB and the barrier is a small fraction of it.

**Why stochastic does not scale with shape.** It is not bandwidth-bound at all. At n=8192/k=512 a token
reads 37 rows = 1.2 MB, which is 2 us of traffic at peak, but the token costs 14.7 us. The gap is
latency: each sampled row is streamed by a single warp, so one row is ~64 dependent 8-float-per-lane
iterations, and the per-token grid barrier adds several microseconds. Rows read per token shrink as `k`
grows (`ssize = (n/k)*ln(1/eps)`), so bigger budgets make each token *more* latency-dominated, which is
why its percentage of peak falls from 51.5% at k=128 to 13.8% at k=512.

Large shapes stop at `m = 11500` (46 KB of state per CTA, the static shared-memory limit); `supports()`
declines beyond that and falls back to Triton.

### Multi-kernel feasibility

`benchmarks/synccost.py`, `benchmarks/launchcost.py` and `benchmarks/graphtest.py` measure the three
primitives a split-kernel design would trade against:

```
grid barrier (84 blocks, back to back):  54.05 us each
kernel launch:  eager 11.04 us (triton)   cudagraph 1.21 us
CuteDSL compiled launch, 2 tensor args:  32.12 us per call (CPU-bound)
CuteDSL compiled launch, our arity
  (6 tensors + 3 ints):                 113.23 us per call
CuteDSL kernel inside torch.cuda.graph:  capture rejected / empty graph
```

Those last three numbers rule the design out for this DSL, by an order of magnitude. A split design needs
at least two launches per token; at 113 us per launch that projects to 29 ms at k=128 and 116 ms at k=512,
against 2.02 ms and 7.56 ms for the fused kernel - 14-15x worse. And the per-launch cost cannot be
amortised, because CuteDSL launches do not go through the capturing stream: `torch.cuda.graph` yields an
empty graph (with a warning) rather than an error, so a capture-based approach silently records nothing.

So for stochastic the fused kernel is the right structure on this runtime: its ~5.9 us grid barrier is
already cheaper than one 32 us kernel launch, and the barrier floor is what bounds the token cost. The
apparent 1.21 us cudagraph launch in the table is a triton measurement, not a CuteDSL one, and does not
apply.

The cost scales with argument count (32 us at two tensor args, 113 us at our nine), so it is Python/MLIR
marshalling rather than the driver launch, which is why it cannot be hidden by queueing several launches.

For the deterministic path the same conclusion holds a fortiori: a round moves 5.4 MB at n=8192, so the
~9 us barrier is a small fraction, and kernel boundaries would additionally cost a round trip through
global memory for partial sums and the state vector (which no longer stays in shared memory).

Reaching the barrier floor for stochastic would need either a lower-overhead launch path from the DSL
(newer nvidia-cutlass-dsl release) or one kernel per token with the whole token fused, which is what the
current kernel already does.

## Development

Linting, formatting and type checking run through [prek](https://github.com/j178/prek):

```bash
uvx prek install
uvx prek run --all-files
```

`ruff format`, `ruff check` and `ty check` are all mandatory and run on every commit.

## Literature

`papers/` collects the PDFs and an index of the published GPU-accelerated submodular solvers and
the parallel/distributed CPU algorithms around them - Flash Greedy itself, the GPU exemplar
clustering work of Honysz et al., IO-aware fused kernels (FlashAttention, FLASH-MAXSIM,
TileMaxSim, Flash-KMeans), the GPU selection loops inside MMTok/SCOPE/FLoC/Selective
Annotation/H2O, and the adaptive-rounds and distributed-memory theory. See `papers/README.md`.

## Roadmap
- [x] Benchmarks and optimizations
- [ ] Add more submodular functions
- [ ] Add more optimizers
- [ ] Add more similarity metrics to graph functions that require a similarity matrix
- [ ] Add knapsack constraints
- [ ] Add sparse matrix support (maybe)
- [ ] Add streaming optimization (maybe)
