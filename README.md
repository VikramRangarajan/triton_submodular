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

- **More CTAs than SMs.** T=2*SMs halves rounds/token (11.5 to 5.8) but doubles the round cost, so it
  is a wash at k=512 and ~10% better at k=128. T=4*SMs cannot be co-scheduled by the cooperative
  launch. T stays at the SM count.
- **Several admissions per round.** Admitting more than one token per barrier (the reference's inner
  loop, as a single-loop state machine) cut rounds by 10-50% but made `MaxCoverage` and
  `FeatureBased("sigmoid")` diverge from ground truth, so it was reverted rather than shipped.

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

`benchmarks/sol.py` reports achieved bandwidth against the 597 GB/s measured peak. The kernel counts its
own traffic per CTA (candidate evaluations, refreshes on admission, runner-up evaluations on rejection),
so the byte total is measured rather than modelled:

| path | n | k | ms | rounds or rows per token | evals/round | achieved | % of peak | vs reference |
|---|---|---|---|---|---|---|---|---|
| deterministic | 8192 | 128 | 20.8 | 11.4 rounds | 2.00 | 413 GB/s | **69.1%** | 0.39x |
| deterministic | 8192 | 512 | 29.0 | 4.04 rounds | 2.00 | 411 GB/s | **68.8%** | 0.39x |
| stochastic | 8192 | 128 | 2.19 | 147 rows | - | 283 GB/s | **47.5%** | 0.11x of lazy |
| stochastic | 8192 | 512 | 8.26 | 36 rows | - | 75 GB/s | **12.6%** | 0.28x of lazy |

An earlier revision of this section reported ~36% for the deterministic path. That was a lower bound that
assumed one row read per round; the counters show exactly two (the candidate plus either a refresh after
an admission or the runner-up after a rejection), which doubles the traffic and puts the real figure at
69%.

What remains is sync, not bandwidth: a round moves 5.4 MB at n=8192 in ~14 us, and the gap to peak is the
grid barrier plus the reductions. Rows read per token is already competitive - 22.8 for k=128 against the
reference's 23 rounds per token - so the levers are a cheaper barrier, not less traffic.

Stochastic reaches the highest fraction of peak for small k because it streams many sampled rows per
token; at k=512 it samples only 36 rows, so the per-token state update dominates and it drops to 12.6%.

Large shapes stop at `m = 11500` (46 KB of state per CTA, the static shared-memory limit); `supports()`
declines beyond that and falls back to Triton. Paths measured and rejected:

- **State in global memory** removes the limit and runs at n=16384 and 32768, but the per-CTA copies
  (T*m*4 = 5.4 MB at n=16384) no longer fit in the 6 MB L2 beside the row traffic: 195 ms against the
  reference's 122 ms at n=16384/k=512, 1.6x slower, and ~30% worse even at n=8192. Reverted.
- **Opt-in dynamic shared memory** is what the reference uses. `cute.arch.get_dyn_smem` with `smem=` in
  `LaunchConfig` works in isolation, including alongside static allocations and through `@cute.jit`
  helpers, and the real kernel runs correctly with it at n=256 and n=1024. It then faults with an illegal
  address when several cutedsl kernels run in one process, so it is not shipped.

The reference cannot run n=32768 at all: its cooperative launch needs 138 KB per block and cannot
co-schedule.

### Multi-kernel feasibility

`benchmarks/synccost.py` measures the two primitives a split-kernel design would need to trade:

```
grid barrier (84 blocks, back to back):  59.57 us each
kernel launch:  eager 15.35 us   cudagraph 1.23 us
```

The 59.6 us is a pathological ceiling: 200 barriers with no work between them, so every block spins on
the same line. In the real kernels the sync costs far less - the stochastic kernel completes a whole
token (one barrier plus sample evaluation) in 5.9 us at n=1152 - and the large-shape round at n=8192 is
121 us, of which the row reads are 20-30 us.

So a two-tier reduction over a temporary buffer, with the second kernel launched from a CUDA graph,
would replace a ~3-5 us grid barrier with a ~1.2 us launch plus a round trip through global memory for
the partial sums and the state vector (which would no longer stay resident in shared memory). The
saving is a few microseconds against a 121 us round, and it does not remove the real cost, which is
waiting for the slowest block - a kernel boundary waits just as long. Not worth it for this algorithm;
it would only pay if the barrier stayed at its 60 us ceiling.

## Development

Linting, formatting and type checking run through [prek](https://github.com/j178/prek):

```bash
uvx prek install
uvx prek run --all-files
```

`ruff format`, `ruff check` and `ty check` are all mandatory and run on every commit.

## Roadmap
- [x] Benchmarks and optimizations
- [ ] Add more submodular functions
- [ ] Add more optimizers
- [ ] Add more similarity metrics to graph functions that require a similarity matrix
- [ ] Add knapsack constraints
- [ ] Add sparse matrix support (maybe)
- [ ] Add streaming optimization (maybe)
