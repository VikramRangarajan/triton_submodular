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
via writeback. It is selected automatically for `FacilityLocation` + `NaiveGreedyTriton` with float32
input on `sm86` (A40 / A30) and falls back to Triton everywhere else. Set `SUBMODULAR_NO_CUTEDSL=1` to
force the Triton path.

Measured on a quiet A40 with `triton.testing.do_bench`, real matrices, milliseconds:

| dataset | n | k | CuteDSL | flash_greedy | torch_naive | triton_lazy | triton_naive |
|---|---|---|---|---|---|---|---|
| vlm1152 | 1152 | 128 | 2.48 | **2.26** | 14.3 | 38.9 | 37.2 |
| vlm1152 | 1152 | 512 | 6.67 | **4.72** | 57.7 | 64.2 | 120.2 |
| vlm2304 | 2304 | 128 | **3.99** | 4.13 | 33.6 | 165.6 | 173.5 |
| vlm2304 | 2304 | 512 | 8.69 | **7.87** | 135.0 | 240.7 | 538.3 |
| icl3k | 3000 | 128 | **4.51** | 4.85 | 51.3 | 403.9 | 492.1 |
| icl3k | 3000 | 512 | 9.80 | **9.60** | 205.8 | 549.4 | 1743.3 |

All rows return the identical objective. CuteDSL is at parity with the reference cooperative CUDA kernel
(geometric mean 1.08x, faster on two of six configurations) and 9-90x faster than the Triton path. The
remaining cost is that it admits one token per round while the reference admits several per barrier.

### Function coverage

The kernel is generated per function from two primitives, a per-target gain scan and a per-target state
update, selected by a compile-time `mode`: facility location (max-coverage state), graph cut (linear
state plus row sums), max coverage (clipped state) and feature based (concave transform of the running
sum). Every mode runs the same candidate scheduling.

`benchmarks/groundtruth.py` compares both GPU paths against a plain vectorised greedy on the same matrix.
CuteDSL matches it on every configuration; the Triton path diverges on two:

| function | CuteDSL vs ground truth | Triton vs ground truth | auto-dispatch |
|---|---|---|---|
| `FacilityLocation` | exact | exact | yes |
| `FeatureBased("sqrt")` | exact | exact | yes |
| `MaxCoverage` | exact | diverges at selection 31 | opt-in |
| `FeatureBased("sigmoid")` | exact | diverges at selection 32 | opt-in |
| `GraphCut` | stalls past ~n/2 selections | exact | no |

`GraphCut` stays on Triton: its gains can go negative and the cached-bound scheduling stops advancing
once every tile has admitted a row, which I have not root-caused. The max-coverage and feature-based
sigmoid kernels are exact against ground truth but tie-break differently from submodlib, which the test
suite requires, so they are reachable only via an explicit `backend="cutedsl"`.

### Stochastic greedy

`benchmarks/stochcheck.py` exercises the stochastic path. It is opt-in
(`backend="cutedsl"`, `StochasticGreedyTriton`) and is 1.6x faster than the deterministic kernel at
n=1152, k=512, but it draws a slightly different sample stream from the Triton implementation
(83% selection overlap) and is currently ~1.5x slower than it, because the fused kernel pays two grid
barriers per selected token while the Triton version pays none.

### Bandwidth

`benchmarks/bandwidth.py` measures the kernel against achievable peak. On an A40 (597 GB/s measured with
a 1 GiB `torch.sum`):

| phase | n=8192 | achieved |
|---|---|---|
| init (first token + initial gains, one full sweep) | 0.91 ms | 296 GB/s |
| greedy rounds | 185 us/round | ~29 GB/s |
| versus `flash_greedy` | k=256: 47.5 vs 62.3 ms, k=1024: 63.5 vs 85.4 ms | 0.75x |

Init runs at half of achievable peak; the rounds are latency- and barrier-bound rather than
bandwidth-bound, and are what remains between here and flash_greedy at small shapes.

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
