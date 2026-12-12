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
  - Naive Greedy
  - Stochastic Greedy
  - Lazy Greedy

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

`src/triton_submodular/backends/cutedsl.py` is a CuteDSL implementation of facility location with a
cooperative launch: one row tile per SM, a grid-wide barrier built from atomics, a per-SM replica of
the coverage vector, and 128-bit vectorised row scans. It is selected automatically for
`FacilityLocation` + `NaiveGreedyTriton` with float32 input on `sm86` (A40 / A30) and falls back to
Triton everywhere else. Set `SUBMODULAR_NO_CUTEDSL=1` to force the Triton path.

Measured on an A40 with `triton.testing.do_bench`, real matrices, milliseconds:

| dataset | k | CuteDSL | flash_greedy | torch_naive | triton_lazy | triton_naive |
|---|---|---|---|---|---|---|
| vlm1152 | 128 | **2.25** | 2.26 | 14.0 | 38.9 | 37.2 |
| vlm1152 | 512 | **8.98** | 4.72 | 56.0 | 64.2 | 120.2 |
| icl3k | 128 | **10.32** | 4.85 | 51.3 | 403.9 | 492.4 |
| icl3k | 512 | **41.20** | 9.60 | 205.7 | 549.4 | 1742.7 |

It ties the reference cooperative CUDA kernel on the 1.3k matrix at k=128 and is 7-13x faster than
the Triton path, but stays 1.9x (vlm1152, k=512) to 4.3x (icl3k, k=512) behind `flash_greedy`. The
remaining gap is algorithmic: this kernel re-reads every tile each iteration, while the reference
re-evaluates one candidate row per SM per iteration.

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
