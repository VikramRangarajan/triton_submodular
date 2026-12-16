# triton_submodular

Submodular optimization for Python: greedy, lazy, stochastic, streaming, distributed and
constrained solvers for submodular maximization, on CPU and GPU, with a native PyTorch backend and
fused CuteDSL kernels for the tight loops.

The API follows `submodlib` and `apricot` so code written against them ports directly, and the
function and optimizer sets are a superset of both.

## Install

```bash
pip install triton_submodular
```

Submodular selection needs nothing beyond `torch`; `numpy`, `pytest`, `apricot-select` and
`submodlib-py` are only used by the test and benchmark suites.

## Quick start

```python
import torch
from triton_submodular import FacilityLocation, Greedy

X = torch.randn(1000, 64, device="cuda")
fn = FacilityLocation(X)                      # builds the similarity matrix
idx, gains = fn.maximize(50, Greedy())         # 1 - 1/e greedy
print(idx.shape, gains.shape)                 # (50,) (50,)
```

Optimizers can be passed as instances or by registry name:

```python
from triton_submodular import StochasticGreedy

idx, gains = fn.maximize(50, "StochasticGreedy")
idx, gains = fn.maximize(50, StochasticGreedy(epsilon=0.05, seed=0))
```

### Backends

Without a backend an optimizer runs eagerly on the function's own gains. Passing a backend routes
execution through it:

```python
from triton_submodular.backends.torch import TorchBackend

backend = TorchBackend(compile=True, cudagraph=True)   # torch.compile + CUDA graph capture
idx, gains = fn.maximize(50, Greedy(), backend=backend)
```

The native backend compiles the gain with `torch.compile` and, when the optimizer's loop is static
(no data-dependent control flow), captures the whole k-step selection in one CUDA graph. The fused
CuteDSL backend implements the same `Backend` protocol and is being ported onto this API.

### Constraints

```python
from triton_submodular import CostSensitiveGreedy, PartitionGreedy

costs = torch.ones(fn.n, device="cuda")
idx, _ = fn.maximize(50, CostSensitiveGreedy(costs, cost_budget=20.0))  # knapsack

groups = torch.arange(fn.n, device="cuda") % 4
idx, _ = fn.maximize(50, PartitionGreedy(groups, caps=2))               # partition matroid
```

### Streaming

```python
from triton_submodular import SieveGreedy

idx, _ = fn.maximize(50, SieveGreedy(epsilon=0.1))                # sieve
idx, _ = fn.maximize(50, SieveGreedy(epsilon=0.1, num_thresholds=1))  # single pass
```

### Custom objectives

```python
from triton_submodular import CustomFunction

fn = CustomFunction(
    data=X,
    gains=lambda state, idxs: ...,
    update=lambda state, idx: ...,
    evaluate=lambda idxs: ...,
)
```

### Differentiable selection

Submodular selection is discrete, but the scores are differentiable, so a subset can be trained
end to end. `soft_topk` turns a score vector into soft selection weights and
`soft_greedy_weights` does the same for a function's greedy marginal gains (straight-through):

```python
from triton_submodular.differentiable import soft_greedy_weights, soft_topk

weights = soft_topk(fn.gains(state), k=8, temperature=0.5)   # (8, n), differentiable
weights = soft_greedy_weights(fn, budget=8, temperature=0.5)
loss = -(weights.sum(0) * downstream_scores).sum()          # backprops into fn.data
```

## Functions

| function | objective |
|---|---|
| `FacilityLocation` | `sum_j max_{i in S} s_ij` |
| `GraphCut` | `sum_{i in S, j in V} s_ij - sum_{i,j in S} s_ij` |
| `MaxCoverage` | `sum_j min(sum_{i in S} x_ij, threshold)` |
| `FeatureBased` | `sum_j phi(sum_{i in S} x_ij)` for concave `phi` (sqrt / log / sigmoid / callable) |
| `SaturatedCoverage` | `sum_v min(sum_{x in S} phi(x,v), alpha)` |
| `SetCover` | weighted concept coverage |
| `ProbabilisticSetCover` | `sum_u w_u (1 - prod_{x in S} (1 - p_xu))` |
| `SumRedundancy` | `sum_{x,y in V} phi(x,y) - sum_{x,y in S} phi(x,y)` |
| `Mixture` | weighted sum of functions on the same ground set |
| `ConcaveOverModular` | `sum_t phi_t(sum_{i in S} w_it)` over column groups |
| `Clustered` | `sum_c f_c(S cap C_c)` |
| `DisparitySum` | `|S|^2 - sum_{i,j in S} s_ij` |
| `FacilityLocationConditionalGain` | `sum_i max(max_{j in S} s_ij - nu max_{j in P} s_ij, 0)` |
| `FacilityLocationMutualInformation` | `sum_i min(max_{j in S} s_ij, eta max_{j in Q} s_ij)` |
| `CustomFunction` | user-supplied gain/update/evaluate callables |

## Optimizers

| optimizer | notes |
|---|---|
| `Greedy` | exact greedy (`1 - 1/e`); one implementation of two: static loop (CUDA-graph capturable) and lazy heap |
| `StochasticGreedy` | samples `(n/k) ln(1/eps)` rows per step |
| `SampleGreedy` | greedy on a random sample, `two_stage=True` refines on the full set |
| `ModularGreedy` | ranks by singleton gain |
| `RandomGreedy` | uniform random baseline |
| `SieveGreedy` | streaming sieve (`1/2 - eps`); `num_thresholds=1` is single-pass |
| `BidirectionalGreedy` | double greedy for unconstrained non-monotone objectives |
| `GreeDi` | distributed greedy: partition, solve, merge, re-solve |
| `CostSensitiveGreedy` | knapsack budget with the gain/cost rule |
| `PartitionGreedy` | partition matroid (per-group caps) |

## Literature

`papers/` collects the published GPU-accelerated submodular solvers and the parallel/distributed
CPU algorithms around them, with an index in `papers/README.md` - Flash Greedy, the GPU exemplar
clustering of Honysz et al., IO-aware fused kernels (FlashAttention, FLASH-MAXSIM, TileMaxSim,
Flash-KMeans), GPU selection loops inside MMTok / SCOPE / FLoC / Selective Annotation / H2O, GPU
influence maximization, and the adaptive-rounds and distributed-memory theory.

## Design

- **Functions are stateless descriptions**: they hold the data and parameters and expose
  `initial_state`, `gains(state, idxs)`, `update(state, idx)` and `evaluate(idxs)`. Optimizers own
  the mutable state, so any optimizer composes with any function, mixtures and clusters included.
- **One state tensor per run** (functions may define their own layout), always float32 so fp16 and
  bf16 inputs keep fp32 accuracy.
- **Backends implement one `Backend` protocol** (`compile_gains`, `run`), so optimizers never
  depend on a concrete execution engine.
- **Dtypes**: fp32, fp16 and bf16 data, with fp32 state and gains.

## Testing and quality gates

```bash
uv run pytest --cov=triton_submodular     # 98% of the gated code (see docs/PARITY.md)
uv run mypy src                          # strict, clean
uv run ruff check src tests              # clean
```

The suite checks gain/evaluate consistency for every function, exact matching against a
ground-truth greedy, lazy-vs-exact equivalence, the stochastic `(1 - 1/e - eps)` guarantee, the
streaming and knapsack contracts, dtype behaviour, input validation, and CUDA-graph capture. On
tiny exhaustive instances it also checks that the exact greedy meets the `(1 - 1/e)`
approximation guarantee against the true optimum computed by brute force. It
also compares against the real `submodlib` and `apricot` implementations when they are installed
(`tests/test_parity.py`).
