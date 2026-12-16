# Feature parity plan: apricot + submodlib, and beyond

Branch: `parity`. Goal: full feature parity with `apricot` and `submodlib` (streaming, knapsack,
sparsity, ...), plus features real codebases use that neither library has; drop the Triton
implementations in favour of the native PyTorch ones (torch.compile + CUDA graphs) with a CuteDSL
fast path on the GPUs we have kernels for; 100% type safety, 100% test coverage, fp32/fp16/bf16.

## Inventory

### submodlib (decile-team), functions
FacilityLocation (`FL`, `FL2`/Variant), FacilityLocationConditionalGain, FacilityLocationMutualInformation,
FacilityLocationVariantMutualInformation, FacilityLocationConditionalMutualInformation, FeatureBased,
GraphCut, GraphCutConditionalGain, GraphCutMutualInformation, LogDeterminant,
LogDeterminantConditionalGain, LogDeterminantMutualInformation, LogDeterminantConditionalMutualInformation,
SetCover, SetCoverConditionalGain, SetCoverMutualInformation, SetCoverConditionalMutualInformation,
ProbabilisticSetCover (+ ConditionalGain, MutualInformation, ConditionalMutualInformation),
DisparitySum, DisparityMin, ConcaveOverModular, Clustered.

### submodlib, optimizers
Installed `submodlib-py` exposes `NaiveGreedy`, `LazyGreedy`, `StochasticGreedy`,
`LazierThanLazyGreedy` through `maximize(optimizer=...)` (plus cost-sensitive greedy via
`costs=`/`costSensitiveGreedy`). Upstream documents additional optimizers (`LazyGreedyHeap`,
`ApproximateLazyGreedy`, `Sieve`, `StreamGreedy`, `Random`, `IsGreedy`, `ProbabilisticGreedy`,
`GreeDi`) - to verify against the upstream docs before claiming parity.

### apricot (jmschrei), functions
FacilityLocationSelection, GraphCutSelection, MaxCoverageSelection, SaturatedCoverageSelection,
SumRedundancySelection, FeatureBasedSelection, MixtureSelection, CustomSelection, CustomGraphSelection,
BaseSelection, BaseGraphSelection.

### apricot, optimizers
NaiveGreedy, LazyGreedy, ApproximateLazyGreedy, StochasticGreedy, SampleGreedy, RandomizedGreedy
(`RandomGreedy`), ModularGreedy, TwoStageGreedy, SieveGreedy, BidirectionalGreedy, GreeDi,
PriorityQueue (helper), BaseOptimizer.

### What neither library has (candidates, to research and prioritise)
- **GPU execution** of the greedy family (this repo's CuteDSL backend, flash greedy).
- **Token/visual-token selection workloads** (MMTok, SCOPE, FLoC) - the reason this repo exists.
- **Dtype flexibility** (fp16/bf16 similarity matrices); apricot patches float32 and submodlib is
  double/float32 C++.
- **KV-cache / streaming attention selection** (H2O formulates eviction as dynamic submodular).
- **Differentiable / end-to-end submodular layers** for training-time use.
- **Batched selection** over many small matrices (one launch for a batch), which is what inference
  pipelines actually call.
- **CRAIG/GLISTER-style gradient-based subset selection** for training data (used in real ML code).

The "practical uses" list (data subset selection, active learning, token pruning, ICL example
selection, KV cache, summarization, sensor placement, influence maximization) is being collected in
`papers/README.md` with the PDFs.

## Target API (draft)

```python
from triton_submodular import maximize, functions as F, optimizers as O

idx, gains = maximize(
    data,                  # Tensor | ndarray, (n, d), fp32/fp16/bf16
    function=F.FacilityLocation(metric="euclidean"),
    optimizer=O.LazyGreedy(),
    budget=128,
    backend="auto",        # "auto" | "torch" | "cutedsl"
)
```

Design rules:
1. Functions are **stateless descriptions** (they hold data and parameters); optimizers own the
   state. This is what makes `mixture`/`clustered` composable and lets every optimizer work with
   every function.
2. Every function exposes a small `gains(state, candidates)` / `update(state, idx)` pair so a
   backend can fuse it; the torch backend compiles that pair, the CuteDSL backend generates the
   fused kernel from it.
3. `backend="auto"` picks CuteDSL when a kernel exists for (function, optimizer, dtype, GPU),
   otherwise the compiled torch path.
4. Dtypes: compute in fp32 accumulation, accept fp16/bf16/fp32 storage.

## Constraints

- **Pure Python.** No raw C++/CUDA extensions anywhere in the library: CuteDSL (a Python DSL) for
  the fused kernels, PyTorch for everything else. This is a portability requirement - the package
  must install with `pip install` on any machine.
- GPUs: A40 (sm86) first; A30 and V100 only after the A40 target is complete.
- Every function/optimizer must work in fp32, fp16 and bf16 (fp32 accumulation).

## Roadmap

1. Core: function/optimizer protocols, registry, dtype handling, torch backend with
   compile + CUDA graph, tests. **done** (`core/`, `optimizers/base.py`, `backends/torch.py`,
   `tests/test_core.py` 30 passing)
2. Functions: the four original ones are ported; next saturated coverage, sum redundancy, mixture,
   log determinant, disparity, set cover (deterministic + probabilistic), concave-over-modular,
   clustered, mutual information / conditional gain variants.
3. Optimizers: naive, lazy, lazy-heap, approximate-lazy, stochastic, lazier-than-lazy, random,
   sample, modular, two-stage, sieve, streaming, bidirectional, GreeDi.
4. Streaming and knapsack/sparsity constraints.
5. CuteDSL backend for the hot (function, optimizer) pairs, fp32 then fp16/bf16.
6. Benchmarks (A40), docs, 100% coverage gate, type-check gate.
