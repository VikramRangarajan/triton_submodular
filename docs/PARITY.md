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

### What neither library has (general features, no application code)

This repository stays a general submodular solver library - no token pruning, no KV cache, no
model-specific code. The features below are ones real users of submodular optimization keep
reimplementing, so they belong in the library:

- **GPU execution** of the greedy family with fused kernels (CuteDSL), instead of CPU-only solvers.
- **Multi-dtype support** (fp32/fp16/bf16) for the data matrix, with fp32 accumulation.
- **Batched selection**: many small matrices in one call, which is how the solver is used in a loop.
- **Constraint generality**: knapsack / cost-sensitive budgets, partition matroids, sparsity
  constraints, must-include / must-exclude and group constraints on the ground set.
- **Streaming** with an explicit memory budget for data that does not fit in memory.
- **Sparse similarity matrices** (CSR) as first-class input.
- **Differentiable selection**: gains usable inside autograd so subset selection can be trained
  end-to-end (soft/relaxed top-k, straight-through), which neither library offers.
- **Minimization**: submodular minimization (SFM) in addition to maximization.
- **Distributed execution** (multi-GPU / multi-process) with the approximation guarantees of the
  parallel literature (GreeDi, RandGreedi, DASH, GreedyML).
- **A proper test/benchmark rig**: ground-truth greedy references, approximation-guarantee checks,
  and a benchmark suite that compares against the reference libraries.
- **Reproducibility**: explicit seeds everywhere, deterministic tie-breaking, and documented
  complexity per (function, optimizer).

Practical uses are surveyed in `papers/README.md` (with PDFs) but are not implemented here: the
library only provides the general solvers those applications build on.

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

1. **Core and native backend - done.** Function/optimizer protocols, registry, dtype
   handling, `torch.compile` + CUDA-graph capture, auto backend selection, tests.
2. **Functions - done for apricot, nearly done for submodlib (21).** Implemented:
   FL, FL2MI, FL conditional gain / mutual information, GraphCut (+ conditional gain,
   mutual information), MaxCoverage, SaturatedCoverage, FeatureBased, LogDeterminant
   (+ conditional gain), SetCover, ProbabilisticSetCover (+ MI/CG for both), SumRedundancy,
   Mixture, ConcaveOverModular, Clustered, DisparitySum, DisparityMin, SparseFacilityLocation,
   CustomFunction.
   Deliberately not shipped: LogDet mutual information and the conditional-mutual-information
   family - their exact reference is numerically unreliable (a difference of log-determinants of
   nearly singular submatrices), so they cannot be validated to the same standard yet.
3. **Optimizers - largely done.** Greedy (static + lazy), Stochastic, Sample/two-stage, Modular,
   Random, Sieve/streaming, Bidirectional (double greedy), GreeDi, CostSensitive (knapsack),
   Partition (matroid). Remaining: a device-side double greedy, a sparse-input path.
4. **CuteDSL backend - ported and dtype-generic.** Behind the `Backend` protocol for
   FL/GC/MC/FB modes with fp32/fp16/bf16 storage (fp32 state), auto dispatch for FL and FB.sqrt.
   Weighted set cover is now a kernel mode (mode 5, with the concept weights in shared
   memory). Remaining: private-set modes.
5. **Quality - ongoing.** ruff clean, mypy strict clean, 98% coverage of the gated code,
   parity tests against submodlib and apricot.

## Open issues

- **Host synchronisation in the native fallback** is gone from `Greedy` (on CUDA), `restricted_greedy`,
  `CostSensitiveGreedy` and `PartitionGreedy`; `BidirectionalGreedy` still reads one boolean per
  element because double greedy evaluates arbitrary shrinking sets, which the index-based
  `evaluate` cannot express without a host round-trip. A masked-set evaluate or `torch.while_loop`
  formulation is the fix.
- **Coverage exception**: `backends/cutedsl.py` is omitted from the line-coverage gate. Its
  kernel modes are GPU-only code paths exercised end-to-end by the backend tests, and the traced
  generator bodies cannot be covered line by line; every other module is gated.
- **GraphCut kernel non-determinism - fixed.** The init phase reduced the per-tile records into
  `g_a[0]`/`t_a[0]` from block 0 and every block then read them back with only a block-local
  barrier in between, so a block could pick up a stale winner from the shared buffer and diverge
  from the other blocks' state replicas (which is exactly what produced a duplicated admission).
  Every block now reduces the records itself into registers. Four consecutive full suites and a
  150-case stress run pass, and GraphCut is back in automatic dispatch.
