# Changelog

All notable changes on the `parity` branch, newest first. It started from the `cutedsl-fastpath`
work (fused CuteDSL kernels for the greedy family on A40) and rewrote the library around a
function/optimizer/backend protocol.

## Unreleased

### Added
- **Core protocols**: a stateless `SubmodularFunction` (`prepare`, `initial_state`, `gains`,
  `update`, `evaluate`, `to(device)`), an `Optimizer` registry, and a `Backend` protocol with a
  registry (`backends.get_backend`).
- **Native PyTorch backend** (`torch.compile` of the gain, CUDA-graph capture of the whole
  selection loop, cached per function with weak keys) and automatic fastpath to the fused kernel.
- **Functions (21)**: FacilityLocation (+ conditional gain, mutual information, FL2MI), GraphCut
  (+ conditional gain, mutual information), MaxCoverage, SaturatedCoverage, SetCover,
  ProbabilisticSetCover (+ mutual information and conditional gain for both), FeatureBased,
  SumRedundancy, Mixture, ConcaveOverModular, Clustered, DisparitySum, DisparityMin,
  SparseFacilityLocation, LogDeterminant (+ conditional gain), CustomFunction.
- **Optimizers (10)**: Greedy (one feature, two implementations: static loop and lazy heap),
  StochasticGreedy, SampleGreedy (with two-stage refinement), ModularGreedy, RandomGreedy,
  SieveGreedy (multi-threshold and single-pass), BidirectionalGreedy (double greedy), GreeDi,
  CostSensitiveGreedy (knapsack), PartitionGreedy (partition matroid).
- **Fused CuteDSL backend** behind the `Backend` protocol: modes for facility location, graph cut,
  maximum coverage, saturated coverage, feature based (sqrt/sigmoid), weighted set cover,
  probabilistic set cover, and facility-location conditional gain / mutual information. Storage
  dtypes fp32/fp16/bf16 with fp32 state and gains; sweep scheduling for the sqrt gain; a
  `SUBMODULAR_PROFILE` phase profiler for sm86.
- **Differentiable selection**: `soft_topk` and `soft_greedy_weights` (successive softmax with a
  straight-through mask).
- **Docs**: rewritten README, `docs/PARITY.md` (inventory, constraints, roadmap, open issues),
  `docs/BENCHMARKS.md`, and `papers/` with 34 papers on GPU submodular solvers and an index.
- **Tests**: generic gain/evaluate consistency, exact ground-truth greedy, brute-force
  `(1-1/e)` guarantee on tiny instances, lazy-vs-exact equivalence, stochastic guarantee,
  streaming and constraint contracts, CUDA-graph capture, dtype coverage (fp32/fp16/bf16),
  validation, README snippets, and parity against the real submodlib and apricot.

### Changed
- Removed the Triton implementations in favour of the native PyTorch path.
- Duplicate optimizers from the reference libraries are one feature here: `Greedy` has two
  implementations, `SampleGreedy(two_stage=True)` covers TwoStageGreedy, and the sieve with
  `num_thresholds=1` covers StreamGreedy.
- All state, gains and evaluations accumulate in float32 (float64 for the log-determinant
  factorisation), so fp16/bf16 data keeps fp32 accuracy.
- `pyproject.toml`: one runtime dependency (torch), optional extras, pinned dev tools, strict mypy,
  ruff with the annotation rules, and branch coverage.

### Fixed
- The GraphCut kernel race: block 0 reduced the per-tile records into shared buffers that every
  block then read back with only a block-local barrier, so a block could pick up a stale winner
  and diverge (which duplicated an admission). Every block now reduces into registers.
- A stale `(data_ptr, shape)`-keyed row-sum cache that could serve another function's data; caches
  are weakly keyed by the function.
- The Woodbury update in the log-determinant factorisation (a quadratic term divided by `c_a`
  twice) and an infinite lazy loop on `-inf` bounds.
- Low-precision data was silently accepted by the fused kernel before the storage dtypes were
  handled explicitly.
- Empty-set objectives for concave functions (`f(empty) = sum_j phi(0)`, not 0).
