# Changelog

All notable changes on the `parity` branch, newest first. The branch starts from the
`cutedsl-fastpath` work (fused CuteDSL kernels for the greedy family on A40).

## Unreleased

### Added
- Core protocols: stateless `SubmodularFunction` (`initial_state`, `gains`, `update`,
  `evaluate`), `Optimizer` with a string registry, and the `Backend` protocol.
- Native PyTorch backend with `torch.compile` of the gain and CUDA-graph capture of the whole
  selection loop, plus automatic fastpath to the fused CuteDSL kernel when one exists.
- Functions: FacilityLocation, GraphCut, MaxCoverage, FeatureBased, SaturatedCoverage, SetCover,
  ProbabilisticSetCover, SumRedundancy, Mixture, ConcaveOverModular, Clustered, DisparitySum,
  CustomFunction, and the conditional-gain / mutual-information variants for facility location and
  graph cut.
- Optimizers: Greedy (static and lazy implementations of the same sequence), StochasticGreedy,
  SampleGreedy (with two-stage refinement), ModularGreedy, RandomGreedy, SieveGreedy (multi- and
  single-threshold streaming), BidirectionalGreedy (double greedy), GreeDi, CostSensitiveGreedy
  (knapsack), PartitionGreedy (partition matroid).
- Backend registry (`backends.get_backend`), `SubmodularFunction.to(device)`.
- Fused CuteDSL backend behind the `Backend` protocol, with sweep scheduling for the sqrt gain.
- Tests: generic gain/evaluate consistency, exact ground-truth greedy, lazy-vs-exact equivalence,
  stochastic guarantees, streaming and constraint contracts, CUDA-graph capture, dtype coverage
  (fp32/fp16/bf16), validation, README snippets, and parity against the real submodlib and apricot.

### Changed
- Removed the Triton implementations in favour of the native PyTorch path.
- Evaluations accumulate in float32 for every input dtype; derived buffers (row sums,
  diagonals) are float32.
- Duplicate optimizers from the reference libraries are one feature here (`Greedy` has two
  implementations; `SampleGreedy(two_stage=True)` covers apricot's TwoStageGreedy; the sieve with
  `num_thresholds=1` covers StreamGreedy).

### Fixed
- Empty-set objectives for concave functions (`f(empty)` is `sum_j phi(0)`, not 0).
- A stale `(data_ptr, shape)`-keyed row-sum cache that could serve another function's data;
  caches are now weakly keyed by the function.
- The fused kernel now refuses fp16/bf16 data instead of silently returning a wrong objective.

### Known issues
- The GraphCut path of the fused kernel is intermittently non-deterministic late in a long
  process; it is excluded from automatic dispatch and covered by an `xfail` test.
- The fused kernel is float32-only.
- `BidirectionalGreedy` still reads one boolean per element; double greedy evaluates arbitrary
  shrinking sets, which needs a masked-set evaluate to stay on device.
