# Benchmarks

All numbers on one A40 (scholar cluster, sm86), `triton.testing.do_bench` with warmup,
`vlm1152` (1152x1152 similarity matrix from CLIP patch tokens), median of 30 repeats.
Reproduce with:

```bash
python benchmarks/bench.py --dataset vlm1152 --k 128
```

`native` is `TorchBackend(compile=True, cudagraph=True)`: the greedy loop compiled with
`torch.compile` and captured as one CUDA graph. `fused` is `CuteDSLBackend`, the persistent
cooperative kernel. `speedup` is native / fused.

## k = 128

| function | optimizer | native ms | fused ms | speedup |
|---|---|---|---|---|
| FacilityLocation | Greedy | 3.198 | 1.008 | 3.17x |
| FacilityLocation | StochasticGreedy | 2.466 | 0.680 | 3.62x |
| FB.sqrt | Greedy | 3.228 | 1.610 | 2.00x |
| FB.sqrt | StochasticGreedy | 2.516 | 0.928 | 2.71x |

## k = 512

| function | optimizer | native ms | fused ms | speedup |
|---|---|---|---|---|
| FacilityLocation | Greedy | 12.725 | 3.001 | 4.24x |
| FacilityLocation | StochasticGreedy | 10.464 | 2.335 | 4.48x |
| FB.sqrt | Greedy | 12.782 | 6.354 | 2.01x |
| FB.sqrt | StochasticGreedy | 10.778 | 3.240 | 3.33x |

The fused kernel wins everywhere it runs, by 2.0-4.5x over the compiled native path. Auto
dispatch therefore prefers it whenever `cutedsl.supports(function, optimizer)` is true.

## Against the reference libraries

Measured earlier on the same matrices (see the literature in `papers/`): the fused kernel is
10.7-23.2x faster than MMTok's GPU selection loop, 35-76x faster than SCOPE's, 30-439x faster than
submodlib's lazy greedy, 78-170x faster than apricot's, and 1.5-2.3x faster than the Flash Greedy
reference CUDA kernel. The solvers themselves are catalogued in `papers/README.md`.

## Every fused kernel mode

vlm1152, k=128, one A40, `do_bench` 30 repeats. `native` is the compiled + CUDA-graph PyTorch
backend, `fused` is the CuteDSL kernel; both return the same selection.

| function | optimizer | native ms | fused ms | speedup |
|---|---|---|---|---|
| FacilityLocation | Greedy | 3.197 | 1.007 | 3.18x |
| FacilityLocation | StochasticGreedy | 2.431 | 0.679 | 3.58x |
| MaxCoverage | Greedy | 3.464 | 0.953 | 3.63x |
| MaxCoverage | StochasticGreedy | 2.734 | 0.917 | 2.98x |
| SaturatedCoverage | Greedy | 3.469 | 0.804 | 4.32x |
| SaturatedCoverage | StochasticGreedy | 2.732 | 0.916 | 2.98x |
| FB.sqrt | Greedy | 3.216 | 1.613 | 1.99x |
| FB.sqrt | StochasticGreedy | 2.480 | 0.928 | 2.67x |
| FB.sigmoid | Greedy | 3.229 | 1.617 | 2.00x |
| FB.sigmoid | StochasticGreedy | 2.442 | 1.061 | 2.30x |
| SetCover | Greedy | 3.470 | 0.965 | 3.60x |
| SetCover | StochasticGreedy | 2.739 | 0.274 | 9.98x |
| FL conditional gain | Greedy | 3.199 | 1.101 | 2.91x |
| FL conditional gain | StochasticGreedy | 2.472 | 0.275 | 9.00x |
| FL mutual information | Greedy | 3.199 | 1.058 | 3.02x |
| FL mutual information | StochasticGreedy | 2.462 | 0.274 | 8.97x |

The fused kernel wins in every mode, 2.0x to 10.0x. Sampling benefits most because a token only
streams `ssize` rows, and the fused kernel does that with warp-per-row scans instead of the many
small PyTorch kernels the native loop needs.

## Size sweep (facility location)

One A40, `k = max(8, n/8)`, 40 repeats. This is what justifies auto-dispatch preferring the fused
kernel at *every* size rather than only for large matrices:

| n | k | optimizer | native | fused | speedup |
|---|---|---|---|---|---|
| 64 | 8 | Greedy | 140.2 us | 44.0 us | 3.19x |
| 64 | 8 | StochasticGreedy | 159.0 us | 37.2 us | 4.28x |
| 256 | 32 | Greedy | 515.9 us | 167.1 us | 3.09x |
| 256 | 32 | StochasticGreedy | 615.4 us | 111.2 us | 5.53x |
| 1152 | 144 | Greedy | 3647 us | 795.1 us | 4.59x |
| 1152 | 144 | StochasticGreedy | 3065 us | 766.4 us | 4.00x |
