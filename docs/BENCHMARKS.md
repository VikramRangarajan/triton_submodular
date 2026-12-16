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
reference CUDA kernel. Those comparisons live on the `cutedsl-fastpath` branch's README.
