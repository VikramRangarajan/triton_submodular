"""Cross-GPU benchmark: the same workloads on whichever GPU this runs on.

    python benchmarks/cross_gpu.py

Times the compiled native backend everywhere, and tries the fused CuteDSL kernel on every
architecture (reporting the exact error if the DSL refuses it), so the A40/A30/V100 comparison is
one table.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

from triton_submodular import (
    FacilityLocation,
    FeatureBased,
    Greedy,
    MaxCoverage,
    StochasticGreedy,
)
from triton_submodular.backends.torch import TorchBackend

CASES = {
    "FacilityLocation": lambda s: FacilityLocation(s, metric=None),
    "MaxCoverage": lambda s: MaxCoverage((s > 0.9).float(), threshold=1.0),
    "FB.sqrt": lambda s: FeatureBased(s, "sqrt"),
    "FB.sigmoid": lambda s: FeatureBased(s, "sigmoid"),
}


def psd(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 16, generator=g)
    s = x @ x.T / 16.0
    return (s / s.max().clamp_min(1e-12)).cuda().contiguous()


def main() -> None:
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {name}  capability {cap}  SMs {props.multi_processor_count}", flush=True)
    n, k = 1152, 128
    s = psd(n)
    native = TorchBackend(compile=True, cudagraph=True)
    fused = None
    fused_err = ""
    try:
        from triton_submodular.backends import cutedsl

        cutedsl.KERNEL_ARCHS = (cap,)
        if cutedsl.available():
            fused = cutedsl.CuteDSLBackend()
        else:
            fused_err = "cutedsl.available() false"
    except Exception as e:  # noqa: BLE001
        fused_err = f"{type(e).__name__}: {str(e)[:120]}"
    print(f"{'function':20} {'optimizer':17} {'native ms':>10} {'fused ms':>10} {'speedup':>8}  objective")
    for fn_name, make in CASES.items():
        for opt in (Greedy(), StochasticGreedy(seed=0)):
            fn = make(s)
            ms_n = float(
                do_bench(partial(fn.maximize, k, opt, backend=native), warmup=10, rep=20)
            )
            ms_f = float("nan")
            same = "-"
            if fused is not None:
                try:
                    ms_f = float(
                        do_bench(partial(fn.maximize, k, opt, backend=fused), warmup=10, rep=20)
                    )
                    a = fn.evaluate(fn.maximize(k, opt, backend=native)[0])
                    b = fn.evaluate(fn.maximize(k, opt, backend=fused)[0])
                    same = "yes" if torch.allclose(a, b, rtol=1e-3, atol=1e-3) else f"NO ({float(a):.3f} vs {float(b):.3f})"
                except Exception as e:  # noqa: BLE001
                    fused_err = f"{type(e).__name__}: {str(e)[:100]}"
            sp = ms_n / ms_f if ms_f == ms_f else float("nan")
            print(
                f"{fn_name:20} {type(opt).__name__:17} {ms_n:10.3f} {ms_f:10.3f} {sp:7.2f}x  same={same}",
                flush=True,
            )
    if fused_err:
        print(f"fused kernel note: {fused_err}", flush=True)


if __name__ == "__main__":
    main()
