"""Benchmark every (function, optimizer) pair on the native and fused backends.

    python benchmarks/bench.py --dataset vlm1152 --k 128 --repeats 30

Prints one row per pair with the wall time of each backend and the speedup of the
fused CuteDSL kernel over the compiled native one.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data

from triton_submodular import (
    FacilityLocation,
    FacilityLocationConditionalGain,
    FacilityLocationMutualInformation,
    FeatureBased,
    Greedy,
    MaxCoverage,
    SaturatedCoverage,
    SetCover,
    StochasticGreedy,
)
from triton_submodular.backends import cutedsl
from triton_submodular.backends.torch import TorchBackend

CASES = {
    "FacilityLocation": lambda s: FacilityLocation(s, metric=None),
    "MaxCoverage": lambda s: MaxCoverage((s > 0.9).float(), threshold=1.0),
    "SaturatedCoverage": lambda s: SaturatedCoverage(s, alpha=0.5, metric=None),
    "FB.sqrt": lambda s: FeatureBased(s, "sqrt"),
    "FB.sigmoid": lambda s: FeatureBased(s, "sigmoid"),
    "SetCover": lambda s: SetCover((s > 0.9).float(), concept_weights=s.sum(0)),
    "FL.condgain": lambda s: FacilityLocationConditionalGain(s, private_idxs=torch.arange(8)),
    "FL.mutinfo": lambda s: FacilityLocationMutualInformation(s, private_idxs=torch.arange(8)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="vlm1152")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    s = data.suites()[args.dataset]().cuda().contiguous()
    native = TorchBackend(compile=True, cudagraph=True)
    fused = cutedsl.CuteDSLBackend()
    print(f"{'function':16} {'optimizer':16} {'native ms':>10} {'fused ms':>10} {'speedup':>8}")
    for name, make in CASES.items():
        for opt in (Greedy(), StochasticGreedy(seed=0)):
            fn = make(s)
            if not cutedsl.supports(fn, opt):
                continue
            ms_n = float(do_bench(partial(fn.maximize, args.k, opt, backend=native), warmup=10, rep=args.repeats))
            ms_f = float(do_bench(partial(fn.maximize, args.k, opt, backend=fused), warmup=10, rep=args.repeats))
            print(
                f"{name:16} {type(opt).__name__:16} {ms_n:10.3f} {ms_f:10.3f} {ms_n / ms_f:7.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
