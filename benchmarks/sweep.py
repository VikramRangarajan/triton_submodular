"""Speedup and speed-of-light sweeps over problem size.

Times each supported (function, optimizer) pair on the native and fused backends for a list of
sizes, reports the speedup and the achieved bandwidth from the kernel's own counters, writes a
JSON record and optionally renders the figures.

    python benchmarks/sweep.py --optimizer Greedy --sizes 256,1024,4096 --plot
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

from triton_submodular import (
    FacilityLocation,
    FacilityLocationConditionalGain,
    FacilityLocationMutualInformation,
    FeatureBased,
    Greedy,
    MaxCoverage,
    ProbabilisticSetCover,
    SaturatedCoverage,
    SetCover,
    StochasticGreedy,
)
from triton_submodular.backends import cutedsl
from triton_submodular.backends.torch import TorchBackend

PEAK_GBS = 597.0
CASES = {
    "FacilityLocation": lambda s: FacilityLocation(s, metric=None),
    "MaxCoverage": lambda s: MaxCoverage((s > 0.9).float(), threshold=1.0),
    "SaturatedCoverage": lambda s: SaturatedCoverage(s, alpha=0.5, metric=None),
    "FB.sqrt": lambda s: FeatureBased(s, "sqrt"),
    "FB.sigmoid": lambda s: FeatureBased(s, "sigmoid"),
    "SetCover": lambda s: SetCover((s > 0.9).float(), concept_weights=s.sum(0)),
    "ProbabilisticSetCover": lambda s: ProbabilisticSetCover(s * 0.5, concept_weights=s.sum(0)),
    "FL.condgain": lambda s: FacilityLocationConditionalGain(s, private_idxs=torch.arange(8)),
    "FL.mutinfo": lambda s: FacilityLocationMutualInformation(s, private_idxs=torch.arange(8)),
}


def psd(n: int, seed: int = 0) -> torch.Tensor:
    """A normalised PSD similarity matrix in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 16, generator=g)
    s = x @ x.T / 16.0
    return (s / s.max().clamp_min(1e-12)).cuda().contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,1024,4096")
    ap.add_argument("--k-frac", type=float, default=0.125)
    ap.add_argument("--optimizer", default="Greedy", choices=["Greedy", "StochasticGreedy"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="benchmarks/results/sweep.json")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    native = TorchBackend(compile=True, cudagraph=True)
    fused = cutedsl.CuteDSLBackend()
    rows: list[dict[str, float | str | int]] = []
    for n in [int(v) for v in args.sizes.split(",")]:
        s = psd(n)
        k = max(8, int(n * args.k_frac))
        for name, make in CASES.items():
            opt = Greedy() if args.optimizer == "Greedy" else StochasticGreedy(seed=0)
            fn = make(s)
            if not cutedsl.supports(fn, opt):
                continue
            ms_n = float(
                do_bench(partial(fn.maximize, k, opt, backend=native), warmup=10, rep=args.repeats)
            )
            ms_f = float(
                do_bench(partial(fn.maximize, k, opt, backend=fused), warmup=10, rep=args.repeats)
            )
            if args.optimizer == "Greedy":
                st = dict(cutedsl.STATS)
                evals = st.get("n_cand", 0) + st.get("n_ref", 0) + st.get("n_ru", 0)
                nbytes = 2 * n * n * 4 + evals * n * 4 + k * n * 4
            else:
                ssize = max(1, min(int((n / k) * 2.302585), n))
                nbytes = k * ssize * n * 4 + k * n * 4
            pct = 100 * (nbytes / (ms_f * 1e-3) / 1e9) / PEAK_GBS
            rows.append(
                {
                    "n": n,
                    "k": k,
                    "function": name,
                    "optimizer": args.optimizer,
                    "native_ms": ms_n,
                    "fused_ms": ms_f,
                    "speedup": ms_n / ms_f,
                    "pct_peak": pct,
                }
            )
            print(
                f"n={n:6d} k={k:4d} {name:16} {args.optimizer:16} "
                f"native={ms_n:8.3f} fused={ms_f:8.3f} speedup={ms_n / ms_f:5.2f}x "
                f"sol={pct:5.1f}%",
                flush=True,
            )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1))
    if args.plot:
        plot(rows, path.with_suffix(".png"))


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in dict.fromkeys(str(r["function"]) for r in rows):
        sel = [r for r in rows if r["function"] == name]
        ns = [int(r["n"]) for r in sel]
        axes[0].plot(ns, [float(r["speedup"]) for r in sel], marker="o", label=name)
        axes[1].plot(ns, [float(r["pct_peak"]) for r in sel], marker="o", label=name)
    axes[0].set(xlabel="n", ylabel="speedup over native", title="Fused vs compiled native")
    axes[1].set(xlabel="n", ylabel="% of 597 GB/s", title="Speed of light")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
