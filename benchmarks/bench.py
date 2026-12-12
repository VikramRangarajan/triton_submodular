import argparse
import json
from functools import partial
from pathlib import Path

import data
import gpu_baselines as baselines
import torch
from triton.testing import do_bench

from triton_submodular.functions import FacilityLocation

GRID = {"icl3k": [128, 512, 1024], "icl10k": [128, 512], "vlm1152": [128, 512], "vlm2304": [512]}


def runners(backend):
    fns = {}
    if backend in ("auto", "triton"):
        fns["triton_naive"] = lambda f, k: f.maximize(k, "NaiveGreedyTriton", backend="triton")
        fns["triton_lazy"] = lambda f, k: f.maximize(k, "LazyGreedyTriton", backend="triton")
    if backend in ("auto", "cutedsl"):
        from triton_submodular.backends import cutedsl

        if cutedsl.available():
            fns["cutedsl"] = lambda f, k: cutedsl.maximize(f, k)
    fns["flash_greedy"] = lambda f, k: (baselines.flash_greedy(f.data, k), None)
    fns["torch_naive"] = lambda f, k: (baselines.torch_naive(f.data, k), None)
    return fns


def time_all(name, s, ks, backends, repeats):
    out = []
    for k in ks:
        ref = baselines.flash_greedy(s, k)
        ref_val = baselines.fvalue(s, ref)
        for meth, fn in runners(backends).items():
            f = FacilityLocation(s, metric=None)
            fn(f, k)
            ms = float(do_bench(partial(fn, f, k), warmup=25, rep=repeats))
            f = FacilityLocation(s, metric=None)
            idx, _ = fn(f, k)
            idx = torch.as_tensor(idx, device=s.device)
            val = baselines.fvalue(s, idx)
            out.append(
                {
                    "dataset": name,
                    "n": int(s.shape[0]),
                    "m": int(s.shape[1]),
                    "k": k,
                    "method": meth,
                    "ms": ms,
                    "f": val,
                    "ref": ref_val,
                    "match": abs(val - ref_val) <= 1e-4 * max(1.0, abs(ref_val)),
                }
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="icl3k,vlm1152")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--out", default="benchmarks/results/bench.jsonl")
    args = ap.parse_args()
    avail = data.suites()
    rows = []
    for name in args.datasets.split(","):
        s = avail[name]().cuda().contiguous()
        rows += time_all(name, s, GRID[name], args.backend, args.repeats)
        del s
        torch.cuda.empty_cache()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{'dataset':10} {'k':>5} {'method':14} {'ms':>10} {'f':>14} {'ok':>3}")
    for r in rows:
        print(
            f"{r['dataset']:10} {r['k']:5d} {r['method']:14} {r['ms']:10.3f} "
            f"{r['f']:14.3f} {str(r['match']):>3}"
        )


if __name__ == "__main__":
    main()
