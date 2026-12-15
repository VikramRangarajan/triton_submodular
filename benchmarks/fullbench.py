"""Full (function x optimizer) benchmark matrix for the CuteDSL backend.

For every combo it times the CuteDSL kernel, the Triton fallback, an optimised PyTorch baseline
(torch.compile + CUDA graphs) and the reference implementations (flash_greedy for facility
location, torch_naive for facility location), checks the objective against the Triton reference,
and for the CuteDSL kernel reports achieved bandwidth as a fraction of the measured peak (speed
of light).

Usage:
    python benchmarks/fullbench.py --datasets vlm1152 --ks 128,512 --repeats 50
"""

import argparse
import json
import math
import os
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("SUBMODULAR_STATS", "1")

import data
import gpu_baselines as base
import gpu_opt

from triton_submodular.backends import cutedsl
from triton_submodular.functions import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
)

# kind -> (display name, torch-opt gain kind, factory on the similarity matrix, torch data)
FUNCS = {
    "fl": ("FacilityLocation", "fl", lambda s: FacilityLocation(s, metric=None), None),
    "gc": ("GraphCut", "gc", lambda s: GraphCut(s, metric=None), None),
    "fb_sqrt": ("FB.sqrt", "fb_sqrt", lambda s: FeatureBased(s, "sqrt"), None),
    "fb_sigmoid": ("FB.sigmoid", "fb_sigmoid", lambda s: FeatureBased(s, "sigmoid"), None),
    "mc": ("MaxCoverage", "mc", lambda s: MaxCoverage((s > 0.9).float(), 1.0), lambda s: (s > 0.9).float()),
}
OPTS = {"lazy": "LazyGreedyTriton", "stoch": "StochasticGreedyTriton"}
EPS = 0.1


def peak_gbs():
    n = 1 << 28
    x = torch.empty(n, device="cuda", dtype=torch.float32)
    ms = float(do_bench(partial(torch.sum, x), warmup=50, rep=200))
    del x
    torch.cuda.empty_cache()
    return n * 4 / (ms * 1e-3) / 1e9


def _row(name, k, fname, opt, method, ms, **kw):
    r = {
        "dataset": name,
        "k": k,
        "function": fname,
        "optimizer": opt,
        "method": method,
        "ms": ms,
    }
    r.update(kw)
    return r


def _bench_cutedsl(name, kind, opt, s, k, repeats):
    fname, _, factory, _ = FUNCS[kind]
    f = factory(s)
    try:
        call = (
            partial(cutedsl.maximize, f, k, OPTS[opt], seed=0)
            if opt == "stoch"
            else partial(cutedsl.maximize, f, k)
        )
        call()
        torch.cuda.synchronize()
        ms = float(do_bench(call, warmup=25, rep=repeats))
        idx, _ = call()
        stats = dict(cutedsl.STATS)
        val = float(f.evaluate(idx))
        return _row(name, k, fname, opt, "cutedsl", ms, f=val, **{f"stat_{a}": b for a, b in stats.items()})
    except Exception as e:  # noqa: BLE001
        return _row(name, k, fname, opt, "cutedsl", float("nan"), error=f"{type(e).__name__}: {str(e)[:160]}")


def _bench_triton(name, kind, opt, s, k, repeats):
    fname, _, factory, _ = FUNCS[kind]
    f = factory(s)
    try:
        kwargs = {"seed": 0} if opt == "stoch" else {}
        call = partial(f.maximize, k, OPTS[opt], backend="triton", **kwargs)
        call()
        torch.cuda.synchronize()
        ms = float(do_bench(call, warmup=25, rep=repeats))
        idx, _ = call()
        return _row(name, k, fname, opt, "triton", ms, f=float(f.evaluate(idx)))
    except Exception as e:  # noqa: BLE001
        return _row(name, k, fname, opt, "triton", float("nan"), error=f"{type(e).__name__}: {str(e)[:160]}")


def _bench_torch_opt(name, kind, opt, s, k, repeats):
    fname, tkind, factory, tdata = FUNCS[kind]
    try:
        sd = tdata(s) if tdata is not None else s
        thr = 1.0
        if opt == "lazy":
            tg = gpu_opt.TorchGreedy(sd, k, tkind, thr=thr)
        else:
            n = s.shape[0]
            ssize = max(1, min(int((n / k) * math.log(1 / EPS)), n))
            tg = gpu_opt.TorchGreedyStoch(sd, k, tkind, ssize, thr=thr, seed=0)
        tg.replay()
        torch.cuda.synchronize()
        ms = float(do_bench(tg.replay, warmup=25, rep=repeats))
        idx = tg.replay()
        return _row(name, k, fname, opt, "torch_opt", ms, f=float(factory(s).evaluate(idx)))
    except Exception as e:  # noqa: BLE001
        return _row(name, k, fname, opt, "torch_opt", float("nan"), error=f"{type(e).__name__}: {str(e)[:160]}")


def _bench_reference(name, kind, opt, s, k, repeats):
    fname, _, factory, _ = FUNCS[kind]
    if opt != "lazy" or kind != "fl":
        return []
    out = []
    for meth, fn in (("torch_naive", base.torch_naive), ("flash_greedy", base.flash_greedy)):
        try:
            fn(s, k)
            torch.cuda.synchronize()
            ms = float(do_bench(partial(fn, s, k), warmup=25, rep=repeats))
            idx = fn(s, k)
            out.append(_row(name, k, fname, opt, meth, ms, f=float(factory(s).evaluate(idx))))
        except Exception as e:  # noqa: BLE001
            out.append(_row(name, k, fname, opt, meth, float("nan"), error=f"{type(e).__name__}: {str(e)[:160]}"))
    return out


def sol_bytes(row, n, m):
    """Measured HBM traffic for the CuteDSL kernel (see README byte accounting)."""
    if row["method"] != "cutedsl" or "stat_rounds" not in row:
        return None
    k = row["k"]
    if row["optimizer"] == "lazy":
        evals = row.get("stat_n_cand", 0) + row.get("stat_n_ref", 0) + row.get("stat_n_ru", 0)
        return 2 * n * m * 4 + evals * n * 4 + k * m * 4
    ssize = max(1, min(int((n / k) * math.log(1 / EPS)), n))
    return k * ssize * m * 4 + k * m * 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="vlm1152")
    ap.add_argument("--ks", default="128,512")
    ap.add_argument("--funcs", default="fl,gc,fb_sqrt,fb_sigmoid,mc")
    ap.add_argument("--opts", default="lazy,stoch")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--out", default="benchmarks/results/fullbench.jsonl")
    args = ap.parse_args()

    peak = peak_gbs()
    print(f"measured peak {peak:.1f} GB/s", flush=True)
    avail = data.suites()
    rows = []
    for name in args.datasets.split(","):
        s = avail[name]().cuda().contiguous()
        n, m = s.shape
        for k in [int(v) for v in args.ks.split(",")]:
            for kind in args.funcs.split(","):
                for opt in args.opts.split(","):
                    got = [
                        _bench_cutedsl(name, kind, opt, s, k, args.repeats),
                        _bench_triton(name, kind, opt, s, k, args.repeats),
                    ]
                    to = _bench_torch_opt(name, kind, opt, s, k, args.repeats)
                    if to is not None:
                        got.append(to)
                    got += _bench_reference(name, kind, opt, s, k, args.repeats)
                    ref = next((r.get("f") for r in got if r["method"] == "triton" and "f" in r), None)
                    for r in got:
                        if "f" in r and ref is not None and r["ms"] == r["ms"]:
                            if opt == "lazy":
                                r["ok"] = abs(r["f"] - ref) <= 1e-4 * max(1.0, abs(ref))
                            else:
                                r["ok"] = r["f"] >= (1 - 1 / math.e - 0.02) * ref
                        b = sol_bytes(r, n, m)
                        if b is not None and r["ms"] == r["ms"]:
                            r["gbs"] = b / (r["ms"] * 1e-3) / 1e9
                            r["pct_peak"] = 100 * r["gbs"] / peak
                        rows.append(r)
                        print(
                            f"{name:9} k={k:4d} {r['function']:12} {r['optimizer']:5} "
                            f"{r['method']:12} {r['ms']:9.3f} ms "
                            f"{r.get('pct_peak', float('nan')):5.1f}% "
                            f"ok={r.get('ok', '')} {r.get('error', '')}",
                            flush=True,
                        )
        del s
        torch.cuda.empty_cache()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
