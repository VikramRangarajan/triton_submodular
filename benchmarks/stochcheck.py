import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data

from triton_submodular.functions import FacilityLocation


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1152
    s = data.vlm(n).cuda().contiguous() if n == 1152 else torch.rand(n, n, device="cuda") + 0.1
    for k in (128, 512):
        kw = {"epsilon": 0.1, "seed": 0}
        ia, ga = FacilityLocation(s, metric=None).maximize(
            k, "StochasticGreedyTriton", backend="triton", **kw
        )
        ib, gb = FacilityLocation(s, metric=None).maximize(
            k, "StochasticGreedyTriton", backend="cutedsl", **kw
        )
        ov = len(set(ia.tolist()) & set(ib.tolist()))
        dg = float((ga - gb).abs().max())
        print(
            f"n={n} k={k:4d} identical={ia.tolist() == ib.tolist()} overlap={ov}/{k} dg={dg:.3e}",
            flush=True,
        )
        f1 = FacilityLocation(s, metric=None)
        sc = partial(f1.maximize, k, "StochasticGreedyTriton", backend="cutedsl", **kw)
        f2 = FacilityLocation(s, metric=None)
        st = partial(f2.maximize, k, "StochasticGreedyTriton", backend="triton", **kw)
        f3 = FacilityLocation(s, metric=None)
        lz = partial(f3.maximize, k, "LazyGreedyTriton", backend="cutedsl")
        t_cute = float(do_bench(sc, warmup=10, rep=40))
        t_triton = float(do_bench(st, warmup=10, rep=40))
        t_lazy = float(do_bench(lz, warmup=10, rep=40))
        print(
            f"n={n} k={k:4d} stoch_cute={t_cute:7.2f} stoch_triton={t_triton:7.2f} "
            f"lazy_cute={t_lazy:7.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
