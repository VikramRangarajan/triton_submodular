import os
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["SUBMODULAR_STATS"] = "1"

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation

PEAK = 597.0


def main():
    k = 512
    eps = 0.1
    rows = []
    for n in (1024, 2048, 4096, 8192):
        s = torch.rand(n, n, device="cuda") + 0.1
        f = FacilityLocation(s, metric=None)
        cutedsl.maximize(f, k, "StochasticGreedyTriton", epsilon=eps, seed=0)
        torch.cuda.synchronize()
        ms = float(
            do_bench(
                partial(
                    cutedsl.maximize,
                    f,
                    k,
                    "StochasticGreedyTriton",
                    epsilon=eps,
                    seed=0,
                ),
                warmup=10,
                rep=30,
            )
        )
        ssize = max(1, min(int((n / k) * 2.302585), n))
        byt = (ssize + 1) * n * 4
        per = ms * 1e3 / k
        rows.append((n, ssize, byt, per))
        print(
            f"n={n:5d} rows/tok={ssize:4d} bytes/tok={byt / 1e3:8.1f} kB "
            f"{per:6.2f} us/tok  total {ms:6.2f} ms  {byt / (per * 1e-6) / 1e9:6.1f} GB/s",
            flush=True,
        )
        del s, f
        torch.cuda.empty_cache()
    x = [r[2] for r in rows]
    y = [r[3] for r in rows]
    nb = len(x)
    mx = sum(x) / nb
    my = sum(y) / nb
    var = sum((v - mx) ** 2 for v in x)
    slope = sum((x[i] - mx) * (y[i] - my) for i in range(nb)) / var
    inter = my - slope * mx
    print(
        f"fit: time/token = {inter:5.2f} us + {slope * 1e6 * 1e-3:7.3f} us/MB "
        f"-> implied bandwidth {1 / slope / 1e9:6.1f} GB/s ({100 / slope / 1e9 / PEAK:5.1f}% peak)",
        flush=True,
    )


if __name__ == "__main__":
    main()
