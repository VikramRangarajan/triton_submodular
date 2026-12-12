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
    n = 8192
    s = torch.rand(n, n, device="cuda") + 0.1
    row = n * 4
    print("--- stochastic: per-token overhead vs sampled rows ---", flush=True)
    for t in (8, 16, 32, 84):
        os.environ["SUBMODULAR_T"] = str(t)
        for eps in (0.9, 0.5, 0.1, 0.01):
            k = 512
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
                    warmup=5,
                    rep=20,
                )
            )
            ssize = max(1, min(int((n / k) * -torch.log(torch.tensor(eps)).item()), n))
            per_tok = ms * 1e3 / k
            gb = (ssize + 1) * row * k / (ms * 1e-3) / 1e9
            print(
                f"T={t:3d} eps={eps:6.3f} rows={ssize:4d} {ms:7.2f} ms "
                f"{per_tok:6.1f} us/tok  {gb:6.1f} GB/s ({100 * gb / PEAK:5.1f}%)",
                flush=True,
            )
    print("--- deterministic: T sweep ---", flush=True)
    for t in (8, 16, 32, 84):
        os.environ["SUBMODULAR_T"] = str(t)
        for k in (128, 512):
            f = FacilityLocation(s, metric=None)
            cutedsl.maximize(f, k)
            torch.cuda.synchronize()
            ms = float(do_bench(partial(cutedsl.maximize, f, k), warmup=5, rep=20))
            r = cutedsl.STATS["rounds"]
            ev = cutedsl.STATS["n_cand"] + cutedsl.STATS["n_ref"] + cutedsl.STATS["n_ru"]
            gb = (2 * n * n + ev * n + k * n) * 4 / (ms * 1e-3) / 1e9
            print(
                f"T={t:3d} k={k:4d} {ms:7.2f} ms rounds={r:5d} "
                f"{ms * 1e3 / r:6.1f} us/round  {gb:6.1f} GB/s ({100 * gb / PEAK:5.1f}%)",
                flush=True,
            )
    del s


if __name__ == "__main__":
    main()
