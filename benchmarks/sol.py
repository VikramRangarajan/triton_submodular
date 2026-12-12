import os
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["SUBMODULAR_STATS"] = "1"

import gpu_baselines as base

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation

PEAK = 597.0


def gbs(nbytes, ms):
    return nbytes / (ms * 1e-3) / 1e9


def main():
    sizes = [int(v) for v in (sys.argv[1:] or ["8192", "16384", "32768"])]
    for n in sizes:
        s = torch.rand(n, n, device="cuda") + 0.1
        for k in (128, 512):
            f = FacilityLocation(s, metric=None)
            cutedsl.maximize(f, k)
            torch.cuda.synchronize()
            ms = float(do_bench(partial(cutedsl.maximize, f, k), warmup=5, rep=20))
            rounds = cutedsl.STATS["rounds"]
            evals = cutedsl.STATS["n_cand"] + cutedsl.STATS["n_ref"] + cutedsl.STATS["n_ru"]
            t = min(torch.cuda.get_device_properties(0).multi_processor_count, n)
            w = (n + t - 1) // t
            t_cta = (n + w - 1) // w
            hbm = 2 * n * n * 4 + evals * n * 4 + k * n * 4
            ref = float(do_bench(partial(base.flash_greedy, s, k), warmup=5, rep=20))
            print(
                f"lazy  n={n:6d} k={k:4d} {ms:8.2f} ms rounds={rounds:6d} "
                f"({rounds / k:5.2f}/tok) evals/round={evals / max(rounds, 1) / t_cta:4.2f} "
                f"hbm={gbs(hbm, ms):6.1f} GB/s ({100 * gbs(hbm, ms) / PEAK:5.1f}% peak)"
                f"  ref {ref:7.2f} ms  {ms / ref:5.2f}x",
                flush=True,
            )
            for eps in (0.1,):
                fn = FacilityLocation(s, metric=None)
                cutedsl.maximize(fn, k, "StochasticGreedyTriton", epsilon=eps, seed=0)
                torch.cuda.synchronize()
                ms_s = float(
                    do_bench(
                        partial(
                            cutedsl.maximize,
                            fn,
                            k,
                            "StochasticGreedyTriton",
                            epsilon=eps,
                            seed=0,
                        ),
                        warmup=5,
                        rep=20,
                    )
                )
                ssize = max(1, min(int((n / k) * 2.302585), n))
                hbm_s = k * ssize * n * 4 + k * n * 4
                print(
                    f"stoch n={n:6d} k={k:4d} {ms_s:8.2f} ms rows/tok={ssize:5d} "
                    f"hbm={gbs(hbm_s, ms_s):6.1f} GB/s "
                    f"({100 * gbs(hbm_s, ms_s) / PEAK:5.1f}% peak)  "
                    f"{ms_s / ms:5.2f}x lazy",
                    flush=True,
                )
        del s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
