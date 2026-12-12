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
    for t in (84, 126, 168, 252, 336, 504):
        os.environ["SUBMODULAR_T"] = str(t)
        for k in (128, 512):
            try:
                f = FacilityLocation(s, metric=None)
                cutedsl.maximize(f, k)
                torch.cuda.synchronize()
                ms = float(do_bench(partial(cutedsl.maximize, f, k), warmup=5, rep=20))
                r = cutedsl.STATS["rounds"]
                ev = cutedsl.STATS["n_cand"] + cutedsl.STATS["n_ref"] + cutedsl.STATS["n_ru"]
                gb = (2 * n * n + ev * n + k * n) * 4 / (ms * 1e-3) / 1e9
                print(
                    f"T={t:4d} k={k:4d} {ms:7.2f} ms rounds={r:5d} "
                    f"{ms * 1e3 / r:6.1f} us/round {gb:6.1f} GB/s "
                    f"({100 * gb / PEAK:5.1f}%)",
                    flush=True,
                )
            except Exception as e:
                print(f"T={t:4d} k={k:4d} FAIL {type(e).__name__} {str(e)[:90]}", flush=True)
    del s


if __name__ == "__main__":
    main()
