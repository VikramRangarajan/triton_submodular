import os
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "iclrpaper_code"))

os.environ["SUBMODULAR_STATS"] = "1"

import gpu_baselines as base

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    s = torch.rand(n, n, device="cuda") + 0.1
    for k in (128, 256, 512):
        f = FacilityLocation(s, metric=None)
        t0 = do_bench(partial(cutedsl.maximize, f, k), warmup=10, rep=30)
        mine_rounds = cutedsl.STATS["rounds"]
        res = base._fg().run(s, k, 0, 0, "auto", True, True, False, False)
        ref_iters = int(res[2][0].item())
        t1 = do_bench(partial(base.flash_greedy, s, k), warmup=10, rep=30)
        print(
            f"n={n} k={k:4d} mine {float(t0):7.2f} ms rounds={mine_rounds:5d} "
            f"({mine_rounds / k:5.2f}/tok)   ref {float(t1):7.2f} ms rounds={ref_iters:5d} "
            f"({ref_iters / k:5.2f}/tok)  ratio={float(t0) / float(t1):5.2f}x",
            flush=True,
        )
    del s
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
