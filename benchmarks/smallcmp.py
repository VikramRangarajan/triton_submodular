import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_baselines as base

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def main():
    for n in (256, 512, 1024, 2048, 3000):
        s = torch.rand(n, n, device="cuda") + 0.1
        base.flash_greedy(s, 8)
        torch.cuda.synchronize()
        for k in (64, 128, 256):
            k = min(k, n // 2)
            f = FacilityLocation(s, metric=None)
            mine = float(do_bench(partial(cutedsl.maximize, f, k), warmup=10, rep=50))
            ref = float(do_bench(partial(base.flash_greedy, s, k), warmup=10, rep=50))
            print(
                f"n={n:5d} k={k:4d} cutedsl={mine:7.3f} ms flash={ref:7.3f} ms "
                f"ratio={mine / ref:5.2f}x",
                flush=True,
            )
        del s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
