import os
import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation

n = 8192
s = torch.rand(n, n, device="cuda") + 0.1
for t in (2, 4, 8, 16, 32):
    os.environ["SUBMODULAR_T"] = str(t)
    for k in (128, 512):
        f = FacilityLocation(s, metric=None)
        cutedsl.maximize(f, k, "StochasticGreedyTriton", epsilon=0.1, seed=0)
        torch.cuda.synchronize()
        ms = float(
            do_bench(
                partial(
                    cutedsl.maximize,
                    f,
                    k,
                    "StochasticGreedyTriton",
                    epsilon=0.1,
                    seed=0,
                ),
                warmup=10,
                rep=30,
            )
        )
        print(f"T={t:3d} k={k:4d} {ms:6.2f} ms  {ms * 1e3 / k:5.2f} us/tok", flush=True)
