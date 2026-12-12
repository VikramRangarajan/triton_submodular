import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["SUBMODULAR_STATS"] = "1"

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def main():
    for n in (2048, 8192):
        s = torch.rand(n, n, device="cuda") + 0.1
        for k in (128, 256, 512):
            cutedsl.maximize(FacilityLocation(s, metric=None), k)
            r = cutedsl.STATS["rounds"]
            print(
                f"n={n:5d} k={k:4d} rounds={r:6d} per_token={r / k:6.2f}",
                flush=True,
            )
        del s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
