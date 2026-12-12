import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "iclrpaper_code"))

from baselines.reference import fl_value, naive_greedy_np

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def main():
    torch.manual_seed(0)
    ok = True
    for n, m, k in [(1024, 1024, 16), (3000, 3000, 32), (997, 1301, 8), (5120, 2048, 24)]:
        s = torch.rand(n, m, device="cuda", dtype=torch.float32) + 0.5
        ref = naive_greedy_np(s.cpu().numpy(), k)
        f = FacilityLocation(s, metric=None)
        idx, _ = cutedsl.maximize(f, k)
        got = idx.tolist()
        same = got == ref
        dv = abs(fl_value(s.cpu(), got) - fl_value(s.cpu(), ref))
        ok &= same
        print(f"n={n} m={m} k={k} exact={same} dvalue={dv:.3e}", flush=True)
    print("CUTEDSL_OK" if ok else "CUTEDSL_MISMATCH", flush=True)


if __name__ == "__main__":
    main()
