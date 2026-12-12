import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "iclrpaper_code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data
from baselines.reference import fl_value, naive_greedy_np

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def main():
    torch.manual_seed(0)
    ok = True
    cases = [(1024, 1024, 16), (1024, 1024, 200), (3000, 3000, 32), (997, 1301, 8), (512, 4096, 64)]
    for n, m, k in cases:
        s = torch.rand(n, m, device="cuda", dtype=torch.float32) + 0.5
        ref = naive_greedy_np(s.cpu().numpy(), k)
        idx, _ = cutedsl.maximize(FacilityLocation(s, metric=None), k)
        got = idx.tolist()
        same = got == ref
        ok &= same
        dv = abs(fl_value(s.cpu(), got) - fl_value(s.cpu(), ref))
        print(f"rand n={n} m={m} k={k} exact={same} dv={dv:.3e}", flush=True)
    for name, mat, ks in (
        ("vlm1152", data.vlm(1152), (128, 512)),
        ("icl3k", data.icl("mnli", 3000), (128, 512)),
    ):
        s = mat.cuda().contiguous()
        for k in ks:
            ref = naive_greedy_np(s.cpu().numpy(), k)
            idx, _ = cutedsl.maximize(FacilityLocation(s, metric=None), k)
            got = idx.tolist()
            same = got == ref
            ok &= same
            dv = abs(fl_value(s.cpu(), got) - fl_value(s.cpu(), ref))
            print(f"{name} k={k} exact={same} dv={dv:.3e}", flush=True)
    print("ALL_EXACT" if ok else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
