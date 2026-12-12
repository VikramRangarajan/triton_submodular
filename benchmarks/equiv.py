import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data

from triton_submodular.functions import FacilityLocation, FeatureBased, GraphCut, MaxCoverage


def main():
    sim = data.vlm(1152).cuda().contiguous()
    big = data.icl("mnli", 3000).cuda().contiguous()
    torch.manual_seed(0)
    binm = (torch.rand(1024, 512, device="cuda") < 0.05).float()
    feats = torch.rand(2048, 64, device="cuda")
    cases = [
        ("FL vlm", lambda: FacilityLocation(sim, metric=None), 96),
        ("FL icl", lambda: FacilityLocation(big, metric=None), 64),
        ("GC vlm", lambda: GraphCut(sim, metric=None), 96),
        ("MC", lambda: MaxCoverage(binm, threshold=1.0), 64),
        ("FBs", lambda: FeatureBased(feats, "sqrt"), 96),
        ("FBg", lambda: FeatureBased(feats, "sigmoid"), 96),
    ]
    ok = True
    for name, make, k in cases:
        a, ga = make().maximize(k, "LazyGreedyTriton", backend="triton")
        b, gb = make().maximize(k, "LazyGreedyTriton", backend="triton")
        same = a.tolist() == b.tolist()
        dg = float((ga - gb).abs().max())
        ok &= same
        print(f"{name:7} k={k:3d} identical={same} max_gain_delta={dg:.3e}", flush=True)
    print("EQUIVALENT" if ok else "DIFFERENT", flush=True)


if __name__ == "__main__":
    main()
