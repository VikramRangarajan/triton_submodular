import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data

from triton_submodular.functions import FacilityLocation, FeatureBased, GraphCut, MaxCoverage


def check(name, make, k):
    a = make()
    idx_a, g_a = a.maximize(k, "NaiveGreedyTriton", backend="triton")
    b = make()
    idx_b, g_b = b.maximize(k, "NaiveGreedyTriton", backend="cutedsl")
    same = idx_a.tolist() == idx_b.tolist()
    dg = float((g_a - g_b).abs().max())
    print(f"{name:16} k={k:4d} match={same} max_gain_diff={dg:.3e}", flush=True)
    return same


def main():
    sim = data.icl("mnli", 3000).cuda().contiguous()
    small = data.vlm(1152).cuda().contiguous()
    torch.manual_seed(0)
    binmat = (torch.rand(1024, 512, device="cuda") < 0.05).float()
    feats = torch.rand(2048, 64, device="cuda")
    ok = True
    ok &= check("FacilityLocation", lambda: FacilityLocation(small, metric=None), 128)
    ok &= check("GraphCut", lambda: GraphCut(small, metric=None), 128)
    ok &= check("MaxCoverage", lambda: MaxCoverage(binmat, threshold=1.0), 64)
    ok &= check("FeatureBased", lambda: FeatureBased(feats, "sqrt"), 128)
    ok &= check("FB sigmoid", lambda: FeatureBased(feats, "sigmoid"), 64)
    ok &= check("FL big", lambda: FacilityLocation(sim, metric=None), 256)
    ok &= check("GC big", lambda: GraphCut(sim, metric=None), 256)
    print("ALL_MATCH" if ok else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
