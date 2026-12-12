import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data

from triton_submodular.functions import FacilityLocation, FeatureBased, GraphCut, MaxCoverage

BIG = -1e30


def greedy(s, gain, update, state, k):
    st = state
    dead = torch.zeros(s.shape[0], dtype=torch.bool, device=s.device)
    out = []
    for _ in range(k):
        g = torch.where(dead, torch.full((s.shape[0],), BIG, device=s.device), gain(s, st))
        v = int(torch.argmax(g))
        out.append(v)
        dead[v] = True
        st = update(st, s[v])
    return out


def main():
    sim = data.vlm(1152).cuda().contiguous()
    torch.manual_seed(0)
    binm = (torch.rand(1024, 512, device="cuda") < 0.05).float()
    feats = torch.rand(2048, 64, device="cuda")
    cases = [
        (
            "FL",
            lambda: FacilityLocation(sim, metric=None),
            sim,
            lambda s, st: torch.clamp(s - st, min=0).sum(1),
            lambda st, r: torch.maximum(st, r),
            torch.zeros(1152, device="cuda"),
        ),
        (
            "GC",
            lambda: GraphCut(sim, metric=None),
            sim,
            lambda s, st: s.sum(1) - st,
            lambda st, r: st + 2 * r,
            sim.diag().clone(),
        ),
        (
            "MC",
            lambda: MaxCoverage(binm, threshold=1.0),
            binm,
            lambda s, st: torch.minimum(s, 1.0 - st).sum(1),
            lambda st, r: torch.minimum(st + r, torch.tensor(1.0, device="cuda")),
            torch.zeros(512, device="cuda"),
        ),
        (
            "FBs",
            lambda: FeatureBased(feats, "sqrt"),
            feats,
            lambda s, st: (torch.sqrt(st + s) - torch.sqrt(st)).sum(1),
            lambda st, r: st + r,
            torch.zeros(64, device="cuda"),
        ),
        (
            "FBg",
            lambda: FeatureBased(feats, "sigmoid"),
            feats,
            lambda s, st: (torch.sigmoid(st + s) - torch.sigmoid(st)).sum(1),
            lambda st, r: st + r,
            torch.zeros(64, device="cuda"),
        ),
    ]
    for name, make, s, gain, update, state in cases:
        k = 96 if name != "MC" else 64
        ref = greedy(s, gain, update, state, k)
        row = []
        for backend in ("triton", "cutedsl", "auto"):
            f = make()
            idx, _ = f.maximize(k, "NaiveGreedyTriton", backend=backend)
            got = idx.tolist()
            d = next((i for i, (a, b) in enumerate(zip(got, ref, strict=False)) if a != b), -1)
            row.append(f"{backend}_diff={d}")
        print(f"{name:4} k={k} " + " ".join(row), flush=True)


if __name__ == "__main__":
    main()
