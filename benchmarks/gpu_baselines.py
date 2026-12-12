import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

PAPER = Path(__file__).resolve().parents[1] / "iclrpaper_code"
BUILD = Path(__file__).parent / "build"
_MOD = {}


def _fg():
    if "fg" not in _MOD:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        name = f"flash_greedy_sm{arch}"
        src = PAPER / "flashgreedy" / "csrc" / "flash_greedy.cu"
        _MOD["fg"] = load(
            name=name,
            sources=[str(src)],
            build_directory=str(BUILD / name),
            extra_cuda_cflags=[
                "-O3",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "-std=c++20",
            ],
            extra_cflags=["-O3", "-std=c++20"],
            verbose=False,
        )
    return _MOD["fg"]


def flash_greedy(s, k):
    S, *_ = _fg().run(s.contiguous(), int(k), 0, 0, "auto", True, True, False, False)
    return S.long()


@torch.no_grad()
def torch_naive(s, k):
    n = s.shape[0]
    v = int(torch.argmax(s.sum(1)))
    S = [v]
    y = s[v].clone()
    dead = torch.zeros(n, dtype=torch.bool, device=s.device)
    dead[v] = True
    for _ in range(k - 1):
        g = torch.clamp(s - y[None, :], min=0).sum(1)
        g[dead] = -1
        v = int(torch.argmax(g))
        S.append(v)
        dead[v] = True
        y = torch.maximum(y, s[v])
    return torch.tensor(S, device=s.device)


def cpu(name):
    sys.path.insert(0, str(PAPER))
    from baselines import wrappers as W

    if name == "submodlib_lazy":
        return lambda s, k: W.submodlib_greedy(
            W.submodlib_prepare(s.cpu().numpy()), k, "LazyGreedy"
        )
    if name == "submodlib_naive":
        return lambda s, k: W.submodlib_greedy(
            W.submodlib_prepare(s.cpu().numpy()), k, "NaiveGreedy"
        )
    if name == "apricot_lazy":
        return lambda s, k: W.apricot_greedy(s.cpu().numpy(), k, "lazy")
    if name == "apricot_naive":
        return lambda s, k: W.apricot_greedy(s.cpu().numpy(), k, "naive")
    raise ValueError(name)


def fvalue(s, idx):
    return float(s[torch.as_tensor(idx, device=s.device)].amax(0).sum())
