import sys
from functools import partial
from pathlib import Path

import torch
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_baselines as base

from triton_submodular.backends import cutedsl
from triton_submodular.functions import FacilityLocation


def gbs(nbytes, ms):
    return nbytes / (ms * 1e-3) / 1e9


def peak():
    x = torch.empty(1 << 28, device="cuda", dtype=torch.float32)
    nbytes = x.numel() * 4
    ms = float(do_bench(partial(torch.sum, x), warmup=50, rep=200))
    print(f"torch.sum 1GiB      {ms:7.3f} ms  {gbs(nbytes, ms):6.1f} GB/s", flush=True)
    del x
    torch.cuda.empty_cache()


def split(n):
    s = torch.rand(n, n, device="cuda") + 0.1
    f = FacilityLocation(s, metric=None)
    cutedsl.maximize(f, 1)
    torch.cuda.synchronize()
    t1 = float(do_bench(partial(cutedsl.maximize, f, 1), warmup=10, rep=50))
    tk = float(do_bench(partial(cutedsl.maximize, f, 257), warmup=10, rep=50))
    init_bytes = n * n * 4
    print(
        f"n={n:6d} init          {t1:7.3f} ms  {gbs(init_bytes, t1):6.1f} GB/s",
        flush=True,
    )
    print(
        f"n={n:6d} init+k=257    {tk:7.3f} ms  rounds {(tk - t1) / 256 * 1e3:6.1f} us",
        flush=True,
    )
    del s
    torch.cuda.empty_cache()


def versus(n, ks):
    s = torch.rand(n, n, device="cuda") + 0.1
    base.flash_greedy(s, 8)
    torch.cuda.synchronize()
    for k in ks:
        f = FacilityLocation(s, metric=None)
        mine = float(do_bench(partial(cutedsl.maximize, f, k), warmup=10, rep=40))
        ref = float(do_bench(partial(base.flash_greedy, s, k), warmup=10, rep=40))
        print(
            f"n={n:6d} k={k:5d}    cutedsl {mine:7.2f} ms  flash {ref:7.2f} ms"
            f"  ratio {mine / ref:5.2f}x",
            flush=True,
        )
    del s
    torch.cuda.empty_cache()


def main():
    peak()
    for n in (2048, 8192):
        split(n)
    versus(8192, (256, 1024))


if __name__ == "__main__":
    main()
