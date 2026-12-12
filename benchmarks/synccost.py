import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cutlass
import cutlass.cute as cute

from triton_submodular.backends.cutedsl import _grid_sync

NB = 200


@triton.jit
def _nop(x):
    tl.store(x, 1.0)


@cute.kernel
def _bars(bar: cute.Tensor, t: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    leader = tidx == 0
    phase = cutlass.Uint32(0)
    i = cutlass.Int32(0)
    while i < NB:
        phase = _grid_sync(bar, phase, t, leader)
        i += 1


@cute.jit
def _run_bars(bar, t):
    _bars(bar, t).launch(grid=[t, 1, 1], block=[256, 1, 1], cooperative=True)


def barrier_cost(t):
    bar = torch.zeros(64, device="cuda", dtype=torch.uint32)
    _run_bars(bar, t)
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        bar.zero_()
        t0 = time.perf_counter()
        _run_bars(bar, t)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    print(f"grid barrier ({t} blocks): {min(ts) / NB:7.2f} us each", flush=True)


def launch_cost(n=1000):
    x = torch.zeros(1, device="cuda")
    _nop[(1,)](x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        _nop[(1,)](x)
    torch.cuda.synchronize()
    eager = (time.perf_counter() - t0) * 1e6 / n
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _nop[(1,)](x)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(n):
            _nop[(1,)](x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    graphed = (time.perf_counter() - t0) * 1e6 / n
    print(f"kernel launch: eager {eager:7.2f} us   cudagraph {graphed:7.2f} us", flush=True)


if __name__ == "__main__":
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    barrier_cost(sms)
    launch_cost()
