import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cutlass
import cutlass.cute as cute


@cute.kernel
def k(out: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    i = tidx
    while i < n:
        out[i] = out[i] + cutlass.Float32(1.0)
        i += 256


@cute.jit
def go(out, n):
    k(out, n).launch(grid=[1, 1, 1], block=[256, 1, 1])


n = 256
out = torch.zeros(n, device="cuda")
go(out, n)
torch.cuda.synchronize()
print("eager once:", out[0].item(), flush=True)
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    go(out, n)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()
before = out[0].item()
with torch.cuda.graph(g):
    for _ in range(10):
        go(out, n)
torch.cuda.synchronize()
print("after capture (should equal before):", out[0].item(), flush=True)
g.replay()
torch.cuda.synchronize()
print("after replay (+10 expected):", out[0].item(), "delta", out[0].item() - before)
