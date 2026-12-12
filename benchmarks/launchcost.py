import sys
import time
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
fn = cute.compile(go, out, n)
for _ in range(5):
    fn(out, n)
torch.cuda.synchronize()

N = 5000
t0 = time.perf_counter()
for _ in range(N):
    fn(out, n)
torch.cuda.synchronize()
print(f"dsl launch: {(time.perf_counter() - t0) * 1e6 / N:6.2f} us each", flush=True)

g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    fn(out, n)
    fn(out, n)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()
try:
    with torch.cuda.graph(g):
        fn(out, n)
    g.replay()
    torch.cuda.synchronize()
    print("single-launch capture: OK", flush=True)
except Exception as e:
    print("single-launch capture failed:", str(e)[:100], flush=True)
