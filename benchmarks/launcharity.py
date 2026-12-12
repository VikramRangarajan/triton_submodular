import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cutlass
import cutlass.cute as cute


@cute.kernel
def k(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    d: cute.Tensor,
    e: cute.Tensor,
    f: cute.Tensor,
    n: cutlass.Int32,
    m: cutlass.Int32,
    t: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    i = tidx
    while i < n:
        a[i] = a[i] + f[i]
        i += 256


@cute.jit
def go(a, b, c, d, e, f, n, m, t):
    k(a, b, c, d, e, f, n, m, t).launch(grid=[t, 1, 1], block=[256, 1, 1])


n = 4096
t = 32
bufs = [torch.zeros(n, device="cuda") for _ in range(6)]
fn = cute.compile(go, *bufs, n, n, t)
for _ in range(5):
    fn(*bufs, n, n, t)
torch.cuda.synchronize()

N = 2000
t0 = time.perf_counter()
for _ in range(N):
    fn(*bufs, n, n, t)
torch.cuda.synchronize()
per = (time.perf_counter() - t0) * 1e6 / N
print(f"arity-matched dsl launch: {per:6.2f} us each", flush=True)
for k_tok in (128, 512):
    print(
        f"  k={k_tok}: 2 launches/token = {2 * k_tok * per / 1000:6.2f} ms "
        f"(fused kernel: {2.02 if k_tok == 128 else 7.56:.2f} ms)",
        flush=True,
    )
