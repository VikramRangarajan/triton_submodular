import torch
from torch.profiler import ProfilerActivity, profile

from src.opt_torch import FLF_GPU

x = torch.randn(512, 200, device="cuda")


for i in range(10):
    flf = FLF_GPU(x)
    flf.maximize(200)

torch.cuda.synchronize()

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ]
    if torch.cuda.is_available()
    else [ProfilerActivity.CPU],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    flf = FLF_GPU(x)
    flf.maximize(200)

    if torch.cuda.is_available():
        torch.cuda.synchronize()


prof.export_chrome_trace("trace.json")
