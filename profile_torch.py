import torch
from torch.profiler import ProfilerActivity, profile

from src.opt_torch import FLF_GPU


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if torch.mps.is_available():
        torch.mps.synchronize()


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


if __name__ == "__main__":
    x = torch.randn(512, 200, device=device())

    for i in range(10):
        flf = FLF_GPU(x)
        flf.maximize(200)

    synchronize()

    acts = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        acts.append(ProfilerActivity.CUDA)

    with profile(
        activities=acts,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        flf = FLF_GPU(x)
        flf.maximize(200)

        synchronize()

    prof.export_chrome_trace("trace.json")
