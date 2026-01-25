import torch
from torch.profiler import ProfilerActivity, profile

from src.submodlibtesting.functions import FacilityLocation
from src.submodlibtesting.optimizers import create_optimizer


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
    N = 100
    K = 10
    D = 100
    x = torch.randn(N, D, device=device())

    for i in range(10):
        flf = FacilityLocation(x, "submodlib")
        optimizer = create_optimizer("StochasticGreedyTriton", flf, epsilon=0.1)
        optimizer.maximize(K)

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
        flf = FacilityLocation(x, "submodlib")
        optimizer = create_optimizer("StochasticGreedyTriton", flf, epsilon=0.1)
        optimizer.maximize(K)

        synchronize()

    prof.export_chrome_trace("trace.json")
