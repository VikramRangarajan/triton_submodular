import argparse
from time import perf_counter

import numpy as np
import torch
from src.test_utils import synchronize, device, time, compare_results


@time
def run_triton(X, subset_size: int, epsilon: float = 0.1):
    from src.stochastic_greedy import stochastic_greedy_cuda

    t1 = perf_counter()
    data = X.cpu()  # match reference
    sim_matrix = torch.exp(-1.0 / data.shape[1] * torch.cdist(data, data, p=2))
    synchronize()
    t2 = perf_counter()
    out = stochastic_greedy_cuda(sim_matrix.to(device()), subset_size, epsilon)
    synchronize()
    t3 = perf_counter()
    return out, (t2 - t1, t3 - t2)


@time
def run_reference(X, subset_size: int, epsilon: float = 0.1):
    from src.opt_torch import stochastic_greedy

    t1 = perf_counter()
    data = X.cpu()
    sim_matrix = torch.exp(-1.0 / data.shape[1] * torch.cdist(data, data, p=2))
    synchronize()
    t2 = perf_counter()
    out = stochastic_greedy(sim_matrix.to(device()), subset_size, epsilon)
    synchronize()
    t3 = perf_counter()
    return out, (t2 - t1, t3 - t2)


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    np.random.seed(0)
    parser = argparse.ArgumentParser(description="Stochastic Greedy Test")
    parser.add_argument("-n", type=int, default=256)
    parser.add_argument("-k", type=int, default=32)
    parser.add_argument("-e", type=float, default=0.1)
    parser.add_argument("-d", type=int, default=10)
    args = parser.parse_args()

    N = args.n
    D = args.d
    k = args.k
    epsilon = args.e
    X = torch.randn(N, D, device=device(), dtype=torch.float32)

    ref_out = run_reference(X, k, epsilon)
    triton_out = run_triton(X, k, epsilon)

    compare_results(torch=ref_out, triton=triton_out)
