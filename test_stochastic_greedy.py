import argparse
from time import perf_counter
from src.opt_torch import FLF_GPU
import numpy as np
import torch
from src.test_utils import synchronize, device, time, compare_results


@time
def run_triton(X, subset_size: int, epsilon: float = 0.1):
    t1 = perf_counter()
    obj = FLF_GPU(X, "StochasticGreedyTriton")
    synchronize()
    t2 = perf_counter()
    out = obj.maximize(subset_size, epsilon=0.1)
    synchronize()
    t3 = perf_counter()
    return out, (t2 - t1, t3 - t2)


@time
def run_reference(X, subset_size: int, epsilon: float = 0.1):
    t1 = perf_counter()
    obj = FLF_GPU(X, "StochasticGreedy")
    synchronize()
    t2 = perf_counter()
    out = obj.maximize(subset_size, epsilon=0.1)
    synchronize()
    t3 = perf_counter()
    return out, (t2 - t1, t3 - t2)


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description="Stochastic Greedy Test")
    parser.add_argument("-n", type=int, default=256)
    parser.add_argument("-k", type=int, default=32)
    parser.add_argument("-e", type=float, default=0.1)
    parser.add_argument("-d", type=int, default=10)
    parser.add_argument("-s", type=int, default=None)
    args = parser.parse_args()

    N = args.n
    D = args.d
    k = args.k
    epsilon = args.e
    np.random.seed(args.s)
    if args.s is not None:
        torch.manual_seed(args.s)
    X = torch.randn(N, D, device=device(), dtype=torch.float32)

    ref_out = run_reference(X, k, epsilon)
    triton_out = run_triton(X, k, epsilon)

    compare_results(torch=ref_out, triton=triton_out)
