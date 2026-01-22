import argparse
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from apricot.functions import FacilityLocationSelection as FLF_Apricot
from submodlib.functions import FacilityLocationFunction

from src.opt_torch import FLF_GPU, OptimizerType
from src.optimize import FLF
from src.test_utils import compare_results, synchronize, time


@time
def run_submodlib(
    X,
    subset_size: int,
    mode: Literal["dense", "sparse", "clustered"],
    metric: Literal["euclidean", "cosine"],
    optimizer: Literal[
        "NaiveGreedy", "StochasticGreedy", "LazyGreedy", "LazierThanLazyGreedy"
    ],
    num_neighbors=None,
):
    t1 = perf_counter()
    obj = FacilityLocationFunction(
        n=X.shape[0], data=X, mode=mode, metric=metric, num_neighbors=num_neighbors
    )
    t2 = perf_counter()
    out = obj.maximize(
        budget=subset_size,
        optimizer=optimizer,
        stopIfZeroGain=False,
        stopIfNegativeGain=False,
        show_progress=False,
    )
    t3 = perf_counter()
    out = [np.array(x) for x in zip(*out)]
    return out, (t2 - t1, t3 - t2)


@time
def run_apricot(X, subset_size: int):
    t1 = perf_counter()
    obj = FLF_Apricot(subset_size)
    t2 = perf_counter()
    out = obj.fit(X)
    t3 = perf_counter()
    out = out.ranking, out.gains
    return out, (t2 - t1, t3 - t2)


@time
def run_numpy(X, subset_size: int, sim_matrix_init):
    t1 = perf_counter()
    obj = FLF(X, sim_matrix_init)
    t2 = perf_counter()
    out = obj.maximize(subset_size)
    t3 = perf_counter()
    out = [np.array(x) for x in zip(*out)]
    return out, (t2 - t1, t3 - t2)


@time
def run_gpu(X, subset_size: int, opt: OptimizerType, sim_matrix_init):
    X = torch.from_numpy(X).float().cuda()
    t1 = perf_counter()
    obj = FLF_GPU(X, opt, sim_matrix_init)
    synchronize()
    t2 = perf_counter()
    out = obj.maximize(subset_size, epsilon=0.1)
    synchronize()
    t3 = perf_counter()
    return out, (t2 - t1, t3 - t2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lazy Greedy Test")
    parser.add_argument("-n", type=int, default=256)
    parser.add_argument("-k", type=int, default=32)
    parser.add_argument("-d", type=int, default=10)
    parser.add_argument("-s", type=int, default=None)
    args = parser.parse_args()

    N = args.n
    D = args.d
    k = args.k
    np.random.seed(args.s)
    X = np.random.randn(N, D)

    print("TESTING AGAINST SUBMODLIB")
    out1 = run_submodlib(X, k, "dense", "euclidean", optimizer="LazyGreedy")
    out2 = run_numpy(X, k, "submodlib")
    out3 = run_gpu(X, k, "LazyGreedy", "submodlib")
    out4 = run_gpu(X, k, "LazyGreedyTriton", "submodlib")

    compare_results(submodlib=out1, numpy=out2, torch=out3, triton=out4)

    print("TESTING AGAINST APRICOT")
    out1 = run_apricot(X, k)
    out2 = run_numpy(X, k, "apricot")
    out3 = run_gpu(X, k, "LazyGreedy", "apricot")
    out4 = run_gpu(X, k, "LazyGreedyTriton", "apricot")

    compare_results(apricot=out1, numpy=out2, torch=out3, triton=out4)
