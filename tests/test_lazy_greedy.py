import numpy as np
import torch
from apricot.functions import FacilityLocationSelection as FLF_Apricot
from submodlib.functions import FacilityLocationFunction

from submodlibtesting.functions import FacilityLocation
from submodlibtesting.optimizers import OptimizerType, create_optimizer
from test_utils import compare_results, time


@time
def run_submodlib(X, subset_size):
    obj = FacilityLocationFunction(
        n=X.shape[0], data=X, mode="dense", metric="euclidean"
    )
    out = obj.maximize(budget=subset_size, optimizer="LazyGreedy", show_progress=False)
    return out


@time
def run_apricot(X, subset_size):
    obj = FLF_Apricot(subset_size, metric="euclidean", optimizer="lazy")
    out = obj.fit(X)
    return out.ranking, out.gains


@time
def run_gpu(X, subset_size, opt: OptimizerType, sim_matrix_init):
    X_gpu = torch.from_numpy(X).float().cuda()
    func = FacilityLocation(X_gpu, sim_matrix_init)
    optimizer = create_optimizer(opt, func)
    out = optimizer.maximize(subset_size)
    return out


def test_lazy_greedy_submodlib():
    np.random.seed(0)
    trials = [
        ((2, 10), 1),
        ((127, 10), 126),
        ((128, 10), 64),
    ]
    for (n, d), k in trials:
        X = np.random.randn(n, d).astype(np.float32)
        out1 = run_submodlib(X, k)
        out2 = run_gpu(X, k, "LazyGreedyTriton", "submodlib")
        compare_results(submodlib=out1, triton=out2)
