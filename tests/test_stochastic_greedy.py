from submodlibtesting.functions import FacilityLocation
from submodlibtesting.optimizers import create_optimizer
from test_utils import time, compare_results, device
import numpy as np
import torch


@time
def run_triton(X, subset_size: int, epsilon: float = 0.1):
    obj = FacilityLocation(X, "submodlib")
    optimizer = create_optimizer("StochasticGreedyTriton", obj, epsilon=0.1)
    out = optimizer.maximize(subset_size)
    return out, obj


@time
def run_reference(X, subset_size: int, epsilon: float = 0.1):
    obj = FacilityLocation(X, "submodlib")
    optimizer = create_optimizer("StochasticGreedy", obj, epsilon=0.1)
    out = optimizer.maximize(subset_size)
    return out, obj


def test_stochastic_greedy():
    np.random.seed(0)
    trials = [  # epsilon = 0.1
        ((2, 10), 1),
        ((127, 10), 126),
        ((128, 10), 64),
    ]
    for (n, d), k in trials:
        X = np.random.randn(n, d)
        X = torch.from_numpy(X).to(device()).float()
        out1, obj1 = run_reference(X, k)
        out2, obj2 = run_triton(X, k)
        compare_results(submodlib=out1, triton=out2)
        eval_1 = obj2.evaluate(torch.from_numpy(out1[0]).to(device()))
        eval_2 = obj2.evaluate(out2[0])
        assert torch.allclose(eval_1, eval_2, rtol=0.01)
