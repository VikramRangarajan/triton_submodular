"""Every snippet in README.md must run: the docs are part of the test suite."""

import pytest
import torch

from triton_submodular import (
    CostSensitiveGreedy,
    CustomFunction,
    FacilityLocation,
    Greedy,
    PartitionGreedy,
    SieveGreedy,
    StochasticGreedy,
)


def test_readme_quick_start() -> None:
    X = torch.randn(100, 16)
    fn = FacilityLocation(X)
    idx, gains = fn.maximize(10, Greedy())
    assert idx.shape == (10,) and gains.shape == (10,)
    idx, gains = fn.maximize(10, "StochasticGreedy")
    idx, gains = fn.maximize(10, StochasticGreedy(epsilon=0.05, seed=0))
    assert idx.unique().numel() == 10


def test_readme_constraints_and_streaming() -> None:
    fn = FacilityLocation(torch.randn(100, 16))
    costs = torch.ones(fn.n)
    idx, _ = fn.maximize(10, CostSensitiveGreedy(costs, cost_budget=5.0))
    assert idx.numel() == 5
    groups = torch.arange(fn.n) % 4
    idx, _ = fn.maximize(10, PartitionGreedy(groups, caps=2))
    assert idx.numel() == 8
    idx, _ = fn.maximize(10, SieveGreedy(epsilon=0.1))
    assert idx.numel() >= 1
    idx, _ = fn.maximize(10, SieveGreedy(epsilon=0.1, num_thresholds=1))
    assert idx.numel() >= 1


def test_readme_custom_function() -> None:
    X = torch.randn(50, 8)
    fn = CustomFunction(
        data=X,
        gains=lambda state, idxs: (X if idxs is None else X[idxs]).sum(1) - state.sum(),
        update=lambda state, idx: state + X[idx],
        evaluate=lambda idxs: X[idxs].sum() if idxs.numel() else torch.zeros(()),
    )
    idx, gains = fn.maximize(5, Greedy())
    assert idx.numel() == 5 and gains.numel() == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_readme_backend() -> None:
    from triton_submodular.backends.torch import TorchBackend

    fn = FacilityLocation(torch.randn(100, 16, device="cuda"))
    backend = TorchBackend(compile=True, cudagraph=True)
    idx, gains = fn.maximize(10, Greedy(), backend=backend)
    assert idx.shape == (10,) and gains.shape == (10,)
