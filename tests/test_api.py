"""API-surface tests: configuration keys, backend dispatch and error branches."""

import pytest
import torch

from triton_submodular import (
    BidirectionalGreedy,
    ConcaveOverModular,
    CostSensitiveGreedy,
    CustomFunction,
    FacilityLocation,
    GraphCut,
    GreeDi,
    Greedy,
    Mixture,
    PartitionGreedy,
    ProbabilisticSetCover,
    RandomGreedy,
    SampleGreedy,
    SaturatedCoverage,
    SieveGreedy,
    StochasticGreedy,
)
from triton_submodular.backends.torch import TorchBackend, torch_backend
from triton_submodular.optimizers.base import Optimizer, register_optimizer


def _sim(n: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, n, generator=g)
    return ((x + x.T) / 2).clamp(min=0.05)


def test_optimizer_configs_are_hashable() -> None:
    opts = [
        Greedy(),
        StochasticGreedy(seed=1),
        SampleGreedy(sample_size=4),
        RandomGreedy(seed=1),
        SieveGreedy(0.2),
        GreeDi(num_parts=2),
        BidirectionalGreedy(randomized=True),
        CostSensitiveGreedy(torch.ones(8), 1.0),
        PartitionGreedy(torch.arange(8), 1),
    ]
    for opt in opts:
        cfg = opt.config()
        assert isinstance(cfg, tuple) and hash(cfg) is not None
    assert StochasticGreedy(seed=1).config() != StochasticGreedy(seed=2).config()


def test_base_optimizer_repr_and_defaults() -> None:
    class Dummy(Optimizer):
        name = "Dummy"

        def maximize(self, function, budget, backend=None):
            return torch.empty(0), torch.empty(0)

    assert repr(Dummy()) == "Dummy()"


def test_duplicate_registration_rejected() -> None:
    from triton_submodular.optimizers import Greedy as Registered

    with pytest.raises(ValueError):
        register_optimizer(Registered)


def test_abstract_build_raises() -> None:
    from triton_submodular.optimizers.greedy import GreedyOptimizer

    fn = FacilityLocation(_sim(), metric=None)
    with pytest.raises(NotImplementedError):
        GreedyOptimizer().build(fn, 4)
    assert GreedyOptimizer().config() == ("Optimizer",)


def test_torch_backend_dispatch() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    backend = TorchBackend(compile=False, cudagraph=False)
    with pytest.raises(ValueError):
        backend.run(fn, Greedy(), 0)
    idx, _ = backend.run(fn, RandomGreedy(seed=0), 4)
    assert idx.numel() == 4
    assert torch_backend(compile=False, cudagraph=False).name == "torch"


def test_torch_backend_eager_compiled() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    backend = TorchBackend(compile=True, cudagraph=False)
    idx, _ = backend.run(fn, Greedy(), 4)
    assert idx.numel() == 4


def test_function_error_branches() -> None:
    s = _sim()
    with pytest.raises(ValueError):
        Mixture([FacilityLocation(s, metric=None), FacilityLocation(_sim(8), metric=None)])
    with pytest.raises(ValueError):
        Mixture([FacilityLocation(s, metric=None)], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        ConcaveOverModular(s, ["sqrt", "log"], group_sizes=[16])
    assert ConcaveOverModular(s).group_sizes == [1] * s.shape[1]
    assert SaturatedCoverage(s, alpha=0.5, metric="apricot").alpha == 0.5
    assert GraphCut(s, metric="apricot").data.shape == s.shape
    assert ProbabilisticSetCover(_binary()).concept_weights.sum() == 48


def _binary(n: int = 16, d: int = 48) -> torch.Tensor:
    return (torch.rand(n, d, generator=torch.Generator().manual_seed(0)) < 0.1).float()


def test_custom_function_paths() -> None:
    s = _sim()
    fn = CustomFunction(
        s,
        gains=lambda state, idxs: (s if idxs is None else s[idxs]).sum(1) - state.sum(),
        update=lambda state, idx: state + s[idx],
        evaluate=lambda idxs: s[idxs].sum() if idxs.numel() else torch.zeros(()),
    )
    state = fn.initial_state()
    assert fn.gains(state).shape == (s.shape[0],)
    assert fn.evaluate(torch.tensor([0, 1])).item() == pytest.approx(float(s[[0, 1]].sum()))


def test_greedy_lazy_with_full_budget() -> None:
    fn = FacilityLocation(_sim(8), metric=None)
    idx, gains = fn.maximize(8, Greedy())
    assert idx.unique().numel() == 8 and gains.numel() == 8


def test_sample_greedy_two_stage_refine() -> None:
    fn = FacilityLocation(_sim(32), metric=None)
    idx, gains = fn.maximize(8, SampleGreedy(sample_size=10, two_stage=True, seed=0))
    assert idx.unique().numel() == 8 and gains.numel() == 8


def test_sieve_edge_cases() -> None:
    zeros = torch.zeros(8, 8, device="cuda" if torch.cuda.is_available() else "cpu")
    fn = FacilityLocation(zeros, metric=None)
    idx, gains = fn.maximize(4, SieveGreedy(0.5))
    assert idx.numel() == 0 and gains.numel() == 0
    fn2 = FacilityLocation(_sim(), metric=None)
    idx2, _ = fn2.maximize(4, SieveGreedy(0.5, num_thresholds=2))
    assert idx2.numel() > 0


def test_partition_exhausted() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    groups = torch.zeros(fn.n, dtype=torch.long)
    idx, gains = fn.maximize(4, PartitionGreedy(groups, 0))
    assert idx.numel() == 0 and gains.numel() == 0


def test_backend_entry_points() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    backend = TorchBackend(compile=False, cudagraph=False)
    idx, _ = Greedy().maximize(fn, 4, backend=backend)
    assert idx.numel() == 4
    idx2, _ = RandomGreedy(seed=0).maximize(fn, 4, backend=backend)
    assert idx2.numel() == 4


def test_backend_with_plain_optimizer() -> None:
    class Plain(Optimizer):
        name = "Plain"

        def maximize(self, function, budget, backend=None):
            return torch.arange(budget), torch.zeros(budget)

    fn = FacilityLocation(_sim(), metric=None)
    idx, gains = TorchBackend(compile=False, cudagraph=False).run(fn, Plain(), 3)
    assert idx.tolist() == [0, 1, 2] and gains.numel() == 3


def test_cutedsl_rejects_low_precision() -> None:
    from triton_submodular.backends import cutedsl

    for dtype in (torch.float16, torch.bfloat16):
        fn = FacilityLocation(torch.rand(16, 16, dtype=dtype), metric=None)
        with pytest.raises(TypeError):
            cutedsl.maximize(fn, 4)
        with pytest.raises(TypeError):
            cutedsl.maximize_stochastic(fn, 4)
        assert not cutedsl.supports(fn, Greedy())


def test_backend_registry() -> None:
    from triton_submodular.backends import get_backend

    b = get_backend("torch", compile=False, cudagraph=False)
    assert b.name == "torch"
    fn = FacilityLocation(_sim(), metric=None)
    idx, _ = fn.maximize(4, Greedy(), backend=b)
    assert idx.numel() == 4
    with pytest.raises(ValueError):
        get_backend("nope")
