"""Core protocol, function and optimizer tests."""

import math

import pytest
import torch

from triton_submodular import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    LazyGreedy,
    MaxCoverage,
    ModularGreedy,
    RandomGreedy,
    SampleGreedy,
    TwoStageGreedy,
    NaiveGreedy,
    ProbabilisticSetCover,
    SaturatedCoverage,
    SetCover,
    StochasticGreedy,
    SumRedundancy,
)
from triton_submodular.backends.torch import TorchBackend
from triton_submodular.optimizers import (
    ApproximateLazyGreedy,
    BidirectionalGreedy,
    CostSensitiveGreedy,
    GreeDi,
    LazyGreedyHeap,
    PartitionGreedy,
    SieveGreedy,
    StreamGreedy,
)
from triton_submodular.optimizers.base import OPTIMIZERS, get_optimizer

N = 64
K = 16


def _sim(n: int = N, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, n, generator=g)
    return ((x + x.T) / 2).clamp(min=0.05)


def _feats(n: int = N, d: int = 32) -> torch.Tensor:
    return torch.rand(n, d, generator=torch.Generator().manual_seed(0))


def _binary(n: int = N, d: int = 48) -> torch.Tensor:
    return (torch.rand(n, d, generator=torch.Generator().manual_seed(0)) < 0.1).float()


def _functions() -> list:
    s = _sim()
    return [
        FacilityLocation(s, metric=None),
        GraphCut(s, metric=None),
        MaxCoverage(_binary(), threshold=1.0),
        FeatureBased(_feats(), "sqrt"),
        FeatureBased(_feats(), "sigmoid"),
        SaturatedCoverage(s, alpha=0.5, metric=None),
        SumRedundancy(s),
        SetCover(_binary()),
        ProbabilisticSetCover(_binary() * 0.5, concept_weights=torch.rand(48)),
    ]


def _ground_truth(fn, k: int) -> list[int]:
    state = fn.initial_state()
    picks: list[int] = []
    dead = torch.zeros(fn.n, dtype=torch.bool, device=state.device)
    for _ in range(k):
        g = fn.gains(state).masked_fill(dead, float("-inf"))
        v = int(torch.argmax(g))
        picks.append(v)
        dead[v] = True
        state = fn.update(state, torch.tensor(v, device=state.device))
    return picks


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_gains_match_evaluate(fn) -> None:
    state = fn.initial_state()
    picked: list[int] = []
    dead = torch.zeros(fn.n, dtype=torch.bool, device=state.device)
    for _ in range(8):
        g = fn.gains(state)
        for i in (0, 3, fn.n - 1):
            base = fn.evaluate(torch.tensor(picked, device=state.device))
            with_i = fn.evaluate(torch.tensor([*picked, i], device=state.device))
            assert torch.allclose(g[i], with_i - base, atol=1e-4, rtol=1e-3)
        v = int(torch.argmax(g.masked_fill(dead, float("-inf"))))
        picked.append(v)
        dead[v] = True
        state = fn.update(state, torch.tensor(v, device=state.device))


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_naive_greedy_matches_ground_truth(fn) -> None:
    idx, gains = fn.maximize(K, NaiveGreedy())
    assert idx.tolist() == _ground_truth(fn, K)
    empty = fn.evaluate(torch.empty(0, dtype=torch.long, device=fn.device))
    assert torch.allclose(fn.evaluate(idx) - empty, gains.sum(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
@pytest.mark.parametrize("opt", [LazyGreedy(), LazyGreedyHeap()], ids=["lazy", "heap"])
def test_exact_lazy_matches_naive(fn, opt) -> None:
    a, ga = fn.maximize(K, NaiveGreedy())
    b, gb = fn.maximize(K, opt)
    assert torch.allclose(ga.sum(), gb.sum(), rtol=1e-4, atol=1e-4)
    assert torch.allclose(fn.evaluate(a), fn.evaluate(b), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
@pytest.mark.parametrize(
    "opt",
    [ApproximateLazyGreedy(0.01), SampleGreedy(seed=0), TwoStageGreedy(seed=0)],
    ids=["approx-lazy", "sample", "two-stage"],
)
def test_approximate_lazy_runs(fn, opt) -> None:
    idx, gains = fn.maximize(K, opt)
    assert idx.numel() == K and idx.unique().numel() == K
    assert gains.shape == (K,)


def test_random_and_modular_greedy() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    idx, gains = fn.maximize(K, RandomGreedy(seed=0))
    assert idx.unique().numel() == K
    assert gains.shape == (K,)
    idx2, _ = fn.maximize(K, ModularGreedy())
    assert idx2.unique().numel() == K
    ref, _ = fn.maximize(K, NaiveGreedy())
    assert fn.evaluate(idx2) <= fn.evaluate(ref) + 1e-4


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_stochastic_approximation_guarantee(fn) -> None:
    ref, _ = fn.maximize(K, NaiveGreedy())
    f_ref = fn.evaluate(ref)
    for seed in (0, 1, 2):
        idx, _ = fn.maximize(K, StochasticGreedy(seed=seed))
        assert fn.evaluate(idx) >= (1 - 1 / math.e - 0.1) * f_ref - 1e-3


def test_registry() -> None:
    assert {
        "NaiveGreedy",
        "LazyGreedy",
        "StochasticGreedy",
        "LazyGreedyHeap",
        "ApproximateLazyGreedy",
        "SampleGreedy",
        "TwoStageGreedy",
        "ModularGreedy",
        "RandomGreedy",
    } <= set(OPTIMIZERS)
    assert isinstance(get_optimizer("LazyGreedy"), LazyGreedy)
    with pytest.raises(ValueError):
        get_optimizer("nope")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_torch_backend_cudagraph(fn) -> None:
    fn = type(fn)(fn.data.to("cuda")) if not isinstance(fn, FeatureBased) else type(fn)(fn.data.to("cuda"), fn.concave)
    backend = TorchBackend(compile=False, cudagraph=True)
    got, _ = backend.run(fn, NaiveGreedy(), K)
    ref, _ = fn.maximize(K, NaiveGreedy())
    assert got.tolist() == ref.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_torch_backend_compiled() -> None:
    s = _sim().cuda()
    fn = FacilityLocation(s, metric=None)
    backend = TorchBackend(compile=True, cudagraph=True)
    got, _ = backend.run(fn, NaiveGreedy(), K)
    ref, _ = fn.maximize(K, NaiveGreedy())
    assert got.tolist() == ref.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision(dtype) -> None:
    s = _sim().cuda()
    ref = FacilityLocation(s, metric=None).maximize(K, NaiveGreedy())[0]
    half = s.to(dtype)
    fn = FacilityLocation(half, metric=None)
    got, _ = fn.maximize(K, NaiveGreedy())
    assert torch.allclose(
        fn.evaluate(got).float(), FacilityLocation(s, metric=None).evaluate(ref), rtol=5e-2, atol=5e-2
    )


def test_validation() -> None:
    with pytest.raises(ValueError):
        FacilityLocation(torch.rand(8), metric=None)
    with pytest.raises(TypeError):
        FacilityLocation(torch.zeros(4, 4, dtype=torch.int64), metric=None)
    fn = FacilityLocation(_sim(8), metric=None)
    with pytest.raises(ValueError):
        fn.maximize(0, NaiveGreedy())
    with pytest.raises(ValueError):
        fn.maximize(9, NaiveGreedy())
    with pytest.raises(ValueError):
        MaxCoverage(_binary(), threshold=0.0)


def test_greedi_quality() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = fn.maximize(K, NaiveGreedy())
    b, _ = fn.maximize(K, GreeDi(num_parts=4, seed=0))
    assert b.unique().numel() == K
    assert fn.evaluate(b) >= 0.95 * fn.evaluate(a)


@pytest.mark.parametrize("opt", [SieveGreedy(0.1), StreamGreedy()], ids=["sieve", "stream"])
def test_streaming_guarantee(opt) -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = fn.maximize(K, NaiveGreedy())
    idx, _ = fn.maximize(K, opt)
    assert 1 <= idx.numel() <= K and idx.unique().numel() == idx.numel()
    # ((1/2 - eps) / (1 - 1/e)) of greedy is the worst the streaming guarantee allows.
    assert fn.evaluate(idx) >= 0.6 * fn.evaluate(a)


def test_bidirectional_greedy() -> None:
    fn = SumRedundancy(_sim())
    idx, gains = fn.maximize(K, BidirectionalGreedy(seed=0))
    assert idx.unique().numel() == idx.numel()
    assert idx.numel() == gains.numel()
    assert fn.evaluate(idx) >= fn.evaluate(torch.arange(K, device=idx.device))


def test_cost_sensitive_equals_naive_with_unit_costs() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = fn.maximize(K, NaiveGreedy())
    b, _ = fn.maximize(K, CostSensitiveGreedy(torch.ones(fn.n), float(K)))
    assert b.tolist() == a.tolist()
    c, _ = fn.maximize(K, CostSensitiveGreedy(torch.ones(fn.n), 3.0))
    assert c.numel() == 3


def test_partition_greedy_respects_caps() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    groups = torch.arange(fn.n) % 4
    idx, _ = fn.maximize(8, PartitionGreedy(groups, 2))
    assert idx.numel() == 8
    assert int(torch.bincount(groups[idx]).max()) <= 2
