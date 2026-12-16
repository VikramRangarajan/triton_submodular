"""Core protocol, function and optimizer tests."""


import math

import pytest
import torch

from triton_submodular import (
    BidirectionalGreedy,
    Clustered,
    ConcaveOverModular,
    CostSensitiveGreedy,
    CustomFunction,
    DisparityMin,
    DisparitySum,
    FacilityLocation,
    FacilityLocationConditionalGain,
    FacilityLocationMutualInformation,
    FacilityLocationVariantMutualInformation,
    FeatureBased,
    GraphCut,
    GraphCutConditionalGain,
    GraphCutMutualInformation,
    GreeDi,
    Greedy,
    LogDeterminant,
    LogDeterminantConditionalGain,
    LogDeterminantMutualInformation,
    MaxCoverage,
    Mixture,
    ModularGreedy,
    PartitionGreedy,
    ProbabilisticSetCover,
    ProbabilisticSetCoverConditionalGain,
    ProbabilisticSetCoverMutualInformation,
    RandomGreedy,
    SampleGreedy,
    SaturatedCoverage,
    SetCover,
    SetCoverConditionalGain,
    SetCoverMutualInformation,
    SieveGreedy,
    SparseFacilityLocation,
    StochasticGreedy,
    SumRedundancy,
)
from triton_submodular.backends.torch import TorchBackend
from triton_submodular.optimizers.base import OPTIMIZERS, get_optimizer

N = 64
K = 16


def _sim(n: int = N, seed: int = 0) -> torch.Tensor:
    """A PSD similarity matrix in [0, 1] (a normalised Gram matrix)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 16, generator=g)
    s = x @ x.T / 16.0
    return s / s.max().clamp_min(1e-12)


def _feats(n: int = N, d: int = 32) -> torch.Tensor:
    return torch.rand(n, d, generator=torch.Generator().manual_seed(0))


def _binary(n: int = N, d: int = 48) -> torch.Tensor:
    return (torch.rand(n, d, generator=torch.Generator().manual_seed(0)) < 0.1).float()


DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _functions(dtype: torch.dtype = torch.float32) -> list:
    s = _sim().to(dtype)
    feats = _feats().to(dtype)
    binary = _binary().to(dtype)
    return [
        FacilityLocation(s, metric=None),
        GraphCut(s, metric=None),
        MaxCoverage(binary, threshold=1.0),
        FeatureBased(feats, "sqrt"),
        FeatureBased(feats, "sigmoid"),
        SaturatedCoverage(s, alpha=0.5, metric=None),
        SumRedundancy(s),
        SetCover(binary),
        ProbabilisticSetCover(binary * 0.5, concept_weights=torch.rand(48)),
        SetCoverConditionalGain(binary, private_idxs=torch.arange(4)),
        SetCoverMutualInformation(binary, query_idxs=torch.arange(4)),
        ProbabilisticSetCoverConditionalGain(binary * 0.5, private_idxs=torch.arange(4)),
        ProbabilisticSetCoverMutualInformation(binary * 0.5, query_idxs=torch.arange(4)),
        Mixture([FacilityLocation(s, metric=None), MaxCoverage(binary * 0.5)]),
        ConcaveOverModular(feats, "sqrt", group_sizes=[8, 8, 16]),
        DisparitySum(s),
        DisparityMin(s),
        LogDeterminant(s, lambda_val=1.0),
        LogDeterminantConditionalGain(s, private_idxs=torch.arange(4), lambda_val=1.0),
        LogDeterminantMutualInformation(s, query_idxs=torch.arange(4), lambda_val=1.0),
        FacilityLocationConditionalGain(s, private_idxs=torch.arange(4, 12), hardness=0.5),
        FacilityLocationMutualInformation(s, private_idxs=torch.arange(4, 12), hardness=1.5),
        FacilityLocationVariantMutualInformation(s, query_idxs=torch.arange(4, 12)),
        GraphCutConditionalGain(s, private_idxs=torch.arange(4, 12), hardness=0.5),
        GraphCutMutualInformation(s, query_idxs=torch.arange(4, 12)),
        Clustered([FacilityLocation(s[:32, :32], metric=None), MaxCoverage(binary[:32], 1.0)]),
    ]


def _exact(fn, k: int, tolerance: float = 0.0):
    """The static (capturable) exact greedy loop."""
    return Greedy(tolerance=tolerance).build(fn, k)()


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


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_gains_match_evaluate(dtype) -> None:
    for fn in _functions(dtype):
        _check_gains(fn)


def _check_gains(fn) -> None:
    fn.prepare(K)
    state = fn.initial_state()
    picked: list[int] = []
    dead = torch.zeros(fn.n, dtype=torch.bool, device=state.device)
    selectable = torch.isfinite(fn.gains(state))
    for _ in range(8):
        g = fn.gains(state)
        for i in (0, 3, fn.n - 1):
            if bool(dead[i]) or not bool(selectable[i]):
                # already selected (or private): the marginal is reported as -inf
                continue
            base = fn.evaluate(torch.tensor(picked, device=state.device))
            with_i = fn.evaluate(torch.tensor([*picked, i], device=state.device))
            if not bool(torch.isfinite(with_i - base)):
                # the exact marginal is singular (log-det of a dependent set): nothing to compare
                continue
            # clamp at -80 so that -inf and an underflowed log(tiny) compare equal:
            # both mean "this row adds nothing"
            # compare in float64: the reference is a difference of two objectives, so its
            # error scales with their magnitude, and some functions keep float64 state
            atol = 1e-4 * max(1.0, abs(float(base)))
            assert torch.allclose(
                g[i].double().clamp(min=-80.0),
                (with_i.double() - base.double()).clamp(min=-80.0),
                atol=atol,
                rtol=1e-3,
            )
        v = int(torch.argmax(g.masked_fill(dead, float("-inf"))))
        picked.append(v)
        dead[v] = True
        state = fn.update(state, torch.tensor(v, device=state.device))


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_exact_greedy_matches_ground_truth(dtype) -> None:
    for fn in _functions(dtype):
        _check_exact(fn)


def _check_exact(fn) -> None:
    idx, gains = _exact(fn, K)
    assert idx.tolist() == _ground_truth(fn, K)
    empty = fn.evaluate(torch.empty(0, dtype=torch.long, device=fn.device))
    assert torch.allclose(
        fn.evaluate(idx).double() - empty.double(), gains.sum().double(), rtol=1e-3, atol=1e-3
    ), repr(fn)


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_lazy_and_static_implementations_agree(fn) -> None:
    static_idx, static_gains = _exact(fn, K)
    lazy_idx, lazy_gains = fn.maximize(K, Greedy())
    assert torch.allclose(static_gains.sum(), lazy_gains.sum(), rtol=1e-4, atol=1e-4)
    assert torch.allclose(fn.evaluate(static_idx), fn.evaluate(lazy_idx), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fn", _functions(), ids=lambda f: repr(f))
def test_stochastic_approximation_guarantee(fn) -> None:
    f_ref = fn.evaluate(_exact(fn, K)[0])
    if float(f_ref) <= 0:
        pytest.skip("the (1 - 1/e) guarantee needs a non-negative objective")
    for seed in (0, 1, 2):
        idx, _ = fn.maximize(K, StochasticGreedy(seed=seed))
        assert fn.evaluate(idx) >= 0.75 * f_ref - 1e-3


def test_registry() -> None:
    assert {
        "Greedy",
        "StochasticGreedy",
        "SampleGreedy",
        "ModularGreedy",
        "RandomGreedy",
        "SieveGreedy",
        "BidirectionalGreedy",
        "GreeDi",
        "CostSensitiveGreedy",
        "PartitionGreedy",
    } <= set(OPTIMIZERS)
    assert isinstance(get_optimizer("Greedy"), Greedy)
    with pytest.raises(ValueError):
        get_optimizer("nope")


def test_sample_and_modular_greedy() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    ref = fn.evaluate(_exact(fn, K)[0])
    for opt in (SampleGreedy(seed=0), SampleGreedy(two_stage=True, seed=0), ModularGreedy()):
        idx, gains = fn.maximize(K, opt)
        assert idx.unique().numel() == K and gains.shape == (K,)
        assert fn.evaluate(idx) <= ref + 1e-4


def test_random_greedy() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    idx, gains = fn.maximize(K, RandomGreedy(seed=0))
    assert idx.unique().numel() == K and gains.shape == (K,)


def test_greedi_quality() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = _exact(fn, K)
    b, _ = fn.maximize(K, GreeDi(num_parts=4, seed=0))
    assert b.unique().numel() == K
    assert fn.evaluate(b) >= 0.95 * fn.evaluate(a)


@pytest.mark.parametrize("opt", [SieveGreedy(0.1), SieveGreedy(0.1, num_thresholds=1)])
def test_streaming_guarantee(opt) -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = _exact(fn, K)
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


def test_cost_sensitive_equals_greedy_with_unit_costs() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    a, _ = _exact(fn, K)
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


def test_custom_function() -> None:
    s = _sim()

    def gains(state, idxs):
        rows = s if idxs is None else s[idxs]
        return torch.clamp(rows - state, min=0).sum(1)

    def update(state, idx):
        return torch.maximum(state, s[idx])

    def evaluate(idxs):
        return s[idxs].amax(0).sum() if idxs.numel() else torch.zeros(())

    fn = CustomFunction(
        s, gains, update, evaluate, initial_state=lambda: torch.zeros(s.shape[1])
    )
    a, _ = _exact(fn, K)
    b, _ = _exact(FacilityLocation(s, metric=None), K)
    assert a.tolist() == b.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_torch_backend_cudagraph() -> None:
    s = _sim().cuda()
    cases = [
        FacilityLocation(s, metric=None),
        MaxCoverage(_binary().cuda(), threshold=1.0),
        FeatureBased(_feats().cuda(), "sqrt"),
    ]
    backend = TorchBackend(compile=False, cudagraph=True)
    for fn in cases:
        got, _ = backend.run(fn, Greedy(), K)
        ref, _ = fn.maximize(K, Greedy())
        assert torch.allclose(fn.evaluate(got), fn.evaluate(ref), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_torch_backend_compiled() -> None:
    fn = FacilityLocation(_sim().cuda(), metric=None)
    backend = TorchBackend(compile=True, cudagraph=True)
    got, _ = backend.run(fn, Greedy(), K)
    ref, _ = fn.maximize(K, Greedy())
    assert got.tolist() == ref.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision(dtype) -> None:
    s = _sim().cuda()
    ref = FacilityLocation(s, metric=None).maximize(K, Greedy())[0]
    half = s.to(dtype)
    fn = FacilityLocation(half, metric=None)
    got, _ = fn.maximize(K, Greedy())
    assert torch.allclose(
        fn.evaluate(got).float(),
        FacilityLocation(s, metric=None).evaluate(ref),
        rtol=5e-2,
        atol=5e-2,
    )


def test_validation() -> None:
    with pytest.raises(ValueError):
        FacilityLocation(torch.rand(8), metric=None)
    with pytest.raises(TypeError):
        FacilityLocation(torch.zeros(4, 4, dtype=torch.int64), metric=None)
    fn = FacilityLocation(_sim(8), metric=None)
    with pytest.raises(ValueError):
        fn.maximize(0, Greedy())
    with pytest.raises(ValueError):
        fn.maximize(9, Greedy())
    with pytest.raises(ValueError):
        MaxCoverage(_binary(), threshold=0.0)
    with pytest.raises(ValueError):
        Mixture([])
    with pytest.raises(ValueError):
        Clustered([])
    with pytest.raises(ValueError):
        ConcaveOverModular(_feats(), "sqrt", group_sizes=[1, 2])


def test_similarity_matrix_metrics() -> None:
    from triton_submodular.functions.facility_location import similarity_matrix

    x = _feats()
    for metric in ("submodlib", "apricot"):
        s = similarity_matrix(x, metric)
        assert s.shape == (x.shape[0], x.shape[0])
        fn = FacilityLocation(x, metric=metric)
        assert fn.data.shape == s.shape
    with pytest.raises(ValueError):
        similarity_matrix(x, "nope")
    fn = FacilityLocation(_feats())  # default metric
    assert fn.d == fn.n


def test_feature_based_callable_and_invalid() -> None:
    f = FeatureBased(_feats(), lambda x: torch.sqrt(x))
    assert f.gains(f.initial_state()).shape == (N,)
    with pytest.raises(ValueError):
        FeatureBased(_feats(), "bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FeatureBased(_feats(), 3)  # type: ignore[arg-type]


def test_types_validation() -> None:
    from triton_submodular.core.types import check_matrix

    with pytest.raises(TypeError):
        check_matrix([[1.0]], name="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_matrix(torch.zeros(0, 3))


def test_registry_errors() -> None:
    with pytest.raises(TypeError):
        get_optimizer(3)  # type: ignore[arg-type]


def test_gain_of_and_repr() -> None:
    fn = FacilityLocation(_sim(), metric=None)
    st = fn.initial_state()
    assert torch.allclose(fn.gain_of(st, 0), fn.gains(st)[0])
    assert "FacilityLocation" in repr(fn)


def test_custom_function_validation() -> None:
    s = _sim()
    with pytest.raises(TypeError):
        CustomFunction(s, None, None, None)  # type: ignore[arg-type]


def test_concave_over_modular_validation() -> None:
    with pytest.raises(ValueError):
        ConcaveOverModular(_feats(), "bogus", group_sizes=[32])  # type: ignore[arg-type]


def test_probabilistic_set_cover_validation() -> None:
    with pytest.raises(ValueError):
        ProbabilisticSetCover(torch.full((4, 4), 2.0))
    with pytest.raises(ValueError):
        ProbabilisticSetCover(_binary(), concept_weights=torch.ones(3))


def test_set_cover_weights_validation() -> None:
    with pytest.raises(ValueError):
        SetCover(_binary(), concept_weights=torch.ones(3))


def test_check_idxs_range() -> None:
    fn = FacilityLocation(_sim(8), metric=None)
    with pytest.raises(IndexError):
        fn.evaluate(torch.tensor([9]))
    with pytest.raises(IndexError):
        fn.evaluate(torch.tensor([-1]))


def test_optimizer_budget_validation() -> None:
    fn = FacilityLocation(_sim(8), metric=None)
    opts = [
        Greedy(),
        StochasticGreedy(),
        SampleGreedy(),
        SieveGreedy(),
        GreeDi(),
        BidirectionalGreedy(),
        CostSensitiveGreedy(torch.ones(8), 2.0),
        PartitionGreedy(torch.arange(8), 1),
        ModularGreedy(),
        RandomGreedy(),
    ]
    for opt in opts:
        with pytest.raises(ValueError):
            opt.maximize(fn, 0)
        with pytest.raises(ValueError):
            opt.maximize(fn, 9)


def test_optimizer_config_validation() -> None:
    with pytest.raises(ValueError):
        StochasticGreedy(epsilon=0.0)
    with pytest.raises(ValueError):
        Greedy(tolerance=1.5)
    with pytest.raises(ValueError):
        SampleGreedy(sample_size=0).maximize(FacilityLocation(_sim(8), metric=None), 9)
    with pytest.raises(ValueError):
        GreeDi(num_parts=0)
    with pytest.raises(ValueError):
        CostSensitiveGreedy(torch.ones(8), 0.0)
    with pytest.raises(ValueError):
        SieveGreedy(epsilon=0.0)
    with pytest.raises(ValueError):
        SieveGreedy(num_thresholds=0)


def test_cost_sensitive_shapes_and_empty() -> None:
    fn = FacilityLocation(_sim(8), metric=None)
    with pytest.raises(ValueError):
        CostSensitiveGreedy(torch.ones(3), 2.0).maximize(fn, 4)
    idx, gains = CostSensitiveGreedy(torch.full((8,), 10.0), 5.0).maximize(fn, 4)
    assert idx.numel() == 0 and gains.numel() == 0


def test_partition_caps_validation() -> None:
    fn = FacilityLocation(_sim(8), metric=None)
    with pytest.raises(ValueError):
        PartitionGreedy(torch.arange(3), 1).maximize(fn, 4)
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        PartitionGreedy(groups, [1]).maximize(fn, 4)
    idx, _ = PartitionGreedy(groups, [1, 1]).maximize(fn, 4)
    assert idx.numel() == 2


def test_bidirectional_randomized() -> None:
    fn = SumRedundancy(_sim())
    idx, gains = fn.maximize(K, BidirectionalGreedy(randomized=True, seed=0))
    assert idx.numel() == gains.numel()


def test_mutual_information_validation() -> None:
    s = _sim()
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(torch.rand(8, 4), private_idxs=torch.arange(2))
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(s)
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(s, private_idxs=torch.arange(2), private_sijs=s)
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(s, private_idxs=torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(s, private_sijs=torch.rand(4, 4))
    with pytest.raises(ValueError):
        FacilityLocationConditionalGain(s, private_idxs=torch.arange(2), hardness=0.0)


def test_mutual_information_private_forms_agree() -> None:
    s = _sim()
    a = FacilityLocationMutualInformation(s, private_idxs=torch.arange(4), hardness=1.5)
    b = FacilityLocationMutualInformation(s, private_sijs=s[:, :4], hardness=1.5)
    st = a.initial_state()
    assert torch.allclose(a.gains(st), b.gains(st), rtol=1e-5, atol=1e-5)
    # hardness 0 makes conditional gain collapse to plain facility location
    cg = FacilityLocationConditionalGain(s, private_idxs=torch.arange(4), hardness=1e-6)
    fl = FacilityLocation(s, metric=None)
    assert torch.allclose(cg.gains(st), fl.gains(st), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cutedsl_backend_matches_torch() -> None:
    from triton_submodular.backends import cutedsl
    from triton_submodular.backends.cutedsl import CuteDSLBackend

    if not cutedsl.available():
        pytest.skip("cutedsl backend not available on this device")
    s = _sim().cuda()
    cases = [
        FacilityLocation(s, metric=None),
        MaxCoverage(_binary().cuda(), threshold=1.0),
        FeatureBased(_feats().cuda(), "sqrt"),
        FeatureBased(_feats().cuda(), "sigmoid"),
    ]
    backend = CuteDSLBackend()
    for fn in cases:
        a, _ = fn.maximize(K, Greedy())
        b, _ = fn.maximize(K, Greedy(), backend=backend)
        assert torch.allclose(fn.evaluate(a), fn.evaluate(b), rtol=1e-4, atol=1e-4), repr(fn)
    fn = FacilityLocation(s, metric=None)
    a, _ = fn.maximize(K, StochasticGreedy(seed=0))
    b, _ = fn.maximize(K, StochasticGreedy(seed=0), backend=backend)
    assert fn.evaluate(b) >= 0.75 * fn.evaluate(a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cutedsl_graph_cut_matches_torch() -> None:
    from triton_submodular.backends import cutedsl
    from triton_submodular.backends.cutedsl import CuteDSLBackend

    if not cutedsl.available():
        pytest.skip("cutedsl backend not available on this device")
    fn = GraphCut(_sim().cuda(), metric=None)
    a, _ = fn.maximize(K, Greedy())
    b, _ = fn.maximize(K, Greedy(), backend=CuteDSLBackend())
    assert torch.allclose(fn.evaluate(a), fn.evaluate(b), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fn", _functions()[:5], ids=lambda f: repr(f))
def test_to_device(fn) -> None:
    moved = fn.to("cuda")
    assert moved.data.is_cuda and moved.device.type == "cuda"
    assert fn.data.device.type == "cpu"
    idx, _ = moved.maximize(4, Greedy())
    assert idx.numel() == 4
    assert torch.allclose(
        moved.evaluate(idx).cpu(), fn.evaluate(idx.cpu()), rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cutedsl_half_precision(dtype) -> None:
    from triton_submodular.backends import cutedsl
    from triton_submodular.backends.cutedsl import CuteDSLBackend

    if not cutedsl.available():
        pytest.skip("cutedsl backend not available on this device")
    s = _sim().cuda()
    backend = CuteDSLBackend()
    for fn in (
        FacilityLocation(s.to(dtype), metric=None),
        FeatureBased(s.to(dtype), "sqrt"),
        FeatureBased(s.to(dtype), "sigmoid"),
        MaxCoverage((s > 0.9).to(dtype), threshold=1.0),
    ):
        exact, _ = fn.maximize(K, Greedy())
        kern, _ = fn.maximize(K, Greedy(), backend=backend)
        assert exact.tolist() == kern.tolist(), repr(fn)
        # the sampling kernel is a different kernel: same warp-per-row scan
        if fn.gains(fn.initial_state()).max() > 0:
            a, _ = fn.maximize(K, StochasticGreedy(seed=0))
            b, _ = fn.maximize(K, StochasticGreedy(seed=0), backend=backend)
            assert fn.evaluate(b) >= 0.75 * fn.evaluate(a), repr(fn)


def test_sparse_facility_location_matches_dense() -> None:
    s = _sim()
    # keep only the strong similarities: for y >= 0 the dropped zeros contribute nothing
    sparse = s.clone()
    sparse[sparse < 0.5] = 0.0
    dense = FacilityLocation(sparse, metric=None)

    def to_csr(x):
        mask = x != 0
        idx = torch.nonzero(mask).T
        return torch.sparse_coo_tensor(idx, x[mask], x.shape).to_sparse_csr()

    fn = SparseFacilityLocation(to_csr(sparse))

    def dense_gt():
        state = dense.initial_state()
        picks = []
        dead = torch.zeros(dense.n, dtype=torch.bool)
        for _ in range(K):
            g = dense.gains(state).masked_fill(dead, float("-inf"))
            v = int(torch.argmax(g))
            picks.append(v)
            dead[v] = True
            state = dense.update(state, torch.tensor(v))
        return picks

    state = fn.initial_state()
    picks = []
    dead = torch.zeros(fn.n, dtype=torch.bool)
    for _ in range(K):
        g = fn.gains(state).masked_fill(dead, float("-inf"))
        v = int(torch.argmax(g))
        picks.append(v)
        dead[v] = True
        state = fn.update(state, torch.tensor(v))
    assert picks == dense_gt()
    assert torch.allclose(
        fn.evaluate(torch.tensor(picks)), dense.evaluate(torch.tensor(picks)), rtol=1e-4, atol=1e-4
    )



def _small_functions() -> list:
    s = _sim(10)
    return [
        FacilityLocation(s, metric=None),
        MaxCoverage(_binary(10, 12), threshold=1.0),
        FeatureBased(_feats(10, 6), "sqrt"),
        FeatureBased(_feats(10, 6), "sigmoid"),
        SaturatedCoverage(s, alpha=0.5, metric=None),
        SetCover(_binary(10, 12)),
        ProbabilisticSetCover(_binary(10, 12) * 0.5),
        Mixture([FacilityLocation(s, metric=None), MaxCoverage(_binary(10, 12) * 0.5)]),
        ConcaveOverModular(_feats(10, 6), "sqrt", group_sizes=[2, 4]),
        FacilityLocationConditionalGain(s, private_idxs=torch.arange(2)),
        FacilityLocationMutualInformation(s, private_idxs=torch.arange(2)),
        GraphCutConditionalGain(s, private_idxs=torch.arange(2)),
        GraphCutMutualInformation(s, query_idxs=torch.arange(2)),
        LogDeterminant(s, lambda_val=1.0),
        LogDeterminantConditionalGain(s, private_idxs=torch.arange(2), lambda_val=1.0),
    ]


@pytest.mark.parametrize("fn", _small_functions(), ids=lambda f: repr(f))
def test_greedy_meets_approximation_guarantee(fn) -> None:
    """Exact greedy is at least (1 - 1/e) of the true optimum on a tiny exhaustive instance."""
    import itertools

    k = 3
    best = max(
        float(fn.evaluate(torch.tensor(subset)))
        for subset in itertools.combinations(range(fn.n), k)
    )
    idx, _ = _exact(fn, k)
    got = float(fn.evaluate(idx))
    assert got >= (1 - 1 / math.e) * best - 1e-2, (got, best)


def test_soft_topk_is_differentiable() -> None:
    from triton_submodular.differentiable import soft_greedy_weights, soft_topk

    scores = torch.tensor([0.1, 0.9, 0.5, 0.3], requires_grad=True)
    w = soft_topk(scores, 2, temperature=0.1)
    assert w.shape == (2, 4)
    assert torch.allclose(w.sum(), torch.tensor(2.0), atol=1e-5)
    assert torch.allclose(w.sum(0), torch.clamp(w.sum(0), max=1.0), atol=1e-5)
    w.sum().backward()
    assert scores.grad is not None and scores.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        soft_topk(torch.rand(3, 3), 1)
    with pytest.raises(ValueError):
        soft_topk(scores, 5)
    with pytest.raises(ValueError):
        soft_topk(scores, 1, temperature=0.0)
    fn = FacilityLocation(_sim(), metric=None)
    gw = soft_greedy_weights(fn, 4, temperature=0.5)
    assert gw.shape == (4, fn.n)
    assert torch.allclose(gw.sum(1), torch.ones(4), atol=1e-5)
    with pytest.raises(TypeError):
        soft_greedy_weights(object(), 2)  # type: ignore[arg-type]

def test_soft_topk_sharpens_with_temperature() -> None:
    from triton_submodular.differentiable import soft_topk

    scores = torch.tensor([0.0, 5.0, 1.0])
    sharp = soft_topk(scores, 1, temperature=0.01)[0]
    assert int(torch.argmax(sharp)) == 1
    assert float(sharp[1]) > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cutedsl_weighted_coverage() -> None:
    from triton_submodular.backends import cutedsl
    from triton_submodular.backends.cutedsl import CuteDSLBackend
    from triton_submodular.backends.torch import TorchBackend

    if not cutedsl.available():
        pytest.skip("cutedsl backend not available on this device")
    s = _sim().cuda()
    weights = torch.rand(s.shape[0], device=s.device)
    for fn in (
        SetCover((s > 0.9).float(), concept_weights=weights),
        ProbabilisticSetCover(s * 0.5, concept_weights=weights),
    ):
        a, _ = fn.maximize(K, Greedy(), backend=TorchBackend(compile=True, cudagraph=True))
        b, _ = fn.maximize(K, Greedy(), backend=CuteDSLBackend())
        assert a.tolist() == b.tolist(), repr(fn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cutedsl_private_set_modes() -> None:
    from triton_submodular.backends import cutedsl
    from triton_submodular.backends.cutedsl import CuteDSLBackend
    from triton_submodular.backends.torch import TorchBackend

    if not cutedsl.available():
        pytest.skip("cutedsl backend not available on this device")
    s = _sim().cuda()
    for fn in (
        FacilityLocationConditionalGain(s, private_idxs=torch.arange(4), hardness=0.5),
        FacilityLocationMutualInformation(s, private_idxs=torch.arange(4), hardness=1.5),
    ):
        a, _ = fn.maximize(K, Greedy(), backend=TorchBackend(compile=True, cudagraph=True))
        b, _ = fn.maximize(K, Greedy(), backend=CuteDSLBackend())
        assert a.tolist() == b.tolist(), repr(fn)


def test_early_stopping() -> None:
    x = torch.eye(4).repeat(2, 1)  # 8 rows, 4 concepts
    fn = MaxCoverage(x, threshold=1.0)
    idx, gains = fn.maximize(8, Greedy(stop_if_zero_gain=True))
    assert idx.numel() == 4  # once every concept is covered the gain is zero
    assert gains.numel() == 4
    full, _ = fn.maximize(8, Greedy())
    assert full.numel() == 8
    assert not Greedy(stop_if_zero_gain=True).can_capture()
    assert Greedy().can_capture()
    ld = LogDeterminant(_sim(8), lambda_val=1.0)
    idx2, _ = ld.maximize(8, Greedy(stop_if_negative_gain=True))
    assert idx2.numel() >= 1


def test_remaining_error_branches() -> None:
    s = _sim()
    empty = torch.empty(0, dtype=torch.long)
    with pytest.raises(ValueError):
        SetCoverConditionalGain(_binary(), private_idxs=empty)
    with pytest.raises(ValueError):
        SetCoverMutualInformation(_binary(), query_idxs=empty)
    with pytest.raises(ValueError):
        ProbabilisticSetCoverConditionalGain(_binary() * 0.5, private_idxs=empty)
    with pytest.raises(ValueError):
        ProbabilisticSetCoverMutualInformation(_binary() * 0.5, query_idxs=empty)
    with pytest.raises(ValueError):
        DisparityMin(torch.rand(4, 8))
    dm = DisparityMin(s)
    with pytest.raises(RuntimeError):
        _ = dm.budget
    with pytest.raises(ValueError):
        dm.prepare(0)
    with pytest.raises(ValueError):
        LogDeterminant(torch.rand(4, 8))
    with pytest.raises(ValueError):
        LogDeterminant(s, lambda_val=-1.0)
    with pytest.raises(ValueError):
        LogDeterminant(s).prepare(0)
    mix = Mixture([FacilityLocation(s, metric=None)])
    assert mix.sizes == [mix.functions[0].initial_state().numel()]
    clus = Clustered([FacilityLocation(s, metric=None)])
    assert clus.state_sizes == [clus.functions[0].initial_state().numel()]


def test_log_determinant_error_branches() -> None:
    s = _sim()
    ld = LogDeterminant(s, lambda_val=1.0)
    with pytest.raises(RuntimeError):
        _ = ld.initial_state()
    with pytest.raises(ValueError):
        LogDeterminantConditionalGain(s, private_idxs=torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        LogDeterminantConditionalGain(s, private_idxs=torch.arange(s.shape[0]))
    cg = LogDeterminantConditionalGain(s, private_idxs=torch.arange(2), lambda_val=1.0)
    with pytest.raises(ValueError):
        cg.prepare(s.shape[0])
    assert torch.isfinite(cg.evaluate(torch.arange(s.shape[0])))


def test_private_matrix_validation() -> None:
    s = _sim()
    with pytest.raises(ValueError):
        FacilityLocationMutualInformation(s)
    with pytest.raises(ValueError):
        FacilityLocationMutualInformation(s, private_idxs=torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        FacilityLocationMutualInformation(s, private_sijs=torch.rand(4, 4))
