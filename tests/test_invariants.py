import math

import pytest
import torch

from triton_submodular.functions import FacilityLocation, FeatureBased, GraphCut, MaxCoverage

N = 1024
K = 64
EPS = 0.1
SEEDS = (0, 1, 2, 3)


def _sim():
    torch.manual_seed(0)
    x = torch.rand(N, N, device="cuda") + 0.1
    return (x + x.T) * 0.5


def _binary():
    torch.manual_seed(0)
    return (torch.rand(N, 512, device="cuda") < 0.05).float()


def _feats():
    torch.manual_seed(0)
    return torch.rand(N, 64, device="cuda")


BIG = -1e30


def _greedy(s, gain, update, state, k):
    st = state
    dead = torch.zeros(s.shape[0], dtype=torch.bool, device=s.device)
    out = []
    for _ in range(k):
        raw = gain(st)
        g = torch.where(dead, torch.full((s.shape[0],), BIG, device=s.device), raw)
        v = int(torch.argmax(g))
        out.append(v)
        dead[v] = True
        st = update(st, s[v])
    return out


GROUND = {
    "fl": lambda s: (
        lambda st: torch.clamp(s - st, min=0).sum(1),
        lambda st, r: torch.maximum(st, r),
        torch.zeros(s.shape[1], device=s.device),
    ),
    "gc": lambda s: (lambda st: s.sum(1) - st, lambda st, r: st + 2 * r, s.diag().clone()),
    "mc": lambda s: (
        lambda st: torch.minimum(s, 1.0 - st).sum(1),
        lambda st, r: torch.minimum(st + r, torch.ones((), device=s.device)),
        torch.zeros(s.shape[1], device=s.device),
    ),
    "fb": lambda s: (
        lambda st: (torch.sqrt(st + s) - torch.sqrt(st)).sum(1),
        lambda st, r: st + r,
        torch.zeros(s.shape[1], device=s.device),
    ),
}

MAKERS = {
    "fl": lambda: FacilityLocation(_sim(), metric=None),
    "gc": lambda: GraphCut(_sim(), metric=None),
    "mc": lambda: MaxCoverage(_binary(), threshold=1.0),
    "fb": lambda: FeatureBased(_feats(), "sqrt"),
}


def _check_selection(fn, idx, gains, k, monotone=True):
    ids = idx.tolist()
    assert len(ids) == k, f"expected {k} selections, got {len(ids)}"
    assert len(set(ids)) == k, "duplicate selections"
    n = fn.data.shape[0]
    assert all(0 <= i < n for i in ids), "selection out of range"
    g = gains.tolist()
    if monotone:
        for a, b in zip(g, g[1:], strict=False):
            assert a >= b - 1e-3 * max(1.0, abs(a)), f"gains not monotone: {a} then {b}"
    total = fn.evaluate(torch.tensor(ids, device=fn.data.device))
    assert abs(float(total) - sum(g)) <= 1e-3 * max(1.0, abs(float(total)))


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_deterministic_invariants(name):
    fn = MAKERS[name]()
    idx, gains = fn.maximize(K, "LazyGreedyTriton", backend="cutedsl")
    _check_selection(fn, idx, gains, K)


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_matches_ground_truth(name):
    fn = MAKERS[name]()
    gain, update, state = GROUND[name](fn.data)
    ref = _greedy(fn.data, gain, update, state, K)
    idx, _ = fn.maximize(K, "LazyGreedyTriton", backend="cutedsl")
    got = idx.tolist()
    first = next((i for i, (a, b) in enumerate(zip(got, ref, strict=False)) if a != b), -1)
    assert got == ref, f"first difference at {first}"
    f_got = float(fn.evaluate(torch.tensor(got, device=fn.data.device)))
    f_ref = float(fn.evaluate(torch.tensor(ref, device=fn.data.device)))
    assert abs(f_got - f_ref) <= 1e-3 * max(1.0, abs(f_ref))


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_stochastic_invariants(name):
    fn = MAKERS[name]()
    idx, gains = fn.maximize(K, "StochasticGreedyTriton", epsilon=EPS, seed=0, backend="cutedsl")
    _check_selection(fn, idx, gains, K, monotone=False)


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_stochastic_approximation_guarantee(name):
    ref = MAKERS[name]()
    ir, _ = ref.maximize(K, "LazyGreedyTriton", backend="triton")
    f_ref = float(ref.evaluate(ir))
    bound = (1.0 - 1.0 / math.e - EPS) * f_ref
    for seed in SEEDS:
        fn = MAKERS[name]()
        idx, _ = fn.maximize(K, "StochasticGreedyTriton", epsilon=EPS, seed=seed, backend="cutedsl")
        f = float(fn.evaluate(idx))
        assert f >= bound * (1 - 1e-3), f"{name} seed={seed}: {f} below bound {bound}"


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_stochastic_matches_reference_in_expectation(name):
    vals_cute = []
    vals_triton = []
    for seed in SEEDS:
        a = MAKERS[name]()
        ia, _ = a.maximize(K, "StochasticGreedyTriton", epsilon=EPS, seed=seed, backend="cutedsl")
        vals_cute.append(float(a.evaluate(ia)))
        b = MAKERS[name]()
        ib, _ = b.maximize(K, "StochasticGreedyTriton", epsilon=EPS, seed=seed, backend="triton")
        vals_triton.append(float(b.evaluate(ib)))
    ma = sum(vals_cute) / len(vals_cute)
    mb = sum(vals_triton) / len(vals_triton)
    assert abs(ma - mb) <= 0.05 * max(1.0, abs(mb)), f"mean objective {ma:.4f} vs {mb:.4f}"
