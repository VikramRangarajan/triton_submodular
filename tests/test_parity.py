"""Parity against the reference libraries: same objective, comparable selections.

These tests are skipped when ``submodlib``/``apricot`` are not installed, so the suite still runs on
a machine without them. They compare the *objective value* of each library's selection with ours
under our own objective (their tie-breaking and approximate optimizers differ, so the selected
sequences are not expected to be identical).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from triton_submodular import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
    NaiveGreedy,
    ProbabilisticSetCover,
    SaturatedCoverage,
    SetCover,
    SumRedundancy,
)

N = 128
D = 32
K = 24
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sim_np() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.random((N, N), dtype=np.float32)
    return ((x + x.T) / 2).clip(min=0.05)


def _feat_np() -> np.ndarray:
    return np.random.default_rng(0).random((N, D), dtype=np.float32)


def _binary_np() -> np.ndarray:
    return (np.random.default_rng(0).random((N, 48)) < 0.1).astype(np.float32)


def _close(a: torch.Tensor, b: torch.Tensor, rtol: float = 5e-2) -> bool:
    return torch.allclose(a.float().cpu(), b.float().cpu(), rtol=rtol, atol=rtol)


# --------------------------------------------------------------------------- apricot
apricot = pytest.importorskip("apricot")


@pytest.mark.parametrize("k", [K])
def test_apricot_facility_location(k: int) -> None:
    s = _sim_np()
    ref = apricot.FacilityLocationSelection(k, metric="precomputed").fit(s).ranking
    fn = FacilityLocation(torch.from_numpy(s).to(DEVICE), metric=None)
    got, _ = fn.maximize(k, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref, device=DEVICE)))


def test_apricot_max_coverage() -> None:
    x = _binary_np()
    ref = apricot.MaxCoverageSelection(K).fit(x).ranking
    fn = MaxCoverage(torch.from_numpy(x).to(DEVICE), threshold=1.0)
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref, device=DEVICE)))


def test_apricot_saturated_coverage() -> None:
    s = _sim_np()
    ref = (
        apricot.SaturatedCoverageSelection(K, metric="precomputed", alpha=0.5).fit(s).ranking
    )
    fn = SaturatedCoverage(torch.from_numpy(s).to(DEVICE), alpha=0.5, metric=None)
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref, device=DEVICE)))


def test_apricot_sum_redundancy() -> None:
    s = _sim_np()
    ref = apricot.SumRedundancySelection(K, metric="precomputed").fit(s).ranking
    fn = SumRedundancy(torch.from_numpy(s).to(DEVICE))
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref, device=DEVICE)))


def test_apricot_feature_based() -> None:
    x = _feat_np()
    ref = apricot.FeatureBasedSelection(K, concave_func="sqrt").fit(x).ranking
    fn = FeatureBased(torch.from_numpy(x).to(DEVICE), "sqrt")
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref, device=DEVICE)))


# -------------------------------------------------------------------------- submodlib
submodlib = pytest.importorskip("submodlib")


def _submodlib_idx(ret: list) -> list[int]:
    return [int(i) for i, _ in ret]


def test_submodlib_facility_location() -> None:
    s = _sim_np().astype("float64")
    ref = submodlib.FacilityLocationFunction(
        n=N, mode="dense", sijs=s, separate_rep=False
    )
    ref_idx = _submodlib_idx(ref.maximize(K, optimizer="LazyGreedy"))
    fn = FacilityLocation(torch.from_numpy(s.astype("float32")).to(DEVICE), metric=None)
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref_idx, device=DEVICE)))


def test_submodlib_graph_cut() -> None:
    s = _sim_np().astype("float64")
    ref = submodlib.GraphCutFunction(n=N, mode="dense", lambdaVal=1.0, ggsijs=s)
    ref_idx = _submodlib_idx(ref.maximize(K, optimizer="LazyGreedy"))
    fn = GraphCut(torch.from_numpy(s.astype("float32")).to(DEVICE), metric=None)
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref_idx, device=DEVICE)))


def test_submodlib_set_cover() -> None:
    x = _binary_np()
    w = np.random.default_rng(1).random(48).astype(np.float32)
    cover = [set(np.flatnonzero(row).tolist()) for row in x]
    ref = submodlib.SetCoverFunction(n=N, cover_set=cover, num_concepts=48, concept_weights=w)
    ref_idx = _submodlib_idx(ref.maximize(K, optimizer="LazyGreedy"))
    fn = SetCover(torch.from_numpy(x).to(DEVICE), concept_weights=torch.from_numpy(w))
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref_idx, device=DEVICE)))


def test_submodlib_probabilistic_set_cover() -> None:
    p = _binary_np() * 0.5
    w = np.random.default_rng(1).random(48).astype(np.float32)
    ref = submodlib.ProbabilisticSetCoverFunction(
        n=N, probs=p, num_concepts=48, concept_weights=w
    )
    ref_idx = _submodlib_idx(ref.maximize(K, optimizer="LazyGreedy"))
    fn = ProbabilisticSetCover(torch.from_numpy(p).to(DEVICE), concept_weights=torch.from_numpy(w))
    got, _ = fn.maximize(K, NaiveGreedy())
    assert _close(fn.evaluate(got), fn.evaluate(torch.as_tensor(ref_idx, device=DEVICE)))
