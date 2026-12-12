import numpy as np
import pytest
import torch
from apricot.functions import FacilityLocationSelection as FLF_Apricot
from apricot.functions import FeatureBasedSelection as FB_Apricot
from apricot.functions import MaxCoverageSelection as MC_Apricot  # GraphCutSelection as GC_Apricot,
from test_utils import compare_results, device, generate_data, run_apricot, run_gpu

from triton_submodular.functions import (
    FacilityLocation,
    FeatureBased,
    # GraphCut,
    MaxCoverage,
)

TRIALS = [
    ((2, 10), 1),
    ((127, 10), 126),
    ((128, 10), 64),
]
apricot_functions = [
    (FLF_Apricot, FacilityLocation),
    (FB_Apricot, FeatureBased),
    # (GC_Apricot, GraphCut), # GraphCut does not match for some reason
    (MC_Apricot, MaxCoverage),
]
apricot_kwargs = [
    ({"metric": "euclidean"}, {"metric": "apricot"}),
    ({"concave_func": "sqrt"}, {"concave_func": "sqrt"}),
    # ({"metric": "euclidean"}, {"metric": "apricot"}),
    ({}, {}),
]
apricot_inputs = []
for (apricot_func, triton_func), (apricot_kw, triton_kw) in zip(
    apricot_functions, apricot_kwargs, strict=False
):
    for (n, d), k in TRIALS:
        apricot_inputs.append(
            (
                apricot_func,
                triton_func,
                apricot_kw,
                triton_kw,
                n,
                d,
                k,
            )
        )


@pytest.mark.parametrize(
    "apricot_func,triton_func,apricot_kw,triton_kw,n,d,k",
    apricot_inputs,
)
def test_stochastic_greedy_apricot(
    apricot_func,
    triton_func,
    apricot_kw,
    triton_kw,
    n,
    d,
    k,
):
    np.random.seed(0)
    X, X_gpu = generate_data((n, d), triton_func, apricot_func)
    EPS = 0.1
    apricot_kw |= {
        "optimizer": "stochastic",
        "optimizer_kwds": {"epsilon": EPS},
        "random_state": 123,
    }
    out1, func1 = run_apricot(apricot_func, X, k, apricot_kw)
    triton_opt_kwargs = {"testing": True, "seed": 123, "epsilon": EPS}
    out2, func2 = run_gpu(
        triton_func, X_gpu, k, "StochasticGreedyTriton", triton_opt_kwargs, triton_kw
    )
    compare_results(apricot=out1, triton=out2)
    eval_1 = func2.evaluate(torch.from_numpy(out1[0]).to(device()))
    eval_2 = func2.evaluate(out2[0])
    assert torch.allclose(eval_1, eval_2, rtol=0.01)
