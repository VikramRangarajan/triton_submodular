from submodlibtesting.functions import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
)
from apricot.functions import (
    FacilityLocationSelection as FLF_Apricot,
    FeatureBasedSelection as FB_Apricot,
    GraphCutSelection as GC_Apricot,
    MaxCoverageSelection as MC_Apricot,
)
from test_utils import compare_results, device, run_apricot, run_gpu
import numpy as np
import torch
import pytest


def generate_data(shape, triton_func, other_func):
    if triton_func is MaxCoverage:
        X = np.random.choice(2, shape)
        X_gpu = torch.from_numpy(X).to(device()).float()
        X = X.astype(np.float32)
        return X, X_gpu

    X = np.random.uniform(0, 10, size=shape).astype(np.float32)
    X_gpu = torch.from_numpy(X).to(device())
    return X, X_gpu

TRIALS = [
    ((2, 10), 1),
    ((127, 10), 126),
    ((128, 10), 64),
]
apricot_optimizers = [
    ("naive", {}, "NaiveGreedyTriton", {}),
    ("lazy", {}, "LazyGreedyTriton", {}),
]
apricot_functions = [
    (FLF_Apricot, FacilityLocation),
    (FB_Apricot, FeatureBased),
    (GC_Apricot, GraphCut),
    (MC_Apricot, MaxCoverage),
]
apricot_kwargs = [
    ({"metric": "euclidean"}, {"metric": "apricot"}),
    ({"concave_func": "sqrt"}, {"concave_func": "sqrt"}),
    ({"metric": "euclidean"}, {"metric": "apricot"}),
    ({}, {}),
]
apricot_inputs = []
for apricot_opt, apricot_opt_kw, triton_opt, triton_opt_kw in apricot_optimizers:
    for (apricot_func, triton_func), (apricot_kw, triton_kw) in zip(
        apricot_functions, apricot_kwargs
    ):
        for (n, d), k in TRIALS:
            apricot_inputs.append(
                (
                    apricot_func,
                    apricot_opt,
                    apricot_opt_kw,
                    triton_func,
                    triton_opt,
                    triton_opt_kw,
                    apricot_kw,
                    triton_kw,
                    n,
                    d,
                    k,
                )
            )


@pytest.mark.parametrize(
    "apricot_func,apricot_opt,apricot_opt_kw,triton_func,triton_opt,triton_opt_kw,apricot_kw,triton_kw,n,d,k",
    apricot_inputs,
)
def test_naive_greedy_apricot(
    apricot_func,
    apricot_opt,
    apricot_opt_kw,
    triton_func,
    triton_opt,
    triton_opt_kw,
    apricot_kw,
    triton_kw,
    n,
    d,
    k,
):
    np.random.seed(0)
    X, X_gpu = generate_data((n, d), triton_func, apricot_func)
    apricot_kw |= {"optimizer": apricot_opt} | apricot_opt_kw
    out1, func1 = run_apricot(apricot_func, X, k, apricot_kw)
    out2, func2 = run_gpu(triton_func, X_gpu, k, triton_opt, triton_opt_kw, triton_kw)
    compare_results(apricot=out1, triton=out2)
    eval_1 = func2.evaluate(torch.from_numpy(out1[0]).to(device()))
    eval_2 = func2.evaluate(out2[0])
    assert torch.allclose(eval_1, eval_2, rtol=0.01)
