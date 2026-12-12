import numpy as np
import pytest
import torch
from apricot.functions import FacilityLocationSelection as FLF_Apricot
from apricot.functions import FeatureBasedSelection as FB_Apricot
from apricot.functions import GraphCutSelection as GC_Apricot
from apricot.functions import MaxCoverageSelection as MC_Apricot
from submodlib.functions import (
    FacilityLocationFunction,
    FeatureBasedFunction,
    GraphCutFunction,
    SetCoverFunction,
)
from submodlib_cpp import FeatureBased as CONCAVE_FNS  # ty: ignore[unresolved-import]
from test_utils import (
    compare_results,
    device,
    generate_data,
    run_apricot,
    run_gpu,
    run_submodlib,
)

from triton_submodular.functions import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
)

TRIALS = [
    ((2, 10), 1),
    ((127, 10), 126),
    ((128, 10), 64),
]

submodlib_functions = [
    (FacilityLocationFunction, FacilityLocation),
    (FeatureBasedFunction, FeatureBased),
    (GraphCutFunction, GraphCut),
    (SetCoverFunction, MaxCoverage),
]
submodlib_kwargs = [
    (
        {"metric": "euclidean", "mode": "dense", "data_kwarg": "data"},
        {"metric": "submodlib"},
    ),
    (
        {"mode": CONCAVE_FNS.squareRoot, "data_kwarg": "features"},
        {"concave_func": "sqrt"},
    ),
    (
        {
            "metric": "euclidean",
            "mode": "dense",
            "data_kwarg": "data",
            "lambdaVal": 1.0,
        },
        {"metric": "submodlib"},
    ),
    (
        {"data_kwarg": "cover_set"},
        {},
    ),
]
submodlib_optimizer = [
    ("NaiveGreedy", {}, "NaiveGreedyTriton", {}),
    ("LazyGreedy", {}, "LazyGreedyTriton", {}),
]
submodlib_inputs = []
for submodlib_opt, submodlib_opt_kw, triton_opt, triton_opt_kw in submodlib_optimizer:
    for (submodlib_func, triton_func), (submodlib_kw, triton_kw) in zip(
        submodlib_functions, submodlib_kwargs, strict=False
    ):
        for (n, d), k in TRIALS:
            submodlib_inputs.append(
                (
                    submodlib_func,
                    submodlib_opt,
                    submodlib_opt_kw,
                    triton_func,
                    triton_opt,
                    triton_opt_kw,
                    submodlib_kw,
                    triton_kw,
                    n,
                    d,
                    k,
                )
            )


@pytest.mark.parametrize(
    "sml_func,sml_opt,sml_opt_kw,triton_func,triton_opt,triton_opt_kw,sml_kw,triton_kw,n,d,k",
    submodlib_inputs,
)
def test_deterministic_greedy_submodlib(
    sml_func,
    sml_opt,
    sml_opt_kw,
    triton_func,
    triton_opt,
    triton_opt_kw,
    sml_kw,
    triton_kw,
    n,
    d,
    k,
):
    np.random.seed(0)
    X, X_gpu = generate_data((n, d), triton_func, sml_func)
    out1, func1 = run_submodlib(sml_func, sml_opt, sml_opt_kw, X, k, sml_kw, (n, d))
    out2, func2 = run_gpu(triton_func, X_gpu, k, triton_opt, triton_opt_kw, triton_kw)
    compare_results(submodlib=out1, triton=out2)
    eval_1 = func2.evaluate(torch.from_numpy(out1[0]).to(device()))
    eval_2 = func2.evaluate(out2[0])
    assert torch.allclose(eval_1, eval_2, rtol=0.01)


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
        apricot_functions, apricot_kwargs, strict=False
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
def test_deterministic_greedy_apricot(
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
