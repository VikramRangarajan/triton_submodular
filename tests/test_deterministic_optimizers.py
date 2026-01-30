import numpy as np
import pytest
import torch
from apricot.functions import (
    FacilityLocationSelection as FLF_Apricot,
)
from apricot.functions import (
    FeatureBasedSelection as FB_Apricot,
)
from apricot.functions import (
    GraphCutSelection as GC_Apricot,
)
from apricot.functions import (
    MaxCoverageSelection as MC_Apricot,
)
from submodlib.functions import (
    FacilityLocationFunction,
    FeatureBasedFunction,
    GraphCutFunction,
    SetCoverFunction,
)
from submodlib_cpp import FeatureBased as CONCAVE_FNS  # ty: ignore[unresolved-import]
from test_utils import compare_results, device, time

from submodlibtesting.functions import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
)
from submodlibtesting.optimizers import OptimizerType, create_optimizer


@time
def run_submodlib(function, optimizer, opt_kwargs, X, subset_size, func_kwargs, shape):
    n, d = shape
    data_kwarg = func_kwargs["data_kwarg"]
    func_kwargs[data_kwarg] = X
    func_kwargs = {k: v for k, v in func_kwargs.items() if k != "data_kwarg"}
    if function is FeatureBasedFunction:
        func_kwargs["numFeatures"] = d
        func_kwargs["sparse"] = False
    if function is SetCoverFunction:
        func_kwargs["num_concepts"] = d
    obj = function(n=n, **func_kwargs)
    out = obj.maximize(
        budget=subset_size, optimizer=optimizer, show_progress=False, **opt_kwargs
    )
    return out, obj


@time
def run_apricot(function, X, subset_size, func_kwargs):
    obj = function(subset_size, **func_kwargs)
    out = obj.fit(X)
    return (out.ranking, out.gains), obj


@time
def run_gpu(function, X, subset_size, opt: OptimizerType, opt_kwargs, func_kwargs):
    func = function(X, **func_kwargs)
    optimizer = create_optimizer(opt, func, **opt_kwargs)
    out = optimizer.maximize(subset_size)
    return out, func


def generate_data(shape, triton_func, other_func):
    if triton_func is MaxCoverage:
        X = np.random.choice(2, shape)
        X_gpu = torch.from_numpy(X).to(device()).float()
        if other_func is MC_Apricot:
            X = X.astype(np.float32)
        else:  # other_func is SetCoverFunction
            X = [set(np.where(x)[0].tolist()) for x in X]
        return X, X_gpu

    X = np.random.uniform(0, 10, size=shape).astype(np.float32)
    X_gpu = torch.from_numpy(X).to(device())
    if other_func is FeatureBasedFunction:
        X_min, X_max = X_gpu.amin(0), X_gpu.amax(0)
        X_gpu = (X_gpu - X_min) / (X_max - X_min)
    return X, X_gpu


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
        submodlib_functions, submodlib_kwargs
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
def test_naive_greedy_submodlib(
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
