import numpy as np
import torch
from apricot.functions import (
    FacilityLocationSelection as FLF_Apricot,
    FeatureBasedSelection as FB_Apricot,
    GraphCutSelection as GC_Apricot,
)
from submodlib.functions import (
    FacilityLocationFunction,
    FeatureBasedFunction,
    GraphCutFunction,
)
from submodlib_cpp import FeatureBased as CONCAVE_FNS  # ty: ignore[unresolved-import]

from submodlibtesting.functions import FacilityLocation, FeatureBased, GraphCut
from submodlibtesting.optimizers import OptimizerType, create_optimizer
from test_utils import compare_results, time


@time
def run_submodlib(function, X, subset_size, func_kwargs):
    n, d = X.shape
    data_kwarg = func_kwargs["data_kwarg"]
    func_kwargs[data_kwarg] = X
    func_kwargs = {k: v for k, v in func_kwargs.items() if k != "data_kwarg"}
    if function is FeatureBasedFunction:
        func_kwargs["numFeatures"] = d
        func_kwargs["sparse"] = False
    obj = function(n=n, **func_kwargs)
    out = obj.maximize(budget=subset_size, optimizer="LazyGreedy", show_progress=False)
    return out


@time
def run_apricot(function, X, subset_size, func_kwargs):
    obj = function(subset_size, optimizer="lazy", **func_kwargs)
    out = obj.fit(X)
    return out.ranking, out.gains


@time
def run_gpu(function, X, subset_size, opt: OptimizerType, func_kwargs):
    func = function(X, **func_kwargs)
    optimizer = create_optimizer(opt, func)
    out = optimizer.maximize(subset_size)
    return out


def test_lazy_greedy_submodlib():
    np.random.seed(0)
    trials = [
        ((2, 10), 1),
        ((127, 10), 126),
        ((128, 10), 64),
    ]
    functions = [
        (FacilityLocationFunction, FacilityLocation),
        (FeatureBasedFunction, FeatureBased),
        (GraphCutFunction, GraphCut),
    ]
    kwargs = [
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
    ]
    for (submodlib_func, triton_func), (submodlib_kw, triton_kw) in zip(
        functions, kwargs
    ):
        for (n, d), k in trials:
            X = abs(np.random.randn(n, d).astype(np.float32))
            X_gpu = torch.from_numpy(X).float().cuda()
            if submodlib_func is FeatureBasedFunction:
                # Submodlib normalizes data
                X_gpu = (X_gpu - X_gpu.amin(dim=0)) / (
                    X_gpu.amax(dim=0) - X_gpu.amin(dim=0)
                )
            out1 = run_submodlib(submodlib_func, X, k, submodlib_kw)
            out2 = run_gpu(triton_func, X_gpu, k, "LazyGreedyTriton", triton_kw)
            compare_results(submodlib=out1, triton=out2)


def test_lazy_greedy_apricot():
    np.random.seed(0)
    trials = [
        ((2, 10), 1),
        ((127, 10), 126),
        ((128, 10), 64),
    ]
    functions = [
        (FLF_Apricot, FacilityLocation),
        (FB_Apricot, FeatureBased),
        (GC_Apricot, GraphCut),
    ]
    kwargs = [
        ({"metric": "euclidean"}, {"metric": "apricot"}),
        ({"concave_func": "sqrt"}, {"concave_func": "sqrt"}),
        ({"metric": "euclidean"}, {"metric": "apricot"}),
    ]
    for (apricot_func, triton_func), (apricot_kw, triton_kw) in zip(functions, kwargs):
        for (n, d), k in trials:
            X = abs(np.random.randn(n, d).astype(np.float32))
            X_gpu = torch.from_numpy(X).float().cuda()
            out1 = run_apricot(apricot_func, X, k, apricot_kw)
            out2 = run_gpu(triton_func, X_gpu, k, "LazyGreedyTriton", triton_kw)
            compare_results(apricot=out1, triton=out2)
