import numpy as np
import torch
from apricot.functions import (
    FacilityLocationSelection as FLF_Apricot,
    FeatureBasedSelection as FB_Apricot,
    GraphCutSelection as GC_Apricot,
    MaxCoverageSelection as MC_Apricot,
)
from submodlib.functions import (
    FacilityLocationFunction,
    FeatureBasedFunction,
    GraphCutFunction,
    SetCoverFunction,
)
from collections import defaultdict
from submodlib_cpp import FeatureBased as CONCAVE_FNS  # ty: ignore[unresolved-import]
from benchmark_utils import device, generate_data, run_apricot, run_gpu, run_submodlib
import matplotlib.pyplot as plt

from triton_submodular.functions import (
    FacilityLocation,
    FeatureBased,
    GraphCut,
    MaxCoverage,
)

TRIALS = [
    ((2**i, 10), 2 ** (i - 1))
    for i in range(1, 11)  # 15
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


def benchmark_greedy_submodlib(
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
    out1, func1, times1 = run_submodlib(
        sml_func, sml_opt, sml_opt_kw, X, k, sml_kw, (n, d)
    )
    out2, func2, times2 = run_gpu(
        triton_func, X_gpu, k, triton_opt, triton_opt_kw, triton_kw
    )
    eval_1 = func2.evaluate(torch.from_numpy(out1[0]).to(device()))
    eval_2 = func2.evaluate(out2[0])
    assert torch.allclose(eval_1, eval_2, rtol=0.01)
    return times1, times2


data = defaultdict(lambda: defaultdict(list))

for inp in submodlib_inputs:
    times1, times2 = benchmark_greedy_submodlib(*inp)
    # print(times1, times2)
    fn_name = inp[3].__name__
    opt_name = inp[1]
    fn_name = f"{fn_name} {opt_name}"
    n = inp[-3]
    mean1 = np.mean(times1).item()
    mean2 = np.mean(times2).item()
    std1 = np.std(times1).item()
    std2 = np.std(times2).item()
    data[fn_name]["n"].append(n)
    data[fn_name]["submodlib_mean"].append(mean1)
    data[fn_name]["triton_mean"].append(mean2)
    data[fn_name]["submodlib_std"].append(std1)
    data[fn_name]["triton_std"].append(std2)

for fn_name, fn_data in data.items():
    from pprint import pprint
    pprint(fn_data)
    plt.figure()
    plt.errorbar(fn_data["n"], fn_data["submodlib_mean"], yerr=fn_data["submodlib_std"], label="submodlib")
    plt.errorbar(fn_data["n"], fn_data["triton_mean"], yerr=fn_data["triton_std"], label="triton")
    plt.xlabel("n")
    plt.ylabel("time (s)")
    plt.legend()
    plt.title(fn_name)
    plt.savefig(f"{fn_name}.png")

apricot_optimizers = [
    # ("naive", {}, "NaiveGreedyTriton", {}),
    # ("lazy", {}, "LazyGreedyTriton", {}),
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


def benchmark_greedy_apricot(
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
    out1, func1, times1 = run_apricot(apricot_func, X, k, apricot_kw)
    out2, func2, times2 = run_gpu(
        triton_func, X_gpu, k, triton_opt, triton_opt_kw, triton_kw
    )
    eval_1 = func2.evaluate(torch.from_numpy(out1[0]).to(device()))
    eval_2 = func2.evaluate(out2[0])
    assert torch.allclose(eval_1, eval_2, rtol=0.01)
    return times1, times2
