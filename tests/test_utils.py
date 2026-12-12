from time import perf_counter

import numpy as np
import pandas as pd
import torch
from apricot.functions import MaxCoverageSelection as MC_Apricot
from submodlib.functions import FeatureBasedFunction, SetCoverFunction

from triton_submodular.functions import MaxCoverage
from triton_submodular.optimizers import OptimizerType


def time(f):
    def wrapper(*args, **kwargs):
        times = []
        subsets = []
        for _ in range(3):
            # Warmup and compilation overhead
            f(*args, **kwargs)
        N = 10
        for _ in range(N):
            synchronize()
            start_time = perf_counter()
            out, func = f(*args, **kwargs)
            synchronize()
            end_time = perf_counter()
            if isinstance(out, list) and isinstance(out[0], tuple):
                # Submodlib output
                subset, gains = zip(*out, strict=False)
                subset, gains = np.array(subset), np.array(gains)
            else:
                subset, gains = out
            if isinstance(subset, torch.Tensor):
                subset = subset.cpu().numpy()
            if isinstance(gains, torch.Tensor):
                gains = gains.cpu().numpy()
            times.append(end_time - start_time)
            subsets.append(subset)

        for i in range(1, N):
            assert (subsets[0] == subsets[i]).all(), "NONDETERMINISM!!!"
        mean_time = np.mean(times)
        print(f"{f.__name__} - Time taken: {mean_time:.4f} total")
        return (subset, gains), func

    return wrapper


def compare_results(atol=1e-2, rtol=1e-2, **reports: tuple[np.ndarray, np.ndarray]):
    col_names, outs = zip(*reports.items(), strict=False)
    indices_list, values_list = zip(*outs, strict=False)
    table = {}
    for col, idxs, vals in zip(col_names, indices_list, values_list, strict=False):
        table[f"{col}_idx"] = idxs
        table[f"{col}_vals"] = vals
    idx_cols = [f"{col}_idx" for col in col_names]
    val_cols = [f"{col}_vals" for col in col_names]
    table = pd.DataFrame(table)

    table["Matches"] = table[idx_cols].nunique(axis=1) == 1

    print("\n--- Detailed Comparison (First 10) ---")
    print(table.head(10))

    print("\n--- Summary ---")
    print(f"Matching Indices: {100 * table['Matches'].mean():.4f}%")

    # Find first divergence
    divergence_idx = table.loc[table["Matches"] == False]  # noqa
    if divergence_idx.shape[0] > 0:
        print("Divergence Found:")
        print(divergence_idx)
        min_div = divergence_idx[val_cols].min(axis=1)
        max_div = divergence_idx[val_cols].max(axis=1)
        good_aerr = abs(max_div - min_div) < atol
        good_rerr = (max_div == 0) | (1 - abs(min_div / max_div) < rtol)
        ok_rows = good_aerr & good_rerr
        if ok_rows.all():
            print("However, all values are within tolerance")
        else:
            print("Some values are outside tolerance")
            print(divergence_idx.loc[~ok_rows])
            raise AssertionError("Divergence Found")
    else:
        print("No divergence found in selected indices.")


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if torch.mps.is_available():
        torch.mps.synchronize()


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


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
    out = obj.maximize(budget=subset_size, optimizer=optimizer, show_progress=False, **opt_kwargs)
    return out, obj


@time
def run_apricot(function, X, subset_size, func_kwargs):
    obj = function(subset_size, **func_kwargs)
    out = obj.fit(X)
    return (out.ranking, out.gains), obj


@time
def run_gpu(function, X, subset_size, opt: OptimizerType, opt_kwargs, func_kwargs):
    func = function(X, **func_kwargs)
    out = func.maximize(subset_size, opt, **opt_kwargs)
    return out, func
