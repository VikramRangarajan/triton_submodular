import numpy as np
import torch
import pandas as pd
from time import perf_counter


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
                subset, gains = zip(*out)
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
    col_names, outs = zip(*reports.items())
    indices_list, values_list = zip(*outs)
    table = {}
    for col, idxs, vals in zip(col_names, indices_list, values_list):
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
