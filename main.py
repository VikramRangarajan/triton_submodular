import numpy as np
from submodlib.functions import FacilityLocationFunction
from typing import Literal
from src.optimize import lazy_greedy_optimize, FLF, lgo
from scipy.spatial.distance import pdist, squareform
from time import perf_counter


def time(f):
    def wrapper(*args, **kwargs):
        times = []
        for _ in range(1):
            start = perf_counter()
            result = f(*args, **kwargs)
            end = perf_counter()
            times.append(end - start)
        print(f"Time taken: {np.mean(times):.4f} seconds")
        return result

    return wrapper


@time
def run_submodlib(
    X,
    subset_size: int,
    mode: Literal["dense", "sparse", "clustered"],
    metric: Literal["euclidean", "cosine"],
    optimizer: Literal[
        "NaiveGreedy", "StochasticGreedy", "LazyGreedy", "LazierThanLazyGreedy"
    ],
    num_neighbors=None,
):
    start = perf_counter()
    obj = FacilityLocationFunction(
        n=X.shape[0], data=X, mode=mode, metric=metric, num_neighbors=num_neighbors
    )
    print("Init:", perf_counter() - start)
    out = obj.maximize(
        budget=subset_size,
        optimizer=optimizer,
        stopIfZeroGain=False,
        stopIfNegativeGain=False,
        show_progress=False,
    )
    return out


@time
def run_custom(
    X,
    subset_size: int,
    fast: bool,
):
    if not fast:
        start = perf_counter()
        obj = FLF(X)
        print("Init:", perf_counter() - start)
    if fast:
        start = perf_counter()
        dist_matrix = pdist(X, "euclidean")

        # Calculate Euclidean similarity as per C++ implementation
        gamma = 1 / X.shape[1]
        similarity_matrix = squareform(np.exp(-gamma * dist_matrix))
        np.fill_diagonal(similarity_matrix, 1.0)
        print("Init:", perf_counter() - start)
        out = lgo(similarity_matrix, budget=subset_size)
    else:
        out = obj.maximize(subset_size)
    return out


if __name__ == "__main__":
    N = 10000
    D = 20
    X = np.random.randn(N, D)
    out = run_submodlib(X, 100, "dense", "euclidean", optimizer="StochasticGreedy")
    i1, v1 = [np.array(x) for x in zip(*out)]
    out2 = run_custom(X, 100, False)
    i2, v2 = [np.array(x) for x in zip(*out2)]
    out3 = run_custom(X, 100, True)
    i3, v3 = [np.array(x) for x in zip(*out3)]
    # breakpoint()
    assert (
        ((i1 == i2) & (i2 == i3)).all()
        and np.allclose(v1, v2, atol=1e-5)
        and np.allclose(v2, v3, atol=1e-5)
    )
