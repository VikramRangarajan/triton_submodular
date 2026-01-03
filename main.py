import numpy as np
from submodlib.functions import FacilityLocationFunction
from typing import Literal
from src.optimize import lazy_greedy_optimize, FLF, lgo
from scipy.spatial.distance import pdist, squareform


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
    print("Initializing")
    obj = FacilityLocationFunction(
        n=X.shape[0], data=X, mode=mode, metric=metric, num_neighbors=num_neighbors
    )
    out = obj.maximize(
        budget=subset_size,
        optimizer=optimizer,
        stopIfZeroGain=False,
        stopIfNegativeGain=False,
    )
    return out


def run_custom(
    X,
    subset_size: int,
    mode: Literal["dense", "sparse", "clustered"],
    metric: Literal["euclidean", "cosine"],
    num_neighbors=None,
):
    print("Initializing")
    # obj = FLF(X)
    print("Maximizing")
    dist_matrix = pdist(X, "euclidean")

    # Calculate Euclidean similarity as per C++ implementation
    gamma = 1 / X.shape[1]
    similarity_matrix = squareform(np.exp(-gamma * dist_matrix))
    np.fill_diagonal(similarity_matrix, 1.0)
    out = lgo(similarity_matrix, budget=subset_size)
    return out


if __name__ == "__main__":
    N = 10000
    D = 20
    X = np.random.randn(N, D)
    out = run_submodlib(X, 100, "dense", "euclidean", optimizer="LazyGreedy")
    i1, v1 = [np.array(x) for x in zip(*out)]
    out2 = run_custom(X, 100, "dense", "euclidean")
    i2, v2 = [np.array(x) for x in zip(*out2)]
    assert (i1 == i2).all() and np.allclose(v1, v2)
