import numpy as np
from submodlib.functions import FacilityLocationFunction
from typing import Literal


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
    print("Maximizing")
    out = obj.maximize(
        budget=subset_size,
        optimizer=optimizer,
        stopIfZeroGain=False,
        stopIfNegativeGain=False,
    )
    return out


if __name__ == "__main__":
    N = 10000
    D = 20
    X = np.random.randn(N, D)
    out = run_submodlib(X, 1000, "dense", "euclidean", optimizer="LazyGreedy")
    indices1, values1 = [np.array(x) for x in zip(*out)]
    # out = run_submodlib(X, 1000, "dense", "euclidean", optimizer="LazyGreedy")
    # indices2, values2 = [np.array(x) for x in zip(*out)]
    breakpoint()
