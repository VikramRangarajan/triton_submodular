import numpy as np
from submodlib.functions import FacilityLocationFunction
from typing import Literal
from src.optimize import lazy_greedy_optimize, FLF, lgo
from scipy.spatial.distance import pdist, squareform
from time import perf_counter


def time(f):
    def wrapper(*args, **kwargs):
        init_times = []
        greedy_times = []
        for _ in range(10):
            result, (init_time, greedy_time), reward = f(*args, **kwargs)
            init_times.append(init_time)
            greedy_times.append(greedy_time)
        mean_init = np.mean(init_times)
        mean_greedy = np.mean(greedy_times)
        print(
            f"Reward: {reward:.4f}, Time taken: {mean_init:.4f} init, {mean_greedy:.4f} greedy, {mean_init + mean_greedy:.4f} total"
        )
        return result, reward

    return wrapper


def objective(similarity, subset):
    return np.sum(np.max(similarity[:, subset], axis=1))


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
    t1 = perf_counter()
    obj = FacilityLocationFunction(
        n=X.shape[0], data=X, mode=mode, metric=metric, num_neighbors=num_neighbors
    )
    t2 = perf_counter()
    out = obj.maximize(
        budget=subset_size,
        optimizer=optimizer,
        stopIfZeroGain=False,
        stopIfNegativeGain=False,
        show_progress=False,
    )
    t3 = perf_counter()
    subset, _ = [np.array(x) for x in zip(*out)]
    reward = objective(obj.sijs, subset)
    return out, (t2 - t1, t3 - t2), reward


@time
def run_custom(
    X,
    subset_size: int,
    fast: bool,
):
    t1 = perf_counter()
    if fast:
        dist_matrix = pdist(X, "euclidean")

        # Calculate Euclidean similarity as per C++ implementation
        gamma = 1 / X.shape[1]
        similarity_matrix = squareform(np.exp(-gamma * dist_matrix))
        np.fill_diagonal(similarity_matrix, 1.0)
        t2 = perf_counter()
        out = lgo(similarity_matrix, budget=subset_size)
        t3 = perf_counter()
        sim = similarity_matrix
    else:
        obj = FLF(X)
        t2 = perf_counter()
        out = obj.maximize(subset_size)
        t3 = perf_counter()
        sim = obj.similarity_matrix
    subset, _ = [np.array(x) for x in zip(*out)]
    reward = objective(sim, subset)
    return out, (t2 - t1, t3 - t2), reward


if __name__ == "__main__":
    N = 1000
    D = 20
    k = 100
    X = np.random.randn(N, D)
    out, r1 = run_submodlib(X, k, "dense", "euclidean", optimizer="LazyGreedy")
    i1, v1 = [np.array(x) for x in zip(*out)]
    out2, r2 = run_custom(X, k, False)
    i2, v2 = [np.array(x) for x in zip(*out2)]
    # out3 = run_custom(X, k, True)
    # i3, v3 = [np.array(x) for x in zip(*out3)]

    np.sort(i1)
    np.sort(i2)
    # np.sort(i3)

    print(f"Matching Indices: {100 * (i1 == i2).mean():.4f}%")
    print("All Match:", (i1 == i2).all())
    print("All Close:", np.allclose(v1, v2, atol=1e-5))
    relative_error = abs(r1 - r2) / r1
    print(f"Relative error: {relative_error:.4f}")
    assert relative_error < 1e-4
    # print("Matching Indices:", ((i1 == i2).mean() + (i2 == i3).mean()) / 2)
    # print("All Match:", ((i1 == i2) & (i2 == i3)).all())
    # print(np.allclose(v1, v2, atol=1e-5), np.allclose(v2, v3, atol=1e-5))

    # assert (
    #     ((i1 == i2) & (i2 == i3)).all()
    #     and np.allclose(v1, v2, atol=1e-5)
    #     and np.allclose(v2, v3, atol=1e-5)
    # )
