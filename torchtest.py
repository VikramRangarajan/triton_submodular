import numpy as np
from submodlib.functions import FacilityLocationFunction
from typing import Literal
from src.opt_torch import FLF_GPU as FLF
from scipy.spatial.distance import pdist, squareform
from time import perf_counter
import torch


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


def time(f):
    def wrapper(*args, **kwargs):
        init_times = []
        greedy_times = []
        rewards = []
        for _ in range(3):
            f(*args, **kwargs)
        for _ in range(10):
            result, (init_time, greedy_time), reward = f(*args, **kwargs)
            rewards.append(result)
            init_times.append(init_time)
            greedy_times.append(greedy_time)
        mean_init = np.mean(init_times)
        mean_greedy = np.mean(greedy_times)
        mean_reward = np.mean(rewards)
        print(
            f"Reward: {mean_reward:.4f}, Time taken: {mean_init:.4f} init, {mean_greedy:.4f} greedy, {mean_init + mean_greedy:.4f} total"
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
    obj = FLF(X)
    synchronize()
    t2 = perf_counter()
    subset, _ = obj.maximize(subset_size, epsilon=0.1)
    synchronize()
    t3 = perf_counter()
    sim = obj.sim_matrix.cpu().numpy()
    reward = objective(sim, subset.cpu().numpy())
    return out, (t2 - t1, t3 - t2), reward


if __name__ == "__main__":
    N = 512
    D = 200
    k = 200
    X = torch.randn(N, D, device=device())
    out, r1 = run_submodlib(
        X.cpu().numpy(), k, "dense", "euclidean", optimizer="StochasticGreedy"
    )
    i1, v1 = [np.array(x) for x in zip(*out)]
    out2, r2 = run_custom(X, k, False)
    i2, v2 = [np.array(x) for x in zip(*out2)]

    np.sort(i1)
    np.sort(i2)

    print(f"Matching Indices: {100 * (i1 == i2).mean():.4f}%")
    print("All Match:", (i1 == i2).all())
    print("All Close:", np.allclose(v1, v2, atol=1e-5))
    relative_error = abs(r1 - r2) / r1
    print(f"Relative error: {relative_error:.4f}")
    assert relative_error < 1e-3
