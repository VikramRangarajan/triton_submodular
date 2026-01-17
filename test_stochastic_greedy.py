import torch
import numpy as np
from time import perf_counter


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


def objective(similarity, subset):
    return np.sum(np.max(similarity[:, subset], axis=1))


def time(f):
    def wrapper(*args, **kwargs):
        init_times = []
        greedy_times = []
        rewards = []
        for _ in range(3):
            f(*args, **kwargs)
        for _ in range(10):
            (subset, values), (init_time, greedy_time), reward = f(*args, **kwargs)
            rewards.append(reward)
            init_times.append(init_time)
            greedy_times.append(greedy_time)
        mean_init = np.mean(init_times)
        mean_greedy = np.mean(greedy_times)
        mean_reward = np.mean(rewards)
        print(
            f"Reward: {mean_reward:.4f}, Time taken: {mean_init:.4f} init, {mean_greedy:.4f} greedy, {mean_init + mean_greedy:.4f} total"
        )
        return (subset, values), reward

    return wrapper


@time
def run_cuda(X, subset_size: int, epsilon: float = 0.1):
    from src.stochastic_greedy import stochastic_greedy_cuda

    t1 = perf_counter()
    data = X.cpu()  # match reference
    sim_matrix = torch.exp(-1.0 / data.shape[1] * torch.cdist(data, data, p=2))
    synchronize()
    t2 = perf_counter()
    out = stochastic_greedy_cuda(sim_matrix.to(device()), subset_size, epsilon)
    synchronize()
    t3 = perf_counter()
    sim = sim_matrix.cpu().numpy()
    reward = objective(sim, out[0].cpu().numpy())
    return out, (t2 - t1, t3 - t2), reward


@time
def run_reference(X, subset_size: int, epsilon: float = 0.1):
    from src.opt_torch import stochastic_greedy

    t1 = perf_counter()
    data = X.cpu()
    sim_matrix = torch.exp(-1.0 / data.shape[1] * torch.cdist(data, data, p=2))
    synchronize()
    t2 = perf_counter()
    out = stochastic_greedy(sim_matrix.to(device()), subset_size, epsilon)
    synchronize()
    t3 = perf_counter()
    sim = sim_matrix.cpu().numpy()
    reward = objective(sim, out[0].cpu().numpy())
    return out, (t2 - t1, t3 - t2), reward


def compare_results(ref_out, cuda_out, ref_reward, cuda_reward, atol=1e-5):
    i1, v1 = ref_out
    i2, v2 = cuda_out
    print((i1 == i2).float().mean())
    i1 = set(i1.cpu().numpy().tolist())
    i2 = set(i2.cpu().numpy().tolist())
    print(f"Matching Indices: {100 * len(i1 & i2) / len(i1):.4f}%")
    all_match = i1 == i2
    print("All Match:", all_match)
    print("All Close:", np.allclose(v1.cpu().numpy(), v2.cpu().numpy(), atol=atol))
    relative_error = abs(ref_reward - cuda_reward) / (abs(ref_reward) + 1e-8)
    print(f"Relative error: {relative_error:.6f}")
    assert all_match or relative_error < 1e-4


if __name__ == "__main__":
    N = 2048
    D = 10
    k = 2047
    epsilon = 0.1
    torch.manual_seed(42)
    np.random.seed(42)
    X = torch.randn(N, D, device=device()) * 10000


    print("Running reference (PyTorch) implementation...")
    ref_out, ref_reward = run_reference(X, k, epsilon)
    print("\nRunning CUDA implementation...")
    cuda_out, cuda_reward = run_cuda(X, k, epsilon)

    print("\nComparing results...")
    compare_results(ref_out, cuda_out, ref_reward, cuda_reward)
