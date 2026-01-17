import argparse
from time import perf_counter

import numpy as np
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


def objective(similarity, subset):
    return np.sum(np.max(similarity[:, subset], axis=1))


def time(f):
    def wrapper(*args, **kwargs):
        init_times = []
        greedy_times = []
        rewards = []
        subsets = []
        for _ in range(3):
            f(*args, **kwargs)
        N = 10
        for _ in range(N):
            (subset, values), (init_time, greedy_time), reward = f(*args, **kwargs)
            rewards.append(reward)
            init_times.append(init_time)
            greedy_times.append(greedy_time)
            subsets.append(subset)

        for i in range(1, N):
            if not (subsets[0] == subsets[i]).all():
                print("NONDETERMINISM!!")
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

    print("\n--- Detailed Comparison (First 10) ---")
    print("Step | Ref Idx | CUDA Idx | Ref Gain     | CUDA Gain    | Match")
    print("-----------------------------------------------------------------")
    for i in range(min(10, len(i1))):
        match = "✅" if i1[i] == i2[i] else "❌"
        print(
            f"{i:4d} | {i1[i]:7d} | {i2[i]:8d} | {v1[i]:12.6f} | {v2[i]:12.6f} | {match}"
        )

    print("\n--- Summary ---")
    print(f"Matching Indices: {100 * (i1 == i2).float().mean().item():.4f}%")
    all_close_values = np.allclose(v1.cpu().numpy(), v2.cpu().numpy(), atol=atol)
    print(f"Marginal Gains All Close: {all_close_values}")

    # Find first divergence
    divergence_idx = (i1 != i2).nonzero(as_tuple=True)[0]
    if len(divergence_idx) > 0:
        d_idx = divergence_idx[0].item()
        print(
            f"First divergence at step {d_idx}: Ref picked {i1[d_idx]}, CUDA picked {i2[d_idx]}"
        )
    else:
        print("No divergence found in selected indices.")

    i1_set = set(i1.cpu().numpy().tolist())
    i2_set = set(i2.cpu().numpy().tolist())
    all_match_set = i1_set == i2_set
    print("Final Sets Match:", all_match_set)

    relative_error = abs(ref_reward - cuda_reward) / (abs(ref_reward) + 1e-8)
    print(f"Relative error of final objective: {relative_error:.6f}")
    assert all_match_set or relative_error < 1e-4


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    parser = argparse.ArgumentParser(description="Stochastic Greedy Test")
    parser.add_argument("-n", type=int, default=256)
    parser.add_argument("-k", type=int, default=32)
    parser.add_argument("-e", type=float, default=0.1)
    parser.add_argument("-d", type=int, default=10)
    args = parser.parse_args()

    N = args.n
    D = args.d
    k = args.k
    epsilon = args.e
    torch.manual_seed(42)
    np.random.seed(42)
    X = torch.randn(N, D, device=device(), dtype=torch.float32)

    print("Running reference (PyTorch) implementation...")
    ref_out, ref_reward = run_reference(X, k, epsilon)
    print("\nRunning CUDA implementation...")
    cuda_out, cuda_reward = run_cuda(X, k, epsilon)

    print("\nComparing results...")
    compare_results(ref_out, cuda_out, ref_reward, cuda_reward)
