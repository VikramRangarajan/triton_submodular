from math import log
from typing import Literal

import torch

from .lazy_greedy import lazy_greedy_cuda
from .stochastic_greedy import stochastic_greedy_cuda

OptimizerType = Literal[
    "StochasticGreedy", "StochasticGreedyTriton", "LazyGreedy", "LazyGreedyTriton"
]


class FLF_GPU:
    def __init__(
        self,
        data: torch.Tensor,
        optimizer: OptimizerType = "StochasticGreedy",
        sim_matrix: Literal["submodlib", "apricot"] = "submodlib",
    ):
        self.device = data.device
        self.n, self.d = data.shape
        dist_matrix = torch.cdist(data, data, p=2)
        if sim_matrix == "submodlib":
            gamma = 1.0 / self.d
            self.sim_matrix = torch.exp(-gamma * dist_matrix)
        else:
            dist_matrix.square_()
            self.sim_matrix = dist_matrix.max() - dist_matrix
        self.optimizer: OptimizerType = optimizer

    def maximize(self, budget: int, epsilon: float = 0.1):
        if self.optimizer == "StochasticGreedy":
            return stochastic_greedy(self.sim_matrix, budget, epsilon)
        elif self.optimizer == "StochasticGreedyTriton":
            return stochastic_greedy_cuda(self.sim_matrix, budget, epsilon)
        elif self.optimizer == "LazyGreedy":
            return lazy_greedy(self.sim_matrix, budget)
        elif self.optimizer == "LazyGreedyTriton":
            return lazy_greedy_cuda(self.sim_matrix, budget)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")


def stochastic_greedy(
    sim_matrix: torch.Tensor, budget: int, epsilon: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    budget: Number of items to select.
    epsilon: Error tolerance parameter. determines sample size.
             Smaller epsilon = larger sample size = closer to optimal but slower.
    """
    n = sim_matrix.shape[0]
    device = sim_matrix.device
    current_max_sims = torch.zeros(n, dtype=sim_matrix.dtype, device=device)
    greedy_indices = torch.empty(budget, device=device, dtype=torch.long)
    greedy_rewards = torch.empty(budget, device=device, dtype=sim_matrix.dtype)
    all_indices = torch.arange(n, device=device, dtype=torch.long)

    # Calculate sample size for Stochastic Greedy
    # Formula: (N / K) * log(1 / epsilon)
    # We clip it between 1 and N
    sample_size = int((n / budget) * -log(epsilon))
    sample_size = max(1, min(sample_size, n))
    gen = torch.Generator(device=sim_matrix.device).manual_seed(123)
    unif_numbers = (
        torch.empty((budget, n), device=device, dtype=sim_matrix.dtype)
        .uniform_(0.1, 1, generator=gen)
        .flip(1)  # So that we match up with the triton kernel (not necessary)
    )
    for i in range(budget):
        # --- 1. Random Sampling (GPU) ---
        current_pool_size = n - i
        last_idx = current_pool_size - 1
        true_sample_size = min(sample_size, current_pool_size)
        _, perm = unif_numbers[i, :current_pool_size].topk(
            true_sample_size, sorted=False
        )
        candidates = all_indices[perm]

        # --- 2. Batch Gain Calculation (GPU) ---
        # Extract rows corresponding to candidates
        # Shape: (Sample_Size, N)
        cand_rows = sim_matrix[candidates]

        # Calculate Marginal Gains in Parallel
        # Gain(e) = sum( max(sim_matrix[e] - current_max_sims, 0) )
        # We broadcast current_max_sims (1, N) across cand_rows (S, N)

        # delta shape: (Sample_Size, N)
        delta = torch.clamp(cand_rows - current_max_sims[None], min=0)

        # gains shape: (Sample_Size,)
        gains = torch.sum(delta, dim=1)

        # --- 3. Selection (GPU) ---
        best_gain, best_arg_idx = gains.max(
            0, keepdim=True
        )  # keepdim=True to prevent d2h
        best_global_idx = candidates[best_arg_idx]

        # --- 4. Update State (GPU) ---
        greedy_indices[i : i + 1] = best_global_idx  # slice to prevent d2h
        greedy_rewards[i : i + 1] = best_gain

        # Update the max similarity vector
        # We compare the current max vector with the newly selected row
        current_max_sims = torch.max(current_max_sims, sim_matrix[best_global_idx][0])

        # Remove selected from pool
        pos_in_pool = perm[best_arg_idx]
        all_indices.scatter_(0, pos_in_pool, all_indices[last_idx].clone())

    return greedy_indices, greedy_rewards


def lazy_greedy(
    sim_matrix: torch.Tensor, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n = sim_matrix.shape[0]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    greedy_indices = torch.zeros(budget, dtype=torch.long, device=dev)
    greedy_rewards = torch.zeros(budget, dtype=dt, device=dev)
    greedy_set = torch.ones(n, dtype=dt, device=dev)  # 0 if in set, 1 if not
    max_heap: torch.Tensor = sim_matrix.relu().sum(axis=1)
    neg_inf = torch.tensor(-torch.inf, device=dev, dtype=dt)

    idx = 0
    while budget > 0:
        cur_max_idx = max_heap.argmax(keepdim=True)  # keepdim=True to prevent d2h
        max_heap[cur_max_idx] = neg_inf  # neg_inf on gpu to prevent h2d
        new_max_bound: float = (
            greedy_set[cur_max_idx]
            * (sim_matrix[cur_max_idx] - current_max_sims).relu_().sum()
        )

        if (new_max_bound >= max_heap.max()).item():  # getting rid of d2h is hard here
            in_greedy_set = greedy_set[cur_max_idx]
            current_max_sims = (
                1 - in_greedy_set
            ) * current_max_sims + in_greedy_set * torch.maximum(
                current_max_sims, sim_matrix[cur_max_idx]
            )
            greedy_set[cur_max_idx] = 0.0

            greedy_indices[idx] = cur_max_idx
            greedy_rewards[idx] = new_max_bound
            idx += 1
            budget -= 1
        else:
            max_heap[cur_max_idx] = new_max_bound
    return greedy_indices, greedy_rewards
