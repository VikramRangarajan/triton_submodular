from math import log

import torch
from ..stochastic_greedy import stochastic_greedy_cuda


# From src/opt_torch.py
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

    sample_size = int((n / budget) * -log(epsilon))
    sample_size = max(1, min(sample_size, n))
    gen = torch.Generator(device=sim_matrix.device).manual_seed(123)
    unif_numbers = (
        torch.empty((budget, n), device=device, dtype=sim_matrix.dtype)
        .uniform_(0.1, 1, generator=gen)
        .flip(1)
    )
    for i in range(budget):
        current_pool_size = n - i
        last_idx = current_pool_size - 1
        true_sample_size = min(sample_size, current_pool_size)
        _, perm = unif_numbers[i, :current_pool_size].topk(
            true_sample_size, sorted=False
        )
        candidates = all_indices[perm]
        cand_rows = sim_matrix[candidates]
        delta = torch.clamp(cand_rows - current_max_sims[None], min=0)
        gains = torch.sum(delta, dim=1)
        best_gain, best_arg_idx = gains.max(0, keepdim=True)
        best_global_idx = candidates[best_arg_idx]

        greedy_indices[i : i + 1] = best_global_idx
        greedy_rewards[i : i + 1] = best_gain

        current_max_sims = torch.max(current_max_sims, sim_matrix[best_global_idx][0])

        pos_in_pool = perm[best_arg_idx]
        all_indices.scatter_(0, pos_in_pool, all_indices[last_idx].clone())

    return greedy_indices, greedy_rewards


class StochasticGreedy:
    def __init__(self, function, epsilon: float = 0.1):
        self.function = function
        self.epsilon = epsilon

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        sim_matrix = self.function.get_similarity_matrix()
        return stochastic_greedy(sim_matrix, budget, self.epsilon)


class StochasticGreedyTriton:
    def __init__(self, function, epsilon: float = 0.1):
        self.function = function
        self.epsilon = epsilon

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        sim_matrix = self.function.get_similarity_matrix()
        # NOTE: The triton kernel for stochastic greedy has not been refactored yet.
        return stochastic_greedy_cuda(sim_matrix, budget, self.epsilon)
