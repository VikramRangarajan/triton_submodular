from math import log
import torch


class FLF_GPU:
    def __init__(self, data: torch.Tensor, optimizer="StochasticGreedy"):
        # data = data.cpu()  # THIS LINE SPEEDS EVERYTHING UP GREATLY
        self.device = data.device
        self.n, self.d = data.shape
        dist_matrix = torch.cdist(data, data, p=2)
        gamma = 1.0 / self.d
        self.sim_matrix = torch.exp(-gamma * dist_matrix)
        self.optimizer = optimizer

    def maximize(self, budget: int, epsilon: float = 0.1):
        if self.optimizer == "StochasticGreedy":
            return stochastic_greedy(self.sim_matrix, budget, epsilon)
        elif self.optimizer == "LazyGreedy":
            return lazy_greedy(self.sim_matrix, budget)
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
        best_gain, best_arg_idx = gains.max(0)
        best_global_idx = candidates[best_arg_idx]

        # --- 4. Update State (GPU) ---
        greedy_indices[i] = best_global_idx
        greedy_rewards[i] = best_gain

        # Update the max similarity vector
        # We compare the current max vector with the newly selected row
        current_max_sims = torch.max(current_max_sims, sim_matrix[best_global_idx])

        # Remove selected from pool
        pos_in_pool = perm[best_arg_idx]
        all_indices[pos_in_pool] = all_indices[last_idx]

    return greedy_indices, greedy_rewards


def lazy_greedy(
    sim_matrix: torch.Tensor, budget: float
) -> tuple[torch.Tensor, torch.Tensor]:
    import heapq

    n = sim_matrix.shape[0]
    current_max_sims = torch.zeros(n).to(sim_matrix)
    greedy_indices = []
    greedy_rewards = []
    greedy_set: set[int] = set()
    rem_budget: float = budget
    max_heap: list[tuple[float, int]] = []
    for elem in range(n):
        heapq.heappush(
            max_heap,
            (-(sim_matrix[elem] - current_max_sims).relu_().sum().item(), elem),
        )

    while rem_budget > 0:
        current_max = heapq.heappop(max_heap)
        current_max = (-current_max[0], current_max[1])
        cur_max_gain, cur_max_idx = current_max
        new_max_bound: float = (
            0
            if cur_max_idx in greedy_set
            else -((sim_matrix[cur_max_idx] - current_max_sims).relu_().sum()).item()
        )

        if new_max_bound >= -max_heap[0][0]:
            if cur_max_idx not in greedy_set:
                current_max_sims = torch.maximum(
                    current_max_sims, sim_matrix[cur_max_idx]
                )
            greedy_set.add(cur_max_idx)

            greedy_indices.append(cur_max_idx)
            greedy_rewards.append(new_max_bound)
            rem_budget -= 1
        else:
            heapq.heappush(max_heap, (-new_max_bound, cur_max_idx))
    return torch.tensor(greedy_indices), torch.tensor(greedy_rewards)
