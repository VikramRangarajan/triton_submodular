import triton
import triton.language as tl
import torch
from math import log

@triton.jit
def fused_stochastic_greedy_triton(
    sim_matrix_ptr,       # pointer to [n, n]
    current_max_sims_ptr, # pointer to [n]
    indices_ptr,          # pointer to [n], arange
    out_indices_ptr,      # pointer to [budget]
    rewards_out_ptr,      # pointer to [budget]
    # candidates_ptr,       # pointer to [sample_size], temp
    gains_ptr,            # pointer to [sample_size], temp
    n: tl.constexpr,
    sample_size: tl.constexpr,
    budget: tl.constexpr
):
    candidates_ptr = indices_ptr
    # Single-threaded version for testing
    n_range = tl.arange(0, triton.next_power_of_2(n))
    s_range = tl.arange(0, triton.next_power_of_2(sample_size))
    for i in range(budget):
        # Calculate marginal gains for every element in sample
        for j in range(sample_size):
            cand = tl.load(candidates_ptr + j) # Get candidate index, 0<cand<n
            sim_vec = tl.load((sim_matrix_ptr + cand * n) + n_range, mask=n_range < n)
            cur_max_sims_vec = tl.load(current_max_sims_ptr + n_range, mask=n_range < n)
            gain = tl.sum(tl.maximum(sim_vec - cur_max_sims_vec, 0.0), axis=0)
            tl.store(gains_ptr + j, gain)

        # Get the element which gave the best gains
        gains_vec = tl.load(gains_ptr + s_range, mask=s_range < sample_size)
        best = tl.argmax(gains_vec, axis=0)
        global_best = tl.load(candidates_ptr + best)

        # Store the reward and index of best element
        tl.store(out_indices_ptr + i, global_best)
        reward = tl.load(gains_ptr + best)
        tl.store(rewards_out_ptr + i, reward)

        # Update the current max similarity vector
        cur_max_sims_vec = tl.load(current_max_sims_ptr + n_range, mask=n_range < n)
        best_sim_vec = tl.load((sim_matrix_ptr + global_best * n) + n_range, mask=n_range < n)
        new_max_sims = tl.maximum(cur_max_sims_vec, best_sim_vec)
        tl.store(current_max_sims_ptr + n_range, new_max_sims, mask=n_range < n)

        # Remove best from selection pool by swapping it with last element
        last_idx = n - i - 1
        last_ind = tl.load(indices_ptr + last_idx)
        tl.store(indices_ptr + global_best, last_ind)

def stochastic_greedy_cuda(sim_matrix: torch.Tensor, budget: int, epsilon: float = 0.1):
    n = sim_matrix.shape[0]
    fn = fused_stochastic_greedy_triton[(1,)]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    indices = torch.arange(n, device=dev, dtype=torch.long)
    out_indices = torch.empty(budget, device=dev, dtype=torch.long)
    rewards_out = torch.empty(budget, device=dev, dtype=dt)
    # candidates = torch.zeros(budget, device=dev, dtype=torch.long)
    sample_size = int((n / budget) * -log(epsilon))
    gains = torch.empty(sample_size, device=dev, dtype=dt)
    fn(sim_matrix, current_max_sims, indices, out_indices, rewards_out, gains, n, sample_size, budget)
    return out_indices, rewards_out
