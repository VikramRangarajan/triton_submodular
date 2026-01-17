import triton
import triton.language as tl
import torch
from math import log


@triton.jit
def fused_stochastic_greedy_triton(
    sim_matrix_ptr: tl.pointer_type,  # pointer to [n, n]
    current_max_sims_ptr: tl.pointer_type,  # pointer to [n]
    indices_ptr: tl.pointer_type,  # pointer to [n], arange
    out_indices_ptr: tl.pointer_type,  # pointer to [budget]
    rewards_out_ptr: tl.pointer_type,  # pointer to [budget]
    samples_ptr: tl.pointer_type,  # pointer to [budget, sample_size], temp
    gains_ptr: tl.pointer_type,  # pointer to [sample_size], temp
    n: tl.constexpr,
    sample_size: tl.constexpr,
    budget: tl.constexpr,
):
    # Single-threaded version for testing
    n_range = tl.arange(0, triton.next_power_of_2(n))
    s_range = tl.arange(0, triton.next_power_of_2(sample_size))
    for i in range(budget):
        current_pool_size = n - i
        last_idx = current_pool_size - 1
        # Calculate marginal gains for every element in sample
        cur_max_sims_vec = tl.load(current_max_sims_ptr + n_range, mask=n_range < n)
        true_sample_size = min(sample_size, current_pool_size)
        for j in range(true_sample_size):
            pos_in_pool = tl.load(samples_ptr + i * sample_size + j)
            val_global = tl.load(indices_ptr + pos_in_pool)
            sim_vec = tl.load(
                (sim_matrix_ptr + val_global * n) + n_range, mask=n_range < n
            )
            gain = tl.sum(
                tl.maximum(sim_vec - cur_max_sims_vec, 0.0),
                axis=0,
                dtype=tl.float64,
            )
            tl.store(gains_ptr + j, gain)

        # Get the element which gave the best gains
        gains_vec = tl.load(gains_ptr + s_range, mask=s_range < true_sample_size)
        gains_vec = tl.where(s_range < true_sample_size, gains_vec, -float("inf"))
        best = tl.argmax(gains_vec, axis=0)
        global_best_idx = tl.load(samples_ptr + i * sample_size + best)
        global_best = tl.load(indices_ptr + global_best_idx)

        # Store the reward and index of best element
        tl.store(out_indices_ptr + i, global_best)
        reward = tl.load(gains_ptr + best)
        tl.store(rewards_out_ptr + i, reward)

        # Update the current max similarity vector
        best_sim_vec = tl.load(
            (sim_matrix_ptr + global_best * n) + n_range, mask=n_range < n
        )
        new_max_sims = tl.maximum(cur_max_sims_vec, best_sim_vec)
        tl.store(current_max_sims_ptr + n_range, new_max_sims, mask=n_range < n)

        # Remove best from selection pool by overwriting it with last element
        last_ind = tl.load(indices_ptr + last_idx)
        tl.store(indices_ptr + global_best_idx, last_ind)


def stochastic_greedy_cuda(sim_matrix: torch.Tensor, budget: int, epsilon: float = 0.1):
    n = sim_matrix.shape[0]
    fn = fused_stochastic_greedy_triton[(1,)]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    indices = torch.arange(n, device=dev, dtype=torch.long)
    out_indices = torch.empty(budget, device=dev, dtype=torch.long)
    rewards_out = torch.empty(budget, device=dev, dtype=dt)
    sample_size = int((n / budget) * -log(epsilon))
    sample_size = max(1, min(sample_size, n))
    gains = torch.empty(sample_size, device=dev, dtype=dt)
    gen = torch.Generator(device=sim_matrix.device).manual_seed(123)
    samples = []
    for i in range(budget):
        # Precompute samples without replacement
        current_pool_size = n - i
        perm = torch.randperm(current_pool_size, device=dev, generator=gen)[
            : min(sample_size, current_pool_size)
        ]
        # Padding ensures a crash if there's an indexing error
        padding = torch.full(
            (sample_size - perm.shape[0],),
            torch.iinfo(perm.dtype).max,
            device=dev,
            dtype=perm.dtype,
        )
        samples.append(torch.cat([perm, padding]))
    samples = torch.stack(samples)
    fn(
        sim_matrix,
        current_max_sims,
        indices,
        out_indices,
        rewards_out,
        samples,
        gains,
        n,
        sample_size,
        budget,
    )
    return out_indices, rewards_out
