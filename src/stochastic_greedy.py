from math import log

import torch
import triton
import triton.language as tl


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
    BLOCK_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    n_range = tl.arange(0, BLOCK_N)
    s_range = tl.arange(0, BLOCK_S)

    for i in range(budget):
        current_pool_size = n - i
        true_sample_size = tl.minimum(sample_size, current_pool_size)
        # Compute gains for all samples (vector)
        for s_off in range(0, sample_size, BLOCK_S):
            j = s_off + s_range
            j_mask = j < true_sample_size

            pos_in_pool = tl.load(samples_ptr + i * sample_size + j, mask=j_mask)
            val_global = tl.load(indices_ptr + pos_in_pool, mask=j_mask)

            acc = tl.zeros([BLOCK_S], dtype=tl.float32)

            # reduction over n
            for n_off in range(0, n, BLOCK_N):
                offs = n_off + n_range
                n_mask = offs < n

                cur_max = tl.load(current_max_sims_ptr + offs, mask=n_mask)

                # Get chosen rows from sim matrix using tensor indexing
                sim = tl.load(
                    sim_matrix_ptr + val_global[:, None] * n + offs[None, :],
                    mask=j_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )

                acc += tl.sum(tl.maximum(sim - cur_max[None, :], 0.0), axis=1)

            tl.store(gains_ptr + j, acc, mask=j_mask)

        # Argmax over gains (vector reduction)
        best_gain = -float("inf")
        best_j = 0

        for s_off in range(0, sample_size, BLOCK_S):
            j = s_off + s_range
            mask = j < true_sample_size

            gains_vec = tl.load(
                gains_ptr + j,
                mask=mask,
                other=-float("inf"),
            )

            block_best_gain = tl.max(gains_vec, axis=0)
            is_best = gains_vec == block_best_gain
            block_best_j = tl.sum(tl.where(is_best, j, 0), axis=0)
            update = block_best_gain > best_gain
            best_gain = tl.where(update, block_best_gain, best_gain)
            best_j = tl.where(update, block_best_j, best_j)

        global_best_idx = tl.load(samples_ptr + i * sample_size + best_j)
        global_best = tl.load(indices_ptr + global_best_idx)
        reward = best_gain

        # Update current_max_sims
        for n_off in range(0, n, BLOCK_N):
            offs = n_off + n_range
            mask = offs < n

            cur = tl.load(current_max_sims_ptr + offs, mask=mask)
            best_sim = tl.load(
                sim_matrix_ptr + global_best * n + offs,
                mask=mask,
            )
            tl.store(
                current_max_sims_ptr + offs,
                tl.maximum(cur, best_sim),
                mask=mask,
            )
        tl.store(out_indices_ptr + i, global_best)
        tl.store(rewards_out_ptr + i, reward)

        last_idx = current_pool_size - 1
        last_ind = tl.load(indices_ptr + last_idx)
        tl.store(indices_ptr + global_best_idx, last_ind)


def stochastic_greedy_cuda(sim_matrix: torch.Tensor, budget: int, epsilon: float = 0.1):
    n = sim_matrix.shape[0]
    fn = fused_stochastic_greedy_triton[(1,)]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    indices = torch.arange(n, device=dev, dtype=torch.long)
    out_indices = torch.zeros(budget, device=dev, dtype=torch.long)
    rewards_out = torch.zeros(budget, device=dev, dtype=dt)
    sample_size = int((n / budget) * -log(epsilon))
    sample_size = max(1, min(sample_size, n))
    gains = torch.zeros(sample_size, device=dev, dtype=dt)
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
        32,
        16,
    )
    return out_indices, rewards_out
