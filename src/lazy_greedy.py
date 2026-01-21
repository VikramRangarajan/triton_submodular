import torch
import triton
import triton.language as tl


@triton.jit
def fused_lazy_greedy_triton(
    sim_matrix_ptr: tl.pointer_type,  # pointer to [n, n]
    max_heap_ptr: tl.pointer_type,  # pointer to [n]
    greedy_set_ptr: tl.pointer_type,  # pointer to [n]
    current_max_sims_ptr: tl.pointer_type,  # pointer to [n]
    out_indices_ptr: tl.pointer_type,  # pointer to [budget]
    rewards_out_ptr: tl.pointer_type,  # pointer to [budget]
    n: tl.constexpr,
    budget: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    n_range = tl.arange(0, BLOCK_N)
    idx = 0
    remaining_budget = budget
    while remaining_budget > 0:
        tl.device_print("remaining budget:", remaining_budget)
        # First, do a blocked argmax over the max heap
        cur_max = -float("inf")
        cur_max_idx = torch.iinfo(torch.long).max  # will crash on memory error
        for n_off in range(0, n, BLOCK_N):
            n_idx = n_range + n_off
            n_mask = n_idx < n
            heap_block = tl.load(max_heap_ptr + n_idx, mask=n_mask)
            cur_max_block, cur_max_idx_block = tl.max(heap_block, axis=0, return_indices=True)
            cur_max_idx_block += n_off
            update = cur_max_block > cur_max
            cur_max = tl.where(update, cur_max_block, cur_max)
            cur_max_idx = tl.where(update, cur_max_idx_block, cur_max_idx)

        tl.store(max_heap_ptr + cur_max_idx, -float("inf"))

        new_max_bound = 0.0
        for n_off in range(0, n, BLOCK_N):
            n_idx = n_range + n_off
            n_mask = n_idx < n
            sim_block = tl.load(sim_matrix_ptr + cur_max_idx * n + n_idx, mask=n_mask)
            cur_max_sims_block = tl.load(current_max_sims_ptr + n_idx, mask=n_mask)
            new_max_bound += tl.sum(
                tl.maximum(sim_block - cur_max_sims_block, 0.0), axis=0
            )
        new_max_bound *= tl.load(greedy_set_ptr + cur_max_idx)

        # Recalculate the max. It may be possible to keep track of the top 2 max values in max_heap
        # in the argmax loop
        cur_max = -float("inf")
        for n_off in range(0, n, BLOCK_N):
            n_idx = n_range + n_off
            n_mask = n_idx < n
            heap_block = tl.load(max_heap_ptr + n_idx, mask=n_mask)
            cur_max_block = tl.max(heap_block)
            update = cur_max_block > cur_max
            cur_max = tl.where(update, cur_max_block, cur_max)

        if new_max_bound > cur_max:
            in_greedy_set = tl.load(greedy_set_ptr + cur_max_idx)
            # update current_max_sims
            for n_off in range(0, n, BLOCK_N):
                n_idx = n_range + n_off
                n_mask = n_idx < n
                sim_block = tl.load(
                    sim_matrix_ptr + cur_max_idx * n + n_idx, mask=n_mask
                )
                current_max_sims_block = tl.load(
                    current_max_sims_ptr + n_idx, mask=n_mask
                )
                new_max_sims_block = (
                    1 - in_greedy_set
                ) * current_max_sims_block + in_greedy_set * tl.maximum(
                    current_max_sims_block, sim_block
                )
                tl.store(current_max_sims_ptr + n_idx, new_max_sims_block, mask=n_mask)

            tl.store(greedy_set_ptr + cur_max_idx, 0.0)

            tl.store(out_indices_ptr + idx, cur_max_idx)
            tl.store(rewards_out_ptr + idx, new_max_bound)
            idx += 1
            remaining_budget -= 1
        else:
            tl.store(max_heap_ptr + cur_max_idx, new_max_bound)


def lazy_greedy_cuda(sim_matrix: torch.Tensor, budget: int):
    n = sim_matrix.shape[0]
    assert 0 < budget <= n
    fn = fused_lazy_greedy_triton[(1,)]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    out_indices = torch.zeros(budget, device=dev, dtype=torch.long)
    rewards_out = torch.zeros(budget, device=dev, dtype=dt)
    max_heap = sim_matrix.relu().sum(axis=1)
    greedy_set = torch.ones(n, dtype=dt, device=dev)
    fn(
        sim_matrix,
        max_heap,
        greedy_set,
        current_max_sims,
        out_indices,
        rewards_out,
        n,
        budget,
        32,
    )
    return out_indices, rewards_out
