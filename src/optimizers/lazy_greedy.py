import torch
import triton
import triton.language as tl
from functools import cache


# Helper functions from original lazy_greedy.py
@triton.jit
def block_argmax(ptr: tl.pointer_type, n: tl.constexpr, block_size: tl.constexpr):
    n_range = tl.arange(0, block_size)
    max_val = -torch.inf
    max_idx = torch.iinfo(torch.long).max
    for n_off in range(0, n, block_size):
        offs = n_off + n_range
        mask = offs < n
        block = tl.load(ptr + offs, mask=mask, other=-torch.inf)
        max_block, argmax_block = tl.max(block, axis=0, return_indices=True)
        update = max_block > max_val
        max_val = tl.where(update, max_block, max_val)
        max_idx = tl.where(update, argmax_block + n_off, max_idx)
    return max_val, max_idx


@triton.jit
def block_max(ptr: tl.pointer_type, n: tl.constexpr, block_size: tl.constexpr):
    n_range = tl.arange(0, block_size)
    max_val = -torch.inf
    for n_off in range(0, n, block_size):
        offs = n_off + n_range
        mask = offs < n
        block = tl.load(ptr + offs, mask=mask, other=-torch.inf)
        max_block = tl.max(block)
        update = max_block > max_val
        max_val = tl.where(update, max_block, max_val)
    return max_val


@cache
def get_lazy_greedy_kernel(calculate_gains_fn, update_gains_fn):
    @triton.jit
    def _kernel(
        sim_matrix_ptr: tl.pointer_type,
        max_heap_ptr: tl.pointer_type,
        greedy_set_ptr: tl.pointer_type,
        current_max_sims_ptr: tl.pointer_type,
        out_indices_ptr: tl.pointer_type,
        rewards_out_ptr: tl.pointer_type,
        n: tl.constexpr,
        budget: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        idx = 0
        remaining_budget = budget
        upper_bound = n * budget  # A safe upper bound for iterations

        for i in range(upper_bound):
            if remaining_budget > 0:
                _, cur_max_idx = block_argmax(max_heap_ptr, n, BLOCK_N)
                tl.store(max_heap_ptr + cur_max_idx, -torch.inf)

                new_max_bound = calculate_gains_fn(
                    sim_matrix_ptr, cur_max_idx, current_max_sims_ptr, n, BLOCK_N
                )
                new_max_bound *= tl.load(greedy_set_ptr + cur_max_idx)

                cur_max = block_max(max_heap_ptr, n, BLOCK_N)

                if new_max_bound >= cur_max:
                    in_greedy_set = tl.load(greedy_set_ptr + cur_max_idx)

                    # This is the critical change: only update if the item is not already in the greedy set.
                    # The update function itself is now generic.
                    if in_greedy_set > 0:
                        update_gains_fn(
                            sim_matrix_ptr,
                            cur_max_idx,
                            current_max_sims_ptr,
                            n,
                            BLOCK_N,
                        )

                    tl.store(greedy_set_ptr + cur_max_idx, 0.0)
                    tl.store(out_indices_ptr + idx, cur_max_idx)
                    tl.store(rewards_out_ptr + idx, new_max_bound)
                    idx += 1
                    remaining_budget -= 1
                else:
                    tl.store(max_heap_ptr + cur_max_idx, new_max_bound)

    return _kernel


class LazyGreedyTriton:
    def __init__(self, function):
        self.function = function

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        lazy_greedy_kernel = get_lazy_greedy_kernel(
            self.function.calculate_gains_triton, self.function.update_gains_triton
        )

        sim_matrix = self.function.sim_matrix
        n = sim_matrix.shape[0]
        dev = sim_matrix.device
        dt = sim_matrix.dtype

        current_max_sims = torch.zeros(n, device=dev, dtype=dt)
        out_indices = torch.zeros(budget, device=dev, dtype=torch.long)
        rewards_out = torch.zeros(budget, device=dev, dtype=dt)
        max_heap = sim_matrix.relu().sum(axis=1)
        greedy_set = torch.ones(n, dtype=dt, device=dev)

        lazy_greedy_kernel[(1,)](
            sim_matrix,
            max_heap,
            greedy_set,
            current_max_sims,
            out_indices,
            rewards_out,
            n=n,
            budget=budget,
            BLOCK_N=256,
        )
        return out_indices, rewards_out


# Standard torch implementation
def lazy_greedy(
    sim_matrix: torch.Tensor, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n = sim_matrix.shape[0]
    dev = sim_matrix.device
    dt = sim_matrix.dtype
    current_max_sims = torch.zeros(n, device=dev, dtype=dt)
    greedy_indices = torch.zeros(budget, dtype=torch.long, device=dev)
    greedy_rewards = torch.zeros(budget, dtype=dt, device=dev)
    greedy_set = torch.ones(n, dtype=dt, device=dev)
    max_heap: torch.Tensor = sim_matrix.relu().sum(axis=1)
    neg_inf = torch.tensor(-torch.inf, device=dev, dtype=dt)

    idx = 0
    while budget > 0:
        cur_max_idx = max_heap.argmax(keepdim=True)
        max_heap[cur_max_idx] = neg_inf
        new_max_bound: float = (
            greedy_set[cur_max_idx]
            * (sim_matrix[cur_max_idx] - current_max_sims).relu_().sum()
        )

        if (new_max_bound >= max_heap.max()).item():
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


class LazyGreedy:
    def __init__(self, function):
        self.function = function

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        sim_matrix = self.function.sim_matrix
        return lazy_greedy(sim_matrix, budget)
