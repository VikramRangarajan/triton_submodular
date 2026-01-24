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
        data_ptr: tl.pointer_type,
        max_heap_ptr: tl.pointer_type,
        current_values_ptr: tl.pointer_type,
        max_values_ptr: tl.pointer_type,
        out_indices_ptr: tl.pointer_type,
        gains_out_ptr: tl.pointer_type,
        n: tl.constexpr,
        d: tl.constexpr,
        budget: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        threshold: tl.constexpr
    ):
        idx = 0
        remaining_budget = budget
        upper_bound = n * budget  # A safe upper bound for iterations

        n_range = tl.arange(0, BLOCK_N)
        for n_off in range(0, n, BLOCK_N):
            idxs = n_off + n_range
            idx_mask = idxs < n
            gains = calculate_gains_fn(
                data_ptr,
                idxs,
                idx_mask,
                current_values_ptr,
                max_values_ptr,
                n,
                d,
                BLOCK_N,
                BLOCK_D,
                BLOCK_N,
                threshold,
            )
            tl.store(max_heap_ptr + idxs, gains, mask=idx_mask)


        for i in range(upper_bound):
            if remaining_budget > 0:
                _, cur_max_idx = block_argmax(max_heap_ptr, n, BLOCK_N)
                tl.store(max_heap_ptr + cur_max_idx, -torch.inf)

                new_max_bound = calculate_gains_fn(
                    data_ptr,
                    cur_max_idx,
                    cur_max_idx < n,
                    current_values_ptr,
                    max_values_ptr,
                    n,
                    d,
                    BLOCK_N,
                    BLOCK_D,
                    1,
                    threshold,
                ).item()

                cur_max = block_max(max_heap_ptr, n, BLOCK_N)

                if new_max_bound >= cur_max:

                    # This is the critical change: only update if the item is not already in the greedy set.
                    # The update function itself is now generic.
                    # if in_greedy_set > 0:
                    update_gains_fn(
                        data_ptr + n * cur_max_idx,
                        current_values_ptr,
                        max_values_ptr,
                        n,
                        d,
                        BLOCK_N,
                        BLOCK_D,
                        threshold,
                    )
                    tl.store(out_indices_ptr + idx, cur_max_idx)
                    tl.store(gains_out_ptr + idx, new_max_bound)
                    idx += 1
                    remaining_budget -= 1
                else:
                    tl.store(max_heap_ptr + cur_max_idx, new_max_bound)

    return _kernel


class LazyGreedyTriton:
    def __init__(self, function):
        self.function = function

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        threshold = getattr(self.function, "threshold", None)
        lazy_greedy_kernel = get_lazy_greedy_kernel(
            self.function.calculate_gains, self.function.update
        )

        sim_matrix = self.function.data
        n, d = sim_matrix.shape
        dev = sim_matrix.device
        dt = sim_matrix.dtype

        current_values = torch.zeros(n, device=dev, dtype=dt)
        max_values = torch.zeros_like(current_values)
        out_indices = torch.zeros(budget, device=dev, dtype=torch.long)
        gains_out = torch.zeros(budget, device=dev, dtype=dt)
        max_heap = torch.zeros_like(current_values)

        lazy_greedy_kernel[(1,)](
            sim_matrix,
            max_heap,
            current_values,
            max_values,
            out_indices,
            gains_out,
            n=n,
            d=d,
            budget=budget,
            BLOCK_N=256,
            BLOCK_D=128,
            threshold=threshold,
        )
        return out_indices, gains_out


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
    max_heap: torch.Tensor = sim_matrix.relu().sum(axis=1)
    neg_inf = torch.tensor(-torch.inf, device=dev, dtype=dt)

    idx = 0
    while budget > 0:
        cur_max_idx = max_heap.argmax(keepdim=True)
        max_heap[cur_max_idx] = neg_inf
        new_max_bound: float = (
            (sim_matrix[cur_max_idx] - current_max_sims).relu_().sum()
        )

        if (new_max_bound >= max_heap.max()).item():
            current_max_sims = torch.maximum(current_max_sims, sim_matrix[cur_max_idx])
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
        sim_matrix = self.function.data
        return lazy_greedy(sim_matrix, budget)
