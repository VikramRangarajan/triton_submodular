from math import log
from typing import Optional

import torch
from functools import cache


import triton
import triton.language as tl
import numpy as np


@cache
def get_stochastic_greedy_kernel(calculate_gains_fn, update_gains_fn):
    @triton.jit
    def _kernel(
        data_ptr,
        current_values_ptr,
        max_values_ptr,
        indices_ptr,
        out_indices_ptr,
        out_gains_ptr,
        samples_ptr,
        n: tl.constexpr,
        d: tl.constexpr,
        sample_size: tl.constexpr,
        budget: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        threshold: tl.constexpr,
    ):
        s_range = tl.arange(0, BLOCK_S)

        for i in range(budget):
            current_pool_size = n - i
            true_sample_size = min(sample_size, current_pool_size)
            best_gain = -float("inf")
            best_j = torch.iinfo(torch.long).max  # will crash on memory error
            for s_off in range(0, sample_size, BLOCK_S):
                # Compute gains for all samples (vector)
                j = s_off + s_range
                j_mask = j < true_sample_size

                pos_in_pool = tl.load(samples_ptr + i * sample_size + j, mask=j_mask)
                val_global = tl.load(indices_ptr + pos_in_pool, mask=j_mask)

                gains_vec = calculate_gains_fn(
                    data_ptr,
                    val_global,
                    j < true_sample_size,
                    current_values_ptr,
                    max_values_ptr,
                    n,
                    d,
                    BLOCK_N,
                    BLOCK_D,
                    BLOCK_S,
                    threshold,
                )
                gains_vec = tl.where(j < true_sample_size, gains_vec, -torch.inf)

                # Argmax over gains (vector reduction)
                block_best_gain, block_best_j = tl.max(
                    gains_vec, axis=0, return_indices=True
                )
                update = block_best_gain > best_gain
                best_gain = tl.where(update, block_best_gain, best_gain)
                best_j = tl.where(update, block_best_j + s_off, best_j)

            global_best_idx = tl.load(samples_ptr + i * sample_size + best_j)
            global_best = tl.load(indices_ptr + global_best_idx)

            update_gains_fn(
                data_ptr + global_best * d,
                current_values_ptr,
                max_values_ptr,
                n,
                d,
                BLOCK_N,
                BLOCK_D,
                threshold,
            )
            tl.store(out_indices_ptr + i, global_best)
            tl.store(out_gains_ptr + i, best_gain)

            last_idx = current_pool_size - 1
            last_ind = tl.load(indices_ptr + last_idx)
            tl.store(indices_ptr + global_best_idx, last_ind)

    return _kernel


class StochasticGreedyTriton:
    def __init__(
        self,
        function,
        epsilon: float = 0.1,
        testing: bool = False,
        seed: Optional[int] = None,
    ):
        self.function = function
        self.epsilon = epsilon
        self.testing = testing
        self.seed = seed

    def maximize(self, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        threshold = getattr(self.function, "threshold", None)
        stochastic_greedy_kernel = get_stochastic_greedy_kernel(
            self.function.calculate_gains, self.function.update
        )
        data = self.function.data
        n, d = data.shape
        fn = stochastic_greedy_kernel[(1,)]
        dev = data.device
        dt = data.dtype
        current_values, max_values = self.function.initial_buffers()
        indices = torch.arange(n, device=dev, dtype=torch.long)
        out_indices = torch.zeros(budget, device=dev, dtype=torch.long)
        out_gains = torch.zeros(budget, device=dev, dtype=dt)
        sample_size = int((n / budget) * -log(self.epsilon))
        sample_size = max(1, min(sample_size, n))
        gen = torch.Generator(device=data.device)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        _, samples = (
            torch.empty((budget, n), device=dev, dtype=dt)
            .uniform_(0.1, 1, generator=gen)  # Uniform between eps and 1
            .triu()  # Sets unavailable indices to 0, so 0 NEVER chosen (0 < eps from above)
            .flip(1)  # triu gives it flipped, so we flip it back
            # topk of independent uniform numbers gives uniform sampling w/o/r
            .topk(sample_size, sorted=False)
        )
        if self.testing:
            # Used for 1:1 testing against apricot-select
            samples_list = []
            rs = np.random.RandomState(self.seed)
            for i in range(budget):
                true_sample_size = min(sample_size, n - i)
                sample = rs.choice(n, true_sample_size, replace=False)
                sample = np.pad(sample, (0, sample_size - true_sample_size))
                samples_list.append(sample)
            samples = torch.from_numpy(np.array(samples_list)).to(samples)
        fn(
            data,
            current_values,
            max_values,
            indices,
            out_indices,
            out_gains,
            samples,
            n,
            d,
            sample_size,
            budget,
            128,
            128,
            128,
            threshold,
        )
        return out_indices, out_gains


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
        sim_matrix = self.function.data
        return stochastic_greedy(sim_matrix, budget, self.epsilon)
