from typing import Literal

import torch
import triton
import triton.language as tl

from .base import BaseFunction


@triton.jit
def _calculate_gains_triton(
    sim_matrix_ptr,
    idxs,
    idx_mask,
    current_values,
    max_values,
    n: tl.constexpr,
    d: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    N_IDX,
    threshold: tl.constexpr,
):
    new_max_bound = tl.zeros([N_IDX], dtype=sim_matrix_ptr.dtype.element_ty)
    n_range = tl.arange(0, BLOCK_N)
    for n_off in range(0, n, BLOCK_N):
        n_idx = n_range + n_off
        n_mask = n_idx < n
        sim_block = tl.load(
            sim_matrix_ptr + idxs[:, None] * n + n_idx[None, :],
            mask=idx_mask[:, None] & n_mask[None, :],
            other=-torch.inf,
        )
        cur_max_sims_block = tl.load(
            current_values + n_idx, mask=n_mask, other=torch.inf
        )
        new_max_bound += tl.sum(tl.maximum(sim_block - cur_max_sims_block, 0.0), axis=1)
    return new_max_bound


@triton.jit
def _update_gains_triton(
    best_vec,
    current_values,
    max_values,
    n: tl.constexpr,
    d: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    threshold: tl.constexpr,
):
    n_range = tl.arange(0, BLOCK_N)
    for n_off in range(0, n, BLOCK_N):
        n_idx = n_range + n_off
        n_mask = n_idx < n
        sim_block = tl.load(best_vec + n_idx, mask=n_mask)
        current_max_sims_block = tl.load(current_values + n_idx, mask=n_mask)
        new_max_sims_block = tl.maximum(current_max_sims_block, sim_block)
        tl.store(current_values + n_idx, new_max_sims_block, mask=n_mask)


class FacilityLocation(BaseFunction):
    def __init__(
        self,
        data: torch.Tensor,
        sim_matrix_type: Literal["submodlib", "apricot"] = "submodlib",
    ):
        super().__init__(data, _calculate_gains_triton, _update_gains_triton)
        self.sim_matrix_type = sim_matrix_type
        self._compute_similarity_matrix()

    def _compute_similarity_matrix(self):
        dist_matrix = torch.cdist(self.data, self.data, p=2)
        if self.sim_matrix_type == "submodlib":
            gamma = 1.0 / self.data.shape[1]
            self.data = torch.exp(-gamma * dist_matrix)
        else:  # apricot
            dist_matrix.square_()
            self.data = dist_matrix.max() - dist_matrix
