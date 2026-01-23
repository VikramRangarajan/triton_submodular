from typing import Literal

import torch
import triton
import triton.language as tl

from .base import BaseFunction


class FacilityLocation(BaseFunction):
    def __init__(
        self,
        data: torch.Tensor,
        sim_matrix_type: Literal["submodlib", "apricot"] = "submodlib",
    ):
        super().__init__(data.shape[0], data.device, data.dtype)
        self.data = data
        self.sim_matrix_type = sim_matrix_type
        self._compute_similarity_matrix()

    def _compute_similarity_matrix(self):
        dist_matrix = torch.cdist(self.data, self.data, p=2)
        if self.sim_matrix_type == "submodlib":
            gamma = 1.0 / self.data.shape[1]
            self.sim_matrix = torch.exp(-gamma * dist_matrix)
        else:  # apricot
            dist_matrix.square_()
            self.sim_matrix = dist_matrix.max() - dist_matrix

    def get_similarity_matrix(self):
        return self.sim_matrix

    @staticmethod
    @triton.jit
    def calculate_gains_triton(
        sim_matrix_ptr, cur_max_idx, current_max_sims_ptr, n, BLOCK_N
    ):
        new_max_bound = 0.0
        n_range = tl.arange(0, BLOCK_N)
        for n_off in range(0, n, BLOCK_N):
            n_idx = n_range + n_off
            n_mask = n_idx < n
            sim_block = tl.load(
                sim_matrix_ptr + cur_max_idx * n + n_idx, mask=n_mask, other=-torch.inf
            )
            cur_max_sims_block = tl.load(
                current_max_sims_ptr + n_idx, mask=n_mask, other=torch.inf
            )
            new_max_bound += tl.sum(
                tl.maximum(sim_block - cur_max_sims_block, 0.0), axis=0
            )
        return new_max_bound

    @staticmethod
    @triton.jit
    def update_gains_triton(
        sim_matrix_ptr, cur_max_idx, current_max_sims_ptr, n, BLOCK_N
    ):
        n_range = tl.arange(0, BLOCK_N)
        for n_off in range(0, n, BLOCK_N):
            n_idx = n_range + n_off
            n_mask = n_idx < n
            sim_block = tl.load(sim_matrix_ptr + cur_max_idx * n + n_idx, mask=n_mask)
            current_max_sims_block = tl.load(current_max_sims_ptr + n_idx, mask=n_mask)
            new_max_sims_block = tl.maximum(current_max_sims_block, sim_block)
            tl.store(current_max_sims_ptr + n_idx, new_max_sims_block, mask=n_mask)
