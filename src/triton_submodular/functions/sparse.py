"""Sparse facility location: the FL objective over a CSR similarity matrix.

``SparseSim`` in submodlib is the sparse-input variant of facility location. A sparse matrix
keeps only the non-zero similarities, and for a non-negative similarity matrix dropping zeros does
not change the objective (``max(0, 0 - y_j) = 0`` for ``y_j >= 0``), so this is exact, not an
approximation.
"""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class SparseFacilityLocation(SubmodularFunction):
    """Facility location over a sparse ``(n, d)`` similarity matrix (CSR, COO or CSC).

    The gain of a row is computed from the stored non-zeros with a segment sum, and the state
    update is a scatter-max over the row's columns - both are O(nnz) tensor ops with no host
    synchronisation and no densification.
    """

    name = "SparseFacilityLocation"
    monotone = True

    def __init__(self, data: Tensor) -> None:
        if data.layout == torch.strided:
            raise TypeError("SparseFacilityLocation expects a sparse tensor")
        if data.layout != torch.sparse_csr:
            data = data.to_sparse_csr()
        # cast the values only: Tensor.float() on a CSR tensor would densify it
        data = torch.sparse_csr_tensor(
            data.crow_indices(),
            data.col_indices(),
            data.values().float(),
            size=data.shape,
            device=data.device,
        )
        super().__init__(data)
        self.crow: Tensor = data.crow_indices()
        self.cols: Tensor = data.col_indices()
        self.vals: Tensor = data.values()
        self.nnz = self.vals.numel()
        self.rows_of_nnz: Tensor = torch.repeat_interleave(
            torch.arange(self.n, device=self.device), self.crow[1:] - self.crow[:-1]
        )

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        contrib = torch.clamp(self.vals - torch.index_select(state, 0, self.cols), min=0.0)
        out = torch.zeros(self.n, device=self.device, dtype=torch.float32)
        out.index_add_(0, self.rows_of_nnz, contrib)
        return out if idxs is None else out[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        i = int(idx.reshape(-1)[0])
        lo = self.crow[i]
        hi = self.crow[i + 1]
        pos = torch.arange(self.nnz, device=self.device)
        inside = (pos >= lo) & (pos < hi)
        vals = torch.where(inside, self.vals, torch.full_like(self.vals, float("-inf")))
        state.index_reduce_(0, self.cols, vals, "amax", include_self=True)
        return state

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        inside = torch.isin(self.rows_of_nnz, idxs)
        best = torch.full((self.d,), float("-inf"), device=self.device)
        vals = torch.where(inside, self.vals, torch.full_like(self.vals, float("-inf")))
        best.index_reduce_(0, self.cols, vals, "amax", include_self=True)
        return torch.clamp(best, min=0.0).sum()
