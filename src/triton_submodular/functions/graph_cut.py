"""Graph cut: ``f(S) = sum_{i in S, j in V} s_ij - sum_{i, j in S} s_ij``."""

from __future__ import annotations

from typing import Literal

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .facility_location import similarity_matrix


class GraphCut(SubmodularFunction):
    """Graph cut on a similarity matrix (``metric`` computes it from features first)."""

    name = "GraphCut"
    monotone = False

    def __init__(
        self, data: Tensor, metric: Literal["submodlib", "apricot"] | None = "submodlib"
    ) -> None:
        if metric is not None:
            data = similarity_matrix(data, metric)
        super().__init__(data)
        # derived quantities are kept in fp32 so bf16/fp16 storage does not round them twice
        self.row_sum: Tensor = data.float().sum(1)
        self.diag: Tensor = data.diagonal().float().clone()

    def initial_state(self) -> Tensor:
        return self.diag.clone().float()

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rs = self.row_sum if idxs is None else self.row_sum[idxs]
        st = state if idxs is None else state[idxs]
        return rs - st

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state + 2.0 * self.row(idx)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        sub = self.data[idxs].float()
        return sub.sum() - sub[:, idxs].sum()
