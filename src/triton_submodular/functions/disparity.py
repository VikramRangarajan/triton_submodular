"""Disparity-sum: diversity as the sum of pairwise dissimilarities."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class DisparitySum(SubmodularFunction):
    """``f(X) = sum_{i, j in X} (1 - s_ij) = |X|^2 - sum_{i, j in X} s_ij`` (submodlib's DispSum).

    The state layout is ``[column sums of the selected rows (d), |X|]`` - the last slot carries
    the cardinality, which the marginal gain needs: adding row ``i`` changes the objective by
    ``2|X| + 1 - 2 * sum_{x in X} s_ix - s_ii``.
    """

    name = "DisparitySum"
    monotone = False
    bounds_valid = False
    COUNT = -1

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d + 1, device=self.device, dtype=torch.float32)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        colsum = state[: self.d]
        count = state[self.COUNT]
        g = 2.0 * count + 1.0 - 2.0 * colsum - self.data.diagonal()
        return g if idxs is None else g[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        colsum = state[: self.d] + self.row(idx)
        count = state[self.d :] + 1.0
        return torch.cat([colsum, count])

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        sub = self.data[idxs].float()
        return float(idxs.numel()) ** 2 - sub[:, idxs].sum()
