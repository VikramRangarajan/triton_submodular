"""Facility location: ``f(S) = sum_j max_{i in S} s_ij``."""

from __future__ import annotations

from typing import Literal

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


def similarity_matrix(data: Tensor, metric: Literal["submodlib", "apricot"]) -> Tensor:
    """Turn ``(n, dim)`` features into an ``(n, n)`` similarity matrix.

    ``submodlib`` uses ``exp(-||x_i - x_j|| / dim)``; ``apricot`` uses ``max(dist^2) - dist^2``.
    """
    dist = torch.cdist(data, data, p=2)
    if metric == "submodlib":
        return torch.exp(-dist / data.shape[1])
    if metric == "apricot":
        d2 = dist.square()
        return d2.max() - d2
    raise ValueError(f"unknown metric {metric!r}; expected 'submodlib' or 'apricot'")


class FacilityLocation(SubmodularFunction):
    """Facility location over a similarity matrix.

    Parameters
    ----------
    data:
        Either an ``(n, n)`` similarity matrix or ``(n, dim)`` features together with ``metric``.
    metric:
        ``None`` treats ``data`` as the similarity matrix; otherwise compute it from features.
    """

    name = "FacilityLocation"
    monotone = True

    def __init__(
        self, data: Tensor, metric: Literal["submodlib", "apricot"] | None = "submodlib"
    ) -> None:
        if metric is not None:
            data = similarity_matrix(data, metric)
        super().__init__(data)

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        return torch.clamp(rows - state, min=0).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return torch.maximum(state, self.row(idx))

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        return self.data[idxs].float().amax(0).sum()
