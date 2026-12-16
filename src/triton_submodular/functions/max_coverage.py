"""Maximum coverage: ``f(S) = sum_j min(sum_{i in S} x_ij, threshold)``."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class MaxCoverage(SubmodularFunction):
    """Coverage of ``d`` elements by ``n`` sets, with a per-element cap of ``threshold``.

    ``data`` is an ``(n, d)`` non-negative incidence matrix. ``threshold=1`` is the classic
    maximum coverage objective (each element counts once).
    """

    name = "MaxCoverage"
    monotone = True

    def __init__(self, data: Tensor, threshold: float = 1.0) -> None:
        super().__init__(data)
        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        self.threshold = float(threshold)

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        return torch.minimum(rows, self.threshold - state).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return torch.minimum(state + self.row(idx), torch.full_like(state, self.threshold))

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        cap = torch.tensor(self.threshold, device=self.device)
        return torch.minimum(self.data[idxs].float().sum(0), cap).sum()
