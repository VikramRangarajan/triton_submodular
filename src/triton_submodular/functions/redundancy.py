"""Redundancy-penalising objectives."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class SumRedundancy(SubmodularFunction):
    """``f(X, V) = sum_{x, y in V} phi(x, y) - sum_{x, y in X} phi(x, y)`` (apricot).

    Maximising it selects a set whose members are mutually dissimilar. The constant first
    term does not affect gains, so it is not tracked.
    """

    name = "SumRedundancy"
    monotone = False

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        g = -(2.0 * state + self.data.diagonal())
        return g if idxs is None else g[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state + self.row(idx)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        sub = self.data[idxs].float()
        return self.data.float().sum() - sub[:, idxs].sum()
