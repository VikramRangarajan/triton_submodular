"""Feature based: ``f(S) = sum_j phi(sum_{i in S} x_ij)`` for a concave, increasing ``phi``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor

ConcaveName = Literal["sqrt", "log", "sigmoid"]


def _make_phi(concave: ConcaveName | Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    table: dict[str, Callable[[Tensor], Tensor]] = {
        "sqrt": torch.sqrt,
        "log": torch.log1p,
        "sigmoid": torch.sigmoid,
    }
    if isinstance(concave, str):
        if concave not in table:
            raise ValueError(f"unknown concave {concave!r}; expected one of {sorted(table)}")
        return table[concave]
    if not callable(concave):
        raise TypeError(f"concave must be a name or callable, got {type(concave).__name__}")
    return concave


class FeatureBased(SubmodularFunction):
    """Concave-over-modular objective on an ``(n, d)`` feature matrix."""

    name = "FeatureBased"
    monotone = True

    def __init__(
        self, data: Tensor, concave: ConcaveName | Callable[[Tensor], Tensor] = "sqrt"
    ) -> None:
        super().__init__(data)
        self.concave = concave
        self.phi = _make_phi(concave)

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        return (self.phi(state + rows) - self.phi(state)).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state + self.row(idx)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        base = self.phi(torch.zeros(self.d, device=self.device, dtype=self.state_dtype))
        if idxs.numel() == 0:
            return base.sum()
        return self.phi(self.data[idxs].float().sum(0)).sum()
