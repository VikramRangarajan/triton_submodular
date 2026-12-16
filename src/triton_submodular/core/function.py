"""The function protocol every submodular objective implements.

A function is a *stateless description* of an objective plus its data. The optimizer owns the
mutable state, which is a single tensor (or a small tuple of tensors) whose layout the function
defines. That split is what lets any optimizer run against any function, and lets a backend fuse
``gains``/``update`` without knowing which objective it is running.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from .types import Tensor, check_matrix


class SubmodularFunction(ABC):
    """Base class for submodular objectives over the rows of ``data``.

    Parameters
    ----------
    data:
        ``(n, d)`` matrix. Depending on the function it is a similarity matrix, a feature
        matrix, or a binary incidence matrix.
    """

    #: short registry name, e.g. ``"FacilityLocation"``
    name: ClassVar[str] = "SubmodularFunction"
    #: whether the objective is monotone non-decreasing (lets optimizers drop bounds)
    monotone: bool = True
    #: whether gains never increase as the state grows, i.e. a cached gain stays an upper bound
    #: (what lazy greedy needs; false for e.g. disparity-sum on similarities below 1)
    bounds_valid: bool = True

    def __init__(self, data: Tensor) -> None:
        check_matrix(data)
        self.data: Tensor = data
        self.n: int = int(data.shape[0])
        self.d: int = int(data.shape[1])
        self.device: torch.device = data.device
        self.dtype: torch.dtype = data.dtype

    # ------------------------------------------------------------------ state
    @abstractmethod
    def initial_state(self) -> Tensor:
        """Fresh optimizer state for the empty set."""

    @abstractmethod
    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        """Marginal gain of each row in ``idxs`` (all rows when ``None``) at ``state``."""

    @abstractmethod
    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        """Return the state after adding row ``idx`` (``idx`` may be a 0-dim tensor)."""

    def row(self, idx: Tensor) -> Tensor:
        """``data[idx]`` for a 0-dim index, in a form CUDA graphs can capture.

        Plain ``data[idx]`` goes through ``aten::index``, which is not capturable.
        """
        return torch.index_select(self.data, 0, idx.reshape(1))[0]

    # -------------------------------------------------------------- objective
    def check_idxs(self, idxs: Tensor) -> Tensor:
        """Normalise a selection to a 1-D long tensor and range-check it."""
        out = torch.as_tensor(idxs, device=self.device)
        if out.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        out = out.to(torch.long).reshape(-1)
        if int(out.min()) < 0 or int(out.max()) >= self.n:
            raise IndexError(f"selection out of range for n={self.n}: {out.tolist()}")
        return out

    @abstractmethod
    def evaluate(self, idxs: Tensor) -> Tensor:
        """Objective value ``f(S)`` for the selected rows ``idxs`` (0 for the empty set)."""

    def gain_of(self, state: Tensor, idx: int) -> Tensor:
        """Exact marginal gain of one row, as a scalar tensor."""
        return self.gains(state, torch.tensor([idx], device=self.device, dtype=torch.long))[0]

    def maximize(
        self,
        budget: int,
        optimizer: object = "LazyGreedy",
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Select ``budget`` rows with ``optimizer`` (a name or an Optimizer instance)."""
        from ..optimizers.base import get_optimizer

        return get_optimizer(optimizer).maximize(self, budget, backend)  # type: ignore[arg-type]

    # ------------------------------------------------------------------- misc
    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.n}, d={self.d}, dtype={self.dtype})"
