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

from .types import ACC_DTYPE, Tensor, check_matrix

_AUTO_BACKEND: object | None = None


def _auto_backend(function: SubmodularFunction, optimizer: object) -> object | None:
    """The fastest backend available for this (function, optimizer) on this device."""
    global _AUTO_BACKEND
    if function.device.type != "cuda":
        return None
    from ..backends import cutedsl

    if cutedsl.supports(function, optimizer):
        return cutedsl.CuteDSLBackend()
    if _AUTO_BACKEND is None:
        from ..backends.torch import TorchBackend

        _AUTO_BACKEND = TorchBackend(compile=True, cudagraph=True)
    return _AUTO_BACKEND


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
    #: dtype of the optimizer state and of the gains (float32 keeps fp16/bf16 exact)
    state_dtype: ClassVar[torch.dtype] = ACC_DTYPE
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
    def prepare(self, budget: int) -> None:  # noqa: B027 - optional hook, intentionally not abstract
        """Hook called by the optimizer before a run, for functions whose state layout depends
        on the budget (e.g. those that keep a ``budget x budget`` factor). Default: nothing."""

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
        """Select ``budget`` rows with ``optimizer`` (a name or an Optimizer instance).

        ``backend=None`` (or ``"auto"``) picks the fused CuteDSL kernel when one exists for this
        (function, optimizer, dtype, GPU) and the compiled native backend on CUDA; on CPU it runs
        the optimizer eagerly.
        """
        from ..optimizers.base import get_optimizer

        opt = get_optimizer(optimizer)  # type: ignore[arg-type]
        if backend is None or backend == "auto":
            backend = _auto_backend(self, opt)
        return opt.maximize(self, budget, backend)  # type: ignore[arg-type]

    # ------------------------------------------------------------------- misc
    def to(self, device: torch.device | str) -> SubmodularFunction:
        """Return a copy of the function with every tensor (data and derived buffers) on
        ``device``. The original is unchanged."""
        import copy

        out = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(out, name, value.to(device))
        out.device = out.data.device
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.n}, d={self.d}, dtype={self.dtype})"
