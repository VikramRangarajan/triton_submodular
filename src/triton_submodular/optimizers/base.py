"""Optimizer protocol and registry.

Optimizers are stateless strategy objects: the per-run state lives in the tensors returned by
:meth:`SubmodularFunction.initial_state` and in local variables of :meth:`maximize`, so the same
optimizer instance can be reused across functions and budgets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..core.backend import Backend
from ..core.function import SubmodularFunction
from ..core.types import Tensor


class Optimizer(ABC):
    """Base class for selection strategies."""

    name: ClassVar[str] = "Optimizer"

    @abstractmethod
    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Select ``budget`` rows, returning ``(indices, gains)`` in selection order."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


OPTIMIZERS: dict[str, type[Optimizer]] = {}


def register_optimizer(cls: type[Optimizer]) -> type[Optimizer]:
    """Class decorator adding an optimizer to the string registry."""
    if cls.name in OPTIMIZERS:
        raise ValueError(f"optimizer {cls.name!r} already registered")
    OPTIMIZERS[cls.name] = cls
    return cls


def get_optimizer(optimizer: Optimizer | str) -> Optimizer:
    """Resolve an optimizer instance or registry name."""
    if isinstance(optimizer, Optimizer):
        return optimizer
    if isinstance(optimizer, str):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer {optimizer!r}; known: {sorted(OPTIMIZERS)}")
        return OPTIMIZERS[optimizer]()
    raise TypeError(f"optimizer must be an Optimizer or str, got {type(optimizer).__name__}")
