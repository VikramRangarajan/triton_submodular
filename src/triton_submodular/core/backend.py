"""The backend protocol: what an optimizer needs from an execution engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from .function import SubmodularFunction
from .types import Tensor

if TYPE_CHECKING:
    from ..optimizers.base import Optimizer

GainFn = Callable[..., Tensor]


class Backend(Protocol):
    """Execution engine that runs an optimizer, optionally compiled or captured.

    Both the native PyTorch backend and the CuteDSL backend implement it, and optimizers only
    ever depend on this protocol.
    """

    name: str

    def compile_gains(self, function: SubmodularFunction) -> GainFn:
        """Return the gain function, compiled when the backend supports it."""
        ...

    def run(
        self,
        function: SubmodularFunction,
        optimizer: Optimizer,
        budget: int,
    ) -> tuple[Tensor, Tensor]:
        """Run ``optimizer`` on ``function`` for ``budget`` selections."""
        ...
