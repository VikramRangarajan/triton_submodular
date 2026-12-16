"""User-defined objective: wrap gain/update/evaluate callables as a function.

The equivalent of apricot's ``CustomSelection``: anything that can express its marginal gain
and state update can use the whole optimizer and backend stack.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor

GainCallable = Callable[[Tensor, Tensor | None], Tensor]
UpdateCallable = Callable[[Tensor, Tensor], Tensor]
EvalCallable = Callable[[Tensor], Tensor]


class CustomFunction(SubmodularFunction):
    """Submodular objective defined by callables.

    Parameters
    ----------
    data:
        Ground-set data, ``(n, d)``.
    gains:
        ``(state, idxs) -> Tensor`` marginal gains, ``idxs=None`` means every row.
    update:
        ``(state, idx) -> Tensor`` new state after adding row ``idx``.
    evaluate:
        ``(idxs) -> Tensor`` objective of a selection.
    initial_state:
        ``() -> Tensor`` start state (defaults to zeros of size ``d``).
    """

    name = "CustomFunction"

    def __init__(
        self,
        data: Tensor,
        gains: GainCallable,
        update: UpdateCallable,
        evaluate: EvalCallable,
        initial_state: Callable[[], Tensor] | None = None,
        monotone: bool = True,
    ) -> None:
        super().__init__(data)
        for fn, what in ((gains, "gains"), (update, "update"), (evaluate, "evaluate")):
            if not callable(fn):
                raise TypeError(f"{what} must be callable, got {type(fn).__name__}")
        self._gains = gains
        self._update = update
        self._evaluate = evaluate
        self._initial = initial_state or (
            lambda: torch.zeros(self.d, device=self.device, dtype=self.state_dtype)
        )
        self.monotone = bool(monotone)

    def initial_state(self) -> Tensor:
        return self._initial()

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        return self._gains(state, idxs)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return self._update(state, idx)

    def evaluate(self, idxs: Tensor) -> Tensor:
        return self._evaluate(self.check_idxs(idxs))
