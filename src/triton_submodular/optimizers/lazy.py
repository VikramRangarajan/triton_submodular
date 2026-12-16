"""Lazy-family optimizers: heap greedy and tolerance-based lazy greedy.

Lazy greedy keeps a cache of upper bounds on every row's gain and only re-evaluates the current
best candidate until it provably beats everything else. The variants here differ in the data
structure and in how much staleness they tolerate. All of them are data dependent, so they always
run eagerly (optionally with a compiled gain function).
"""

from __future__ import annotations

import heapq
from typing import ClassVar

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GainFn, GreedyOptimizer


class _LazyBase(GreedyOptimizer):
    """Shared machinery for the lazy family."""

    capturable: ClassVar[bool] = False

    def __init__(self) -> None:
        self.tolerance: float = 0.0

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        gain: GainFn = function.gains if backend is None else backend.compile_gains(function)
        dev = function.device
        state = function.initial_state()
        out_idx = torch.empty(budget, dtype=torch.long, device=dev)
        out_gain = torch.empty(budget, device=dev, dtype=torch.float32)
        vals = gain(state).detach().float().cpu().tolist()
        heap: list[tuple[float, int]] = [(-v, i) for i, v in enumerate(vals)]
        heapq.heapify(heap)
        for i in range(budget):
            v, exact = self._pop_exact(heap, gain, state)
            out_idx[i] = v
            out_gain[i] = exact
            state = function.update(state, torch.tensor([v], device=dev))
        return out_idx, out_gain

    def _pop_exact(
        self, heap: list[tuple[float, int]], gain: GainFn, state: Tensor
    ) -> tuple[int, Tensor]:
        while True:
            neg, v = heapq.heappop(heap)
            exact = gain(state, torch.tensor([v], device=state.device))[0]
            if not heap:
                return v, exact
            second = -heap[0][0]
            bound = second - abs(second) * self.tolerance
            if float(exact) >= bound:
                return v, exact
            heapq.heappush(heap, (-float(exact), v))


@register_optimizer
class LazyGreedyHeap(_LazyBase):
    """Lazy greedy over an explicit binary heap (submodlib's ``LazyGreedyHeap``)."""

    name = "LazyGreedyHeap"


@register_optimizer
class ApproximateLazyGreedy(_LazyBase):
    """Lazy greedy that accepts a candidate within ``(1 - epsilon)`` of the runner-up bound.

    This is apricot's and submodlib's ``ApproximateLazyGreedy``: the selection is no longer
    exactly greedy, but the objective is within a controlled factor.
    """

    name = "ApproximateLazyGreedy"

    def __init__(self, epsilon: float = 0.01) -> None:
        super().__init__()
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f"epsilon must be in [0, 1), got {epsilon}")
        self.epsilon = float(epsilon)
        self.tolerance = self.epsilon

    def config(self) -> tuple[object, ...]:
        return (self.name, self.epsilon)
