"""Streaming submodular maximization: Sieve and single-threshold streaming greedy.

These algorithms see each ground-set element once, keep O(k log k / eps) memory and give a
``1/2 - eps`` approximation for monotone functions (Badanidiyuru et al., KDD 2014). They are the
right choice when the data does not fit in memory; here the data is already resident, so the point
is that the *solution state* stays small and each element is touched a bounded number of times.
"""

from __future__ import annotations

import math

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GreedyOptimizer


class _ThresholdSolution:
    """One candidate solution of the sieve, with its threshold."""

    def __init__(self, threshold: float, function: SubmodularFunction) -> None:
        self.threshold = threshold
        self.state = function.initial_state()
        self.value = 0.0
        self.count = 0
        self.idx: list[int] = []


@register_optimizer
class SieveGreedy(GreedyOptimizer):
    """Multi-threshold streaming greedy (Sieve) for monotone functions."""

    name = "SieveGreedy"

    def __init__(self, epsilon: float = 0.1) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")
        self.epsilon = float(epsilon)

    def config(self) -> tuple[object, ...]:
        return (self.name, self.epsilon)

    def thresholds(self, upper: float, budget: int) -> list[float]:
        ratio = 1.0 - self.epsilon
        low = upper / max(budget, 1)
        out = []
        v = upper
        while v > low and len(out) < 10_000:
            out.append(v)
            v *= ratio
        return out

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        gain = function.gains if backend is None else backend.compile_gains(function)
        dev = function.device
        empty = function.initial_state()
        upper = float(gain(empty).max())
        sols = [_ThresholdSolution(v, function) for v in self.thresholds(upper, budget)]
        for i in range(function.n):
            row = torch.tensor([i], device=dev)
            for sol in sols:
                if sol.count >= budget:
                    continue
                g = float(gain(sol.state, row)[0])
                if g >= sol.threshold - sol.value:
                    sol.state = function.update(sol.state, row)
                    sol.value += g
                    sol.count += 1
                    sol.idx.append(i)
        best = max(sols, key=lambda s: s.value) if sols else None
        if best is None or not best.idx:
            return torch.empty(0, dtype=torch.long, device=dev), torch.empty(
                0, device=dev, dtype=torch.float32
            )
        idx = torch.tensor(best.idx, dtype=torch.long, device=dev)
        gains = torch.full((len(best.idx),), best.value / len(best.idx), device=dev)
        return idx, gains


@register_optimizer
class StreamGreedy(SieveGreedy):
    """Single-threshold streaming greedy: the sieve restricted to ``v = f_max / k``."""

    name = "StreamGreedy"

    def thresholds(self, upper: float, budget: int) -> list[float]:
        return [upper / max(budget, 1)]

    def config(self) -> tuple[object, ...]:
        return (self.name,)
