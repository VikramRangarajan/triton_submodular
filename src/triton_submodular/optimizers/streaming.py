"""Streaming submodular maximization: the sieve and its single-threshold special case.

These algorithms see each ground-set element once, keep O(k log k / eps) memory and give a
``1/2 - eps`` approximation for monotone functions (Badanidiyuru et al., KDD 2014). The data is
resident here, but the solution state stays small and each element is touched a bounded number of
times, which is what matters when the ground set is streamed.
"""

from __future__ import annotations

import torch

from ..core.backend import Backend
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
    """Multi-threshold streaming greedy.

    ``num_thresholds=1`` is the single-threshold streaming greedy (submodlib's
    ``StreamGreedy``); the default geometric ladder is the sieve.
    """

    name = "SieveGreedy"

    def __init__(self, epsilon: float = 0.1, num_thresholds: int | None = None) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")
        if num_thresholds is not None and num_thresholds < 1:
            raise ValueError(f"num_thresholds must be positive, got {num_thresholds}")
        self.epsilon = float(epsilon)
        self.num_thresholds = num_thresholds

    def config(self) -> tuple[object, ...]:
        return (self.name, self.epsilon, self.num_thresholds)

    def thresholds(self, upper: float, budget: int) -> list[float]:
        if self.num_thresholds == 1:
            return [upper / max(budget, 1)]
        ratio = 1.0 - self.epsilon
        low = upper / max(budget, 1)
        out: list[float] = []
        v = upper
        while v > low and len(out) < 10_000:
            out.append(v)
            v *= ratio
        if self.num_thresholds is not None:
            out = out[: self.num_thresholds]
        return out

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        gain = function.gains if backend is None else backend.compile_gains(function)
        dev = function.device
        upper = float(gain(function.initial_state()).max())  # one-time setup read
        thresholds = self.thresholds(upper, budget)
        if not thresholds:
            return (
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, device=dev, dtype=torch.float32),
            )
        num = len(thresholds)
        states = torch.stack([function.initial_state() for _ in range(num)])
        counts = torch.zeros(num, dtype=torch.long, device=dev)
        values = torch.zeros(num, device=dev)
        thr = torch.tensor(thresholds, device=dev)
        chosen = torch.zeros(num, function.n, dtype=torch.bool, device=dev)
        zero = torch.zeros((), device=dev)
        for i in range(function.n):
            row = torch.tensor([i], device=dev)
            for t in range(num):
                g = gain(states[t], row)[0]
                accept = (counts[t] < budget) & (g >= thr[t] - values[t])
                states[t] = torch.where(accept, function.update(states[t], row), states[t])
                counts[t] = counts[t] + accept.long()
                values[t] = values[t] + torch.where(accept, g, zero)
                chosen[t, i] = accept
        best = int(torch.argmax(values))  # one-time read
        idx = torch.nonzero(chosen[best]).flatten()
        gains = torch.ones(idx.numel(), device=dev) * (
            values[best] / max(idx.numel(), 1)
        )
        return idx, gains
