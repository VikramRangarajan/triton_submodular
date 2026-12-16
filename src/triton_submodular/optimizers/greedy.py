"""Greedy optimizers implemented natively in PyTorch.

Each optimizer implements the same small contract: :meth:`Optimizer.maximize` for an eager run, and
:meth:`GreedyOptimizer.build` for a closure that mutates preallocated static buffers - the form a
CUDA graph can capture. The backend decides which one to use and supplies the (optionally compiled)
gain function.
"""

from __future__ import annotations

import math
from typing import Callable, ClassVar

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import Optimizer, register_optimizer

GainFn = Callable[..., Tensor]
RunFn = Callable[[], tuple[Tensor, Tensor]]
_NEG_INF = float("-inf")


class GreedyOptimizer(Optimizer):
    """Base class for the greedy family."""

    capturable: ClassVar[bool] = False
    """whether :meth:`build` returns a loop a CUDA graph can capture."""

    def config(self) -> tuple[object, ...]:
        """Hashable configuration, used to key captured graphs."""
        return (self.name,)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        if budget > function.n:
            raise ValueError(f"budget {budget} exceeds the number of rows {function.n}")
        if backend is not None:
            return backend.run(function, self, budget)  # type: ignore[attr-defined]
        return self.build(function, budget)()

    def build(self, function: SubmodularFunction, budget: int, gain: GainFn | None = None) -> RunFn:
        """Return a closure running the whole selection into static buffers."""
        raise NotImplementedError(
            f"{type(self).__name__} has data-dependent control flow and cannot be captured"
        )


@register_optimizer
class NaiveGreedy(GreedyOptimizer):
    """Recompute every row's gain at every step: the exact greedy baseline."""

    name = "NaiveGreedy"
    capturable = True

    def build(self, function: SubmodularFunction, budget: int, gain: GainFn | None = None) -> RunFn:
        dev = function.device
        state = function.initial_state()
        dead = torch.zeros(function.n, dtype=torch.bool, device=dev)
        out_idx = torch.zeros(budget, dtype=torch.long, device=dev)
        out_gain = torch.zeros(budget, device=dev, dtype=torch.float32)
        gains = gain or function.gains
        update = function.update
        one = torch.ones(1, dtype=torch.long, device=dev)

        def step() -> tuple[Tensor, Tensor]:
            g = gains(state).masked_fill(dead, _NEG_INF)
            v = torch.argmax(g)
            return v, torch.index_select(g, 0, v.reshape(1))[0]

        def run() -> tuple[Tensor, Tensor]:
            state.copy_(function.initial_state())
            dead.zero_()
            for i in range(budget):
                v, val = step()
                out_idx[i] = v
                out_gain[i] = val
                state.copy_(update(state, v))
                dead.index_fill_(0, v.reshape(1), True)
            return out_idx, out_gain

        return run


@register_optimizer
class StochasticGreedy(GreedyOptimizer):
    """Sample ``ssize = (n / k) ln(1 / eps)`` rows per step (Mirzasoleiman et al., AAAI 2015)."""

    name = "StochasticGreedy"
    capturable = True

    def __init__(self, epsilon: float = 0.1, seed: int | None = None) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")
        self.epsilon = float(epsilon)
        self.seed = seed
        self._samples: dict[tuple[int, int, int, str], Tensor] = {}

    def config(self) -> tuple[object, ...]:
        return (self.name, self.epsilon, self.seed)

    def sample_size(self, n: int, budget: int) -> int:
        return max(1, min(int((n / budget) * math.log(1 / self.epsilon)), n))

    def samples(self, n: int, budget: int, device: torch.device) -> Tensor:
        ssize = self.sample_size(n, budget)
        key = (n, budget, ssize, str(device))
        got = self._samples.get(key)
        if got is None:
            gen = torch.Generator(device=device)
            if self.seed is not None:
                gen = gen.manual_seed(self.seed)
            got = torch.randint(0, n, (budget, ssize), generator=gen, device=device)
            self._samples[key] = got
        return got

    def build(self, function: SubmodularFunction, budget: int, gain: GainFn | None = None) -> RunFn:
        dev = function.device
        state = function.initial_state()
        dead = torch.zeros(function.n, dtype=torch.bool, device=dev)
        out_idx = torch.zeros(budget, dtype=torch.long, device=dev)
        out_gain = torch.zeros(budget, device=dev, dtype=torch.float32)
        rows_all = self.samples(function.n, budget, dev)
        gains = gain or function.gains
        update = function.update

        def run() -> tuple[Tensor, Tensor]:
            state.copy_(function.initial_state())
            dead.zero_()
            for t in range(budget):
                rows = rows_all[t]
                g = gains(state, rows).masked_fill(torch.index_select(dead, 0, rows), _NEG_INF)
                j = torch.argmax(g)
                v = torch.index_select(rows, 0, j.reshape(1))[0]
                out_idx[t] = v
                out_gain[t] = torch.index_select(g, 0, j.reshape(1))[0]
                state.copy_(update(state, v))
                dead.index_fill_(0, v.reshape(1), True)
            return out_idx, out_gain

        return run


@register_optimizer
class LazyGreedy(GreedyOptimizer):
    """Priority-queue lazy greedy: cached gains are upper bounds, only the top is re-evaluated."""

    name = "LazyGreedy"
    capturable = False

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
        state = function.initial_state()
        cached = gain(state).clone()
        out_idx = torch.empty(budget, dtype=torch.long, device=dev)
        out_gain = torch.empty(budget, device=dev, dtype=torch.float32)
        for i in range(budget):
            while True:
                v = torch.argmax(cached)
                exact = gain(state, v.reshape(1))[0]
                cached[v] = exact
                second = cached.masked_fill(
                    torch.nn.functional.one_hot(v, function.n).bool(), _NEG_INF
                ).max()
                if bool(exact >= second):
                    break
            out_idx[i] = v
            out_gain[i] = exact
            state = function.update(state, v)
            cached[v] = _NEG_INF
        return out_idx, out_gain
