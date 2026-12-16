"""Greedy optimizers.

There is one exact greedy optimizer, :class:`Greedy`, with two implementations of the same
selection: a static loop over preallocated buffers (the form a CUDA graph can capture) and a lazy
priority-queue loop (fewer gain evaluations, eager). They return the same sequence, so they are not
separate features - the backend picks the implementation that fits the hardware.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from typing import ClassVar

import torch

from ..core.backend import Backend, GainFn
from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import Optimizer, register_optimizer

RunFn = Callable[[], tuple[Tensor, Tensor]]
_NEG_INF = float("-inf")


class GreedyOptimizer(Optimizer):
    """Base class for greedy-family optimizers."""

    capturable: ClassVar[bool] = False
    """whether :meth:`build` returns a loop a CUDA graph can capture."""

    def can_capture(self) -> bool:
        """Whether this configured optimizer's loop is CUDA-graph capturable."""
        return self.capturable

    def config(self) -> tuple[object, ...]:
        """Hashable configuration, used to key captured graphs."""
        return (self.name,)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        if budget > function.n:
            raise ValueError(f"budget {budget} exceeds the number of rows {function.n}")
        if backend is not None:
            return backend.run(function, self, budget)
        return self.build(function, budget)()

    def build(self, function: SubmodularFunction, budget: int, gain: GainFn | None = None) -> RunFn:
        """Return a closure running the whole selection into static buffers."""
        raise NotImplementedError(
            f"{type(self).__name__} has data-dependent control flow and cannot be captured"
        )

    def run_eager(
        self, function: SubmodularFunction, budget: int, gain: GainFn | None = None
    ) -> tuple[Tensor, Tensor]:
        """Run the eager implementation, optionally against a compiled gain."""
        return self.maximize(function, budget)


@register_optimizer
class Greedy(GreedyOptimizer):
    """Exact greedy for monotone submodular maximization (the ``1 - 1/e`` algorithm).

    Equivalent to submodlib's ``NaiveGreedy``/``LazyGreedy``/``LazyGreedyHeap`` and apricot's
    ``NaiveGreedy``/``LazyGreedy``: those differ only in implementation, not in the sequence they
    return (up to ties). Here :meth:`build` is the static loop used for CUDA-graph capture and
    :meth:`maximize` is the lazy heap used eagerly.
    """

    name = "Greedy"
    capturable = True

    def __init__(
        self,
        tolerance: float = 0.0,
        stop_if_zero_gain: bool = False,
        stop_if_negative_gain: bool = False,
    ) -> None:
        if not 0.0 <= tolerance < 1.0:
            raise ValueError(f"tolerance must be in [0, 1), got {tolerance}")
        self.tolerance = float(tolerance)
        self.stop_if_zero_gain = bool(stop_if_zero_gain)
        self.stop_if_negative_gain = bool(stop_if_negative_gain)

    def config(self) -> tuple[object, ...]:
        return (
            self.name,
            self.tolerance,
            self.stop_if_zero_gain,
            self.stop_if_negative_gain,
        )

    def can_capture(self) -> bool:
        # early stopping makes the number of iterations data dependent
        return super().can_capture() and not (
            self.stop_if_zero_gain or self.stop_if_negative_gain
        )

    def _should_stop(self, gain: Tensor) -> bool:
        value = float(gain)
        if self.stop_if_zero_gain and value <= 0.0:
            return True
        return self.stop_if_negative_gain and value < 0.0

    # ----------------------------------------------------------- static loop
    def build(self, function: SubmodularFunction, budget: int, gain: GainFn | None = None) -> RunFn:
        function.prepare(budget)
        dev = function.device
        state = function.initial_state()
        dead = torch.zeros(function.n, dtype=torch.bool, device=dev)
        out_idx = torch.zeros(budget, dtype=torch.long, device=dev)
        out_gain = torch.zeros(budget, device=dev, dtype=torch.float32)
        gains = gain or function.gains
        update = function.update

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

    # ------------------------------------------------------------ lazy heap
    def run_eager(
        self, function: SubmodularFunction, budget: int, gain: GainFn | None = None
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        function.prepare(budget)
        if not function.bounds_valid:
            # a cached gain is not an upper bound, so lazy evaluation is not exact
            return self.build(function, budget, gain)()
        if function.device.type == "cuda" and not (
            self.stop_if_zero_gain or self.stop_if_negative_gain
        ):
            # the lazy heap decides on the host, which would stall the GPU on every pop;
            # on device the static loop is synchronisation-free (and CUDA-graph capturable).
            # Early stopping is data dependent, so it keeps the host-driven loop.
            return self.build(function, budget, gain)()
        return self._lazy(function, budget, gain or function.gains)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if backend is not None:
            return backend.run(function, self, budget)
        return self.run_eager(function, budget)

    def _lazy(
        self, function: SubmodularFunction, budget: int, gain: GainFn
    ) -> tuple[Tensor, Tensor]:
        dev = function.device
        state = function.initial_state()
        out_idx = torch.empty(budget, dtype=torch.long, device=dev)
        out_gain = torch.empty(budget, device=dev, dtype=torch.float32)
        taken = 0
        early = self.stop_if_zero_gain or self.stop_if_negative_gain
        vals = gain(state).detach().float().cpu().tolist()
        heap: list[tuple[float, int]] = [(-v, i) for i, v in enumerate(vals)]
        heapq.heapify(heap)
        for i in range(budget):
            while True:
                _, v = heapq.heappop(heap)
                exact = gain(state, torch.tensor([v], device=dev))[0]
                if not heap:
                    break
                second = -heap[0][0]
                threshold = second - abs(second) * self.tolerance
                # written as !(exact < threshold) so that -inf (a row that can add
                # nothing) terminates instead of looping forever
                if not (float(exact) < threshold):
                    break
                heapq.heappush(heap, (-float(exact), v))
            if early and self._should_stop(exact):
                break
            out_idx[i] = v
            out_gain[i] = exact
            taken = i + 1
            state = function.update(state, torch.tensor([v], device=dev))
        return out_idx[:taken], out_gain[:taken]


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
