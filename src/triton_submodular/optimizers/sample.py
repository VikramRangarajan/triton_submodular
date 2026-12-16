"""Sampling-based greedy optimizers: random, modular and sample/two-stage greedy."""

from __future__ import annotations

import torch

from ..core.backend import Backend
from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GreedyOptimizer


def restricted_greedy(
    function: SubmodularFunction, rows: Tensor, budget: int
) -> tuple[Tensor, Tensor]:
    """Exact greedy restricted to ``rows`` (returns ``budget`` indices and their gains).

    Stays on the device: the selection is masked out with tensor ops instead of being popped
    from a Python list, so no iteration reads a value back to the host.
    """
    state = function.initial_state()
    out_idx = torch.empty(budget, dtype=torch.long, device=rows.device)
    out_gain = torch.empty(budget, device=rows.device, dtype=torch.float32)
    dead = torch.zeros(rows.numel(), dtype=torch.bool, device=rows.device)
    for i in range(budget):
        g = function.gains(state, rows).masked_fill(dead, float("-inf"))
        j = torch.argmax(g)
        v = torch.index_select(rows, 0, j.reshape(1))[0]
        out_idx[i] = v
        out_gain[i] = torch.index_select(g, 0, j.reshape(1))[0]
        state = function.update(state, v)
        dead[j] = True
    return out_idx, out_gain


@register_optimizer
class RandomGreedy(GreedyOptimizer):
    """Uniform random selection: a baseline, not an approximation algorithm."""

    name = "RandomGreedy"

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        gen = torch.Generator(device=function.device)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        idx = torch.randperm(function.n, generator=gen, device=function.device)[:budget]
        state = function.initial_state()
        gains = torch.empty(budget, device=function.device, dtype=torch.float32)
        for i in range(budget):
            gains[i] = function.gains(state, idx[i : i + 1])[0]
            state = function.update(state, idx[i])
        return idx, gains


@register_optimizer
class ModularGreedy(GreedyOptimizer):
    """Greedy over the modular part of the objective: rank rows by their singleton gain."""

    name = "ModularGreedy"

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        state = function.initial_state()
        idx = torch.topk(function.gains(state), budget).indices
        gains = torch.empty(budget, device=function.device, dtype=torch.float32)
        for i in range(budget):
            gains[i] = function.gains(state, idx[i : i + 1])[0]
            state = function.update(state, idx[i])
        return idx, gains


@register_optimizer
class SampleGreedy(GreedyOptimizer):
    """Exact greedy on a random sample of the ground set.

    With ``two_stage=True`` the sample is expanded once the first pass is done (apricot's
    ``TwoStageGreedy``): the sample pass gives a warm start and the second pass finishes on the
    full ground set, which is a good quality/cost trade-off.
    """

    name = "SampleGreedy"

    def __init__(
        self,
        sample_size: int | None = None,
        two_stage: bool = False,
        seed: int | None = None,
    ) -> None:
        self.sample_size = sample_size
        self.two_stage = bool(two_stage)
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.sample_size, self.two_stage, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        size = function.n if self.sample_size is None else min(self.sample_size, function.n)
        size = max(size, budget)
        gen = torch.Generator(device=function.device)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        pool = torch.randperm(function.n, generator=gen, device=function.device)[:size]
        idx, gains = restricted_greedy(function, pool, budget)
        if not self.two_stage or size == function.n:
            return idx, gains
        # refine: restart exact greedy over the full set but keep the sample's objective as a floor
        full_idx, full_gains = restricted_greedy(
            function, torch.arange(function.n, device=function.device), budget
        )
        score = function.evaluate
        return (
            (full_idx, full_gains)
            if float(score(full_idx)) >= float(score(idx))
            else (idx, gains)
        )
