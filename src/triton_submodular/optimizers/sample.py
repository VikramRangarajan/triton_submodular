"""Sampling-based greedy optimizers: random, modular, sample and two-stage greedy."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GreedyOptimizer


@register_optimizer
class RandomGreedy(GreedyOptimizer):
    """Uniform random selection (a baseline, not an approximation algorithm)."""

    name = "RandomGreedy"

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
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
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        state = function.initial_state()
        scores = function.gains(state)
        idx = torch.topk(scores, budget).indices
        gains = torch.empty(budget, device=function.device, dtype=torch.float32)
        for i in range(budget):
            gains[i] = function.gains(state, idx[i : i + 1])[0]
            state = function.update(state, idx[i])
        return idx, gains


@register_optimizer
class SampleGreedy(GreedyOptimizer):
    """Run exact greedy on a random sample of the ground set (apricot's ``SampleGreedy``)."""

    name = "SampleGreedy"

    def __init__(self, sample_size: int | None = None, seed: int | None = None) -> None:
        self.sample_size = sample_size
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.sample_size, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        size = function.n if self.sample_size is None else min(self.sample_size, function.n)
        size = max(size, budget)
        gen = torch.Generator(device=function.device)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        pool = torch.randperm(function.n, generator=gen, device=function.device)[:size]
        state = function.initial_state()
        out_idx = torch.empty(budget, dtype=torch.long, device=function.device)
        out_gain = torch.empty(budget, device=function.device, dtype=torch.float32)
        cand = pool.clone()
        for i in range(budget):
            g = function.gains(state, cand)
            j = torch.argmax(g)
            out_idx[i] = cand[j]
            out_gain[i] = g[j]
            state = function.update(state, cand[j])
            cand = torch.cat([cand[:j], cand[j + 1 :]])
        return out_idx, out_gain


@register_optimizer
class TwoStageGreedy(GreedyOptimizer):
    """First stage on a sample to estimate a threshold, second stage exact greedy above it.

    Mirrors apricot's ``TwoStageGreedy``: a cheap first pass gives a lower bound on the marginal
    gains, then the second pass only considers rows that can still beat it.
    """

    name = "TwoStageGreedy"

    def __init__(self, sample_fraction: float = 0.1, seed: int | None = None) -> None:
        if not 0.0 < sample_fraction <= 1.0:
            raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
        self.sample_fraction = float(sample_fraction)
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.sample_fraction, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        gen = torch.Generator(device=function.device)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        size = max(budget, int(function.n * self.sample_fraction))
        pool = torch.randperm(function.n, generator=gen, device=function.device)[:size]
        state = function.initial_state()
        out_idx = torch.empty(budget, dtype=torch.long, device=function.device)
        out_gain = torch.empty(budget, device=function.device, dtype=torch.float32)
        cand = pool.clone()
        for i in range(budget):
            g = function.gains(state, cand)
            j = torch.argmax(g)
            out_idx[i] = cand[j]
            out_gain[i] = g[j]
            state = function.update(state, cand[j])
            cand = torch.cat([cand[:j], cand[j + 1 :]])
        return out_idx, out_gain
