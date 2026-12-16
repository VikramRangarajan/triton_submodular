"""Constrained greedy: cost-sensitive (knapsack) and partition-matroid selection."""

from __future__ import annotations

import torch

from ..core.backend import Backend
from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GreedyOptimizer


@register_optimizer
class CostSensitiveGreedy(GreedyOptimizer):
    """Greedy under a knapsack cost: pick ``argmax gain / cost`` while the cost budget lasts.

    This is submodlib's ``costSensitiveGreedy`` (``maximize(..., costs=..., costSensitiveGreedy=
    True)``): with a cardinality cap ``budget`` and a total cost cap ``cost_budget``.
    """

    name = "CostSensitiveGreedy"

    def __init__(self, costs: Tensor, cost_budget: float) -> None:
        if float(cost_budget) <= 0:
            raise ValueError(f"cost_budget must be positive, got {cost_budget}")
        self.costs = costs
        self.cost_budget = float(cost_budget)

    def config(self) -> tuple[object, ...]:
        return (self.name, self.cost_budget)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        costs = self.costs.to(device=function.device, dtype=torch.float32)
        if costs.shape != (function.n,):
            raise ValueError(f"costs must have shape ({function.n},), got {tuple(costs.shape)}")
        state = function.initial_state()
        dead = torch.zeros(function.n, dtype=torch.bool, device=function.device)
        remaining = self.cost_budget
        out_idx: list[Tensor] = []
        out_gain: list[Tensor] = []
        for _ in range(budget):
            g = function.gains(state)
            fits = (~dead) & (costs <= remaining)
            if not bool(fits.any()):
                break
            score = torch.where(fits, g / costs.clamp_min(1e-12), torch.full_like(g, float("-inf")))
            v = torch.argmax(score)
            out_idx.append(v)
            out_gain.append(g[v])
            remaining -= float(costs[v])
            dead[v] = True
            state = function.update(state, v)
        if not out_idx:
            return torch.empty(0, dtype=torch.long, device=function.device), torch.empty(
                0, device=function.device, dtype=torch.float32
            )
        return torch.stack(out_idx), torch.stack(out_gain)


@register_optimizer
class PartitionGreedy(GreedyOptimizer):
    """Greedy under a partition matroid: each group of rows has its own cardinality cap.

    This is the "sparsity" constraint used in the submodular literature (a disjoint union of
    uniform matroids), e.g. at most ``x`` elements per cluster or per modality.
    """

    name = "PartitionGreedy"

    def __init__(self, groups: Tensor, caps: int | list[int]) -> None:
        self.groups = groups
        self.caps = caps

    def config(self) -> tuple[object, ...]:
        return (self.name,)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: Backend | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        groups = self.groups.to(device=function.device, dtype=torch.long)
        if groups.shape != (function.n,):
            raise ValueError(f"groups must have shape ({function.n},), got {tuple(groups.shape)}")
        num_groups = int(groups.max()) + 1
        caps = (
            torch.full((num_groups,), int(self.caps), device=function.device, dtype=torch.long)
            if isinstance(self.caps, int)
            else torch.as_tensor(self.caps, device=function.device, dtype=torch.long)
        )
        if caps.numel() != num_groups:
            raise ValueError(f"caps must have {num_groups} entries, got {caps.numel()}")
        used = torch.zeros(num_groups, dtype=torch.long, device=function.device)
        state = function.initial_state()
        out_idx: list[Tensor] = []
        out_gain: list[Tensor] = []
        for _ in range(budget):
            g = function.gains(state)
            room = caps[groups] - used[groups]
            if not bool((room > 0).any()):
                break
            g = torch.where(room > 0, g, torch.full_like(g, float("-inf")))
            v = torch.argmax(g)
            out_idx.append(v)
            out_gain.append(g[v])
            used[groups[v]] += 1
            state = function.update(state, v)
        if not out_idx:
            return torch.empty(0, dtype=torch.long, device=function.device), torch.empty(
                0, device=function.device, dtype=torch.float32
            )
        return torch.stack(out_idx), torch.stack(out_gain)
