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
        dev = function.device
        state = function.initial_state()
        dead = torch.zeros(function.n, dtype=torch.bool, device=dev)
        remaining = torch.tensor(self.cost_budget, device=dev)
        out_idx = torch.full((budget,), -1, dtype=torch.long, device=dev)
        out_gain = torch.zeros(budget, device=dev, dtype=torch.float32)
        for i in range(budget):
            g = function.gains(state)
            fits = (~dead) & (costs <= remaining)
            ok = fits.any()
            score = torch.where(
                fits, g / costs.clamp_min(1e-12), torch.full_like(g, float("-inf"))
            )
            v = torch.argmax(score)
            out_idx[i] = torch.where(ok, v, torch.full_like(v, -1))
            out_gain[i] = torch.where(ok, torch.index_select(g, 0, v.reshape(1))[0], out_gain[i])
            remaining = remaining - torch.where(
                ok, torch.index_select(costs, 0, v.reshape(1))[0], torch.zeros((), device=dev)
            )
            dead.logical_or_(ok & torch.nn.functional.one_hot(v, function.n).bool())
            # an invalid pick cannot be followed by a valid one (costs are fixed), so the
            # state update below is harmless once ``ok`` is false
            state = function.update(state, v)
        keep = out_idx >= 0
        return out_idx[keep], out_gain[keep]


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
        dev = function.device
        groups = self.groups.to(device=dev, dtype=torch.long)
        if groups.shape != (function.n,):
            raise ValueError(f"groups must have shape ({function.n},), got {tuple(groups.shape)}")
        if isinstance(self.caps, int):
            num_groups = int(groups.max()) + 1  # one-time setup read
            caps = torch.full((num_groups,), self.caps, device=dev, dtype=torch.long)
        else:
            caps = torch.as_tensor(self.caps, device=dev, dtype=torch.long)
            num_groups = caps.numel()
            if num_groups <= int(groups.max()):
                need = int(groups.max()) + 1
                raise ValueError(f"caps must have {need} entries, got {num_groups}")
        used = torch.zeros(num_groups, dtype=torch.long, device=dev)
        state = function.initial_state()
        out_idx = torch.full((budget,), -1, dtype=torch.long, device=dev)
        out_gain = torch.zeros(budget, device=dev, dtype=torch.float32)
        one = torch.ones(1, dtype=torch.long, device=dev)
        for i in range(budget):
            g = function.gains(state)
            room = caps[groups] - used[groups]
            ok = (room > 0).any()
            masked = torch.where(room > 0, g, torch.full_like(g, float("-inf")))
            v = torch.argmax(masked)
            out_idx[i] = torch.where(ok, v, torch.full_like(v, -1))
            out_gain[i] = torch.where(
                ok, torch.index_select(masked, 0, v.reshape(1))[0], out_gain[i]
            )
            picked = torch.where(ok, one, torch.zeros_like(one))
            used.scatter_add_(0, torch.index_select(groups, 0, v.reshape(1)), picked)
            # an exhausted constraint cannot recover, so updating past it is harmless
            state = function.update(state, v)
        keep = out_idx >= 0
        return out_idx[keep], out_gain[keep]
