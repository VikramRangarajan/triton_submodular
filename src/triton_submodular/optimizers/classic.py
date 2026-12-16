"""Classic non-greedy optimizers: double greedy and the distributed greedy (GreeDi)."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .base import register_optimizer
from .greedy import GreedyOptimizer, NaiveGreedy


def restricted_greedy(
    function: SubmodularFunction,
    rows: Tensor,
    budget: int,
) -> Tensor:
    """Exact greedy over a restricted ground set ``rows`` (returns ``budget`` indices)."""
    state = function.initial_state()
    out = torch.empty(budget, dtype=torch.long, device=rows.device)
    avail = rows.clone()
    for i in range(budget):
        if avail.numel() == 0:
            out[i:] = out[i - 1]
            break
        g = function.gains(state, avail)
        j = int(torch.argmax(g))
        out[i] = avail[j]
        state = function.update(state, avail[j])
        avail = torch.cat([avail[:j], avail[j + 1 :]])
    return out


@register_optimizer
class GreeDi(GreedyOptimizer):
    """Distributed greedy: partition the ground set, solve each part, merge and re-solve.

    Mirrors submodlib's ``GreeDi`` / Mirzasoleiman et al. (JMLR 2016): the merge step makes the
    result no worse than the best partition solution and usually close to centralised greedy.
    """

    name = "GreeDi"

    def __init__(self, num_parts: int = 4, seed: int | None = None) -> None:
        if num_parts < 1:
            raise ValueError(f"num_parts must be positive, got {num_parts}")
        self.num_parts = int(num_parts)
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.num_parts, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        dev = function.device
        gen = torch.Generator(device=dev)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        perm = torch.randperm(function.n, generator=gen, device=dev)
        parts = torch.chunk(perm, min(self.num_parts, function.n))
        sols = [restricted_greedy(function, part, min(budget, part.numel())) for part in parts]
        candidates = torch.unique(torch.cat(sols))
        idx = restricted_greedy(function, candidates, min(budget, candidates.numel()))
        gains = function.gains(function.initial_state(), idx)
        return idx, gains


@register_optimizer
class BidirectionalGreedy(GreedyOptimizer):
    """Double greedy for unconstrained non-monotone maximization (Buchbinder et al. 2015).

    Keeps a growing set ``X`` and a shrinking set ``Y``; element ``e`` goes to ``X`` if its
    forward marginal is larger than its backward marginal in ``Y``. Achieves ``1/2``
    approximation in expectation, which is optimal for unconstrained non-monotone maximization.
    """

    name = "BidirectionalGreedy"

    def __init__(self, randomized: bool = False, seed: int | None = None) -> None:
        self.randomized = bool(randomized)
        self.seed = seed

    def config(self) -> tuple[object, ...]:
        return (self.name, self.randomized, self.seed)

    def maximize(
        self,
        function: SubmodularFunction,
        budget: int,
        backend: object | None = None,
    ) -> tuple[Tensor, Tensor]:
        # Double greedy has no cardinality parameter; ``budget`` only caps the returned prefix.
        dev = function.device
        gen = torch.Generator(device=dev)
        if self.seed is not None:
            gen = gen.manual_seed(self.seed)
        x: list[int] = []
        y: list[int] = list(range(function.n))
        fx = function.evaluate(torch.empty(0, dtype=torch.long, device=dev))
        fy = function.evaluate(torch.arange(function.n, device=dev))
        gains = torch.empty(min(budget, function.n), device=dev)
        for e in range(function.n):
            e_t = torch.tensor([e], device=dev)
            ex = torch.tensor([*x, e], dtype=torch.long, device=dev)
            fx_e = function.evaluate(ex)
            a = fx_e - fx
            y_wo = torch.tensor([v for v in y if v != e], dtype=torch.long, device=dev)
            fy_e = function.evaluate(y_wo)
            b = fy - fy_e
            take = bool(a >= b)
            if self.randomized:
                p = float(a) / max(float(a + b), 1e-12)
                take = bool(torch.rand((), generator=gen, device=dev) < p)
            if take:
                x.append(e)
                fx = fx_e
                gains[min(len(x), gains.numel()) - 1] = a
            y = [v for v in y if v != e]
            fy = fy_e
            if len(x) >= gains.numel():
                break
        idx = torch.tensor(x[: budget], dtype=torch.long, device=dev)
        return idx, gains[: idx.numel()]
