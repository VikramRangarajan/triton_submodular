"""Differentiable selection helpers.

Submodular selection is discrete, but the *scores* it uses are differentiable functions of the
data. These helpers turn a score vector into soft selection weights so a subset can be trained
end-to-end (STOA / soft top-k), which neither submodlib nor apricot offers.
"""

from __future__ import annotations

import torch

from .core.types import Tensor


def soft_topk(scores: Tensor, k: int, temperature: float = 1.0) -> Tensor:
    """Differentiable top-k as ``(k, n)`` selection weights via successive softmax.

    Each row is a softmax over the remaining scores; the already-selected mass is removed with a
    straight-through mask, so ``weights.sum(0)`` is a soft membership vector and
    ``weights.sum() == k``. As ``temperature -> 0`` each row becomes a one-hot on the hard top-k
    (in order).
    """
    if scores.dim() != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if not 0 < k <= scores.numel():
        raise ValueError(f"k must be in [1, {scores.numel()}], got {k}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    rows = []
    remaining = scores
    for _ in range(k):
        w = torch.softmax(remaining / temperature, dim=-1)
        rows.append(w)
        # hard mask for the next step, gradient flows through the weights themselves
        remaining = remaining - w.detach() * (remaining.detach().abs().max() + 1.0)
    return torch.stack(rows)


def soft_greedy_weights(
    function: object,
    budget: int,
    temperature: float = 1.0,
) -> Tensor:
    """Differentiable greedy: ``(budget, n)`` weights from a function's marginal gains.

    The state is advanced with the *hard* argmax selection at each step (so the sequence of
    states is the greedy one) while the returned weights are the soft relaxations - the standard
    straight-through recipe for differentiable subset selection.
    """
    from .core.function import SubmodularFunction

    if not isinstance(function, SubmodularFunction):
        raise TypeError(f"expected a SubmodularFunction, got {type(function).__name__}")
    function.prepare(budget)
    state = function.initial_state()
    rows = []
    dead = torch.zeros(function.n, dtype=torch.bool, device=function.device)
    for _ in range(budget):
        g = function.gains(state).masked_fill(dead, float("-inf"))
        rows.append(torch.softmax(g / temperature, dim=-1))
        v = torch.argmax(g)
        state = function.update(state, v)
        dead.index_fill_(0, v.reshape(1), True)
    return torch.stack(rows)
