"""Disparity-min: maximin diversity, the minimum dissimilarity to the rest of the ground set."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class DisparityMin(SubmodularFunction):
    """``f(X) = min_{i in X} sum_{j not in X} s_ij`` (submodlib's DispMin).

    Diversity as the worst-covered element of the selection. The state is
    ``[sel (k) | v (k) | count (1)]`` where ``v_x = sum_{j not in X} s_xj`` for every selected
    row ``x`` (``+inf`` in unused slots): the marginal of a candidate is
    ``min(min_x (v_x - s_xa), sum_{j not in X} s_aj - s_aa) - f(X)``.
    """

    name = "DisparityMin"
    monotone = False
    bounds_valid = False

    def __init__(self, data: Tensor) -> None:
        super().__init__(data)
        if self.n != self.d:
            raise ValueError("DisparityMin needs a square similarity matrix")
        self.row_sum: Tensor = data.float().sum(1)
        self.diag: Tensor = data.diagonal().float()

    def prepare(self, budget: int) -> None:
        if budget <= 0 or budget > self.n:
            raise ValueError(f"budget must be in [1, {self.n}], got {budget}")
        self._budget = int(budget)

    @property
    def budget(self) -> int:
        if not getattr(self, "_budget", 0):
            raise RuntimeError("DisparityMin needs prepare(budget) before use")
        return self._budget

    def _unpack(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        k = self.budget
        return state[:k], state[k : 2 * k], state[2 * k]

    def initial_state(self) -> Tensor:
        k = self.budget
        state = torch.empty(2 * k + 1, device=self.device, dtype=torch.float32)
        state[:k] = 0.0
        state[k : 2 * k] = float("inf")
        state[2 * k] = 0.0
        return state

    def _column_sums(self, sel: Tensor, used: Tensor) -> Tensor:
        rows = torch.index_select(self.data.float(), 0, sel.long())
        return (rows * used.unsqueeze(1)).sum(0)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        k = self.budget
        sel, v, count = self._unpack(state)
        used = torch.arange(k, device=self.device) < count
        rows = torch.index_select(self.data.float(), 0, sel.long())
        m1 = (v.unsqueeze(1) - rows).masked_fill(~used.unsqueeze(1), float("inf")).min(0).values
        m2 = self.row_sum - self._column_sums(sel, used) - self.diag
        new_f = torch.minimum(m1, m2)
        current = v.masked_fill(~used, float("inf")).min()
        g = torch.where(count > 0, new_f - current, m2)
        return g if idxs is None else g[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        k = self.budget
        sel, v, count = self._unpack(state)
        used = torch.arange(k, device=self.device) < count
        rows = torch.index_select(self.data.float(), 0, sel.long())
        col = torch.index_select(rows, 1, idx.reshape(1)).squeeze(1)
        v.sub_(torch.where(used, col, torch.zeros_like(col)))
        m2 = self.row_sum - self._column_sums(sel, used) - self.diag
        pos = count.long()
        sel.index_copy_(0, pos, idx.to(sel.dtype))
        v.index_copy_(0, pos, torch.index_select(m2, 0, idx.reshape(1)))
        count.add_(1.0)
        return state

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            # f(empty) is conventionally 0 so that the gains telescope into f(S)
            return torch.zeros((), device=self.device, dtype=torch.float32)
        sub = self.data.float()[idxs]
        return (self.row_sum[idxs] - sub[:, idxs].sum(1)).min()
