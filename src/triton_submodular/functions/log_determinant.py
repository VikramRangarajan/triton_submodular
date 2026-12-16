"""Log-determinant diversity: ``f(S) = log det(L_S)`` over a PSD kernel."""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor

_TINY = torch.finfo(torch.float32).tiny


class LogDeterminant(SubmodularFunction):
    """Log-determinant of the selected submatrix of a PSD kernel (submodlib's LogDet).

    Greedy log-determinant keeps the Schur-complement diagonal ``c_i = L_ii - l_i^T L_S^{-1} l_i``
    (so a marginal gain is simply ``log c_i``), the inverse ``M = L_S^{-1}``, and the projection
    ``Z = M L_S^T``. All of it lives in one flat state tensor::

        [ c (n) | dead (n) | sel (k) | M (k*k) | Z (k*n) | count (1) ]

    An admission is one rank-one (Woodbury) update of ``M``/``Z`` plus ``c_i -= u_i^2 / c_a``,
    which is O(k n) work - the standard cost of greedy DPP-style selection.

    The layout depends on the budget, so :meth:`prepare` is called by the optimizer before a run;
    direct users of :meth:`initial_state` must call it too.
    """

    name = "LogDeterminant"
    monotone = True

    def __init__(self, data: Tensor, lambda_val: float = 1e-6) -> None:
        super().__init__(data)
        if self.n != self.d:
            raise ValueError("LogDeterminant needs a square kernel matrix")
        if lambda_val < 0:
            raise ValueError(f"lambda_val must be non-negative, got {lambda_val}")
        self.lambda_val = float(lambda_val)
        self._budget = 0
        self._kernel: Tensor | None = None

    # ----------------------------------------------------------------- set-up
    def kernel(self) -> Tensor:
        """The PSD kernel ``L + lambda I`` in float32 (built once)."""
        if self._kernel is None:
            eye = torch.eye(self.n, device=self.device, dtype=torch.float32)
            self._kernel = self.data.float() + self.lambda_val * eye
        return self._kernel

    def prepare(self, budget: int) -> None:
        if budget <= 0 or budget > self.n:
            raise ValueError(f"budget must be in [1, {self.n}], got {budget}")
        self._budget = int(budget)

    @property
    def budget(self) -> int:
        if self._budget <= 0:
            raise RuntimeError("LogDeterminant needs prepare(budget) before use")
        return self._budget

    def _offsets(self) -> tuple[int, ...]:
        n, k = self.n, self.budget
        o_c = 0
        o_dead = n
        o_sel = 2 * n
        o_m = o_sel + k
        o_z = o_m + k * k
        o_count = o_z + k * n
        return o_c, o_dead, o_sel, o_m, o_z, o_count

    def _unpack(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        n, k = self.n, self.budget
        o_c, o_dead, o_sel, o_m, o_z, o_count = self._offsets()
        return (
            state[o_c : o_c + n],
            state[o_dead : o_dead + n],
            state[o_sel : o_sel + k],
            state[o_m : o_m + k * k].view(k, k),
            state[o_z : o_z + k * n].view(k, n),
            state[o_count : o_count + 1],
        )

    # ------------------------------------------------------------------ state
    def initial_state(self) -> Tensor:
        n, k = self.n, self.budget
        state = torch.zeros(n + n + k + k * k + k * n + 1, device=self.device, dtype=torch.float32)
        c, _, _, _, _, _ = self._unpack(state)
        c.copy_(self.kernel().diagonal())
        return state

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        c, dead, _, _, _, _ = self._unpack(state)
        # a non-positive Schur complement means the row is linearly dependent: gain -inf
        g = torch.where(c > 0, torch.log(c), torch.full_like(c, float("-inf")))
        g = g.masked_fill(dead > 0, float("-inf"))
        return g if idxs is None else g[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        n, k = self.n, self.budget
        c, dead, sel, m, z_mat, count = self._unpack(state)
        kernel = self.kernel()
        a = idx.reshape(1)
        sel_l = sel.long()
        lsel = torch.index_select(kernel, 0, sel_l)  # (k, n)
        la = torch.index_select(kernel, 0, a)[0]  # (n,)
        l_a = torch.index_select(la, 0, sel_l)  # (k,)
        z = m @ l_a  # (k,)
        zl = z @ lsel  # (n,)
        u = la - zl  # (n,)
        ca = torch.clamp(torch.index_select(c, 0, a)[0], min=1e-12)
        c.sub_(u * u / ca)
        c.clamp_(min=_TINY)
        zc = z / ca
        z_mat.sub_(zc.unsqueeze(1) * u.unsqueeze(0))
        e = torch.nn.functional.one_hot(count.long().reshape(()), k).float()
        m.add_(zc.unsqueeze(1) * z.unsqueeze(0))
        m.sub_(zc.unsqueeze(1) * e.unsqueeze(0))
        m.sub_(e.unsqueeze(1) * zc.unsqueeze(0))
        m.add_(e.unsqueeze(1) * e.unsqueeze(0) / ca)
        z_mat.index_copy_(0, count.long(), (u / ca).unsqueeze(0))
        sel.index_copy_(0, count.long(), a.float())
        dead.index_fill_(0, a, 1.0)
        count.add_(1.0)
        return state

    # -------------------------------------------------------------- objective
    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        sub = self.kernel()[idxs][:, idxs]
        sign, logdet = torch.linalg.slogdet(sub)
        if float(sign) <= 0:
            return torch.tensor(float("-inf"), device=self.device)
        return logdet
