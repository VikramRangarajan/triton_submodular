"""Private-set objectives: conditional gain and mutual information for facility location.

Both are facility-location style objectives evaluated against a *private* (or query) set that the
selection should avoid, respectively cover. They share one state, ``y_i = max_{j in A} s_ij``, and
differ only in how the private similarity enters the per-element increment.
"""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


class _PrivateFacilityLocation(SubmodularFunction):
    """Shared state machinery for the private-set facility-location variants."""

    hardness: float = 1.0

    def __init__(
        self,
        data: Tensor,
        private_idxs: Tensor | None = None,
        private_sijs: Tensor | None = None,
        hardness: float = 1.0,
    ) -> None:
        super().__init__(data)
        if self.n != self.d:
            raise ValueError(f"{type(self).__name__} needs a square similarity matrix")
        if (private_idxs is None) == (private_sijs is None):
            raise ValueError("pass exactly one of private_idxs or private_sijs")
        if private_idxs is not None:
            idx = torch.as_tensor(private_idxs, dtype=torch.long, device=self.device)
            if idx.numel() == 0:
                raise ValueError("private_idxs must be non-empty")
            private_sijs = torch.index_select(self.data, 1, idx)
        assert private_sijs is not None
        if private_sijs.shape[0] != self.n:
            raise ValueError(
                f"private_sijs must have {self.n} rows, got {tuple(private_sijs.shape)}"
            )
        if hardness <= 0:
            raise ValueError(f"hardness must be positive, got {hardness}")
        self.hardness = float(hardness)
        self.private_sijs = private_sijs.float()
        self._base: Tensor = self.hardness * self.private_sijs.max(1).values

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=torch.float32)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return torch.maximum(state, self.row(idx).float())


class FacilityLocationConditionalGain(_PrivateFacilityLocation):
    """``f(A | P) = sum_i max(max_{j in A} s_ij - nu * max_{j in P} s_ij, 0)``.

    ``nu`` is ``hardness``: a larger value enforces stricter privacy irrelevance.
    """

    name = "FacilityLocationConditionalGain"

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        base = self._base
        old = torch.clamp(state - base, min=0)
        new = torch.clamp(torch.maximum(state.unsqueeze(0), rows.float()) - base, min=0)
        return (new - old).sum(1)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        covered = self.data[idxs].float().amax(0)
        return torch.clamp(covered - self._base, min=0).sum()


class FacilityLocationMutualInformation(_PrivateFacilityLocation):
    """``I(A; Q) = sum_i min(max_{j in A} s_ij, eta * max_{j in Q} s_ij)``.

    ``eta`` is ``hardness``: it scales how much of the query similarity can be claimed.
    """

    name = "FacilityLocationMutualInformation"

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        cap = self._base
        old = torch.minimum(state, cap)
        new = torch.minimum(torch.maximum(state.unsqueeze(0), rows.float()), cap)
        return (new - old).sum(1)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        covered = self.data[idxs].float().amax(0)
        return torch.minimum(covered, self._base).sum()
