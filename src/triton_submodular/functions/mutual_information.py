"""Private-set objectives: conditional gain and mutual information for facility location.

Both are facility-location style objectives evaluated against a *private* (or query) set that the
selection should avoid, respectively cover. They share one state, ``y_i = max_{j in A} s_ij``, and
differ only in how the private similarity enters the per-element increment.
"""

from __future__ import annotations

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .graph_cut import GraphCut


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
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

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


def _private_matrix(
    data: Tensor, private_idxs: Tensor | None, private_sijs: Tensor | None
) -> Tensor:
    """Resolve the private/query similarity matrix from indices or a matrix."""
    if (private_idxs is None) == (private_sijs is None):
        raise ValueError("pass exactly one of private_idxs or private_sijs")
    if private_idxs is not None:
        idx = torch.as_tensor(private_idxs, dtype=torch.long, device=data.device)
        if idx.numel() == 0:
            raise ValueError("private_idxs must be non-empty")
        return torch.index_select(data, 1, idx).float()
    assert private_sijs is not None
    if private_sijs.shape[0] != data.shape[0]:
        raise ValueError(
            f"private_sijs must have {data.shape[0]} rows, got {tuple(private_sijs.shape)}"
        )
    return private_sijs.float()


class GraphCutConditionalGain(GraphCut):
    """``f(A|P) = f_lambda(A) - 2 lambda nu sum_{i in A, j in P} s_ij`` (submodlib's GCCG).

    ``hardness`` is ``nu``: a larger value penalises sharing similarity with the private set.
    """

    name = "GraphCutConditionalGain"

    def __init__(
        self,
        data: Tensor,
        private_idxs: Tensor | None = None,
        private_sijs: Tensor | None = None,
        hardness: float = 1.0,
    ) -> None:
        super().__init__(data, metric=None)
        if hardness <= 0:
            raise ValueError(f"hardness must be positive, got {hardness}")
        private = _private_matrix(data, private_idxs, private_sijs)
        self.penalty: Tensor = 2.0 * float(hardness) * private.sum(1)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        pen = self.penalty if idxs is None else self.penalty[idxs]
        return super().gains(state, idxs) - pen

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        total = super().evaluate(idxs)
        if idxs.numel() == 0:
            return total
        return total - self.penalty[idxs].sum()


class GraphCutMutualInformation(SubmodularFunction):
    """``I(A; Q) = 2 lambda sum_{i in A} sum_{j in Q} s_ij`` (submodlib's GCMI).

    Purely modular query relevance, i.e. the retrieval end of the spectrum: the gain of a row
    does not depend on what was already selected.
    """

    name = "GraphCutMutualInformation"
    monotone = True

    def __init__(
        self,
        data: Tensor,
        query_idxs: Tensor | None = None,
        query_sijs: Tensor | None = None,
        hardness: float = 2.0,
    ) -> None:
        super().__init__(data)
        if hardness <= 0:
            raise ValueError(f"hardness must be positive, got {hardness}")
        query = _private_matrix(data, query_idxs, query_sijs)
        self.relevance: Tensor = float(hardness) * query.sum(1)

    def initial_state(self) -> Tensor:
        return torch.zeros(1, device=self.device, dtype=torch.float32)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        return self.relevance if idxs is None else self.relevance[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        return self.relevance[idxs].sum()


class FacilityLocationVariantMutualInformation(SubmodularFunction):
    """``I(A; Q) = sum_{i in Q} max_{j in A} s_ij + eta sum_{i in A} max_{j in Q} s_ij`` (FL2MI).

    Unlike the saturated FL mutual information this one never saturates: it is the plain
    target-to-data coverage plus the data-to-query relevance of the selected rows. The state holds
    the running max over the selected rows for every query element, so its size is the number of
    query elements, not ``d``.
    """

    name = "FacilityLocationVariantMutualInformation"
    monotone = True

    def __init__(
        self,
        data: Tensor,
        query_idxs: Tensor | None = None,
        query_sijs: Tensor | None = None,
        eta: float = 1.0,
    ) -> None:
        super().__init__(data)
        if eta < 0:
            raise ValueError(f"eta must be non-negative, got {eta}")
        self.query_sijs = _private_matrix(data, query_idxs, query_sijs)
        self.query_relevance: Tensor = self.query_sijs.max(1).values
        self.eta = float(eta)

    def initial_state(self) -> Tensor:
        return torch.zeros(
            self.query_sijs.shape[1], device=self.device, dtype=torch.float32
        )

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.query_sijs if idxs is None else self.query_sijs[idxs]
        cover = torch.clamp(rows - state, min=0.0).sum(1)
        rel = self.query_relevance if idxs is None else self.query_relevance[idxs]
        return cover + self.eta * rel

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        row = torch.index_select(self.query_sijs, 0, idx.reshape(1))[0]
        return torch.maximum(state, row)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        cover = self.query_sijs[idxs].amax(0).sum()
        return cover + self.eta * self.query_relevance[idxs].sum()
