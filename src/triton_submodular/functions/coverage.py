"""Coverage-family objectives: saturated coverage, set cover and probabilistic set cover."""

from __future__ import annotations

from typing import Literal

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor
from .facility_location import similarity_matrix
from .max_coverage import MaxCoverage


class SaturatedCoverage(MaxCoverage):
    """``f(X) = sum_v min(sum_{x in X} phi(x, v), alpha)`` over a similarity matrix.

    Same objective as :class:`MaxCoverage` but the data is a ``(n, n)`` similarity matrix (or
    features plus ``metric``), as in apricot's ``SaturatedCoverageSelection``.
    """

    name = "SaturatedCoverage"

    def __init__(
        self,
        data: Tensor,
        alpha: float = 1.0,
        metric: Literal["submodlib", "apricot"] | None = None,
    ) -> None:
        if metric is not None:
            data = similarity_matrix(data, metric)
        super().__init__(data, threshold=alpha)
        self.alpha = float(alpha)


class SetCover(SubmodularFunction):
    """Weighted set cover: ``f(A) = sum_u w_u * [concept u covered by A]``.

    ``data`` is a binary ``(n, concepts)`` incidence matrix.
    """

    name = "SetCover"
    monotone = True

    def __init__(self, data: Tensor, concept_weights: Tensor | None = None) -> None:
        super().__init__(data)
        if concept_weights is None:
            concept_weights = torch.ones(self.d, device=self.device, dtype=torch.float32)
        if concept_weights.shape != (self.d,):
            raise ValueError(
                f"concept_weights must have shape ({self.d},), got {tuple(concept_weights.shape)}"
            )
        self.concept_weights = concept_weights.to(device=self.device, dtype=torch.float32)

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        room = torch.clamp(1.0 - state, min=0.0)
        return (torch.minimum(rows.float(), room) * self.concept_weights).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return torch.minimum(state + self.row(idx).float(), torch.ones_like(state))

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        covered = self.data[idxs].float().sum(0) > 0
        return (covered.float() * self.concept_weights).sum()


class ProbabilisticSetCover(SubmodularFunction):
    """``f(X) = sum_u w_u (1 - prod_{x in X} (1 - p_xu))`` (submodlib's PSC).

    ``data`` holds coverage probabilities ``p_xu`` in ``[0, 1]``, shape ``(n, concepts)``.
    """

    name = "ProbabilisticSetCover"
    monotone = True

    def __init__(self, data: Tensor, concept_weights: Tensor | None = None) -> None:
        super().__init__(data)
        if bool((data < 0).any()) or bool((data > 1).any()):
            raise ValueError("probabilities must be in [0, 1]")
        if concept_weights is None:
            concept_weights = torch.ones(self.d, device=self.device, dtype=torch.float32)
        if concept_weights.shape != (self.d,):
            raise ValueError(
                f"concept_weights must have shape ({self.d},), got {tuple(concept_weights.shape)}"
            )
        self.concept_weights = concept_weights.to(device=self.device, dtype=torch.float32)

    def initial_state(self) -> Tensor:
        return torch.ones(self.d, device=self.device, dtype=torch.float32)

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        return ((state * rows.float()) * self.concept_weights).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state * (1.0 - self.row(idx).float())

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        if idxs.numel() == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        miss = torch.prod(1.0 - self.data[idxs].float(), dim=0)
        return ((1.0 - miss) * self.concept_weights).sum()


def _covered(data: Tensor, idxs: Tensor) -> Tensor:
    """Boolean concept mask covered by the rows ``idxs``."""
    return data[idxs].float().sum(0) > 0


class SetCoverConditionalGain(SetCover):
    """``f(A|P) = w(gamma(A) \\ gamma(P))``: concepts covered by ``A`` but not by the private set.

    The private rows' concepts are folded into the initial state, so the inherited gain
    machinery already excludes them.
    """

    name = "SetCoverConditionalGain"

    def __init__(
        self,
        data: Tensor,
        private_idxs: Tensor,
        concept_weights: Tensor | None = None,
    ) -> None:
        super().__init__(data, concept_weights)
        idx = torch.as_tensor(private_idxs, dtype=torch.long, device=self.device)
        if idx.numel() == 0:
            raise ValueError("private_idxs must be non-empty")
        self.private_mask: Tensor = _covered(self.data, idx)

    def initial_state(self) -> Tensor:
        return self.private_mask.float()

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        covered = _covered(self.data, idxs) | self.private_mask
        return (covered.float() * self.concept_weights).sum()


class SetCoverMutualInformation(SetCover):
    """``I(A; Q) = w(gamma(A) cap gamma(Q))``: weighted concepts shared with the query set."""

    name = "SetCoverMutualInformation"

    def __init__(
        self,
        data: Tensor,
        query_idxs: Tensor,
        concept_weights: Tensor | None = None,
    ) -> None:
        super().__init__(data, concept_weights)
        idx = torch.as_tensor(query_idxs, dtype=torch.long, device=self.device)
        if idx.numel() == 0:
            raise ValueError("query_idxs must be non-empty")
        self.query_mask: Tensor = _covered(self.data, idx)
        self.effective_weights: Tensor = self.concept_weights * self.query_mask.float()

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        room = torch.clamp(1.0 - state, min=0.0)
        return (torch.minimum(rows.float(), room) * self.effective_weights).sum(1)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        covered = _covered(self.data, idxs) & self.query_mask
        return (covered.float() * self.concept_weights).sum()


class ProbabilisticSetCoverConditionalGain(ProbabilisticSetCover):
    """``f(A|P) = sum_u w_u * Pbar_u(A) * P_u(P)``.

    Folding ``P_u(P)`` into the concept weights reduces it to the plain probabilistic cover.
    """

    name = "ProbabilisticSetCoverConditionalGain"

    def __init__(
        self,
        data: Tensor,
        private_idxs: Tensor,
        concept_weights: Tensor | None = None,
    ) -> None:
        idx = torch.as_tensor(private_idxs, dtype=torch.long, device=data.device)
        if idx.numel() == 0:
            raise ValueError("private_idxs must be non-empty")
        miss = torch.prod(1.0 - torch.index_select(data, 0, idx).float(), dim=0)
        w = (
            torch.ones(data.shape[1], device=data.device)
            if concept_weights is None
            else concept_weights
        )
        super().__init__(data, concept_weights=w.float() * miss)


class ProbabilisticSetCoverMutualInformation(ProbabilisticSetCover):
    """``I(A; Q) = sum_u w_u * Pbar_u(A) * Pbar_u(Q)``, again weights times the query factor."""

    name = "ProbabilisticSetCoverMutualInformation"

    def __init__(
        self,
        data: Tensor,
        query_idxs: Tensor,
        concept_weights: Tensor | None = None,
    ) -> None:
        idx = torch.as_tensor(query_idxs, dtype=torch.long, device=data.device)
        if idx.numel() == 0:
            raise ValueError("query_idxs must be non-empty")
        miss = torch.prod(1.0 - torch.index_select(data, 0, idx).float(), dim=0)
        w = (
            torch.ones(data.shape[1], device=data.device)
            if concept_weights is None
            else concept_weights
        )
        super().__init__(data, concept_weights=w.float() * miss)
