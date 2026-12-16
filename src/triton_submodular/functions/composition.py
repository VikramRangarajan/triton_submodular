"""Composition and generalisation: mixtures of objectives and concave-over-modular."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from ..core.function import SubmodularFunction
from ..core.types import Tensor


def _phi(name: str) -> Callable[[Tensor], Tensor]:
    table: dict[str, Callable[[Tensor], Tensor]] = {
        "sqrt": torch.sqrt,
        "log": torch.log1p,
        "sigmoid": torch.sigmoid,
        "min": lambda x: torch.clamp(x, max=1.0),
    }
    if name not in table:
        raise ValueError(f"unknown concave {name!r}; expected one of {sorted(table)}")
    return table[name]


class Mixture(SubmodularFunction):
    """Weighted sum of submodular functions over the same ground set.

    The state is the concatenation of the members' states, so any optimizer works unchanged.
    Mirrors apricot's ``MixtureSelection``.
    """

    name = "Mixture"
    monotone = True

    def __init__(
        self,
        functions: Sequence[SubmodularFunction],
        weights: Sequence[float] | None = None,
    ) -> None:
        if not functions:
            raise ValueError("Mixture needs at least one function")
        n = functions[0].n
        for f in functions:
            if f.n != n:
                raise ValueError("all Mixture members must share the same ground set")
        super().__init__(functions[0].data)
        self.functions = list(functions)
        if weights is None:
            weights = [1.0] * len(functions)
        if len(weights) != len(functions):
            raise ValueError(
                f"got {len(weights)} weights for {len(functions)} functions"
            )
        self.weights = [float(w) for w in weights]
        self._sizes: list[int] | None = None

    def prepare(self, budget: int) -> None:
        for f in self.functions:
            f.prepare(budget)
        self._sizes = [int(f.initial_state().numel()) for f in self.functions]

    @property
    def sizes(self) -> list[int]:
        if self._sizes is None:
            self._sizes = [int(f.initial_state().numel()) for f in self.functions]
        return self._sizes

    def initial_state(self) -> Tensor:
        return torch.cat([f.initial_state() for f in self.functions])

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        total: Tensor | None = None
        parts = torch.split(state, self.sizes)
        for f, w, st in zip(self.functions, self.weights, parts, strict=False):
            g = f.gains(st, idxs) * w
            total = g if total is None else total + g
        assert total is not None
        return total

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        parts = torch.split(state, self.sizes)
        return torch.cat([f.update(st, idx) for f, st in zip(self.functions, parts, strict=False)])

    def evaluate(self, idxs: Tensor) -> Tensor:
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        for f, w in zip(self.functions, self.weights, strict=False):
            total = total + w * f.evaluate(idxs)
        return total


class ConcaveOverModular(SubmodularFunction):
    """``f(X) = sum_t phi_t(sum_{i in X} w_it)`` over groups of columns.

    ``data`` is an ``(n, d)`` modular weight matrix. ``group_sizes`` partitions the ``d`` columns
    into contiguous groups (default: one group per column, which is exactly
    :class:`FeatureBased`); each group applies the concave function to the group's running sum.
    This is submodlib's ``ConcaveOverModularFunction``.
    """

    name = "ConcaveOverModular"
    monotone = True

    def __init__(
        self,
        data: Tensor,
        concave: str | Sequence[str] = "sqrt",
        group_sizes: Sequence[int] | None = None,
    ) -> None:
        super().__init__(data)
        if group_sizes is None:
            group_sizes = [1] * self.d
        if sum(group_sizes) != self.d:
            raise ValueError(f"group_sizes must sum to {self.d}, got {sum(group_sizes)}")
        self.group_sizes = [int(g) for g in group_sizes]
        names = [concave] * len(self.group_sizes) if isinstance(concave, str) else list(concave)
        if len(names) != len(self.group_sizes):
            raise ValueError("one concave function per group is required")
        self.phis = [_phi(nm) for nm in names]
        self._offsets = [0]
        for g in self.group_sizes:
            self._offsets.append(self._offsets[-1] + g)

    def initial_state(self) -> Tensor:
        return torch.zeros(self.d, device=self.device, dtype=self.state_dtype)

    def _apply(self, x: Tensor, sign: int) -> Tensor:
        out = torch.zeros_like(x, dtype=torch.float32)
        for t, phi in enumerate(self.phis):
            lo, hi = self._offsets[t], self._offsets[t + 1]
            out[..., lo:hi] = sign * phi(x[..., lo:hi])
        return out

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        rows = self.data if idxs is None else self.data[idxs]
        new = state.unsqueeze(0) + rows.float()
        return (self._apply(new, 1) - self._apply(state.unsqueeze(0), 1)).sum(1)

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        return state + self.row(idx).float()

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        sums = torch.zeros(self.d, device=self.device, dtype=self.state_dtype)
        if idxs.numel():
            sums = self.data[idxs].float().sum(0)
        return self._apply(sums, 1).sum()


class Clustered(SubmodularFunction):
    """Per-cluster objectives over a partitioned ground set (submodlib's ``ClusteredFunction``).

    ``functions[c]`` is a function on cluster ``c``; the global objective is
    ``f(X) = sum_c f_c(X cap C_c)``. The ground set is the concatenation of the clusters' ground
    sets, so a global index is a cluster index plus an offset. The state is the concatenation of
    the members' states and ``d`` is the sum of their feature sizes.
    """

    name = "Clustered"

    def __init__(self, functions: Sequence[SubmodularFunction]) -> None:
        if not functions:
            raise ValueError("Clustered needs at least one function")
        self.functions = list(functions)
        self._sizes = [f.n for f in self.functions]
        self._offsets = [0]
        for size in self._sizes:
            self._offsets.append(self._offsets[-1] + size)
        self._state_sizes: list[int] | None = None
        # The members own the real data (their widths may differ); the base only needs a
        # device/dtype and the total ground-set size for index validation.
        super().__init__(self.functions[0].data)
        self.n = self._offsets[-1]
        self.d = sum(f.d for f in self.functions)

    def prepare(self, budget: int) -> None:
        for f in self.functions:
            f.prepare(budget)
        self._state_sizes = [int(f.initial_state().numel()) for f in self.functions]

    @property
    def state_sizes(self) -> list[int]:
        if self._state_sizes is None:
            self._state_sizes = [int(f.initial_state().numel()) for f in self.functions]
        return self._state_sizes

    def initial_state(self) -> Tensor:
        return torch.cat([f.initial_state() for f in self.functions])

    def gains(self, state: Tensor, idxs: Tensor | None = None) -> Tensor:
        parts = torch.split(state, self.state_sizes)
        all_gains = torch.cat(
            [f.gains(st) for f, st in zip(self.functions, parts, strict=False)]
        )
        return all_gains if idxs is None else all_gains[idxs]

    def update(self, state: Tensor, idx: Tensor) -> Tensor:
        i = int(idx.reshape(-1)[0])
        cluster = max(c for c, off in enumerate(self._offsets[:-1]) if off <= i)
        local = i - self._offsets[cluster]
        parts = list(torch.split(state, self.state_sizes))
        parts[cluster] = self.functions[cluster].update(
            parts[cluster], torch.tensor([local], device=self.device)
        )
        return torch.cat(parts)

    def evaluate(self, idxs: Tensor) -> Tensor:
        idxs = self.check_idxs(idxs)
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        for c, f in enumerate(self.functions):
            lo, hi = self._offsets[c], self._offsets[c + 1]
            local = idxs[(idxs >= lo) & (idxs < hi)] - lo
            total = total + f.evaluate(local)
        return total
