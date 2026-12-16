"""Shared types for the submodular core."""

from __future__ import annotations

from typing import TypeAlias

import torch

Tensor: TypeAlias = torch.Tensor

#: Storage dtypes we support for the data matrix. Gains are always accumulated in float32.
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)

#: dtype used for every reduction, so that fp16/bf16 inputs keep fp32 accuracy.
ACC_DTYPE = torch.float32


def check_matrix(data: Tensor, name: str = "data") -> None:
    """Validate that ``data`` is a 2-D floating point matrix we can handle."""
    if not isinstance(data, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(data).__name__}")
    if data.dim() != 2:
        raise ValueError(f"{name} must be 2-D (n, d), got shape {tuple(data.shape)}")
    if data.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"{name} dtype must be one of {SUPPORTED_DTYPES}, got {data.dtype}")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(data.shape)}")


def as_float32(data: Tensor) -> Tensor:
    """Return ``data`` in float32 (no copy when it already is)."""
    return data if data.dtype == torch.float32 else data.to(torch.float32)
