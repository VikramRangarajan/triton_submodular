"""Execution backends: the native PyTorch one and the fused CuteDSL one."""

from __future__ import annotations

from ..core.backend import Backend, GainFn
from .torch import TorchBackend, torch_backend


def get_backend(name: str = "torch", *, compile: bool = True, cudagraph: bool = True) -> Backend:
    """Resolve a backend by name.

    ``"torch"`` is the native PyTorch backend (``torch.compile`` + CUDA graphs), ``"cutedsl"``
    the fused kernel backend (falling back to the native one when no kernel is available).
    Automatic per-call selection lives in :meth:`SubmodularFunction.maximize`.
    """
    if name == "torch":
        return TorchBackend(compile=compile, cudagraph=cudagraph)
    if name == "cutedsl":
        from .cutedsl import cutedsl_backend

        return cutedsl_backend()
    raise ValueError(f"unknown backend {name!r}; expected 'torch' or 'cutedsl'")


__all__ = ["Backend", "GainFn", "TorchBackend", "get_backend", "torch_backend"]
