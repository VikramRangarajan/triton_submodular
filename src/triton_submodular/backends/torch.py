"""Native PyTorch backend: eager, ``torch.compile``, and CUDA-graph capture."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import torch

from ..core.backend import GainFn
from ..core.function import SubmodularFunction
from ..core.types import Tensor
from ..optimizers.base import Optimizer, get_optimizer
from ..optimizers.greedy import GreedyOptimizer

RunFn = Callable[[], tuple[Tensor, Tensor]]
GraphKey = tuple[int, int, tuple[object, ...]]


class TorchBackend:
    """Runs optimizers with native PyTorch.

    Parameters
    ----------
    compile:
        Wrap the gain function in ``torch.compile`` (one graph per function instance).
    cudagraph:
        Capture the whole selection loop in a CUDA graph when the optimizer's loop is static
        (no data-dependent control flow) and the data lives on CUDA.
    """

    name = "torch"

    def __init__(self, compile: bool = True, cudagraph: bool = True) -> None:
        self.do_compile = bool(compile)
        self.do_graph = bool(cudagraph)
        # keyed weakly by function so that a collected function cannot collide by id()
        self._graphs: weakref.WeakKeyDictionary[Any, dict[GraphKey, RunFn]] = (
            weakref.WeakKeyDictionary()
        )
        self._compiled: dict[Any, Any] = {}

    # ---------------------------------------------------------------- helpers
    def compile_fn(self, fn: Callable[..., Any], key: Any = None) -> Callable[..., Any]:
        """Compile ``fn`` once per ``key`` (defaults to the function object's identity)."""
        if not self.do_compile:
            return fn
        cache_key = id(fn) if key is None else key
        got = self._compiled.get(cache_key)
        if got is None:
            got = torch.compile(fn)
            self._compiled[cache_key] = got
        return got

    def compile_gains(self, function: SubmodularFunction) -> GainFn:
        return self.compile_fn(function.gains, key=("gains", id(function)))

    # -------------------------------------------------------------------- run
    def run(
        self,
        function: SubmodularFunction,
        optimizer: Optimizer | str,
        budget: int,
    ) -> tuple[Tensor, Tensor]:
        opt = get_optimizer(optimizer)
        if budget <= 0 or budget > function.n:
            raise ValueError(f"budget must be in [1, {function.n}], got {budget}")
        if not isinstance(opt, GreedyOptimizer):
            return opt.maximize(function, budget)
        gain = self.compile_gains(function)
        capturable = opt.can_capture() and self.do_graph and function.device.type == "cuda"
        if not capturable:
            return opt.run_eager(function, budget, gain)
        key: GraphKey = (int(function.data.data_ptr()), budget, opt.config())
        per_fn = self._graphs.setdefault(function, {})
        run = per_fn.get(key)
        if run is None:
            run = self._capture(opt, function, budget, gain)
            per_fn[key] = run
        return run()

    def _capture(
        self,
        opt: GreedyOptimizer,
        function: SubmodularFunction,
        budget: int,
        gain: GainFn,
    ) -> RunFn:
        run = opt.build(function, budget, gain)
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warm_idx, warm_gain = run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()

        def replay() -> tuple[Tensor, Tensor]:
            graph.replay()
            return warm_idx.clone(), warm_gain.clone()

        return replay


def torch_backend(compile: bool = True, cudagraph: bool = True) -> TorchBackend:
    return TorchBackend(compile=compile, cudagraph=cudagraph)
