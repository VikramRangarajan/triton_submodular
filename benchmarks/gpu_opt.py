"""Optimised PyTorch baseline: torch.compile of the greedy step + manual CUDA-graph capture.

This is the "native PyTorch, done well" reference: the per-iteration gain/argmax/update body is
compiled with Inductor and the whole k-step loop (which is a fixed sequence of kernels with
data-dependent values but static shapes) is captured into one CUDA graph, so a call is a single
graph replay with no per-iteration launch overhead.
"""

import torch

torch._dynamo.config.recompile_limit = 64

_NEG = float("-inf")


def _gain(kind, s, y, thr):
    if kind == "fl":
        return torch.clamp(s - y, min=0).sum(1)
    if kind == "gc":
        return s.sum(1) - y
    if kind == "mc":
        return torch.minimum(s, thr - y).sum(1)
    if kind == "fb_sqrt":
        return (torch.sqrt(y + s) - torch.sqrt(y)).sum(1)
    if kind == "fb_sigmoid":
        return (torch.sigmoid(y + s) - torch.sigmoid(y)).sum(1)
    raise ValueError(kind)


def _update(kind, s, y, v, thr=1.0):
    row = torch.index_select(s, 0, v.view(1))[0]
    if kind == "fl":
        torch.maximum(y, row, out=y)
    elif kind == "gc":
        y.add_(row, alpha=2.0)
    elif kind == "mc":
        y.add_(row).clamp_(max=thr)
    elif kind in ("fb_sqrt", "fb_sigmoid"):
        y.add_(row)
    else:
        raise ValueError(kind)


class TorchGreedy:
    """Deterministic greedy for one (matrix, k, function) triple, as one captured CUDA graph."""

    def __init__(self, s, k, kind, thr=1.0, compile_step=True, use_graph=True, update_gain=True):
        self.s = s.contiguous()
        self.k = int(k)
        self.kind = kind
        self.thr = float(thr)
        self.update_gain = update_gain
        n, m = self.s.shape
        self.n, self.m = n, m
        dev = self.s.device
        self.y = torch.zeros(m, device=dev)
        self.dead = torch.zeros(n, dtype=torch.bool, device=dev)
        self.S = torch.zeros(self.k, dtype=torch.long, device=dev)
        self.pos = torch.zeros((), dtype=torch.long, device=dev)
        self.g = torch.empty(n, device=dev)
        self.row_sum = self.s.sum(1) if kind == "gc" else None
        self.diag = self.s.diag().clone() if kind == "gc" else None
        self._gain_fn = self._gain_argmax
        self._update_fn = self._update
        if compile_step:
            self._gain_fn = torch.compile(self._gain_argmax, fullgraph=True)
        self.use_graph = use_graph
        if use_graph:
            self._capture()
        else:
            self._run()

    def _gain(self):
        return _gain(self.kind, self.s, self.y, self.thr)

    def _gain_argmax(self):
        g = _gain(self.kind, self.s, self.y, self.thr)
        return torch.argmax(g.masked_fill(self.dead, _NEG))

    def _update(self, v):
        _update(self.kind, self.s, self.y, v, self.thr)

    def _run(self):
        self.y.zero_()
        if self.kind == "gc":
            self.y.copy_(self.diag)
        self.dead.zero_()
        self.S.zero_()
        self.pos.zero_()
        for _ in range(self.k):
            v = self._gain_fn()
            self.S.scatter_(0, self.pos, v)
            self.pos.add_(1)
            self._update_fn(v)
            self.dead.index_fill_(0, v.view(1), True)

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run()
        self.replay()

    def replay(self):
        if self.use_graph:
            self._graph.replay()
        else:
            self._run()
        return self.S


class TorchGreedyStoch:
    """Stochastic greedy as one captured CUDA graph.

    Sample rows are pre-drawn (with replacement, as the algorithm draws from the live pool) so the
    graph is static; the per-token work - evaluate ``ssize`` rows, mask dead ones, argmax, update the
    state - is identical to the fused kernel's.
    """

    def __init__(self, s, k, kind, ssize, thr=1.0, seed=0, compile_step=True, use_graph=True):
        self.s = s.contiguous()
        self.k = int(k)
        self.kind = kind
        self.thr = float(thr)
        self.ssize = int(ssize)
        n, m = self.s.shape
        self.n, self.m = n, m
        dev = self.s.device
        self.y = torch.zeros(m, device=dev)
        self.dead = torch.zeros(n, dtype=torch.bool, device=dev)
        self.S = torch.zeros(self.k, dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.rows = torch.randint(0, n, (self.k, self.ssize), generator=gen, device=dev)
        self.row_sum = self.s.sum(1) if kind == "gc" else None
        self.diag = self.s.diag().clone() if kind == "gc" else None
        self._gain_fn = self._gain_argmax
        if compile_step:
            self._gain_fn = torch.compile(self._gain_argmax, fullgraph=True)
        self.use_graph = use_graph
        if use_graph:
            self._capture()
        else:
            self._run()

    def _gain_argmax(self, sub, state_rows):
        if self.kind == "gc":
            g = sub.sum(1) - state_rows
        else:
            g = _gain(self.kind, sub, self.y, self.thr)
        return torch.argmax(g.masked_fill(self.dead_rows, _NEG))

    def _run(self):
        self.y.zero_()
        if self.kind == "gc":
            self.y.copy_(self.diag)
        self.dead.zero_()
        self.S.zero_()
        for t in range(self.k):
            rows = self.rows[t]
            sub = torch.index_select(self.s, 0, rows)
            self.dead_rows = torch.index_select(self.dead, 0, rows)
            state_rows = torch.index_select(self.y, 0, rows) if self.kind == "gc" else None
            j = self._gain_fn(sub, state_rows)
            v = torch.index_select(rows, 0, j.view(1))[0]
            self.S[t] = v
            _update(self.kind, self.s, self.y, v, self.thr)
            self.dead.index_fill_(0, v.view(1), True)

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run()
        self.replay()

    def replay(self):
        if self.use_graph:
            self._graph.replay()
        else:
            self._run()
        return self.S


def torch_opt(s, k, kind="fl", thr=1.0):
    return TorchGreedy(s, k, kind, thr=thr).replay()


def torch_opt_eager(s, k, kind="fl", thr=1.0):
    return TorchGreedy(s, k, kind, thr=thr, compile_step=False, use_graph=False).replay()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_baselines as base

    torch.manual_seed(0)
    s = torch.rand(1152, 1152, device="cuda")
    for k in (128, 512):
        idx = torch_opt(s, k)
        ref = base.flash_greedy(s, k)
        ref_val = base.fvalue(s, ref)
        val = base.fvalue(s, idx)
        print(f"k={k} opt={val:.6f} ref={ref_val:.6f} same={idx.tolist() == ref.tolist()}")
