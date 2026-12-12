from __future__ import annotations

import os
from functools import cache

import cutlass
import cutlass.cute as cute
import torch

BLOCK = 256


def available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


@cute.jit
def _sum_red(sm, acc, tidx, half: int):
    sm[tidx] = acc
    cute.arch.sync_threads()
    h = half
    while h > 0:
        if cutlass.Boolean(tidx < h):
            sm[tidx] = sm[tidx] + sm[tidx + h]
        cute.arch.sync_threads()
        h = h // 2
    return sm[0]


@cute.jit
def _argmax_red(sm_v, sm_i, tidx, half: int):
    h = half
    while h > 0:
        if cutlass.Boolean(tidx < h):
            a = sm_v[tidx]
            b = sm_v[tidx + h]
            ai = sm_i[tidx]
            bi = sm_i[tidx + h]
            better = cutlass.Boolean(b > a) | (cutlass.Boolean(b == a) & cutlass.Boolean(bi < ai))
            if better:
                sm_v[tidx] = b
                sm_i[tidx] = bi
        cute.arch.sync_threads()
        h = h // 2
    return sm_v[0], sm_i[0]


@cute.jit
def _grid_sync(bar, phase, nblocks, leader):
    cute.arch.sync_threads()
    if leader:
        old = cute.arch.atomic_add(bar.iterator, cutlass.Uint32(1), sem="acq_rel", scope="gpu")
        target = nblocks * (phase + cutlass.Uint32(1))
        if (old + cutlass.Uint32(1)) == target:
            cute.arch.atomic_add(bar.iterator + 1, cutlass.Uint32(1), sem="acq_rel", scope="gpu")
        spin = cutlass.Int32(0)
        seen = cute.arch.atomic_add(bar.iterator + 1, cutlass.Uint32(0), sem="acquire", scope="gpu")
        while cutlass.Boolean(seen <= phase) & cutlass.Boolean(spin < cutlass.Int32(200000000)):
            seen = cute.arch.atomic_add(
                bar.iterator + 1, cutlass.Uint32(0), sem="acquire", scope="gpu"
            )
            spin += 1
    cute.arch.sync_threads()
    return phase + cutlass.Uint32(1)


@cache
def _build(m: int, w: int, blk: int):
    half = blk // 2
    pw = 1 << (w - 1).bit_length()
    big = cutlass.Float32(-1e30)
    imax = cutlass.Int32(2147483647)

    @cute.kernel
    def _kernel(
        s: cute.Tensor,
        rec_g: cute.Tensor,
        rec_t: cute.Tensor,
        ctl: cute.Tensor,
        ctlf: cute.Tensor,
        sout: cute.Tensor,
        gout: cute.Tensor,
        bar: cute.Tensor,
        n: cutlass.Int32,
        k: cutlass.Int32,
        T: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        r0 = bidx * w
        wa = min(n - r0, w)
        leader = cutlass.Boolean(tidx == 0)
        ys = cute.arch.alloc_smem(cutlass.Float32, m)
        sm = cute.arch.alloc_smem(cutlass.Float32, blk)
        rs = cute.arch.alloc_smem(cutlass.Float32, pw)
        rsi = cute.arch.alloc_smem(cutlass.Int32, pw)
        phase = cutlass.Uint32(0)

        il = cutlass.Int32(0)
        while il < wa:
            acc = cutlass.Float32(0.0)
            j = tidx
            while j < m:
                acc += s[(r0 + il) * m + j]
                j += blk
            tot = _sum_red(sm, acc, tidx, half)
            if cutlass.Boolean(tidx == 0):
                rs[il] = tot
                rsi[il] = il
            il += 1
        il = wa + tidx
        while il < pw:
            rs[il] = big
            rsi[il] = imax
            il += blk
        cute.arch.sync_threads()
        v0, i0 = _argmax_red(rs, rsi, tidx, pw // 2)
        if cutlass.Boolean(tidx == 0):
            rec_g[bidx] = v0
            rec_t[bidx] = r0 + i0
        phase = _grid_sync(bar, phase, T, leader)
        if cutlass.Boolean(tidx == 0):
            bv = big
            bi = imax
            t = cutlass.Int32(0)
            while t < T:
                better = cutlass.Boolean(rec_g[t] > bv) | (
                    cutlass.Boolean(rec_g[t] == bv) & cutlass.Boolean(rec_t[t] < bi)
                )
                if better:
                    bv = rec_g[t]
                    bi = rec_t[t]
                t += 1
            ctl[0] = bi
            ctlf[0] = bv
        cute.arch.sync_threads()
        v = ctl[0]
        g0 = ctlf[0]
        if cutlass.Boolean(tidx == 0) & cutlass.Boolean(bidx == 0):
            sout[0] = v
            gout[0] = g0
        j = tidx
        while j < m:
            ys[j] = s[v * m + j]
            j += blk
        cute.arch.sync_threads()

        nsel = cutlass.Int32(1)
        while nsel < k:
            il = cutlass.Int32(0)
            while il < wa:
                acc = cutlass.Float32(0.0)
                j = tidx
                while j < m:
                    d = s[(r0 + il) * m + j] - ys[j]
                    if cutlass.Boolean(d > cutlass.Float32(0.0)):
                        acc += d
                    j += blk
                tot = _sum_red(sm, acc, tidx, half)
                if cutlass.Boolean(tidx == 0):
                    rs[il] = tot
                    rsi[il] = r0 + il
                il += 1
            il = wa + tidx
            while il < pw:
                rs[il] = big
                rsi[il] = imax
                il += blk
            cute.arch.sync_threads()
            bg, bt = _argmax_red(rs, rsi, tidx, pw // 2)
            if cutlass.Boolean(tidx == 0):
                rec_g[bidx] = bg
                rec_t[bidx] = bt
            phase = _grid_sync(bar, phase, T, leader)
            if cutlass.Boolean(tidx == 0):
                bv = big
                bi = imax
                t = cutlass.Int32(0)
                while t < T:
                    better = cutlass.Boolean(rec_g[t] > bv) | (
                        cutlass.Boolean(rec_g[t] == bv) & cutlass.Boolean(rec_t[t] < bi)
                    )
                    if better:
                        bv = rec_g[t]
                        bi = rec_t[t]
                    t += 1
                ctl[0] = bi
                ctlf[0] = bv
            cute.arch.sync_threads()
            phase = _grid_sync(bar, phase, T, leader)
            tok = ctl[0]
            if cutlass.Boolean(tidx == 0) & cutlass.Boolean(bidx == 0):
                sout[nsel] = tok
                gout[nsel] = ctlf[0]
            j = tidx
            while j < m:
                a = s[tok * m + j]
                if cutlass.Boolean(a > ys[j]):
                    ys[j] = a
                j += blk
            cute.arch.sync_threads()
            nsel = nsel + cutlass.Int32(1)

    @cute.jit
    def _go(s1, rec_g, rec_t, ctl, ctlf, sout, gout, bar, n, k, t):
        _kernel(s1, rec_g, rec_t, ctl, ctlf, sout, gout, bar, n, k, t).launch(
            grid=[t, 1, 1], block=[blk, 1, 1], cooperative=True
        )

    return _go


def maximize(function, budget: int):
    s = function.data
    n, m = s.shape
    dev = s.device
    t = min(torch.cuda.get_device_properties(dev).multi_processor_count, n)
    w = (n + t - 1) // t
    t = (n + w - 1) // w
    rec = max(t, BLOCK)
    rec_g = torch.empty(rec, device=dev, dtype=torch.float32)
    rec_t = torch.empty(rec, device=dev, dtype=torch.int32)
    ctl = torch.zeros(4, device=dev, dtype=torch.int32)
    ctlf = torch.zeros(2, device=dev, dtype=torch.float32)
    sout = torch.zeros(budget, device=dev, dtype=torch.int32)
    gout = torch.zeros(budget, device=dev, dtype=torch.float32)
    bar = torch.zeros(1, device=dev, dtype=torch.int32)
    _build(m, w, BLOCK)(s.reshape(-1), rec_g, rec_t, ctl, ctlf, sout, gout, bar, n, budget, t)
    return sout.long(), gout.to(s.dtype)


OPT_IN = "SUBMODULAR_CUTEDSL"


def supports(function, optimizer_type: str) -> bool:
    from ..functions.facility_location import FacilityLocation

    if os.environ.get(OPT_IN) != "1":
        return False
    if optimizer_type != "NaiveGreedyTriton" or type(function) is not FacilityLocation:
        return False
    if not available():
        return False
    if torch.cuda.get_device_capability() != (8, 6):
        return False
    return function.data.dtype == torch.float32 and function.data.is_contiguous()
