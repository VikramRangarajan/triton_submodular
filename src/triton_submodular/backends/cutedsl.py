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
def _better(v2, i2, v, i):
    return cutlass.Boolean(v2 > v) | (cutlass.Boolean(v2 == v) & cutlass.Boolean(i2 < i))


@cute.jit
def _top2_red(sm_v1, sm_i1, sm_v2, sm_i2, tidx, half: int):
    h = half
    while h > 0:
        if cutlass.Boolean(tidx < h):
            a1 = sm_v1[tidx]
            ai1 = sm_i1[tidx]
            a2 = sm_v2[tidx]
            ai2 = sm_i2[tidx]
            b1 = sm_v1[tidx + h]
            bi1 = sm_i1[tidx + h]
            b2 = sm_v2[tidx + h]
            bi2 = sm_i2[tidx + h]
            cond = _better(b1, bi1, a1, ai1)
            nb = a1
            nbi = ai1
            lv = b1
            li = bi1
            if cond:
                nb = b1
                nbi = bi1
                lv = a1
                li = ai1
            s = lv
            si = li
            if _better(a2, ai2, s, si):
                s = a2
                si = ai2
            if _better(b2, bi2, s, si):
                s = b2
                si = bi2
            if _better(s, si, nb, nbi):
                sm_v2[tidx] = nb
                sm_i2[tidx] = nbi
                sm_v1[tidx] = s
                sm_i1[tidx] = si
            else:
                sm_v1[tidx] = nb
                sm_i1[tidx] = nbi
                sm_v2[tidx] = s
                sm_i2[tidx] = si
        cute.arch.sync_threads()
        h = h // 2
    return sm_v1[0], sm_i1[0], sm_v2[0], sm_i2[0]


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
def _build(m: int, w: int, blk: int, mode: int, thr: float):
    half = blk // 2
    pw = 1 << (w - 1).bit_length()
    VEC = m % 4 == 0
    big = cutlass.Float32(-1e30)
    imax = cutlass.Int32(2147483647)
    neg = cutlass.Float32(-1.0)

    @cute.jit
    def cap(v, room):
        out = v
        if cutlass.Boolean(room < v):
            out = room
        return out

    @cute.jit
    def phi(x):
        sq = cute.math.sqrt(x)
        sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-x))
        y = cutlass.Float32(0.0)
        if mode == 3:
            y = sq
        if mode == 4:
            y = sg
        return y

    @cute.jit
    def gain_row(s, st, row, tidx, sm, half: int, m: int, blk: int):
        acc = cutlass.Float32(0.0)
        if VEC:
            j = tidx * 4
            while j < m:
                base = row * m + j
                if mode == 0:
                    d0 = s[base] - st[j]
                    d1 = s[base + 1] - st[j + 1]
                    d2 = s[base + 2] - st[j + 2]
                    d3 = s[base + 3] - st[j + 3]
                    if cutlass.Boolean(d0 > cutlass.Float32(0.0)):
                        acc += d0
                    if cutlass.Boolean(d1 > cutlass.Float32(0.0)):
                        acc += d1
                    if cutlass.Boolean(d2 > cutlass.Float32(0.0)):
                        acc += d2
                    if cutlass.Boolean(d3 > cutlass.Float32(0.0)):
                        acc += d3
                if mode == 2:
                    acc += cap(s[base], thr - st[j]) + cap(s[base + 1], thr - st[j + 1])
                    acc += cap(s[base + 2], thr - st[j + 2]) + cap(s[base + 3], thr - st[j + 3])
                if mode == 3 or mode == 4:
                    acc += (phi(st[j] + s[base]) - phi(st[j])) + (
                        phi(st[j + 1] + s[base + 1]) - phi(st[j + 1])
                    )
                    acc += (phi(st[j + 2] + s[base + 2]) - phi(st[j + 2])) + (
                        phi(st[j + 3] + s[base + 3]) - phi(st[j + 3])
                    )
                j += blk * 4
        else:
            j = tidx
            while j < m:
                if mode == 0:
                    d = s[row * m + j] - st[j]
                    if cutlass.Boolean(d > cutlass.Float32(0.0)):
                        acc += d
                if mode == 2:
                    acc += cap(s[row * m + j], thr - st[j])
                if mode == 3 or mode == 4:
                    acc += phi(st[j] + s[row * m + j]) - phi(st[j])
                j += blk
        return _sum_red(sm, acc, tidx, half)

    @cute.jit
    def step_state(st, s, row, tidx, m: int, blk: int):
        j = tidx
        while j < m:
            a = s[row * m + j]
            if mode == 0:
                if cutlass.Boolean(a > st[j]):
                    st[j] = a
            if mode == 2:
                st[j] = cap(st[j] + a, thr)
            if mode == 3 or mode == 4:
                st[j] = st[j] + a
            if mode == 1:
                st[j] = st[j] + cutlass.Float32(2.0) * a
            j += blk

    @cute.jit
    def tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk):
        v1 = big
        i1 = imax
        v2 = big
        i2 = imax
        il = tidx
        while il < pw:
            cv = ub[il]
            ci = ui[il]
            if _better(cv, ci, v1, i1):
                v2 = v1
                i2 = i1
                v1 = cv
                i1 = ci
            else:
                if _better(cv, ci, v2, i2):
                    v2 = cv
                    i2 = ci
            il += blk
        r1[tidx] = v1
        j1[tidx] = i1
        r2[tidx] = v2
        j2[tidx] = i2
        cute.arch.sync_threads()
        return _top2_red(r1, j1, r2, j2, tidx, half)

    @cute.kernel
    def _kernel(
        s: cute.Tensor,
        rs: cute.Tensor,
        g_a: cute.Tensor,
        t_a: cute.Tensor,
        u_a: cute.Tensor,
        ut_a: cute.Tensor,
        sout: cute.Tensor,
        gout: cute.Tensor,
        bar: cute.Tensor,
        n: cutlass.Int32,
        k: cutlass.Int32,
        T: cutlass.Int32,
        rec: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        r0 = bidx * w
        wa = min(n - r0, w)
        leader = cutlass.Boolean(tidx == 0)
        st = cute.arch.alloc_smem(cutlass.Float32, m)
        rsv = cute.arch.alloc_smem(cutlass.Float32, pw)
        ub = cute.arch.alloc_smem(cutlass.Float32, pw)
        ui = cute.arch.alloc_smem(cutlass.Int32, pw)
        r1 = cute.arch.alloc_smem(cutlass.Float32, blk)
        j1 = cute.arch.alloc_smem(cutlass.Int32, blk)
        r2 = cute.arch.alloc_smem(cutlass.Float32, blk)
        j2 = cute.arch.alloc_smem(cutlass.Int32, blk)
        sm = cute.arch.alloc_smem(cutlass.Float32, blk)
        phase = cutlass.Uint32(0)

        il = tidx
        while il < pw:
            ub[il] = big
            ui[il] = imax
            rsv[il] = cutlass.Float32(0.0)
            il += blk
        j = tidx
        while j < m:
            st[j] = cutlass.Float32(0.0)
            if mode == 1:
                st[j] = s[j * m + j]
            j += blk
        il = tidx
        while il < wa:
            ui[il] = r0 + il
            il += blk
        cute.arch.sync_threads()

        il = cutlass.Int32(0)
        while il < wa:
            if mode == 1:
                if cutlass.Boolean(tidx == 0):
                    rsv[il] = rs[r0 + il]
                    ub[il] = rs[r0 + il] - st[r0 + il]
            else:
                tot = gain_row(s, st, r0 + il, tidx, sm, half, m, blk)
                if cutlass.Boolean(tidx == 0):
                    ub[il] = tot
            il += 1

        cv0, ci0, _, _ = tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk)
        if cutlass.Boolean(tidx == 0):
            g_a[bidx] = cv0
            t_a[bidx] = ci0
        cute.arch.sync_threads()
        phase = _grid_sync(bar, phase, T, leader)

        if leader:
            bv = big
            bi = imax
            t = cutlass.Int32(0)
            while t < T:
                better = cutlass.Boolean(g_a[t] > bv) | (
                    cutlass.Boolean(g_a[t] == bv) & cutlass.Boolean(t_a[t] < bi)
                )
                if better:
                    bv = g_a[t]
                    bi = t_a[t]
                t += 1
            g_a[0] = bv
            t_a[0] = bi
        cute.arch.sync_threads()
        v = t_a[0]
        g0 = g_a[0]
        if cutlass.Boolean(tidx == 0):
            if cutlass.Boolean(bidx == 0):
                sout[0] = v
                gout[0] = g0
        step_state(st, s, v, tidx, m, blk)
        cute.arch.sync_threads()

        il = cutlass.Int32(0)
        while il < wa:
            if mode == 1:
                if cutlass.Boolean(tidx == 0):
                    ub[il] = rsv[il] - st[r0 + il]
            else:
                tot = gain_row(s, st, r0 + il, tidx, sm, half, m, blk)
                if cutlass.Boolean(tidx == 0):
                    ub[il] = tot
            il += 1
        if cutlass.Boolean(r0 <= v) & cutlass.Boolean(v < r0 + wa):
            if cutlass.Boolean(tidx == 0):
                ub[v - r0] = big
        cute.arch.sync_threads()

        nsel = cutlass.Int32(1)
        p = cutlass.Int32(0)
        rounds = cutlass.Int32(0)
        while cutlass.Boolean(nsel < k) & cutlass.Boolean(rounds < 4 * n):
            rounds = rounds + cutlass.Int32(1)
            cv, ci, uv, ui2 = tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk)
            have = cutlass.Boolean(ci < r0 + wa) & cutlass.Boolean(cv > neg)
            loc = ci - r0
            g = big
            if have:
                if mode == 1:
                    if cutlass.Boolean(tidx == 0):
                        g = rsv[loc] - st[ci]
                else:
                    tot = gain_row(s, st, ci, tidx, sm, half, m, blk)
                    if cutlass.Boolean(tidx == 0):
                        g = tot
            cute.arch.sync_threads()
            sure = cutlass.Boolean(ui2 < r0 + wa) & cutlass.Boolean(uv > big)
            if cutlass.Boolean(tidx == 0):
                g_a[p * rec + bidx] = g
                if have:
                    t_a[p * rec + bidx] = ci
                else:
                    t_a[p * rec + bidx] = cutlass.Int32(-1)
                if sure:
                    u_a[bidx] = uv
                    ut_a[bidx] = ui2
                else:
                    u_a[bidx] = big
                    ut_a[bidx] = imax
            cute.arch.sync_threads()
            phase = _grid_sync(bar, phase, T, leader)

            bv = big
            bi = imax
            ustar = big
            utok = imax
            t = cutlass.Int32(0)
            while t < T:
                gv = g_a[p * rec + t]
                tv = t_a[p * rec + t]
                better = cutlass.Boolean(gv > bv) | (
                    cutlass.Boolean(gv == bv) & cutlass.Boolean(tv < bi)
                )
                if better:
                    bv = gv
                    bi = tv
                if cutlass.Boolean(u_a[t] > big):
                    beyond = cutlass.Boolean(u_a[t] > ustar) | (
                        cutlass.Boolean(u_a[t] == ustar) & cutlass.Boolean(ut_a[t] < utok)
                    )
                    if beyond:
                        ustar = u_a[t]
                        utok = ut_a[t]
                t += 1
            tie = cutlass.Boolean(bv > ustar) | (
                cutlass.Boolean(bv == ustar) & cutlass.Boolean(bi < utok)
            )
            accept = cutlass.Boolean(bv > big) & cutlass.Boolean(nsel < k) & tie
            mine = cutlass.Boolean(have) & cutlass.Boolean(ci == bi)
            if accept:
                if cutlass.Boolean(tidx == 0):
                    if cutlass.Boolean(bidx == 0):
                        sout[nsel] = bi
                        gout[nsel] = bv
                step_state(st, s, bi, tidx, m, blk)
                cute.arch.sync_threads()
                if have:
                    if mine:
                        if cutlass.Boolean(tidx == 0):
                            ub[loc] = big
                    else:
                        if mode == 1:
                            if cutlass.Boolean(tidx == 0):
                                ub[loc] = rsv[loc] - st[ci]
                        else:
                            tot = gain_row(s, st, ci, tidx, sm, half, m, blk)
                            if cutlass.Boolean(tidx == 0):
                                ub[loc] = tot
                nsel = nsel + cutlass.Int32(1)
                p = p ^ cutlass.Int32(1)
            else:
                if have:
                    if cutlass.Boolean(tidx == 0):
                        ub[loc] = g
            cute.arch.sync_threads()

    @cute.jit
    def _go(s1, rs, g_a, t_a, u_a, ut_a, sout, gout, bar, n, k, t, rec):
        _kernel(s1, rs, g_a, t_a, u_a, ut_a, sout, gout, bar, n, k, t, rec).launch(
            grid=[t, 1, 1], block=[blk, 1, 1], cooperative=True
        )

    return _go


_BUFS = {}
_FNS = {}
_RS = {}


def _workspace(n, m, k, dev, t, mode, thr):
    key = (n, m, k, str(dev), mode, thr)
    bufs = _BUFS.get(key)
    if bufs is None:
        rec = max(t, BLOCK)
        bufs = (
            torch.empty(n, device=dev, dtype=torch.float32),
            torch.empty(2 * rec, device=dev, dtype=torch.float32),
            torch.empty(2 * rec, device=dev, dtype=torch.int32),
            torch.empty(rec, device=dev, dtype=torch.float32),
            torch.empty(rec, device=dev, dtype=torch.int32),
            torch.zeros(k, device=dev, dtype=torch.int32),
            torch.zeros(k, device=dev, dtype=torch.float32),
            torch.zeros(4, device=dev, dtype=torch.uint32),
        )
        _BUFS[key] = bufs
    bufs[7].zero_()
    return key, bufs


def maximize(function, budget: int):
    mode, thr = _spec(function)
    rs_host = None
    if mode == 1:
        fn_key = (function.data.data_ptr(), function.data.shape)
        rs_host = _RS.get(fn_key)
        if rs_host is None:
            rs_host = function.data.sum(1).contiguous()
            _RS[fn_key] = rs_host
    s = function.data
    n, m = s.shape
    dev = s.device
    t = min(torch.cuda.get_device_properties(dev).multi_processor_count, n)
    w = (n + t - 1) // t
    t = (n + w - 1) // w
    key, bufs = _workspace(n, m, budget, dev, t, mode, thr)
    if rs_host is not None:
        bufs[0].copy_(rs_host)
    s1 = s.reshape(-1)
    rec = max(t, BLOCK)
    fn = _FNS.get(key)
    if fn is None:
        fn = cute.compile(_build(m, w, BLOCK, mode, thr), s1, *bufs, n, budget, t, rec)
        _FNS[key] = fn
    fn(s1, *bufs, n, budget, t, rec)
    return bufs[5].long(), bufs[6].to(s.dtype)


def _spec(function):
    from ..functions.facility_location import FacilityLocation
    from ..functions.feature_based import FeatureBased
    from ..functions.graph_cut import GraphCut
    from ..functions.max_coverage import MaxCoverage

    kind = type(function)
    if kind is FacilityLocation:
        return (0, 0.0)
    if kind is GraphCut:
        return (1, 0.0)
    if kind is MaxCoverage:
        return (2, float(function.threshold))
    if kind is FeatureBased:
        concave = getattr(function, "concave", None)
        if concave == "sqrt":
            return (3, 0.0)
        if concave == "sigmoid":
            return (4, 0.0)
    return None


OPT_OUT = "SUBMODULAR_NO_CUTEDSL"


def supports(function, optimizer_type: str) -> bool:
    if os.environ.get(OPT_OUT) == "1":
        return False
    if optimizer_type not in ("NaiveGreedyTriton", "LazyGreedyTriton"):
        return False
    if _spec(function) is None:
        return False
    if not available():
        return False
    if torch.cuda.get_device_capability() != (8, 6):
        return False
    s = function.data
    if s.dtype != torch.float32 or not s.is_contiguous():
        return False
    if _spec(function)[0] == 1:
        return s.shape[0] == s.shape[1]
    return True
