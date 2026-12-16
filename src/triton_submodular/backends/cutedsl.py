from __future__ import annotations

import os
import weakref
from collections.abc import Callable
from functools import cache
from typing import Any

import cutlass
import cutlass.cute as cute
import torch

from ..core.types import Tensor

BLOCK = 256

# The CuteDSL frontend is dynamically typed: tensor element access yields a union of scalar,
# tensor and tuple types, so a few expressions inside the kernel bodies need targeted ignores.


def available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


NW_BLOCK = BLOCK // 32


@cute.jit
def _sum_red(sm, acc, tidx, half: int):
    acc = cute.arch.warp_reduction_sum(acc)
    warp = cute.arch.warp_idx()
    lane = tidx - warp * cutlass.Int32(32)
    if cutlass.Boolean(lane == 0):
        sm[warp] = acc
    cute.arch.sync_threads()
    if cutlass.Boolean(warp == 0):
        v = cutlass.Float32(0.0)
        if cutlass.Boolean(lane < cutlass.Int32(NW_BLOCK)):
            v = sm[lane]
        v = cute.arch.warp_reduction_sum(v)
        if cutlass.Boolean(lane == 0):
            sm[0] = v
    cute.arch.sync_threads()
    return sm[0]


@cute.jit
def _better(v2, i2, v, i):
    return cutlass.Boolean(v2 > v) | (cutlass.Boolean(v2 == v) & cutlass.Boolean(i2 < i))


@cute.jit
def _argmax_warp(v, i):
    for off in (16, 8, 4, 2, 1):
        ov = cute.arch.shuffle_sync_bfly(v, offset=off, mask=-1, mask_and_clamp=31)
        oi = cute.arch.shuffle_sync_bfly(i, offset=off, mask=-1, mask_and_clamp=31)
        if _better(ov, oi, v, i):
            v = ov
            i = oi
    return v, i


@cute.jit
def _top2_warp(v1, i1, v2, i2):
    for off in (16, 8, 4, 2, 1):
        w1 = cute.arch.shuffle_sync_bfly(v1, offset=off, mask=-1, mask_and_clamp=31)
        wi1 = cute.arch.shuffle_sync_bfly(i1, offset=off, mask=-1, mask_and_clamp=31)
        w2 = cute.arch.shuffle_sync_bfly(v2, offset=off, mask=-1, mask_and_clamp=31)
        wi2 = cute.arch.shuffle_sync_bfly(i2, offset=off, mask=-1, mask_and_clamp=31)
        cond = _better(w1, wi1, v1, i1)
        nb = v1
        nbi = i1
        lv = w1
        li = wi1
        if cond:
            nb = w1
            nbi = wi1
            lv = v1
            li = i1
        s = lv
        si = li
        if _better(v2, i2, s, si):
            s = v2
            si = i2
        if _better(w2, wi2, s, si):
            s = w2
            si = wi2
        if _better(s, si, nb, nbi):
            v2 = nb
            i2 = nbi
            v1 = s
            i1 = si
        else:
            v1 = nb
            i1 = nbi
            v2 = s
            i2 = si
    return v1, i1, v2, i2


@cute.jit
def _top2_red(sm_v1, sm_i1, sm_v2, sm_i2, tidx, half: int):
    v1 = sm_v1[tidx]
    i1 = sm_i1[tidx]
    v2 = sm_v2[tidx]
    i2 = sm_i2[tidx]
    v1, i1, v2, i2 = _top2_warp(v1, i1, v2, i2)
    warp = cute.arch.warp_idx()
    lane = tidx - warp * cutlass.Int32(32)
    if cutlass.Boolean(lane == 0):
        sm_v1[warp] = v1
        sm_i1[warp] = i1
        sm_v2[warp] = v2
        sm_i2[warp] = i2
    cute.arch.sync_threads()
    if cutlass.Boolean(warp == 0):
        v1 = cutlass.Float32(-1e30)
        i1 = cutlass.Int32(2147483647)
        v2 = cutlass.Float32(-1e30)
        i2 = cutlass.Int32(2147483647)
        if cutlass.Boolean(lane < cutlass.Int32(NW_BLOCK)):
            v1 = sm_v1[lane]
            i1 = sm_i1[lane]
            v2 = sm_v2[lane]
            i2 = sm_i2[lane]
        v1, i1, v2, i2 = _top2_warp(v1, i1, v2, i2)
        if cutlass.Boolean(lane == 0):
            sm_v1[0] = v1
            sm_i1[0] = i1
            sm_v2[0] = v2
            sm_i2[0] = i2
    cute.arch.sync_threads()
    return sm_v1[0], sm_i1[0], sm_v2[0], sm_i2[0]


@cute.jit
def _grid_sync(bar, phase, nblocks, leader):
    cute.arch.sync_threads()
    if leader:
        cute.arch.red(
            bar.iterator,
            cutlass.Uint32(1),
            op="add",
            dtype=cutlass.Uint32,
            sem="release",
            scope="gpu",
        )
        target = nblocks * (phase + cutlass.Uint32(1))
        spin = cutlass.Int32(0)
        seen = cute.arch.load(bar.iterator, cutlass.Uint32, sem="acquire", scope="gpu")
        while cutlass.Boolean(seen < target) & cutlass.Boolean(spin < cutlass.Int32(200000000)):
            cute.arch.nanosleep(sleep_time=64)
            seen = cute.arch.load(bar.iterator, cutlass.Uint32, sem="acquire", scope="gpu")
            spin += 1
    cute.arch.sync_threads()
    return phase + cutlass.Uint32(1)


@cute.jit
def _argmax_red(sm_v, sm_i, tidx, half: int):
    v = sm_v[tidx]
    i = sm_i[tidx]
    v, i = _argmax_warp(v, i)
    warp = cute.arch.warp_idx()
    lane = tidx - warp * cutlass.Int32(32)
    if cutlass.Boolean(lane == 0):
        sm_v[warp] = v
        sm_i[warp] = i
    cute.arch.sync_threads()
    if cutlass.Boolean(warp == 0):
        v = cutlass.Float32(-1e30)
        i = cutlass.Int32(2147483647)
        if cutlass.Boolean(lane < cutlass.Int32(NW_BLOCK)):
            v = sm_v[lane]
            i = sm_i[lane]
        v, i = _argmax_warp(v, i)
        if cutlass.Boolean(lane == 0):
            sm_v[0] = v
            sm_i[0] = i
    cute.arch.sync_threads()
    return sm_v[0], sm_i[0]


@cute.jit
def _rec_best(vals, idxs, base, count, sv, si, tidx, blk: int, half: int, big, imax):
    il = tidx
    while il < blk:
        if cutlass.Boolean(il < count):
            sv[il] = vals[base + il]
            si[il] = idxs[base + il]
        else:
            sv[il] = big
            si[il] = imax
        il += blk
    cute.arch.sync_threads()
    return _argmax_red(sv, si, tidx, half)


@cute.jit
def _rec_best2(v1, i1, v2, i2, base1, base2, count, p1, q1, p2, q2, tidx, blk: int, half: int):
    il = tidx
    while il < blk:
        if cutlass.Boolean(il < count):
            p1[il] = v1[base1 + il]
            q1[il] = i1[base1 + il]
            p2[il] = v2[base2 + il]
            q2[il] = i2[base2 + il]
        else:
            p1[il] = cutlass.Float32(-1e30)
            q1[il] = cutlass.Int32(2147483647)
            p2[il] = cutlass.Float32(-1e30)
            q2[il] = cutlass.Int32(2147483647)
        il += blk
    cute.arch.sync_threads()
    h = half
    while h > 0:
        if cutlass.Boolean(tidx < h):
            a = p1[tidx]
            b = p1[tidx + h]
            ai = q1[tidx]
            bi = q1[tidx + h]
            if cutlass.Boolean(b > a) | (cutlass.Boolean(b == a) & cutlass.Boolean(bi < ai)):
                p1[tidx] = b
                q1[tidx] = bi
            a2 = p2[tidx]
            b2 = p2[tidx + h]
            ai2 = q2[tidx]
            bi2 = q2[tidx + h]
            if cutlass.Boolean(b2 > a2) | (cutlass.Boolean(b2 == a2) & cutlass.Boolean(bi2 < ai2)):
                p2[tidx] = b2
                q2[tidx] = bi2
        cute.arch.sync_threads()
        h = h // 2
    return p1[0], q1[0], p2[0], q2[0]


@cache
def _build(m: int, w: int, blk: int, mode: int, thr: float, sweep: bool = False):
    half = blk // 2
    NW = blk // 32
    pw = 1 << (w - 1).bit_length()
    VEC = m % 4 == 0
    VEC8 = m % 8 == 0
    big = cutlass.Float32(-1e30)
    imax = cutlass.Int32(2147483647)
    neg = cutlass.Float32(-1.0)
    PROF = os.environ.get("SUBMODULAR_PROFILE") == "1"
    SWEEP = sweep

    @cute.jit
    def cap(v, room):
        out = v.to(cutlass.Float32)
        if cutlass.Boolean(room < v):
            out = room
        return out

    @cute.jit
    def vmax(a, b):
        out = a
        if cutlass.Boolean(b > a):
            out = b.to(cutlass.Float32)
        return out

    @cute.jit
    def vmin(a, b):
        out = a
        if cutlass.Boolean(b < a):
            out = b.to(cutlass.Float32)
        return out

    @cute.jit
    def relu(x):
        out = x
        if cutlass.Boolean(x < cutlass.Float32(0.0)):
            out = cutlass.Float32(0.0)
        return out

    @cute.jit
    def phi(x):
        sq = cute.math.sqrt(x, approx=True)
        sg = cute.math.rcp(
            cutlass.Float32(1.0)
            + cute.math.exp2(-x * cutlass.Float32(1.4426950408889634), approx=True),
            approx=True,
        )
        y = cutlass.Float32(0.0)
        if mode == 3:
            y = sq
        if mode == 4:
            y = sg
        return y

    @cute.jit
    def acc4(s, st, wf, base, j, acc):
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
        if mode == 5:
            acc += wf[j] * cap(s[base], thr - st[j])
            acc += wf[j + 1] * cap(s[base + 1], thr - st[j + 1])
            acc += wf[j + 2] * cap(s[base + 2], thr - st[j + 2])
            acc += wf[j + 3] * cap(s[base + 3], thr - st[j + 3])
        if mode == 3 or mode == 4:
            acc += phi(st[j] + s[base]) + phi(st[j + 1] + s[base + 1])
            acc += phi(st[j + 2] + s[base + 2]) + phi(st[j + 3] + s[base + 3])
        if mode == 6:
            acc += relu(vmax(st[j], s[base]) - wf[j]) - relu(st[j] - wf[j])
            acc += relu(vmax(st[j + 1], s[base + 1]) - wf[j + 1]) - relu(st[j + 1] - wf[j + 1])
            acc += relu(vmax(st[j + 2], s[base + 2]) - wf[j + 2]) - relu(st[j + 2] - wf[j + 2])
            acc += relu(vmax(st[j + 3], s[base + 3]) - wf[j + 3]) - relu(st[j + 3] - wf[j + 3])
        if mode == 7:
            acc += vmin(vmax(st[j], s[base]), wf[j]) - vmin(st[j], wf[j])
            acc += vmin(vmax(st[j + 1], s[base + 1]), wf[j + 1]) - vmin(st[j + 1], wf[j + 1])
            acc += vmin(vmax(st[j + 2], s[base + 2]), wf[j + 2]) - vmin(st[j + 2], wf[j + 2])
            acc += vmin(vmax(st[j + 3], s[base + 3]), wf[j + 3]) - vmin(st[j + 3], wf[j + 3])
        if mode == 8:
            acc += wf[j] * st[j] * s[base] + wf[j + 1] * st[j + 1] * s[base + 1]
            acc += wf[j + 2] * st[j + 2] * s[base + 2] + wf[j + 3] * st[j + 3] * s[base + 3]
        return acc

    @cute.jit
    def scan_row(s, st, wf, row, idx, units: int, m: int):
        acc = cutlass.Float32(0.0)
        if VEC8:
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            j = idx * 8
            step = units * 8
            while j < m:
                base = row * m + j
                a0 = acc4(s, st, wf, base, j, a0)
                a1 = acc4(s, st, wf, base + 4, j + 4, a1)
                j += step
            acc = a0 + a1
        elif VEC:
            j = idx * 4
            step = units * 4
            while j < m:
                acc = acc4(s, st, wf, row * m + j, j, acc)
                j += step
        else:
            j = idx
            while j < m:
                if mode == 0:
                    d = s[row * m + j] - st[j]
                    if cutlass.Boolean(d > cutlass.Float32(0.0)):
                        acc += d
                if mode == 2:
                    acc += cap(s[row * m + j], thr - st[j])
                if mode == 5:
                    acc += wf[j] * cap(s[row * m + j], thr - st[j])
                if mode == 6:
                    acc += relu(vmax(st[j], s[row * m + j]) - wf[j]) - relu(st[j] - wf[j])
                if mode == 7:
                    acc += vmin(vmax(st[j], s[row * m + j]), wf[j]) - vmin(st[j], wf[j])
                if mode == 8:
                    acc += wf[j] * st[j] * s[row * m + j]
                if mode == 3 or mode == 4:
                    acc += phi(st[j] + s[row * m + j])
                j += units
        return acc

    @cute.jit
    def gain_row(s, st, wf, row, tidx, sm, half: int, m: int, blk: int, phs):
        tot = _sum_red(sm, scan_row(s, st, wf, row, tidx, blk, m), tidx, half)
        if mode == 3 or mode == 4:
            tot -= phs[0]
        return tot

    @cute.jit
    def refresh_phsum(st, phs, sm, tidx, half: int, m: int, blk: int):
        if mode == 3 or mode == 4:
            acc = cutlass.Float32(0.0)
            j = tidx
            while j < m:
                acc += phi(st[j])
                j += blk
            tot = _sum_red(sm, acc, tidx, half)
            if cutlass.Boolean(tidx == 0):
                phs[0] = tot
            cute.arch.sync_threads()

    @cute.jit
    def upd(cur, a):
        out = cur
        if mode == 0 or mode == 6 or mode == 7:
            if cutlass.Boolean(a > cur):
                out = a.to(cutlass.Float32)
        if mode == 2 or mode == 5:
            out = cap(cur + a, thr)
        if mode == 3 or mode == 4:
            out = cur + a
        if mode == 1:
            out = cur + cutlass.Float32(2.0) * a
        if mode == 8:
            out = cur * (cutlass.Float32(1.0) - a.to(cutlass.Float32))
        return out

    @cute.jit
    def step_state(st, s, row, tidx, m: int, blk: int):
        if VEC8:
            j = tidx * 8
            step = blk * 8
            while j < m:
                base = row * m + j
                st[j] = upd(st[j], s[base])
                st[j + 1] = upd(st[j + 1], s[base + 1])
                st[j + 2] = upd(st[j + 2], s[base + 2])
                st[j + 3] = upd(st[j + 3], s[base + 3])
                st[j + 4] = upd(st[j + 4], s[base + 4])
                st[j + 5] = upd(st[j + 5], s[base + 5])
                st[j + 6] = upd(st[j + 6], s[base + 6])
                st[j + 7] = upd(st[j + 7], s[base + 7])
                j += step
        else:
            j = tidx
            while j < m:
                st[j] = upd(st[j], s[row * m + j])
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
        stat: cute.Tensor,
        bar: cute.Tensor,
        wts: cute.Tensor,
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
        phs = cute.arch.alloc_smem(cutlass.Float32, 1)
        wf = sm  # per-row vector (coverage weights or the private base), staged only when used
        if mode == 5 or mode == 6 or mode == 7 or mode == 8:
            wf = cute.arch.alloc_smem(cutlass.Float32, m)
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
            if mode == 8:
                st[j] = cutlass.Float32(1.0)
            if mode == 5 or mode == 6 or mode == 7 or mode == 8:
                wf[j] = wts[j]
            j += blk
        il = tidx
        while il < wa:
            ui[il] = r0 + il
            il += blk
        cute.arch.sync_threads()
        refresh_phsum(st, phs, sm, tidx, half, m, blk)

        warp = cute.arch.warp_idx()
        lane = tidx - warp * cutlass.Int32(32)
        il = warp
        while il < wa:
            if mode == 1:
                acc = cutlass.Float32(0.0)
                if VEC:
                    j = lane * 4
                    while j < m:
                        base = (r0 + il) * m + j
                        acc += (s[base] + s[base + 1]) + (s[base + 2] + s[base + 3])  # type: ignore[operator]
                        j += 128
                else:
                    j = lane
                    while j < m:
                        acc += s[(r0 + il) * m + j]
                        j += 32
                tot = cute.arch.warp_reduction_sum(acc)
                if cutlass.Boolean(lane == 0):
                    rsv[il] = tot
                    ub[il] = tot - st[r0 + il]
            else:
                acc = scan_row(s, st, wf, r0 + il, lane, 32, m)
                tot = cute.arch.warp_reduction_sum(acc)
                if cutlass.Boolean(lane == 0):
                    if mode == 3 or mode == 4:
                        ub[il] = tot - phs[0]
                    else:
                        ub[il] = tot
            il += NW
        cute.arch.sync_threads()

        cv0, ci0, _, _ = tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk)
        if cutlass.Boolean(tidx == 0):
            g_a[bidx] = cv0
            t_a[bidx] = ci0
        cute.arch.sync_threads()
        phase = _grid_sync(bar, phase, T, leader)

        # every block reduces the per-tile records itself: writing the winner to g_a[0] and
        # reading it back would race, since there is no grid barrier between the two
        bv = big
        bi = imax
        t = cutlass.Int32(0)
        while t < T:
            better = cutlass.Boolean(g_a[t] > bv) | (
                cutlass.Boolean(g_a[t] == bv) & cutlass.Boolean(t_a[t] < bi)
            )
            if better:
                bv = g_a[t]  # type: ignore[assignment]
                bi = t_a[t]  # type: ignore[assignment]
            t += 1
        v = bi
        g0 = bv
        if cutlass.Boolean(tidx == 0):
            if cutlass.Boolean(bidx == 0):
                sout[0] = v
                gout[0] = g0
        step_state(st, s, v, tidx, m, blk)
        cute.arch.sync_threads()
        refresh_phsum(st, phs, sm, tidx, half, m, blk)

        il = cutlass.Int32(0)
        while il < wa:
            if mode == 1:
                if cutlass.Boolean(tidx == 0):
                    ub[il] = rsv[il] - st[r0 + il]
            else:
                tot = gain_row(s, st, wf, r0 + il, tidx, sm, half, m, blk, phs)
                if cutlass.Boolean(tidx == 0):
                    ub[il] = tot
            il += 1
        if cutlass.Boolean(r0 <= v) & cutlass.Boolean(v < r0 + wa):
            if cutlass.Boolean(tidx == 0):
                ub[v - r0] = big
                if SWEEP:
                    ui[v - r0] = imax
        cute.arch.sync_threads()

        nsel = cutlass.Int32(1)
        p = cutlass.Int32(0)
        rounds = cutlass.Int32(0)
        n_cand = cutlass.Int32(0)
        n_ref = cutlass.Int32(0)
        n_ru = cutlass.Int32(0)
        while cutlass.Boolean(SWEEP) & cutlass.Boolean(mode != 1) & cutlass.Boolean(nsel < k):
            rounds = rounds + cutlass.Int32(1)
            il = cutlass.Int32(0)
            while il < wa:
                tot = gain_row(s, st, wf, r0 + il, tidx, sm, half, m, blk, phs)
                if cutlass.Boolean(tidx == 0):
                    ub[il] = tot
                    if cutlass.Boolean(ui[il] == imax):
                        ub[il] = big
                n_cand = n_cand + cutlass.Int32(1)
                il += 1
            cute.arch.sync_threads()
            cv, ci, _, _ = tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk)
            if cutlass.Boolean(tidx == 0):
                g_a[bidx] = cv
                t_a[bidx] = ci
            cute.arch.sync_threads()
            phase = _grid_sync(bar, phase, T, leader)
            bv, bi = _rec_best(g_a, t_a, 0, T, r1, j1, tidx, blk, half, big, imax)
            if cutlass.Boolean(tidx == 0):
                if cutlass.Boolean(bidx == 0):
                    sout[nsel] = bi
                    gout[nsel] = bv
            if cutlass.Boolean(bi < n):
                step_state(st, s, bi, tidx, m, blk)
                cute.arch.sync_threads()
                refresh_phsum(st, phs, sm, tidx, half, m, blk)
                if cutlass.Boolean(r0 <= bi) & cutlass.Boolean(bi < r0 + wa):
                    if cutlass.Boolean(tidx == 0):
                        ui[bi - r0] = imax
            cute.arch.sync_threads()
            nsel = nsel + cutlass.Int32(1)
        while cutlass.Boolean(mode == 1) & cutlass.Boolean(nsel < k):
            bg = big
            bi = imax
            il = cutlass.Int32(0)
            while il < wa:
                if cutlass.Boolean(ub[il] > big):
                    gv = rs[r0 + il] - st[r0 + il]
                    tok = r0 + il
                    better = cutlass.Boolean(gv > bg) | (
                        cutlass.Boolean(gv == bg) & cutlass.Boolean(tok < bi)
                    )
                    if better:
                        bg = gv
                        bi = tok
                il += 1
            if cutlass.Boolean(tidx == 0):
                g_a[p * rec + bidx] = bg
                t_a[p * rec + bidx] = bi
            cute.arch.sync_threads()
            phase = _grid_sync(bar, phase, T, leader)
            bv, btok = _rec_best(g_a, t_a, p * rec, T, r1, j1, tidx, blk, half, big, imax)
            if cutlass.Boolean(tidx == 0):
                if cutlass.Boolean(bidx == 0):
                    sout[nsel] = btok
                    gout[nsel] = bv
            if cutlass.Boolean(btok < n):
                step_state(st, s, btok, tidx, m, blk)
                if cutlass.Boolean(r0 <= btok) & cutlass.Boolean(btok < r0 + wa):
                    if cutlass.Boolean(tidx == 0):
                        ub[btok - r0] = big
            cute.arch.sync_threads()
            p = p ^ cutlass.Int32(1)
            nsel = nsel + cutlass.Int32(1)
        while (
            cutlass.Boolean(mode != 1)
            & cutlass.Boolean(nsel < k)
            & cutlass.Boolean(rounds < 64 * k)
            & cutlass.Boolean(not SWEEP)
        ):
            rounds = rounds + cutlass.Int32(1)
            rt0 = cute.arch.globaltimer_lo()
            cv, ci, uv, ui2 = tile_top2(ub, ui, r1, j1, r2, j2, tidx, half, pw, blk)
            tt1 = cute.arch.globaltimer_lo()
            have = cutlass.Boolean(ci < r0 + wa) & cutlass.Boolean(cv > neg)
            loc = ci - r0
            g = big
            if have:
                n_cand = n_cand + cutlass.Int32(1)
                if mode == 1:
                    if cutlass.Boolean(tidx == 0):
                        g = rsv[loc] - st[ci]
                else:
                    tot = gain_row(s, st, wf, ci, tidx, sm, half, m, blk, phs)
                    if cutlass.Boolean(tidx == 0):
                        g = tot
            sc1 = cute.arch.globaltimer_lo()
            if PROF:
                if cutlass.Boolean(tidx == 0):
                    stat[4 * rec + 2 * T + bidx] += sc1 - tt1
                    stat[4 * rec + 3 * T + bidx] += tt1 - rt0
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
            bt0 = cute.arch.globaltimer_lo()
            phase = _grid_sync(bar, phase, T, leader)
            bt1 = cute.arch.globaltimer_lo()
            bv, bi, ustar, utok = _rec_best2(
                g_a, t_a, u_a, ut_a, p * rec, 0, T, r1, j1, r2, j2, tidx, blk, half
            )
            rt1 = cute.arch.globaltimer_lo()
            if PROF:
                if cutlass.Boolean(tidx == 0):
                    stat[4 * rec + bidx] += bt1 - bt0
                    stat[4 * rec + T + bidx] += rt1 - rt0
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
                refresh_phsum(st, phs, sm, tidx, half, m, blk)
                if have:
                    if mine:
                        if cutlass.Boolean(tidx == 0):
                            ub[loc] = big
                    else:
                        n_ref = n_ref + cutlass.Int32(1)
                        if mode == 1:
                            if cutlass.Boolean(tidx == 0):
                                ub[loc] = rsv[loc] - st[ci]
                        else:
                            tot = gain_row(s, st, wf, ci, tidx, sm, half, m, blk, phs)
                            if cutlass.Boolean(tidx == 0):
                                ub[loc] = tot
                nsel = nsel + cutlass.Int32(1)
                p = p ^ cutlass.Int32(1)
            else:
                if have:
                    if cutlass.Boolean(tidx == 0):
                        ub[loc] = g
                if sure:
                    if mode == 1:
                        if cutlass.Boolean(tidx == 0):
                            ub[ui2 - r0] = rsv[ui2 - r0] - st[ui2]
                    else:
                        n_ru = n_ru + cutlass.Int32(1)
                        tot2 = gain_row(s, st, wf, ui2, tidx, sm, half, m, blk, phs)
                        if cutlass.Boolean(tidx == 0):
                            ub[ui2 - r0] = tot2
            cute.arch.sync_threads()
        if cutlass.Boolean(tidx == 0):
            stat[4 * bidx + 0] = rounds
            stat[4 * bidx + 1] = n_cand
            stat[4 * bidx + 2] = n_ref
            stat[4 * bidx + 3] = n_ru

    @cute.jit
    def _go(s1, rs, g_a, t_a, u_a, ut_a, sout, gout, stat, bar, wts, n, k, t, rec):
        _kernel(s1, rs, g_a, t_a, u_a, ut_a, sout, gout, stat, bar, wts, n, k, t, rec).launch(
            grid=[t, 1, 1], block=[blk, 1, 1], cooperative=True
        )

    return _go


@cache
def _build_stoch(m: int, w: int, blk: int, mode: int, thr: float, budget: int, ssize: int):
    NW = blk // 32
    half = blk // 2
    VEC = m % 4 == 0
    big = cutlass.Float32(-1e30)
    imax = cutlass.Int32(2147483647)

    @cute.jit
    def phi(x):
        sq = cute.math.sqrt(x, approx=True)
        sg = cute.math.rcp(
            cutlass.Float32(1.0)
            + cute.math.exp2(-x * cutlass.Float32(1.4426950408889634), approx=True),
            approx=True,
        )
        y = cutlass.Float32(0.0)
        if mode == 3:
            y = sq
        if mode == 4:
            y = sg
        return y

    @cute.jit
    def cap(v, room):
        out = v.to(cutlass.Float32)
        if cutlass.Boolean(room < v):
            out = room
        return out

    @cute.jit
    def scan_row(s, st, row, idx, units: int, m: int):
        acc = cutlass.Float32(0.0)
        if VEC:
            j = idx * 4
            step = units * 4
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
                    acc += phi(st[j] + s[base]) + phi(st[j + 1] + s[base + 1])
                    acc += phi(st[j + 2] + s[base + 2]) + phi(st[j + 3] + s[base + 3])
                j += step
        else:
            j = idx
            while j < m:
                if mode == 0:
                    d = s[row * m + j] - st[j]
                    if cutlass.Boolean(d > cutlass.Float32(0.0)):
                        acc += d
                if mode == 2:
                    acc += cap(s[row * m + j], thr - st[j])
                if mode == 3 or mode == 4:
                    acc += phi(st[j] + s[row * m + j])
                j += units
        return acc

    @cute.jit
    def refresh_phsum(st, phs, sm, tidx, half: int, m: int, blk: int):
        if mode == 3 or mode == 4:
            acc = cutlass.Float32(0.0)
            j = tidx
            while j < m:
                acc += phi(st[j])
                j += blk
            tot = _sum_red(sm, acc, tidx, half)
            if cutlass.Boolean(tidx == 0):
                phs[0] = tot
            cute.arch.sync_threads()

    @cute.jit
    def step_state(st, s, row, tidx, m: int, blk: int):
        j = tidx
        while j < m:
            a = s[row * m + j]
            if mode == 0:
                if cutlass.Boolean(a > st[j]):
                    st[j] = a.to(cutlass.Float32)
            if mode == 2:
                st[j] = cap(st[j] + a, thr)
            if mode == 3 or mode == 4:
                st[j] = st[j] + a.to(cutlass.Float32)
            if mode == 1:
                st[j] = st[j] + cutlass.Float32(2.0) * a
            j += blk

    @cute.kernel
    def _kernel(
        s: cute.Tensor,
        rs: cute.Tensor,
        pool: cute.Tensor,
        samples: cute.Tensor,
        rec_g: cute.Tensor,
        rec_j: cute.Tensor,
        sout: cute.Tensor,
        gout: cute.Tensor,
        bar: cute.Tensor,
        n: cutlass.Int32,
        k: cutlass.Int32,
        T: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        leader = cutlass.Boolean(tidx == 0)
        st = cute.arch.alloc_smem(cutlass.Float32, m)
        wg = cute.arch.alloc_smem(cutlass.Float32, NW)
        wj = cute.arch.alloc_smem(cutlass.Int32, NW)
        rg = cute.arch.alloc_smem(cutlass.Float32, blk)
        rj = cute.arch.alloc_smem(cutlass.Int32, blk)
        phs = cute.arch.alloc_smem(cutlass.Float32, 1)
        phase = cutlass.Uint32(0)

        j = tidx
        while j < m:
            st[j] = cutlass.Float32(0.0)
            if mode == 1:
                st[j] = s[j * m + j]
            j += blk
        base = bidx * n
        i = tidx
        while i < n:
            pool[base + i] = i
            i += blk
        cute.arch.sync_threads()
        refresh_phsum(st, phs, rg, tidx, half, m, blk)
        phase = _grid_sync(bar, phase, T, leader)

        warp = cute.arch.warp_idx()
        lane = tidx - warp * cutlass.Int32(32)
        base = bidx * n
        it = cutlass.Int32(0)
        p = cutlass.Int32(0)
        while it < k:
            room = n - it
            size = ssize if ssize < room else room
            bg = big
            bj = imax
            j = bidx * NW + warp
            while j < size:
                pos = samples[it * ssize + j]
                tok = pool[base + pos]
                g = big
                if mode == 1:
                    g = rs[tok] - st[tok]  # type: ignore[index]
                if mode != 1:
                    acc = scan_row(s, st, tok, lane, 32, m)
                    g = cute.arch.warp_reduction_sum(acc)
                    if mode == 3 or mode == 4:
                        g = g - phs[0]
                better = cutlass.Boolean(g > bg) | (
                    cutlass.Boolean(g == bg) & cutlass.Boolean(j < bj)
                )
                if better:
                    bg = g
                    bj = j
                j += T * NW
            if cutlass.Boolean(lane == 0):
                wg[warp] = bg
                wj[warp] = bj
            cute.arch.sync_threads()
            if cutlass.Boolean(tidx == 0):
                bv0 = big
                bj0 = imax
                w = cutlass.Int32(0)
                while w < NW:
                    gv = wg[w]
                    jv = wj[w]
                    better = cutlass.Boolean(gv > bv0) | (
                        cutlass.Boolean(gv == bv0) & cutlass.Boolean(jv < bj0)
                    )
                    if better:
                        bv0 = gv
                        bj0 = jv
                    w += 1
                rec_g[p * T + bidx] = bv0
                rec_j[p * T + bidx] = bj0
            cute.arch.sync_threads()
            phase = _grid_sync(bar, phase, T, leader)

            bv, bi = _rec_best(rec_g, rec_j, p * T, T, rg, rj, tidx, blk, half, big, imax)
            pos = samples[it * ssize + bi]
            tok = pool[base + pos]
            if cutlass.Boolean(tidx == 0):
                if cutlass.Boolean(bidx == 0):
                    sout[it] = tok
                    gout[it] = bv
                pool[base + pos] = pool[base + n - it - 1]
            step_state(st, s, tok, tidx, m, blk)
            cute.arch.sync_threads()
            refresh_phsum(st, phs, rg, tidx, half, m, blk)
            p = p ^ cutlass.Int32(1)
            it = it + cutlass.Int32(1)

    @cute.jit
    def _go(s1, rs, pool, samples, rec_g, rec_j, sout, gout, bar, n, k, t):
        _kernel(s1, rs, pool, samples, rec_g, rec_j, sout, gout, bar, n, k, t).launch(
            grid=[t, 1, 1], block=[blk, 1, 1], cooperative=True
        )

    return _go


_BUFS: dict[tuple, tuple] = {}
_FNS: dict[tuple, Callable[..., Any]] = {}
# keyed weakly by the function: (data_ptr, shape) can be reused by a freed tensor, which would
# silently serve another function's row sums
_RS: weakref.WeakKeyDictionary[object, Tensor] = weakref.WeakKeyDictionary()
STATS: dict[str, float] = {}
_SBUFS: dict[tuple, tuple] = {}
_SFNS: dict[tuple, Callable[..., Any]] = {}
_SAMP: dict[tuple, Tensor] = {}


def _ctas(n, dev, m, mode: int = 0):
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    cap = int(os.environ.get("SUBMODULAR_T", "0"))
    if cap > 0:
        return min(cap, n)
    # real shared memory per block is ~4 bytes per state entry plus the reduction
    # scratch; require two blocks to fit comfortably in the 100 KB smem budget.
    per_block = 4 * m + 5 * BLOCK * 4 + 4096
    blocks = 2 if ((n >= 6144 or mode >= 3) and per_block <= 48 * 1024) else 1
    return min(blocks * sms, n)


KERNEL_ARCHS: tuple[tuple[int, int], ...] = ((8, 6), (8, 0))
"""GPU compute capabilities the fused kernel is tuned and verified for.

A40 = 8.6 (the primary target) and A30 = 8.0, where the same kernel compiles and
returns the exact greedy selection, 1.4-4.7x faster than the native backend.
Volta (7.0) is not in the list: the CuteDSL frontend requires Ampere or newer.
"""

KERNEL_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)
"""Storage dtypes of the similarity matrix the fused kernel supports.

The state and the gains are float32 regardless; narrower storage only changes the
matrix reads, which are cast on load. fp16/bf16 selections are identical to the
exact greedy on the same half-precision data.
"""


def _workspace(n, m, k, dev, t, mode, thr, sweep, dtype=torch.float32):
    key = (n, m, k, str(dev), mode, thr, t, sweep, dtype)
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
            torch.zeros(8 * max(t, BLOCK), device=dev, dtype=torch.int32),
            torch.zeros(64, device=dev, dtype=torch.uint32),
            torch.zeros(m, device=dev, dtype=torch.float32),
        )
        _BUFS[key] = bufs
    bufs[8].zero_()
    return key, bufs


def _stoch_workspace(n, m, k, dev, t, ssize, mode, thr):
    key = (n, m, k, str(dev), ssize, mode, thr, t)
    bufs = _SBUFS.get(key)
    if bufs is None:
        rec = max(t, BLOCK)
        bufs = (
            torch.zeros(n, device=dev, dtype=torch.float32),
            torch.zeros(t * n, device=dev, dtype=torch.int32),
            torch.empty(k * ssize, device=dev, dtype=torch.int32),
            torch.empty(2 * rec, device=dev, dtype=torch.float32),
            torch.empty(2 * rec, device=dev, dtype=torch.int32),
            torch.zeros(k, device=dev, dtype=torch.int32),
            torch.zeros(k, device=dev, dtype=torch.float32),
            torch.zeros(64, device=dev, dtype=torch.uint32),
        )
        _SBUFS[key] = bufs
    bufs[7].zero_()
    return key, bufs


def _stoch_samples(n, k, dev, ssize, epsilon, seed):
    key = (n, k, str(dev), ssize, epsilon, seed)
    samp = _SAMP.get(key)
    if samp is None:
        gen = torch.Generator(device=dev)
        if seed is not None:
            gen = gen.manual_seed(seed)
        _, samp = (
            torch.empty((k, n), device=dev, dtype=torch.float32)
            .uniform_(0.1, 1, generator=gen)
            .triu()
            .flip(1)
            .topk(ssize, sorted=False)
        )
        samp = samp.to(torch.int32).contiguous()
        _SAMP[key] = samp
    return samp


def _fallback(function, budget: int, optimizer: object):
    from ..optimizers.base import get_optimizer

    return get_optimizer(optimizer).maximize(function, budget)  # type: ignore[arg-type]


def maximize(function, budget: int, optimizer: object = None, **kwargs):
    """Run the fused kernel, falling back to the native path when it cannot run."""
    from ..optimizers.base import get_optimizer
    from ..optimizers.greedy import Greedy, StochasticGreedy

    if _spec(function) is None:
        return _fallback(function, budget, optimizer or Greedy())
    opt = Greedy() if optimizer is None else get_optimizer(optimizer)  # type: ignore[arg-type]
    if isinstance(opt, StochasticGreedy):
        return maximize_stochastic(function, budget, epsilon=opt.epsilon, seed=opt.seed)
    if not isinstance(opt, Greedy):
        return _fallback(function, budget, opt)
    mode, thr = _spec(function)
    s0 = function.data
    if s0.dtype not in KERNEL_DTYPES:
        raise TypeError(
            f"the fused kernel supports {KERNEL_DTYPES}, got {s0.dtype}; use the native backend"
        )
    rs_host = None
    if mode == 1:
        rs_host = _RS.get(function)
        if rs_host is None:
            rs_host = function.data.float().sum(1).contiguous()
            _RS[function] = rs_host
    s = function.data
    n, m = s.shape
    dev = s.device
    t = _ctas(n, dev, m, mode)
    w = (n + t - 1) // t
    t = (n + w - 1) // w
    # The lazy bound is useless for the sqrt concave gain (it needs ~60 rounds per token at
    # n=10000 against 4 for facility location), so a plain full sweep - one barrier per token -
    # is faster there. Every other function keeps the lazy schedule.
    sched = os.environ.get("SUBMODULAR_SWEEP", "auto")
    SWEEP = (mode == 3) if sched == "auto" else sched == "1"
    key, bufs = _workspace(n, m, budget, dev, t, mode, thr, SWEEP, s.dtype)
    if rs_host is not None:
        bufs[0].copy_(rs_host)
    if mode == 5 or mode == 8:
        bufs[9].copy_(function.concept_weights)
    if mode == 6 or mode == 7:
        bufs[9].copy_(function._base)
    s1 = s.reshape(-1)
    rec = max(t, BLOCK)
    fn = _FNS.get(key)
    if fn is None:
        fn = cute.compile(_build(m, w, BLOCK, mode, thr, SWEEP), s1, *bufs, n, budget, t, rec)
        _FNS[key] = fn
    if os.environ.get("SUBMODULAR_PROFILE") == "1":
        bufs[7][4 * rec :].zero_()
    fn(s1, *bufs, n, budget, t, rec)
    if os.environ.get("SUBMODULAR_STATS") == "1":
        got = bufs[7].tolist()
        per = [got[i : i + 4] for i in range(0, 4 * t, 4)]
        STATS["rounds"] = max(v[0] for v in per)
        STATS["n_cand"] = sum(v[1] for v in per)
        STATS["n_ref"] = sum(v[2] for v in per)
        STATS["n_ru"] = sum(v[3] for v in per)
        if os.environ.get("SUBMODULAR_PROFILE") == "1":
            rounds = max(STATS["rounds"], 1)
            base = 4 * rec
            for q, nm in enumerate(("barrier", "rest", "scan", "top2")):
                tot = sum(got[base + q * t : base + q * t + t])
                STATS[f"prof_{nm}_ns_per_round"] = tot / rounds / t
    return bufs[5].long(), bufs[6]


def maximize_stochastic(function, budget: int, **kwargs):
    from math import log

    mode, thr = _spec(function)
    if function.data.dtype not in KERNEL_DTYPES:
        raise TypeError(
            f"the fused kernel supports {KERNEL_DTYPES}, got {function.data.dtype}; "
            "use the native backend"
        )
    epsilon = float(kwargs.get("epsilon", 0.1))
    seed = kwargs.get("seed")
    s = function.data
    n, m = s.shape
    dev = s.device
    t = _ctas(n, dev, m, mode)
    w = (n + t - 1) // t
    t = (n + w - 1) // w
    ssize = max(1, min(int((n / budget) * -log(epsilon)), n))
    nwarp = BLOCK // 32
    if int(os.environ.get("SUBMODULAR_T", "0")) == 0:
        t = min(max(8, (ssize + nwarp - 1) // nwarp), 2 * t)
    key, bufs = _stoch_workspace(n, m, budget, dev, t, ssize, mode, thr)
    samples = _stoch_samples(n, budget, dev, ssize, epsilon, seed)
    if mode == 1:
        rs_host = _RS.get(function)
        if rs_host is None:
            rs_host = s.float().sum(1).contiguous()
            _RS[function] = rs_host
        bufs[0].copy_(rs_host)
    bufs[2].copy_(samples.reshape(-1))
    s1 = s.reshape(-1)
    fn = _SFNS.get(key)
    args = (s1, *bufs, n, budget, t)
    if fn is None:
        fn = cute.compile(_build_stoch(m, w, BLOCK, mode, thr, budget, ssize), *args)
        _SFNS[key] = fn
    fn(*args)
    return bufs[5].long(), bufs[6]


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
    from ..functions.coverage import SetCover
    from ..functions.mutual_information import (
        FacilityLocationConditionalGain,
        FacilityLocationMutualInformation,
    )

    if isinstance(function, SetCover):
        return (5, 1.0)
    if type(function) is FacilityLocationConditionalGain:
        return (6, 0.0)
    if type(function) is FacilityLocationMutualInformation:
        return (7, 0.0)
    from ..functions.coverage import ProbabilisticSetCover

    if type(function) is ProbabilisticSetCover:
        return (8, 1.0)
    if isinstance(function, MaxCoverage):
        # SaturatedCoverage is MaxCoverage over a similarity matrix: same gains, same update
        return (2, float(function.threshold))
    if kind is FeatureBased:
        concave = getattr(function, "concave", None)
        if concave == "sqrt":
            return (3, 0.0)
        if concave == "sigmoid":
            return (4, 0.0)
    return None


OPT_OUT = "SUBMODULAR_NO_CUTEDSL"


def supports(function, optimizer: object = None) -> bool:
    """Whether the fused kernel can run this (function, optimizer) pair on this GPU."""
    from ..optimizers.base import get_optimizer
    from ..optimizers.greedy import Greedy, StochasticGreedy

    if os.environ.get(OPT_OUT) == "1":
        return False
    opt = Greedy() if optimizer is None else get_optimizer(optimizer)  # type: ignore[arg-type]
    if not isinstance(opt, (Greedy, StochasticGreedy)):
        return False
    spec = _spec(function)
    if spec is None:
        return False
    if not available():
        return False
    if torch.cuda.get_device_capability() not in KERNEL_ARCHS:
        return False
    s = function.data
    if s.dtype not in KERNEL_DTYPES or not s.is_contiguous():
        return False
    if 4 * s.shape[1] > 46000:
        return False
    if spec[0] == 1:
        return s.shape[0] == s.shape[1]
    return True


class CuteDSLBackend:
    """Fused CuteDSL kernels behind the :class:`~triton_submodular.core.backend.Backend` protocol.

    Falls back to the native PyTorch backend when the (function, optimizer, dtype, GPU) pair has
    no fused kernel.
    """

    name = "cutedsl"

    def __init__(self, fallback: object | None = None) -> None:
        from .torch import TorchBackend

        self._fallback = fallback if fallback is not None else TorchBackend()

    def compile_gains(self, function):
        return function.gains

    def run(self, function, optimizer, budget: int):
        if not supports(function, optimizer):
            return self._fallback.run(function, optimizer, budget)  # type: ignore[attr-defined]
        return maximize(function, budget, optimizer)


def cutedsl_backend() -> CuteDSLBackend:
    """The fused backend, or the native one on machines without a supported GPU."""
    if not available():
        from .torch import TorchBackend

        return TorchBackend()  # type: ignore[return-value]
    return CuteDSLBackend()
