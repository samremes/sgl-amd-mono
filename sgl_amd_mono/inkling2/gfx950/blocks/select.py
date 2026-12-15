# SPDX-License-Identifier: Apache-2.0
"""Workgroup scans and radix histogram threshold selection."""

import flydsl.compiler as flyc
import flydsl.expr as fx

from .primitives import THREADS, WAVES, i32

STEP = 4


def _load(pointer):
    return fx.ptr_load(pointer)


def _store(pointer, value):
    fx.ptr_store(value, pointer)


@flyc.jit
def scan2(tid, aux, a, b):
    lane, wave = tid % i32(64), tid // i32(64)
    xa, xb = a, b
    for step in fx.range_constexpr(6):
        d = 1 << step
        xa = xa + (lane >= i32(d)).select(fx.shuffle_up(xa, i32(d), i32(64)), i32(0))
        xb = xb + (lane >= i32(d)).select(fx.shuffle_up(xb, i32(d), i32(64)), i32(0))
    if lane == i32(63):
        _store(aux + wave, xa)
        _store(aux + i32(WAVES) + wave, xb)
    fx.barrier()
    before_a, before_b, total_a = i32(0), i32(0), i32(0)
    for w in fx.range_constexpr(WAVES):
        ta, tb = _load(aux + i32(w)), _load(aux + i32(WAVES + w))
        before_a = before_a + (i32(w) < wave).select(ta, i32(0))
        before_b = before_b + (i32(w) < wave).select(tb, i32(0))
        total_a = total_a + ta
    fx.barrier()
    return before_a + xa - a, before_b + xb - b, total_a


@flyc.jit
def find_threshold(tid, hist, aux, bins: int, want, clear: bool):
    per = max(1, bins // THREADS)
    first = i32(bins) - (tid + i32(1)) * i32(per)
    mine = [
        (first + i32(b) >= i32(0)).select(
            _load(hist + fx.max(first + i32(b), i32(0))), i32(0)
        )
        for b in range(per)
    ]
    if fx.const_expr(clear):
        for b in fx.range_constexpr(0, per, STEP):
            _store(
                hist + first + i32(b),
                fx.Vector.from_elements([i32(0)] * STEP, fx.Int32),
            )
    total = sum(mine[1:], mine[0])
    above, _, _ = scan2(tid, aux, total, i32(0))
    if (above < want) & (above + total >= want):
        acc, found, below, count = above, i32(-1), i32(0), i32(0)
        for b in fx.range_constexpr(per):
            at = per - 1 - b
            hit = (found < i32(0)) & (acc + mine[at] >= want)
            found = hit.select(first + i32(at), found)
            below, count = hit.select(acc, below), hit.select(mine[at], count)
            acc = acc + mine[at]
        _store(aux + i32(2 * WAVES), found)
        _store(aux + i32(2 * WAVES + 1), below)
        _store(aux + i32(2 * WAVES + 2), count)
    fx.barrier()
    return (
        _load(aux + i32(2 * WAVES)),
        _load(aux + i32(2 * WAVES + 1)),
        _load(aux + i32(2 * WAVES + 2)),
    )
