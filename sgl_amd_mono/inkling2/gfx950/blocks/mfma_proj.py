# SPDX-License-Identifier: Apache-2.0
"""Generic 4-wave resident-LDS MFMA and scalar BF16 side-projection helpers."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm

from . import mem, tiled
from .primitives import LANES, WAVES, f32, i32
from .tiled import CHUNK, TILE


def side_operands_resident(page, c_i32, per: int, t: int, rows: int, lane):
    """Read the 4 MFMA B-operand slices for token tile ``t`` at chunk ``c_i32`` from a resident LDS ``page``."""
    token = i32(t * TILE) + lane % i32(TILE)
    if (t + 1) * TILE > rows:
        token = (token < i32(rows)).select(token, i32(rows - 1))
    at = (
        token * i32(tiled.resident_stride(per))
        + c_i32 * i32(CHUNK)
        + (lane // i32(TILE)) * i32(8)
    )
    return [page.vread(at + i32(32 * m), 8) for m in range(4)]


@flyc.jit
def side_proj_slice_mfma_4w(
    page,
    stage_f32,
    wave,
    lane,
    side_w_base,
    side_row0,
    side_count,
    first_chunk,
    per: int,
    tiles: int,
    H: int,
    rows: int,
    split,
    group,
    total_groups: int,
    splits: int,
    side_part_off: int,
    gemm_part,
    side_lds,
    *,
    side_max: int = 8,
):
    """4-wave chunk-parallel 16x16x32 BF16 MFMA side projection reading resident X straight from ``page``.

    Wave ``w`` handles chunks ``w, w + 4, ... < per`` in parallel (0 global X loads), reduces across
    active waves in bank-conflict-free ``stage_f32`` (stride ``side_max + 1`` f32), and writes 16B-aligned
    ``vstore4`` directly into ``gemm_part`` (or ``side_lds`` when ``splits == 1``).
    """
    active_waves = min(per, WAVES)
    max_iters = -(-per // WAVES)
    s_row = lane % i32(TILE)
    k_grp = lane // i32(TILE)
    w_row = side_row0 + (s_row < side_count).select(s_row, i32(0))
    s_acc = [tiled.zeros4() for _ in range(tiles)]

    for it in fx.range_constexpr(max_iters):
        c_i32 = i32(it * WAVES) + wave
        if c_i32 < i32(per):
            a_c = [
                fx.Vector(
                    mem.load(
                        side_w_base,
                        w_row * i32(H)
                        + (first_chunk + c_i32) * i32(CHUNK)
                        + k_grp * i32(8)
                        + i32(32 * m),
                        fx.BFloat16,
                        8,
                    )
                )
                for m in range(4)
            ]
            b_ops = side_operands_resident(page, c_i32, per, 0, rows, lane)
            for t in fx.range_constexpr(tiles):
                b_next = (
                    side_operands_resident(page, c_i32, per, t + 1, rows, lane)
                    if t + 1 < tiles
                    else None
                )
                for m in fx.range_constexpr(4):
                    s_acc[t] = tiled.mma(a_c[m], b_ops[m], s_acc[t])
                b_ops = b_next

    if fx.const_expr(active_waves == 1):
        if (wave == i32(0)) & (lane < i32(32)):
            s_base = k_grp * i32(4)
            for t in fx.range_constexpr(tiles):
                tok = i32(t * TILE) + s_row
                if tok < i32(rows):
                    if fx.const_expr(splits > 1):
                        at = (
                            i32(side_part_off)
                            + ((split * i32(rows) + tok) * i32(total_groups) + group)
                            * i32(side_max)
                            + s_base
                        )
                        gemm_part.vstore(at, s_acc[t], 4)
                    else:
                        for e in fx.range_constexpr(4):
                            side_lds[tok * i32(side_max) + s_base + i32(e)] = s_acc[t][
                                e
                            ]
    else:
        fx.barrier()
        red_stride = side_max + 1  # 9 f32 (36 B) when side_max=8 -> 0 bank conflicts
        if (wave < i32(active_waves)) & (lane < i32(32)):
            s_base = k_grp * i32(4)
            for t in fx.range_constexpr(tiles):
                tok = i32(t * TILE) + s_row
                if tok < i32(rows):
                    base_lds = (wave * i32(rows) + tok) * i32(red_stride) + s_base
                    for e in fx.range_constexpr(4):
                        stage_f32[base_lds + i32(e)] = s_acc[t][e]
        fx.barrier()
        if (wave == i32(0)) & (lane < i32(32)):
            s_base = k_grp * i32(4)
            for t in fx.range_constexpr(tiles):
                tok = i32(t * TILE) + s_row
                if tok < i32(rows):
                    vals = [
                        stage_f32[tok * i32(red_stride) + s_base + i32(e)]
                        for e in range(4)
                    ]
                    for w_idx in fx.range_constexpr(1, active_waves):
                        off_w = (i32(w_idx * rows) + tok) * i32(red_stride) + s_base
                        vals = [vals[e] + stage_f32[off_w + i32(e)] for e in range(4)]
                    if fx.const_expr(splits > 1):
                        at = (
                            i32(side_part_off)
                            + ((split * i32(rows) + tok) * i32(total_groups) + group)
                            * i32(side_max)
                            + s_base
                        )
                        gemm_part.vstore(
                            at, fx.Vector.from_elements(vals, fx.Float32), 4
                        )
                    else:
                        for e in fx.range_constexpr(4):
                            side_lds[tok * i32(side_max) + s_base + i32(e)] = vals[e]


@flyc.jit
def side_proj_slice(
    wave,
    lane,
    side_w_base,
    x_base,
    side_row0,
    side_count,
    k_lo,
    k_hi,
    H: int,
    rows: int,
    split,
    group,
    total_groups: int,
    splits: int,
    side_part_off: int,
    gemm_part,
    side_lds,
    *,
    side_max: int = 8,
):
    """Compute partial dots for up to ``side_max`` side rows over ``[k_lo, k_hi)``."""
    passes = -(-side_max // WAVES)
    for s_pass in fx.range_constexpr(passes):
        s_idx = fx.Int32(s_pass * WAVES) + wave
        if s_idx < side_count:
            w_row = side_row0 + s_idx
            for b in fx.range_constexpr(rows):
                acc = f32(0.0)
                for kk in range(k_lo + lane * i32(8), k_hi, i32(LANES * 8)):
                    wv = fx.Vector(
                        mem.load(side_w_base, w_row * i32(H) + kk, fx.BFloat16, 8)
                    ).to(fx.Float32)
                    xv = fx.Vector(
                        mem.load(
                            x_base,
                            i32(b * H) + kk,
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                        )
                    ).to(fx.Float32)
                    for e in fx.range_constexpr(8):
                        acc = fm.fma(wv[e], xv[e], acc)
                total = mem.wave_sum(acc)
                if lane == i32(0):
                    if fx.const_expr(splits > 1):
                        at = (
                            i32(side_part_off)
                            + ((split * i32(rows) + i32(b)) * i32(total_groups) + group)
                            * i32(side_max)
                            + s_idx
                        )
                        gemm_part.store(at, total)
                    else:
                        side_lds[i32(b * side_max) + s_idx] = total


__all__ = [
    "side_operands_resident",
    "side_proj_slice",
    "side_proj_slice_mfma_4w",
]
