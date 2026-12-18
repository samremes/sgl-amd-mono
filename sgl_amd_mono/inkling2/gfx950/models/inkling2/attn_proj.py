# SPDX-License-Identifier: Apache-2.0
"""Phase-1 attention projections, ShortConv/KV prep epilogue, and Island-A overlapped GEMV/tiled bodies."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm

from ... import formats
from ... import runtime_core as rtm
from ...blocks import gemv, kv, mem, mfma_proj, tiled
from ...blocks.primitives import LANES, WAVES, f32, i32
from ...blocks.tiled import CHUNK, ROWS, TILE
from . import engine as eng
from . import iod, sconv
from .attn_common import (
    D_REL,
    GATE_GEMV_ROWS_PER_CTA,
    GEMV_MAX_BATCH,
    HEAD_DIM,
    MAX_GLOBAL_WORK,
    MIN_TOKS_PER_SPLIT,
    PROJ_GEMV_LOCAL_XCD,
    PROJ_GEMV_ROWS_PER_CTA,
    PROJ_GEMV_USE_NT,
    QKVRS_GEMV_ROWS_PER_CTA,
    R_HEADS_PER_GROUP,
    RESIDENT_MAX_CHUNKS,
    SHORT_CTX_MAX_TOKS,
    SIDE_MAX,
    TILED_M_BLOCK,
    TILED_RESIDENT_MAX_BATCH,
    _bf16_raw_to_pairs,
    _choose_gate_tiled_splits,
    _finish_pending_split_lds,
    _finish_pending_split_regx,
    _hp_choose_splits,
    _hp_max_splits,
    _l2_clip_group8,
    _l2_clip_row16_vec8,
    _l2_clip_wave,
    _load_reg_x_proj,
    _log_scale_tau,
    _NTBF16Codec,
    _rfl,
    _rms_norm_row16_vec8,
    _stage_x_load,
    _u64,
    proj_m_block,
)
from .attn_dpp import _attend_relbias_core, _attend_relbias_impl
from .engine import StateKind, WeightKind


@flyc.jit
def _fold_side_val(
    gemm_part,
    side_lds,
    b,
    group,
    s_idx,
    rows: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    from_part_single: bool = False,
    stage_row_off=0,
):
    if fx.const_expr(from_part_single):
        return gemm_part.load(
            i32(side_part_off) + (b * i32(total_groups) + group) * i32(SIDE_MAX) + s_idx
        )
    if fx.const_expr(splits == 1):
        sb = (
            b
            if (isinstance(stage_row_off, int) and stage_row_off == 0)
            else (b - i32(stage_row_off))
        )
        return side_lds[sb * i32(SIDE_MAX) + s_idx]
    if fx.const_expr(rows > TILED_RESIDENT_MAX_BATCH):
        total = f32(0.0)
        for s in range(i32(0), i32(splits), i32(1)):
            total = total + gemm_part.vload(
                i32(side_part_off)
                + ((s * i32(rows) + b) * i32(total_groups) + group) * i32(SIDE_MAX)
                + s_idx,
                1,
            )
        return total
    loads = [
        gemm_part.load(
            i32(side_part_off)
            + ((i32(s * rows) + b) * i32(total_groups) + group) * i32(SIDE_MAX)
            + s_idx
        )
        for s in range(splits)
    ]
    total = loads[0]
    for v in loads[1:]:
        total = total + v
    return total


@flyc.jit
def _fold_side_vec4(
    gemm_part,
    side_lds,
    b,
    group,
    rows: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    from_part_single: bool = False,
    stage_row_off=0,
):
    if fx.const_expr(from_part_single):
        ld = gemm_part.vload(
            i32(side_part_off) + (b * i32(total_groups) + group) * i32(SIDE_MAX), 4
        )
        return ld[0], ld[1], ld[2], ld[3]
    if fx.const_expr(splits == 1):
        sb = (
            b
            if (isinstance(stage_row_off, int) and stage_row_off == 0)
            else (b - i32(stage_row_off))
        )
        base = sb * i32(SIDE_MAX)
        return (
            side_lds[base],
            side_lds[base + i32(1)],
            side_lds[base + i32(2)],
            side_lds[base + i32(3)],
        )
    v0, v1, v2, v3 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
    for s in range(i32(0), i32(splits), i32(1)):
        ld = gemm_part.vload(
            i32(side_part_off)
            + ((s * i32(rows) + b) * i32(total_groups) + group) * i32(SIDE_MAX),
            4,
        )
        v0, v1, v2, v3 = v0 + ld[0], v1 + ld[1], v2 + ld[2], v3 + ld[3]
    return v0, v1, v2, v3


@flyc.jit
def _fold_pair_val(
    gemm_part,
    stage_f32,
    b,
    group,
    d0,
    rows: int,
    total_groups: int,
    splits: int,
    from_part_single: bool = False,
    stage_row_off=0,
):
    if fx.const_expr(from_part_single):
        row_stride = total_groups * HEAD_DIM
        ld = gemm_part.vload(b * i32(row_stride) + group * i32(HEAD_DIM) + d0, 2)
        return ld[0], ld[1]
    if fx.const_expr(splits == 1):
        sb = (
            b
            if (isinstance(stage_row_off, int) and stage_row_off == 0)
            else (b - i32(stage_row_off))
        )
        off = sb * i32(HEAD_DIM) + d0
        return stage_f32[off], stage_f32[off + i32(1)]
    row_stride = total_groups * HEAD_DIM
    if fx.const_expr(rows > TILED_RESIDENT_MAX_BATCH):
        v0, v1 = f32(0.0), f32(0.0)
        n_blk = (splits // 4) * 4
        if fx.const_expr(n_blk > 0):
            for sb in range(i32(0), i32(n_blk), i32(4)):
                lds = [
                    gemm_part.vload(
                        ((sb + i32(j)) * i32(rows) + b) * i32(row_stride)
                        + group * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for j in range(4)
                ]
                fx.rocdl.sched_barrier(0)
                for j in fx.range_constexpr(4):
                    v0 = v0 + lds[j][0]
                    v1 = v1 + lds[j][1]
        if fx.const_expr(splits % 4):
            lds = [
                gemm_part.vload(
                    (i32(n_blk + j) * i32(rows) + b) * i32(row_stride)
                    + group * i32(HEAD_DIM)
                    + d0,
                    2,
                )
                for j in range(splits % 4)
            ]
            fx.rocdl.sched_barrier(0)
            for j in fx.range_constexpr(splits % 4):
                v0 = v0 + lds[j][0]
                v1 = v1 + lds[j][1]
        return v0, v1
    loads = [
        gemm_part.vload(
            (i32(s * rows) + b) * i32(row_stride) + group * i32(HEAD_DIM) + d0, 2
        )
        for s in range(splits)
    ]
    v0, v1 = loads[0][0], loads[0][1]
    for ld in loads[1:]:
        v0 = v0 + ld[0]
        v1 = v1 + ld[1]
    return v0, v1


@flyc.jit
def _fold_vec8_val(
    gemm_part,
    stage_f32,
    b,
    group,
    d8,
    rows: int,
    total_groups: int,
    splits: int,
    from_part_single: bool = False,
    stage_row_off=0,
) -> fx.Vector:
    if fx.const_expr(from_part_single):
        row_stride = total_groups * HEAD_DIM
        base = b * i32(row_stride) + group * i32(HEAD_DIM) + d8
        lo = gemm_part.vload(base, 4)
        hi = gemm_part.vload(base + i32(4), 4)
        return fx.Vector.from_elements(
            [lo[e] for e in range(4)] + [hi[e] for e in range(4)], dtype=fx.Float32
        )
    if fx.const_expr(splits == 1):
        sb = (
            b
            if (isinstance(stage_row_off, int) and stage_row_off == 0)
            else (b - i32(stage_row_off))
        )
        off = sb * i32(HEAD_DIM) + d8
        return fx.Vector.from_elements(
            [stage_f32[off + i32(e)] for e in range(8)], dtype=fx.Float32
        )
    row_stride = total_groups * HEAD_DIM
    if fx.const_expr(rows > TILED_RESIDENT_MAX_BATCH):
        v0, v1, v2, v3 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
        v4, v5, v6, v7 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
        n_blk = (splits // 4) * 4
        if fx.const_expr(n_blk > 0):
            for sb in range(i32(0), i32(n_blk), i32(4)):
                lo_s = [
                    gemm_part.vload(
                        ((sb + i32(j)) * i32(rows) + b) * i32(row_stride)
                        + group * i32(HEAD_DIM)
                        + d8,
                        4,
                    )
                    for j in range(4)
                ]
                hi_s = [
                    gemm_part.vload(
                        ((sb + i32(j)) * i32(rows) + b) * i32(row_stride)
                        + group * i32(HEAD_DIM)
                        + d8
                        + i32(4),
                        4,
                    )
                    for j in range(4)
                ]
                fx.rocdl.sched_barrier(0)
                for j in fx.range_constexpr(4):
                    v0, v1, v2, v3 = (
                        v0 + lo_s[j][0],
                        v1 + lo_s[j][1],
                        v2 + lo_s[j][2],
                        v3 + lo_s[j][3],
                    )
                    v4, v5, v6, v7 = (
                        v4 + hi_s[j][0],
                        v5 + hi_s[j][1],
                        v6 + hi_s[j][2],
                        v7 + hi_s[j][3],
                    )
        if fx.const_expr(splits % 4):
            lo_s = [
                gemm_part.vload(
                    (i32(n_blk + j) * i32(rows) + b) * i32(row_stride)
                    + group * i32(HEAD_DIM)
                    + d8,
                    4,
                )
                for j in range(splits % 4)
            ]
            hi_s = [
                gemm_part.vload(
                    (i32(n_blk + j) * i32(rows) + b) * i32(row_stride)
                    + group * i32(HEAD_DIM)
                    + d8
                    + i32(4),
                    4,
                )
                for j in range(splits % 4)
            ]
            fx.rocdl.sched_barrier(0)
            for j in fx.range_constexpr(splits % 4):
                v0, v1, v2, v3 = (
                    v0 + lo_s[j][0],
                    v1 + lo_s[j][1],
                    v2 + lo_s[j][2],
                    v3 + lo_s[j][3],
                )
                v4, v5, v6, v7 = (
                    v4 + hi_s[j][0],
                    v5 + hi_s[j][1],
                    v6 + hi_s[j][2],
                    v7 + hi_s[j][3],
                )
        return fx.Vector.from_elements(
            [v0, v1, v2, v3, v4, v5, v6, v7], dtype=fx.Float32
        )
    lo_loads = [
        gemm_part.vload(
            (i32(s * rows) + b) * i32(row_stride) + group * i32(HEAD_DIM) + d8, 4
        )
        for s in range(splits)
    ]
    hi_loads = [
        gemm_part.vload(
            (i32(s * rows) + b) * i32(row_stride) + group * i32(HEAD_DIM) + d8 + i32(4),
            4,
        )
        for s in range(splits)
    ]
    vals = [lo_loads[0][e] for e in range(4)] + [hi_loads[0][e] for e in range(4)]
    for ld in lo_loads[1:]:
        vals = [vals[e] + ld[e] for e in range(4)] + vals[4:]
    for ld in hi_loads[1:]:
        vals = vals[:4] + [vals[4 + e] + ld[e] for e in range(4)]
    return fx.Vector.from_elements(vals, dtype=fx.Float32)


def _prep_dyn_tuple(
    bufs,
    side_lds,
    b,
    group,
    rows: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    from_part_single: bool,
    stage_row_off=0,
):
    if rows > TILED_RESIDENT_MAX_BATCH:
        return _fold_side_vec4(
            bufs.ink_gemm_part,
            side_lds,
            b,
            group,
            rows,
            total_groups,
            splits,
            side_part_off,
            from_part_single,
            stage_row_off=stage_row_off,
        )
    return tuple(
        _fold_side_val(
            bufs.ink_gemm_part,
            side_lds,
            b,
            group,
            i32(lag),
            rows,
            total_groups,
            splits,
            side_part_off,
            from_part_single,
            stage_row_off=stage_row_off,
        )
        for lag in range(4)
    )


def _prep_kv_resources(
    rt, layer_idx, group, k_end: int, *, is_k: bool, win_override=None
):
    w_kind = WeightKind.K_SCONV_W if is_k else WeightKind.V_SCONV_W
    st_kind = StateKind.K_SCONV_STATE if is_k else StateKind.V_SCONV_STATE
    c_kind = StateKind.KV_K_CACHE if is_k else StateKind.KV_V_CACHE
    win_kind = StateKind.K_SCONV_WINDOW if is_k else StateKind.V_SCONV_WINDOW
    kvh = group if is_k else (group - i32(k_end))
    win = (
        _u64(eng.state(rt, win_kind, layer_idx))
        if win_override is None
        else _u64(win_override)
    )
    return (
        _u64(eng.weight(rt, w_kind, layer_idx)),
        _u64(eng.state(rt, st_kind, layer_idx)),
        _u64(eng.state(rt, c_kind, layer_idx)),
        win,
        kvh,
    )


def _prep_kv_resources_dyn(
    rt, layer_idx, group, k_end: int, is_k, k_win_override=None, v_win_override=None
):
    kw = _u64(eng.weight(rt, WeightKind.K_SCONV_W, layer_idx))
    vw = _u64(eng.weight(rt, WeightKind.V_SCONV_W, layer_idx))
    kst = _u64(eng.state(rt, StateKind.K_SCONV_STATE, layer_idx))
    vst = _u64(eng.state(rt, StateKind.V_SCONV_STATE, layer_idx))
    kc = _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx))
    vc = _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx))
    kwin = (
        _u64(eng.state(rt, StateKind.K_SCONV_WINDOW, layer_idx))
        if k_win_override is None
        else _u64(k_win_override)
    )
    vwin = (
        _u64(eng.state(rt, StateKind.V_SCONV_WINDOW, layer_idx))
        if v_win_override is None
        else _u64(v_win_override)
    )
    return (
        _u64(is_k.select(kw, vw)),
        _u64(is_k.select(kst, vst)),
        _u64(is_k.select(kc, vc)),
        _u64(is_k.select(kwin, vwin)),
        is_k.select(group, group - i32(k_end)),
    )


def _prep_kv_post_vec8(rt, y_vec: fx.Vector, *, is_k: bool) -> fx.Vector:
    if is_k:
        return _l2_clip_row16_vec8(y_vec, rt.ink_attn_qk_clip).to(fx.BFloat16)
    return _rms_norm_row16_vec8(y_vec, rt.ink_attn_eps).to(fx.BFloat16)


def _prep_kv_post_dyn_vec8(rt, y_vec: fx.Vector, is_k) -> fx.Vector:
    lane_sq = f32(0.0)
    for e in range(8):
        lane_sq = fm.fma(y_vec[e], y_vec[e], lane_sq)
    sq = mem.row_reduce(lane_sq, lambda a, b: a + b)
    norm = fm.sqrt(sq)
    k_scale = f32(rt.ink_attn_qk_clip) / (norm + f32(1e-6))
    k_factor = (k_scale < f32(1.0)).select(k_scale, f32(1.0))
    v_factor = fm.rsqrt(
        sq * f32(1.0 / float(HEAD_DIM)) + f32(rt.ink_attn_eps), fastmath="afn"
    )
    factor = is_k.select(k_factor, v_factor)
    return fx.Vector.from_elements(
        [y_vec[e] * factor for e in range(8)], dtype=fx.Float32
    ).to(fx.BFloat16)


@flyc.jit
def _prep_kv_verify_group(
    rt,
    pages,
    bufs,
    stage_f32,
    layer_idx,
    group,
    req,
    slot,
    d8,
    lane16,
    kv_row_base,
    kv_row_width,
    kv_f2s_base,
    pos_list,
    x_vecs,
    req_active,
    *,
    is_k,
    is_global: bool,
    from_part_single: bool,
    win_override,
    rows: int,
    q_width: int,
    Hkv: int,
    Dkv: int,
    sconv_slots: int,
    k_end: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    sc_state_elem,
    sc_weight_elem,
    sc_time_first: bool,
    sc_slot_zero_guard: bool,
    sc_win_dedup: bool,
    sc_win_reqs: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    stage_row_off=0,
    k_win_override=None,
    v_win_override=None,
):
    if fx.const_expr(isinstance(is_k, bool)):
        sconv_w, sconv_st, cache_base, win_base, kvh = _prep_kv_resources(
            rt, layer_idx, group, k_end, is_k=is_k, win_override=win_override
        )
    else:
        sconv_w, sconv_st, cache_base, win_base, kvh = _prep_kv_resources_dyn(
            rt,
            layer_idx,
            group,
            k_end,
            is_k,
            k_win_override=k_win_override,
            v_win_override=v_win_override,
        )
    req_win = (win_base != fx.Int64(0)).select(req, i32(-1))
    c8 = kvh * i32(HEAD_DIM) + d8
    if fx.const_expr(is_global):
        dyn_vecs = [
            _prep_dyn_tuple(
                bufs,
                pages.ink_side_lds,
                req * i32(q_width) + i32(qi),
                group,
                rows,
                total_groups,
                splits,
                side_part_off,
                from_part_single,
                stage_row_off=stage_row_off,
            )
            for qi in range(q_width)
        ]
        y_vecs = sconv.dynamic_short_conv_verify_vec8(
            x_vecs,
            dyn_vecs,
            sconv_st,
            win_base,
            slot,
            req_win,
            c8,
            sconv_w,
            Dkv,
            sconv_slots,
            sc_win_reqs,
            req_active,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            dedup=sc_win_dedup,
        )
    else:
        y_vecs = sconv.static_short_conv_verify_vec8(
            x_vecs,
            sconv_st,
            win_base,
            slot,
            req_win,
            c8,
            sconv_w,
            Dkv,
            sconv_slots,
            sc_win_reqs,
            req_active,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            dedup=sc_win_dedup,
        )
    page_tokens = rt.ink_attn_kv_page_tokens
    for qi in fx.range_constexpr(q_width):
        pos_q = pos_list[qi]
        live_q = pos_q >= i32(0)
        if fx.const_expr(isinstance(is_k, bool)):
            out_bf16 = _prep_kv_post_vec8(rt, y_vecs[qi], is_k=is_k)
        else:
            out_bf16 = _prep_kv_post_dyn_vec8(rt, y_vecs[qi], is_k)
        slot_q, slot_ok = kv.lookup_token_slot_uniform(
            kv_row_base,
            kv_row_width,
            kv_f2s_base,
            pos_q,
            page_tokens,
            kv_direct,
            use_swa_lut,
        )
        tok_addr = _u64(
            cache_base + kv.kv_slot_byte_offset(slot_q, kvh, Hkv, page_tokens, kv_nhd)
        )
        if live_q & slot_ok & lane16:
            mem.store(tok_addr, d8, out_bf16, fx.BFloat16, 8, mem.CachePolicy.AGENT)


@flyc.jit
def _prep_kv_verify_group_streamed(
    rt,
    pages,
    bufs,
    stage_f32,
    layer_idx,
    group,
    req,
    slot,
    d8,
    lane16,
    kv_row_base,
    kv_row_width,
    kv_f2s_base,
    pos_list,
    req_active,
    *,
    is_k,
    is_global: bool,
    from_part_single: bool,
    rows: int,
    q_width: int,
    Hkv: int,
    Dkv: int,
    sconv_slots: int,
    k_end: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    sc_state_elem,
    sc_weight_elem,
    sc_time_first: bool,
    sc_slot_zero_guard: bool,
    sc_win_dedup: bool,
    sc_win_reqs: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    stage_row_off=0,
    k_win_override=None,
    v_win_override=None,
):
    """Streamed per-``qi`` verify ShortConv + KV store (keeps only 1 token's x/dyn/y in VGPRs)."""
    sconv_w, sconv_st, cache_base, win_base, kvh = _prep_kv_resources_dyn(
        rt,
        layer_idx,
        group,
        k_end,
        is_k,
        k_win_override=k_win_override,
        v_win_override=v_win_override,
    )
    c8 = kvh * i32(HEAD_DIM) + d8
    s0, s1, s2, _, _ = sconv.load_sconv_state_vec8(
        sconv_st,
        slot,
        c8,
        Dkv,
        sconv_slots,
        req_active,
        state_elem=sc_state_elem,
        time_first=sc_time_first,
        slot_zero_guard=sc_slot_zero_guard,
    )
    if fx.const_expr(is_global):
        sw = sconv._load_dynamic_sconv_w_vec8(
            sconv_w, c8, Dkv, req_active, weight_elem=sc_weight_elem
        )
        scale = f32(sconv.INV_3)
    else:
        w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
            sconv_w, c8, Dkv, req_active, weight_elem=sc_weight_elem
        )
        scale = f32(sconv.INV_SQRT5)

    page_tokens = rt.ink_attn_kv_page_tokens
    for qi in fx.range_constexpr(q_width):
        b_qi = req * i32(q_width) + i32(qi)
        x_vec = _fold_vec8_val(
            bufs.ink_gemm_part,
            stage_f32,
            b_qi,
            group,
            d8,
            rows,
            total_groups,
            splits,
            from_part_single,
            stage_row_off=stage_row_off,
        )
        if fx.const_expr(is_global):
            dw0, dw1, dw2, dw3 = _prep_dyn_tuple(
                bufs,
                pages.ink_side_lds,
                b_qi,
                group,
                rows,
                total_groups,
                splits,
                side_part_off,
                from_part_single,
                stage_row_off=stage_row_off,
            )
            out = [
                fm.fma(
                    sw[3][e] + dw3,
                    s0[e],
                    fm.fma(
                        sw[2][e] + dw2,
                        s1[e],
                        fm.fma(
                            sw[1][e] + dw1,
                            s2[e],
                            fm.fma(sw[0][e] + dw0, x_vec[e], x_vec[e]),
                        ),
                    ),
                )
                * scale
                for e in range(8)
            ]
        else:
            out = [
                fm.fma(
                    x_vec[e],
                    w3[e],
                    fm.fma(
                        s2[e],
                        w2[e],
                        fm.fma(s1[e], w1[e], fm.fma(s0[e], w0[e], x_vec[e])),
                    ),
                )
                * scale
                for e in range(8)
            ]
        y_vec = fx.Vector.from_elements(out, dtype=fx.Float32)
        sconv.store_sconv_verify_window_vec8(
            win_base,
            req,
            qi,
            s1,
            s2,
            x_vec,
            c8,
            Dkv,
            sc_win_reqs,
            q_width,
            req_active,
            state_elem=sc_state_elem,
            dedup=sc_win_dedup,
        )
        pos_q = pos_list[qi]
        live_q = pos_q >= i32(0)
        out_bf16 = _prep_kv_post_dyn_vec8(rt, y_vec, is_k)
        slot_q, slot_ok = kv.lookup_token_slot_uniform(
            kv_row_base,
            kv_row_width,
            kv_f2s_base,
            pos_q,
            page_tokens,
            kv_direct,
            use_swa_lut,
        )
        tok_addr = _u64(
            cache_base + kv.kv_slot_byte_offset(slot_q, kvh, Hkv, page_tokens, kv_nhd)
        )
        if live_q & slot_ok & lane16:
            mem.store(tok_addr, d8, out_bf16, fx.BFloat16, 8, mem.CachePolicy.AGENT)
        s0, s1, s2 = s1, s2, [x_vec[e] for e in range(8)]


@flyc.jit
def _prep_kv_p16_group(
    rt,
    pages,
    bufs,
    stage_f32,
    layer_idx,
    group,
    safe_req,
    slot_p,
    track_slot_p,
    pos_p,
    live_p,
    d8_p,
    sub_id,
    r2t_base,
    f2s_base,
    *,
    is_k: bool,
    is_global: bool,
    from_part_single: bool,
    rows: int,
    requests: int,
    Hkv: int,
    Dkv: int,
    sconv_slots: int,
    k_end: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    sc_state_elem,
    sc_weight_elem,
    sc_time_first: bool,
    sc_slot_zero_guard: bool,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    stage_row_off=0,
):
    sconv_w, sconv_st, cache_base, _, kvh = _prep_kv_resources(
        rt, layer_idx, group, k_end, is_k=is_k
    )
    c8 = kvh * i32(HEAD_DIM) + d8_p
    x_vec = _fold_vec8_val(
        bufs.ink_gemm_part,
        stage_f32,
        safe_req,
        group,
        d8_p,
        rows,
        total_groups,
        splits,
        from_part_single,
        stage_row_off=stage_row_off,
    )
    tok_addr_p, slot_ok_p = kv.kv_token_addr_lane(
        cache_base,
        bufs.ink_kv_table,
        r2t_base,
        f2s_base,
        safe_req,
        kvh,
        pos_p,
        requests=requests,
        Hkv=Hkv,
        page_tokens=rt.ink_attn_kv_page_tokens,
        table_width=rt.ink_attn_kv_table_width,
        kv_nhd=kv_nhd,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
    )
    if fx.const_expr(is_global):
        dyn_vec4 = fx.Vector.from_elements(
            list(
                _prep_dyn_tuple(
                    bufs,
                    pages.ink_side_lds,
                    safe_req,
                    group,
                    rows,
                    total_groups,
                    splits,
                    side_part_off,
                    from_part_single,
                    stage_row_off=stage_row_off,
                )
            ),
            dtype=fx.Float32,
        )
        y_vec = sconv.dynamic_short_conv_vec8(
            x_vec,
            sconv_st,
            slot_p,
            c8,
            sconv_w,
            dyn_vec4,
            Dkv,
            sconv_slots,
            live_p,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            track_slot=track_slot_p,
        )
    else:
        y_vec = sconv.static_short_conv_vec8(
            x_vec,
            sconv_st,
            slot_p,
            c8,
            sconv_w,
            Dkv,
            sconv_slots,
            live_p,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            track_slot=track_slot_p,
        )
    out_bf16 = _prep_kv_post_vec8(rt, y_vec, is_k=is_k)
    write_live = live_p & slot_ok_p
    for sub in fx.range_constexpr(4):
        sub_addr = kv.readlane_u64(tok_addr_p, sub * 16)
        eff_d8 = (write_live & (sub_id == i32(sub))).select(d8_p, i32(HEAD_DIM))
        mem.store(
            sub_addr,
            eff_d8,
            out_bf16,
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=HEAD_DIM,
        )


@flyc.jit
def _prep_kv_wave_step(
    rt,
    pages,
    bufs,
    stage_f32,
    layer_idx,
    group,
    b,
    slot,
    track_slot,
    pos,
    live,
    d8,
    lane16,
    kv_row_base,
    kv_row_width,
    kv_f2s_base,
    *,
    is_k: bool,
    is_global: bool,
    from_part_single: bool,
    rows: int,
    Hkv: int,
    Dkv: int,
    sconv_slots: int,
    k_end: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    sc_state_elem,
    sc_weight_elem,
    sc_time_first: bool,
    sc_slot_zero_guard: bool,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    stage_row_off=0,
):
    sconv_w, sconv_st, cache_base, _, kvh = _prep_kv_resources(
        rt, layer_idx, group, k_end, is_k=is_k
    )
    c8 = kvh * i32(HEAD_DIM) + d8
    lane_active = live & lane16
    x_vec = _fold_vec8_val(
        bufs.ink_gemm_part,
        stage_f32,
        b,
        group,
        d8,
        rows,
        total_groups,
        splits,
        from_part_single,
        stage_row_off=stage_row_off,
    )
    page_tokens = rt.ink_attn_kv_page_tokens
    tok_slot, slot_ok = kv.lookup_token_slot_uniform(
        kv_row_base, kv_row_width, kv_f2s_base, pos, page_tokens, kv_direct, use_swa_lut
    )
    tok_addr = _u64(
        cache_base + kv.kv_slot_byte_offset(tok_slot, kvh, Hkv, page_tokens, kv_nhd)
    )
    if fx.const_expr(is_global):
        dyn_vec4 = fx.Vector.from_elements(
            list(
                _prep_dyn_tuple(
                    bufs,
                    pages.ink_side_lds,
                    b,
                    group,
                    rows,
                    total_groups,
                    splits,
                    side_part_off,
                    from_part_single,
                    stage_row_off=stage_row_off,
                )
            ),
            dtype=fx.Float32,
        )
        y_vec = sconv.dynamic_short_conv_vec8(
            x_vec,
            sconv_st,
            slot,
            c8,
            sconv_w,
            dyn_vec4,
            Dkv,
            sconv_slots,
            lane_active,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            track_slot=track_slot,
        )
    else:
        y_vec = sconv.static_short_conv_vec8(
            x_vec,
            sconv_st,
            slot,
            c8,
            sconv_w,
            Dkv,
            sconv_slots,
            lane_active,
            state_elem=sc_state_elem,
            weight_elem=sc_weight_elem,
            time_first=sc_time_first,
            slot_zero_guard=sc_slot_zero_guard,
            track_slot=track_slot,
        )
    out_bf16 = _prep_kv_post_vec8(rt, y_vec, is_k=is_k)
    if live & slot_ok & lane16:
        mem.store(tok_addr, d8, out_bf16, fx.BFloat16, 8, mem.CachePolicy.AGENT)


@flyc.jit
def _prep_qrg_row_wide(
    rt,
    pages,
    bufs,
    stage_f32,
    b,
    group,
    lane,
    d0,
    layer_idx,
    pos,
    live,
    is_q,
    is_r,
    *,
    Hq: int,
    v_end: int,
    q_end: int,
    r_end: int,
    rows: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    is_global: bool,
    from_part_single: bool,
    stage_row_off=0,
):
    v0, v1 = _fold_pair_val(
        bufs.ink_gemm_part,
        stage_f32,
        b,
        group,
        d0,
        rows,
        total_groups,
        splits,
        from_part_single,
        stage_row_off=stage_row_off,
    )
    if is_q:
        q_clip_base = _u64(eng.weight(rt, WeightKind.Q_CLIP_SCALE, layer_idx))
        h = group - i32(v_end)
        sc = fx.Vector(
            mem.load(q_clip_base, h * i32(HEAD_DIM) + d0, fx.BFloat16, 2)
        ).to(fx.Float32)
        qc0, qc1 = _l2_clip_wave(v0 * sc[0], v1 * sc[1], rt.ink_attn_qk_clip)
        if fx.const_expr(is_global):
            tau = live.select(
                _log_scale_tau(pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor),
                f32(1.0),
            )
            qc0, qc1 = qc0 * tau, qc1 * tau
        bufs.ink_q.vstore(
            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
            fx.Vector.from_elements([qc0, qc1], fx.Float32),
            2,
        )
    elif is_r:
        r_clip_base = _u64(eng.weight(rt, WeightKind.R_CLIP_SCALE, layer_idx))
        rg = group - i32(q_end)
        sub_h = lane // i32(8)
        d_in_h = (lane % i32(8)) * i32(2)
        h = rg * i32(R_HEADS_PER_GROUP) + sub_h
        h_ok = h < i32(Hq)
        h_safe = h_ok.select(h, i32(0))
        sc = fx.Vector(
            mem.load(r_clip_base, h_safe * i32(D_REL) + d_in_h, fx.BFloat16, 2)
        ).to(fx.Float32)
        rc0, rc1 = _l2_clip_group8(v0 * sc[0], v1 * sc[1], rt.ink_attn_r_clip)
        if fx.const_expr(is_global):
            tau = live.select(
                _log_scale_tau(pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor),
                f32(1.0),
            )
            rc0, rc1 = rc0 * tau, rc1 * tau
        if h_ok:
            bufs.ink_r.vstore(
                (b * i32(Hq) + h) * i32(D_REL) + d_in_h,
                fx.Vector.from_elements([rc0, rc1], fx.Float32),
                2,
            )
        if fx.const_expr(not from_part_single):
            sh = rg * i32(R_HEADS_PER_GROUP) + lane
            if (lane < i32(R_HEADS_PER_GROUP)) & (sh < i32(Hq)):
                sval = _fold_side_val(
                    bufs.ink_gemm_part,
                    pages.ink_side_lds,
                    b,
                    group,
                    lane,
                    rows,
                    total_groups,
                    splits,
                    side_part_off,
                    False,
                    stage_row_off=stage_row_off,
                )
                bufs.ink_sink.store(b * i32(Hq) + sh, sval)
    else:
        h = group - i32(r_end)
        bufs.ink_gate.vstore(
            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
            fx.Vector.from_elements([v0, v1], fx.Float32),
            2,
        )


@flyc.jit
def _prep_qrg_row(
    rt,
    pages,
    bufs,
    stage_f32,
    b,
    group,
    lane,
    d0,
    layer_idx,
    pos,
    live,
    is_q,
    is_r,
    *,
    Hq: int,
    v_end: int,
    q_end: int,
    r_end: int,
    rows: int,
    total_groups: int,
    splits: int,
    side_part_off: int,
    is_global: bool,
    from_part_single: bool,
    stage_row_off=0,
):
    if fx.const_expr(rows > TILED_RESIDENT_MAX_BATCH):
        _prep_qrg_row_wide(
            rt,
            pages,
            bufs,
            stage_f32,
            b,
            group,
            lane,
            d0,
            layer_idx,
            pos,
            live,
            is_q,
            is_r,
            Hq=Hq,
            v_end=v_end,
            q_end=q_end,
            r_end=r_end,
            rows=rows,
            total_groups=total_groups,
            splits=splits,
            side_part_off=side_part_off,
            is_global=is_global,
            from_part_single=from_part_single,
            stage_row_off=stage_row_off,
        )
        return
    if is_q:
        q_clip_base = _u64(eng.weight(rt, WeightKind.Q_CLIP_SCALE, layer_idx))
        h = group - i32(v_end)
        sc = fx.Vector(
            mem.load(q_clip_base, h * i32(HEAD_DIM) + d0, fx.BFloat16, 2)
        ).to(fx.Float32)
        v0, v1 = _fold_pair_val(
            bufs.ink_gemm_part,
            stage_f32,
            b,
            group,
            d0,
            rows,
            total_groups,
            splits,
            from_part_single,
            stage_row_off=stage_row_off,
        )
        qc0, qc1 = _l2_clip_wave(v0 * sc[0], v1 * sc[1], rt.ink_attn_qk_clip)
        if fx.const_expr(is_global):
            tau = live.select(
                _log_scale_tau(pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor),
                f32(1.0),
            )
            qc0, qc1 = qc0 * tau, qc1 * tau
        bufs.ink_q.vstore(
            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
            fx.Vector.from_elements([qc0, qc1], fx.Float32),
            2,
        )
    elif is_r:
        r_clip_base = _u64(eng.weight(rt, WeightKind.R_CLIP_SCALE, layer_idx))
        rg = group - i32(q_end)
        sub_h = lane // i32(8)
        d_in_h = (lane % i32(8)) * i32(2)
        h = rg * i32(R_HEADS_PER_GROUP) + sub_h
        h_ok = h < i32(Hq)
        h_safe = h_ok.select(h, i32(0))
        sc = fx.Vector(
            mem.load(r_clip_base, h_safe * i32(D_REL) + d_in_h, fx.BFloat16, 2)
        ).to(fx.Float32)
        v0, v1 = _fold_pair_val(
            bufs.ink_gemm_part,
            stage_f32,
            b,
            group,
            d0,
            rows,
            total_groups,
            splits,
            from_part_single,
            stage_row_off=stage_row_off,
        )
        rc0, rc1 = _l2_clip_group8(v0 * sc[0], v1 * sc[1], rt.ink_attn_r_clip)
        if fx.const_expr(is_global):
            tau = live.select(
                _log_scale_tau(pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor),
                f32(1.0),
            )
            rc0, rc1 = rc0 * tau, rc1 * tau
        if h_ok:
            bufs.ink_r.vstore(
                (b * i32(Hq) + h) * i32(D_REL) + d_in_h,
                fx.Vector.from_elements([rc0, rc1], fx.Float32),
                2,
            )
        if fx.const_expr(not from_part_single):
            sh = rg * i32(R_HEADS_PER_GROUP) + lane
            if (lane < i32(R_HEADS_PER_GROUP)) & (sh < i32(Hq)):
                sval = _fold_side_val(
                    bufs.ink_gemm_part,
                    pages.ink_side_lds,
                    b,
                    group,
                    lane,
                    rows,
                    total_groups,
                    splits,
                    side_part_off,
                    False,
                    stage_row_off=stage_row_off,
                )
                bufs.ink_sink.store(b * i32(Hq) + sh, sval)
    else:
        v0, v1 = _fold_pair_val(
            bufs.ink_gemm_part,
            stage_f32,
            b,
            group,
            d0,
            rows,
            total_groups,
            splits,
            from_part_single,
            stage_row_off=stage_row_off,
        )
        h = group - i32(r_end)
        bufs.ink_gate.vstore(
            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
            fx.Vector.from_elements([v0, v1], fx.Float32),
            2,
        )


@flyc.jit
def _prep_group_epilogue(
    ctx,
    rt,
    pages,
    bufs,
    site,
    group,
    stage_f32,
    *,
    is_global: bool,
    from_part_single: bool = False,
    k_win_base=None,
    v_win_base=None,
    sconv_window_reqs: int | None = None,
    sconv_window_dedup: bool | None = None,
    sconv_slot_zero_guard: bool | None = None,
    row_lo=0,
    row_hi=None,
    stage_row_off=0,
):
    """Wave-owned inline prep epilogue for one completed 128-row projection group."""
    rows, requests, q_width = rt.ink_attn_rows, rt.ink_attn_requests, rt.ink_attn_q
    wide = rows > TILED_RESIDENT_MAX_BATCH
    ep_tid = rtm._launder_tid(ctx.tid) if wide else ctx.tid
    wave, lane = ep_tid // i32(LANES), ep_tid % i32(LANES)
    d0 = lane * i32(2)
    lane16 = lane < i32(16)
    d8 = lane16.select(lane * i32(8), i32(0))

    Hq, Hkv = rt.ink_attn_hq, rt.ink_attn_hkv
    Dkv = Hkv * HEAD_DIM
    sconv_slots = rt.ink_attn_sconv_slots
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    total_groups = 2 * Hkv + 2 * Hq + r_groups
    splits = 1 if from_part_single else rt.ink_attn_proj_splits
    side_part_off = splits * rows * total_groups * HEAD_DIM

    k_end, v_end = Hkv, 2 * Hkv
    q_end, r_end = v_end + Hq, v_end + Hq + r_groups
    layer_idx = site.position
    is_k = group < i32(k_end)
    is_v = (group >= i32(k_end)) & (group < i32(v_end))
    is_q = (group >= i32(v_end)) & (group < i32(q_end))
    is_r = (group >= i32(q_end)) & (group < i32(r_end))

    sc_state_elem = (
        fx.Float32 if getattr(rt, "ink_attn_sconv_state_f32", True) else fx.BFloat16
    )
    sc_weight_elem = (
        fx.Float32 if getattr(rt, "ink_attn_sconv_weight_f32", True) else fx.BFloat16
    )
    sc_time_first = bool(getattr(rt, "ink_attn_sconv_time_first", False))
    sc_track = bool(getattr(rt, "ink_attn_sconv_track", False))
    sc_win_dedup = (
        bool(getattr(rt, "ink_attn_sconv_window_dedup", True))
        if sconv_window_dedup is None
        else bool(sconv_window_dedup)
    )
    sc_win_reqs = (
        int(getattr(rt, "ink_attn_sconv_window_reqs", requests))
        if sconv_window_reqs is None
        else int(sconv_window_reqs)
    )
    sc_slot_zero_guard = (
        bool(getattr(rt, "ink_attn_sconv_slot_zero_guard", False))
        if sconv_slot_zero_guard is None
        else bool(sconv_slot_zero_guard)
    )
    kv_nhd = bool(getattr(rt, "ink_attn_kv_nhd", False))
    kv_direct = bool(getattr(rt, "ink_attn_kv_direct", False))
    use_swa_lut = bool(getattr(rt, "ink_attn_kv_hybrid_swa", False) and (not is_global))
    r2t_base = (
        _u64(eng.state(rt, StateKind.KV_REQ_TO_TOKEN, 0)) if kv_direct else fx.Int64(0)
    )
    f2s_base = (
        _u64(eng.state(rt, StateKind.KV_FULL_TO_SWA, 0)) if use_swa_lut else fx.Int64(0)
    )
    parallel_kv16 = (q_width == 1) and (requests > WAVES)
    row_hi_i = i32(rows) if row_hi is None else i32(row_hi)
    row_lo_i = i32(row_lo)

    if fx.const_expr(q_width > 1):
        req_lo_i = row_lo_i // i32(q_width)
        req_hi_i = (row_hi_i + i32(q_width - 1)) // i32(q_width)
        req_hi_i = (req_hi_i < i32(requests)).select(req_hi_i, i32(requests))
        if is_k | is_v:
            if fx.const_expr(wide):
                for r_it in range(
                    req_lo_i // i32(WAVES),
                    (req_hi_i + i32(WAVES - 1)) // i32(WAVES),
                    i32(1),
                ):
                    req = r_it * i32(WAVES) + wave
                    if (req >= req_lo_i) & (req < req_hi_i):
                        slot = _rfl(bufs.ink_sconv_slot.load(req))
                        kv_row_base, kv_row_width, kv_f2s_base = kv.kv_req_setup(
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            req,
                            requests=requests,
                            table_width=rt.ink_attn_kv_table_width,
                            kv_direct=kv_direct,
                        )
                        pos_list = [
                            _rfl(bufs.ink_positions.load(req * i32(q_width) + i32(qi)))
                            for qi in range(q_width)
                        ]
                        any_live = pos_list[0] >= i32(0)
                        for qi in fx.range_constexpr(1, q_width):
                            any_live = any_live | (pos_list[qi] >= i32(0))
                        req_active = any_live & lane16
                        _prep_kv_verify_group_streamed(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            layer_idx,
                            group,
                            req,
                            slot,
                            d8,
                            lane16,
                            kv_row_base,
                            kv_row_width,
                            kv_f2s_base,
                            pos_list,
                            req_active,
                            is_k=is_k,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            rows=rows,
                            q_width=q_width,
                            Hkv=Hkv,
                            Dkv=Dkv,
                            sconv_slots=sconv_slots,
                            k_end=k_end,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            sc_state_elem=sc_state_elem,
                            sc_weight_elem=sc_weight_elem,
                            sc_time_first=sc_time_first,
                            sc_slot_zero_guard=sc_slot_zero_guard,
                            sc_win_dedup=sc_win_dedup,
                            sc_win_reqs=sc_win_reqs,
                            kv_nhd=kv_nhd,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                            stage_row_off=stage_row_off,
                            k_win_override=k_win_base,
                            v_win_override=v_win_base,
                        )
            else:
                for r_it in fx.range_constexpr(-(-requests // WAVES)):
                    req = i32(r_it * WAVES) + wave
                    if req < i32(requests):
                        slot = _rfl(bufs.ink_sconv_slot.load(req))
                        kv_row_base, kv_row_width, kv_f2s_base = kv.kv_req_setup(
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            req,
                            requests=requests,
                            table_width=rt.ink_attn_kv_table_width,
                            kv_direct=kv_direct,
                        )
                        pos_list = [
                            _rfl(bufs.ink_positions.load(req * i32(q_width) + i32(qi)))
                            for qi in range(q_width)
                        ]
                        any_live = pos_list[0] >= i32(0)
                        for qi in fx.range_constexpr(1, q_width):
                            any_live = any_live | (pos_list[qi] >= i32(0))
                        req_active = any_live & lane16
                        x_vecs = [
                            _fold_vec8_val(
                                bufs.ink_gemm_part,
                                stage_f32,
                                req * i32(q_width) + i32(qi),
                                group,
                                d8,
                                rows,
                                total_groups,
                                splits,
                                from_part_single,
                                stage_row_off=stage_row_off,
                            )
                            for qi in range(q_width)
                        ]
                        if is_k:
                            _prep_kv_verify_group(
                                rt,
                                pages,
                                bufs,
                                stage_f32,
                                layer_idx,
                                group,
                                req,
                                slot,
                                d8,
                                lane16,
                                kv_row_base,
                                kv_row_width,
                                kv_f2s_base,
                                pos_list,
                                x_vecs,
                                req_active,
                                is_k=True,
                                is_global=is_global,
                                from_part_single=from_part_single,
                                win_override=k_win_base,
                                rows=rows,
                                q_width=q_width,
                                Hkv=Hkv,
                                Dkv=Dkv,
                                sconv_slots=sconv_slots,
                                k_end=k_end,
                                total_groups=total_groups,
                                splits=splits,
                                side_part_off=side_part_off,
                                sc_state_elem=sc_state_elem,
                                sc_weight_elem=sc_weight_elem,
                                sc_time_first=sc_time_first,
                                sc_slot_zero_guard=sc_slot_zero_guard,
                                sc_win_dedup=sc_win_dedup,
                                sc_win_reqs=sc_win_reqs,
                                kv_nhd=kv_nhd,
                                kv_direct=kv_direct,
                                use_swa_lut=use_swa_lut,
                                stage_row_off=stage_row_off,
                            )
                        else:
                            _prep_kv_verify_group(
                                rt,
                                pages,
                                bufs,
                                stage_f32,
                                layer_idx,
                                group,
                                req,
                                slot,
                                d8,
                                lane16,
                                kv_row_base,
                                kv_row_width,
                                kv_f2s_base,
                                pos_list,
                                x_vecs,
                                req_active,
                                is_k=False,
                                is_global=is_global,
                                from_part_single=from_part_single,
                                win_override=v_win_base,
                                rows=rows,
                                q_width=q_width,
                                Hkv=Hkv,
                                Dkv=Dkv,
                                sconv_slots=sconv_slots,
                                k_end=k_end,
                                total_groups=total_groups,
                                splits=splits,
                                side_part_off=side_part_off,
                                sc_state_elem=sc_state_elem,
                                sc_weight_elem=sc_weight_elem,
                                sc_time_first=sc_time_first,
                                sc_slot_zero_guard=sc_slot_zero_guard,
                                sc_win_dedup=sc_win_dedup,
                                sc_win_reqs=sc_win_reqs,
                                kv_nhd=kv_nhd,
                                kv_direct=kv_direct,
                                use_swa_lut=use_swa_lut,
                                stage_row_off=stage_row_off,
                            )
        else:
            if fx.const_expr(wide):
                for b_it in range(
                    row_lo_i // i32(WAVES),
                    (row_hi_i + i32(WAVES - 1)) // i32(WAVES),
                    i32(1),
                ):
                    b = b_it * i32(WAVES) + wave
                    if (b >= row_lo_i) & (b < row_hi_i):
                        pos = _rfl(bufs.ink_positions.load(b))
                        _prep_qrg_row(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            b,
                            group,
                            lane,
                            d0,
                            layer_idx,
                            pos,
                            pos >= i32(0),
                            is_q,
                            is_r,
                            Hq=Hq,
                            v_end=v_end,
                            q_end=q_end,
                            r_end=r_end,
                            rows=rows,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            stage_row_off=stage_row_off,
                        )
            else:
                for b_it in fx.range_constexpr(-(-rows // WAVES)):
                    b = i32(b_it * WAVES) + wave
                    if b < i32(rows):
                        pos = _rfl(bufs.ink_positions.load(b))
                        _prep_qrg_row(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            b,
                            group,
                            lane,
                            d0,
                            layer_idx,
                            pos,
                            pos >= i32(0),
                            is_q,
                            is_r,
                            Hq=Hq,
                            v_end=v_end,
                            q_end=q_end,
                            r_end=r_end,
                            rows=rows,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            stage_row_off=stage_row_off,
                        )
        return

    if fx.const_expr(parallel_kv16):
        if is_k | is_v:
            r16, l16 = ep_tid // i32(16), ep_tid % i32(16)
            d8_p, sub_id = l16 * i32(8), lane // i32(16)
            if fx.const_expr(wide):
                for r_base in range(row_lo_i, row_hi_i, i32(16)):
                    req_p = r_base + r16
                    req_ok = req_p < row_hi_i
                    safe_req = req_ok.select(req_p, row_lo_i)
                    slot_p = bufs.ink_sconv_slot.load(safe_req)
                    track_slot_p = (
                        bufs.ink_sconv_track_slot.load(safe_req) if sc_track else None
                    )
                    pos_p = bufs.ink_positions.load(safe_req)
                    live_p = req_ok & (pos_p >= i32(0))
                    if is_k:
                        _prep_kv_p16_group(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            layer_idx,
                            group,
                            safe_req,
                            slot_p,
                            track_slot_p,
                            pos_p,
                            live_p,
                            d8_p,
                            sub_id,
                            r2t_base,
                            f2s_base,
                            is_k=True,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            rows=rows,
                            requests=requests,
                            Hkv=Hkv,
                            Dkv=Dkv,
                            sconv_slots=sconv_slots,
                            k_end=k_end,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            sc_state_elem=sc_state_elem,
                            sc_weight_elem=sc_weight_elem,
                            sc_time_first=sc_time_first,
                            sc_slot_zero_guard=sc_slot_zero_guard,
                            kv_nhd=kv_nhd,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                            stage_row_off=stage_row_off,
                        )
                    else:
                        _prep_kv_p16_group(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            layer_idx,
                            group,
                            safe_req,
                            slot_p,
                            track_slot_p,
                            pos_p,
                            live_p,
                            d8_p,
                            sub_id,
                            r2t_base,
                            f2s_base,
                            is_k=False,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            rows=rows,
                            requests=requests,
                            Hkv=Hkv,
                            Dkv=Dkv,
                            sconv_slots=sconv_slots,
                            k_end=k_end,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            sc_state_elem=sc_state_elem,
                            sc_weight_elem=sc_weight_elem,
                            sc_time_first=sc_time_first,
                            sc_slot_zero_guard=sc_slot_zero_guard,
                            kv_nhd=kv_nhd,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                            stage_row_off=stage_row_off,
                        )
            else:
                for r_base in fx.range_constexpr(0, requests, 16):
                    req_p = i32(r_base) + r16
                    req_ok = req_p < i32(requests)
                    safe_req = req_ok.select(req_p, i32(0))
                    slot_p = bufs.ink_sconv_slot.load(safe_req)
                    track_slot_p = (
                        bufs.ink_sconv_track_slot.load(safe_req) if sc_track else None
                    )
                    pos_p = bufs.ink_positions.load(safe_req)
                    live_p = req_ok & (pos_p >= i32(0))
                    if is_k:
                        _prep_kv_p16_group(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            layer_idx,
                            group,
                            safe_req,
                            slot_p,
                            track_slot_p,
                            pos_p,
                            live_p,
                            d8_p,
                            sub_id,
                            r2t_base,
                            f2s_base,
                            is_k=True,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            rows=rows,
                            requests=requests,
                            Hkv=Hkv,
                            Dkv=Dkv,
                            sconv_slots=sconv_slots,
                            k_end=k_end,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            sc_state_elem=sc_state_elem,
                            sc_weight_elem=sc_weight_elem,
                            sc_time_first=sc_time_first,
                            sc_slot_zero_guard=sc_slot_zero_guard,
                            kv_nhd=kv_nhd,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                            stage_row_off=stage_row_off,
                        )
                    else:
                        _prep_kv_p16_group(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            layer_idx,
                            group,
                            safe_req,
                            slot_p,
                            track_slot_p,
                            pos_p,
                            live_p,
                            d8_p,
                            sub_id,
                            r2t_base,
                            f2s_base,
                            is_k=False,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            rows=rows,
                            requests=requests,
                            Hkv=Hkv,
                            Dkv=Dkv,
                            sconv_slots=sconv_slots,
                            k_end=k_end,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            sc_state_elem=sc_state_elem,
                            sc_weight_elem=sc_weight_elem,
                            sc_time_first=sc_time_first,
                            sc_slot_zero_guard=sc_slot_zero_guard,
                            kv_nhd=kv_nhd,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                            stage_row_off=stage_row_off,
                        )
        else:
            if fx.const_expr(wide):
                for r_it in range(
                    row_lo_i // i32(WAVES),
                    (row_hi_i + i32(WAVES - 1)) // i32(WAVES),
                    i32(1),
                ):
                    b = r_it * i32(WAVES) + wave
                    if (b >= row_lo_i) & (b < row_hi_i):
                        pos = _rfl(bufs.ink_positions.load(b))
                        _prep_qrg_row(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            b,
                            group,
                            lane,
                            d0,
                            layer_idx,
                            pos,
                            pos >= i32(0),
                            is_q,
                            is_r,
                            Hq=Hq,
                            v_end=v_end,
                            q_end=q_end,
                            r_end=r_end,
                            rows=rows,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            stage_row_off=stage_row_off,
                        )
            else:
                for r_it in fx.range_constexpr(-(-requests // WAVES)):
                    b = i32(r_it * WAVES) + wave
                    if b < i32(requests):
                        pos = _rfl(bufs.ink_positions.load(b))
                        _prep_qrg_row(
                            rt,
                            pages,
                            bufs,
                            stage_f32,
                            b,
                            group,
                            lane,
                            d0,
                            layer_idx,
                            pos,
                            pos >= i32(0),
                            is_q,
                            is_r,
                            Hq=Hq,
                            v_end=v_end,
                            q_end=q_end,
                            r_end=r_end,
                            rows=rows,
                            total_groups=total_groups,
                            splits=splits,
                            side_part_off=side_part_off,
                            is_global=is_global,
                            from_part_single=from_part_single,
                            stage_row_off=stage_row_off,
                        )
        return

    for r_it in fx.range_constexpr(-(-requests // WAVES)):
        req = i32(r_it * WAVES) + wave
        if req < i32(requests):
            slot = _rfl(bufs.ink_sconv_slot.load(req))
            track_slot = _rfl(bufs.ink_sconv_track_slot.load(req)) if sc_track else None
            kv_row_base, kv_row_width, kv_f2s_base = kv.kv_req_setup(
                bufs.ink_kv_table,
                r2t_base,
                f2s_base,
                req,
                requests=requests,
                table_width=rt.ink_attn_kv_table_width,
                kv_direct=kv_direct,
            )
            b = req
            pos = _rfl(bufs.ink_positions.load(b))
            live = pos >= i32(0)
            if is_k:
                _prep_kv_wave_step(
                    rt,
                    pages,
                    bufs,
                    stage_f32,
                    layer_idx,
                    group,
                    b,
                    slot,
                    track_slot,
                    pos,
                    live,
                    d8,
                    lane16,
                    kv_row_base,
                    kv_row_width,
                    kv_f2s_base,
                    is_k=True,
                    is_global=is_global,
                    from_part_single=from_part_single,
                    rows=rows,
                    Hkv=Hkv,
                    Dkv=Dkv,
                    sconv_slots=sconv_slots,
                    k_end=k_end,
                    total_groups=total_groups,
                    splits=splits,
                    side_part_off=side_part_off,
                    sc_state_elem=sc_state_elem,
                    sc_weight_elem=sc_weight_elem,
                    sc_time_first=sc_time_first,
                    sc_slot_zero_guard=sc_slot_zero_guard,
                    kv_nhd=kv_nhd,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
                )
            elif is_v:
                _prep_kv_wave_step(
                    rt,
                    pages,
                    bufs,
                    stage_f32,
                    layer_idx,
                    group,
                    b,
                    slot,
                    track_slot,
                    pos,
                    live,
                    d8,
                    lane16,
                    kv_row_base,
                    kv_row_width,
                    kv_f2s_base,
                    is_k=False,
                    is_global=is_global,
                    from_part_single=from_part_single,
                    rows=rows,
                    Hkv=Hkv,
                    Dkv=Dkv,
                    sconv_slots=sconv_slots,
                    k_end=k_end,
                    total_groups=total_groups,
                    splits=splits,
                    side_part_off=side_part_off,
                    sc_state_elem=sc_state_elem,
                    sc_weight_elem=sc_weight_elem,
                    sc_time_first=sc_time_first,
                    sc_slot_zero_guard=sc_slot_zero_guard,
                    kv_nhd=kv_nhd,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
                )
            else:
                _prep_qrg_row(
                    rt,
                    pages,
                    bufs,
                    stage_f32,
                    b,
                    group,
                    lane,
                    d0,
                    layer_idx,
                    pos,
                    live,
                    is_q,
                    is_r,
                    Hq=Hq,
                    v_end=v_end,
                    q_end=q_end,
                    r_end=r_end,
                    rows=rows,
                    total_groups=total_groups,
                    splits=splits,
                    side_part_off=side_part_off,
                    is_global=is_global,
                    from_part_single=from_part_single,
                )


def _proj_gemv_layout(
    Hq: int,
    Hkv: int,
    is_global: bool,
    rows_per_cta: int = PROJ_GEMV_ROWS_PER_CTA,
    *,
    include_gate: bool = True,
):
    """Compile-time CTA unit boundaries for Phase-1 / Stage-1 QKVRS(+gate) GEMV (4, 8, or 16 rows/CTA)."""
    if rows_per_cta not in (4, 8, 16):
        raise ValueError(f"rows_per_cta must be 4, 8, or 16, got {rows_per_cta}")
    ctas_per_128 = HEAD_DIM // rows_per_cta
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    k_ctas = ctas_per_128 + (1 if is_global else 0)
    v_ctas = ctas_per_128 + (1 if is_global else 0)
    q_ctas = ctas_per_128
    g_ctas = ctas_per_128
    r_last_rows = Hq * D_REL - (r_groups - 1) * HEAD_DIM
    if r_last_rows % rows_per_cta != 0:
        raise ValueError(
            f"r_last_rows ({r_last_rows}) must be divisible by rows_per_cta ({rows_per_cta})"
        )
    r_last_ctas = r_last_rows // rows_per_cta
    if rows_per_cta in (8, 16):
        full_sink_ctas, last_sink_ctas = 1, 1
    else:
        full_sink_ctas = R_HEADS_PER_GROUP // WAVES
        last_sink_ctas = -(-(Hq - (r_groups - 1) * R_HEADS_PER_GROUP) // WAVES)
    r_full_ctas = (r_groups - 1) * (ctas_per_128 + full_sink_ctas)
    u_k_end = Hkv * k_ctas
    u_v_end = u_k_end + Hkv * v_ctas
    u_q_end = u_v_end + Hq * q_ctas
    u_r_end = u_q_end + r_full_ctas + (r_last_ctas + last_sink_ctas)
    total_units = (u_r_end + Hq * g_ctas) if include_gate else u_r_end
    return (
        ctas_per_128,
        r_groups,
        qkvrs_groups,
        total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        g_ctas,
        r_last_ctas,
        full_sink_ctas,
        last_sink_ctas,
        r_full_ctas,
        u_k_end,
        u_v_end,
        u_q_end,
        u_r_end,
        total_units,
    )


def _proj_gemv_bases(rt, layer_idx, is_global: bool):
    """Fetch wave-uniform 64-bit base addresses of all ``attn_proj_prep`` weight matrices."""
    return (
        _u64(eng.weight(rt, WeightKind.ATTN_K, layer_idx)),
        _u64(eng.weight(rt, WeightKind.ATTN_V, layer_idx)),
        _u64(eng.weight(rt, WeightKind.ATTN_Q, layer_idx)),
        _u64(eng.weight(rt, WeightKind.ATTN_R, layer_idx)),
        _u64(eng.weight(rt, WeightKind.ATTN_GATE, layer_idx)),
        _u64(eng.weight(rt, WeightKind.ATTN_SINK, layer_idx)),
        _u64(eng.weight(rt, WeightKind.K_SCONV_DYN_PROJ, layer_idx))
        if is_global
        else fx.Int64(0),
        _u64(eng.weight(rt, WeightKind.V_SCONV_DYN_PROJ, layer_idx))
        if is_global
        else fx.Int64(0),
    )


def _proj_gemv_decode(
    unit,
    wave,
    H: int,
    Hq: int,
    Hkv: int,
    is_global: bool,
    bases,
    *,
    include_gate: bool,
    rows_per_cta: int = PROJ_GEMV_ROWS_PER_CTA,
):
    """Decode one CTA-uniform QKVRS(+gate) GEMV unit into wave-uniform row addresses and epilogue metadata."""
    (
        ctas_per_128,
        r_groups,
        _qkvrs_groups,
        _total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        g_ctas,
        r_last_ctas,
        full_sink_ctas,
        last_sink_ctas,
        r_full_ctas,
        u_k_end,
        u_v_end,
        u_q_end,
        u_r_end,
        _total_units,
    ) = _proj_gemv_layout(Hq, Hkv, is_global, rows_per_cta, include_gate=include_gate)
    (
        wk_base,
        wv_base,
        wq_base,
        wr_base,
        wgate_base,
        wsink_base,
        k_dyn_base,
        v_dyn_base,
    ) = bases

    rows_per_wave = rows_per_cta // WAVES
    u = _rfl(unit)
    k_end, v_end = Hkv, 2 * Hkv
    q_end, r_end = v_end + Hq, v_end + Hq + r_groups

    is_k = u < i32(u_k_end)
    is_v = (u >= i32(u_k_end)) & (u < i32(u_v_end))
    is_q = (u >= i32(u_v_end)) & (u < i32(u_q_end))
    if include_gate:
        is_r = (u >= i32(u_q_end)) & (u < i32(u_r_end))
        is_gate = u >= i32(u_r_end)
    else:
        is_r = u >= i32(u_q_end)
        is_gate = i32(0) != i32(0)

    k_h, k_sub = u // i32(k_ctas), u % i32(k_ctas)
    uv = u - i32(u_k_end)
    v_h, v_sub = uv // i32(v_ctas), uv % i32(v_ctas)
    uq = u - i32(u_v_end)
    q_h, q_sub = uq // i32(q_ctas), uq % i32(q_ctas)
    ur = u - i32(u_q_end)
    if r_groups > 1:
        full_stride = ctas_per_128 + full_sink_ctas
        in_full_r = ur < i32(r_full_ctas)
        rg = in_full_r.select(ur // i32(full_stride), i32(r_groups - 1))
        r_sub = in_full_r.select(ur % i32(full_stride), ur - i32(r_full_ctas))
        r_data_ctas = in_full_r.select(i32(ctas_per_128), i32(r_last_ctas))
        is_sink = is_r & (r_sub >= r_data_ctas)
        sink_sub = r_sub - r_data_ctas
        r_arr = in_full_r.select(i32(full_stride), i32(r_last_ctas + last_sink_ctas))
    else:
        rg, r_sub = i32(0), ur
        is_sink = is_r & (r_sub >= i32(r_last_ctas))
        sink_sub = r_sub - i32(r_last_ctas)
        r_arr = i32(r_last_ctas + last_sink_ctas)
    ug = u - i32(u_r_end)
    g_h = (ug // i32(g_ctas)) if include_gate else i32(0)
    g_sub = (ug % i32(g_ctas)) if include_gate else i32(0)

    group = is_k.select(
        k_h,
        is_v.select(i32(k_end) + v_h, is_q.select(i32(v_end) + q_h, i32(q_end) + rg)),
    )
    sub = is_k.select(k_sub, is_v.select(v_sub, is_q.select(q_sub, r_sub)))
    arrivals = is_k.select(
        i32(k_ctas), is_v.select(i32(v_ctas), is_q.select(i32(q_ctas), r_arr))
    )
    head_idx = is_k.select(k_h, is_v.select(v_h, is_q.select(q_h, rg)))
    if include_gate:
        group = is_gate.select(i32(r_end) + g_h, group)
        sub = is_gate.select(g_sub, sub)
        arrivals = is_gate.select(i32(g_ctas), arrivals)
        head_idx = is_gate.select(g_h, head_idx)

    norm_r0 = (
        head_idx * i32(HEAD_DIM) + sub * i32(rows_per_cta) + wave * i32(rows_per_wave)
    )
    norm_rs = [norm_r0 + i32(k) for k in range(rows_per_wave)]

    if rows_per_cta in (8, 16):
        sh0 = rg * i32(R_HEADS_PER_GROUP) + wave * i32(2)
        sh1 = sh0 + i32(1)
    else:
        sh0 = rg * i32(R_HEADS_PER_GROUP) + sink_sub * i32(WAVES) + wave
        sh1 = sh0
    sink_r0 = (sh0 < i32(Hq)).select(sh0, i32(Hq - 1))
    sink_r1 = (sh1 < i32(Hq)).select(sh1, i32(Hq - 1))
    sink_rs = (
        [sink_r0]
        if rows_per_wave == 1
        else (
            [sink_r0, sink_r1]
            if rows_per_wave == 2
            else [sink_r0, sink_r1, sink_r0, sink_r1]
        )
    )

    non_dyn_w = is_k.select(
        wk_base,
        is_v.select(wv_base, is_q.select(wq_base, is_sink.select(wsink_base, wr_base))),
    )
    if include_gate:
        non_dyn_w = is_gate.select(wgate_base, non_dyn_w)

    if is_global:
        is_k_dyn = is_k & (k_sub == i32(ctas_per_128))
        is_v_dyn = is_v & (v_sub == i32(ctas_per_128))
        is_dyn = is_k_dyn | is_v_dyn
        dyn_r = is_k_dyn.select(k_h, v_h) * i32(4) + wave
        x_kind = is_k.select(i32(1), is_v.select(i32(2), i32(0)))
        w_base = is_k_dyn.select(k_dyn_base, is_v_dyn.select(v_dyn_base, non_dyn_w))
        rs = [
            is_dyn.select(dyn_r, is_sink.select(sink_rs[k], norm_rs[k]))
            for k in range(rows_per_wave)
        ]
    else:
        is_dyn = i32(0) != i32(0)
        x_kind = i32(0)
        w_base = non_dyn_w
        rs = [is_sink.select(sink_rs[k], norm_rs[k]) for k in range(rows_per_wave)]

    w_base = _u64(w_base)
    row_bytes = H * 2
    row_bases = [_u64(w_base + fx.Int64(r_k) * fx.Int64(row_bytes)) for r_k in rs]
    return (
        group,
        sub,
        arrivals,
        is_gate,
        is_sink,
        is_dyn,
        x_kind,
        row_bases,
        sh0,
        sh1,
        g_h,
    )


def preload_attn_proj_first_row(ctx, rt, *, site, is_global: bool) -> gemv.Pending:
    """Issue this CTA's first ``attn_proj_prep`` GEMV unit weight loads (2 contiguous BF16 rows/wave)."""
    H, Hq, Hkv = rt.ink_attn_hidden, rt.ink_attn_hq, rt.ink_attn_hkv
    total_units = _proj_gemv_layout(
        Hq, Hkv, is_global, PROJ_GEMV_ROWS_PER_CTA, include_gate=True
    )[-1]
    wid = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    live = wid < i32(total_units)
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, _, row_bases, _, _, _ = _proj_gemv_decode(
        live.select(wid, i32(0)),
        wave,
        H,
        Hq,
        Hkv,
        is_global,
        bases,
        include_gate=True,
        rows_per_cta=PROJ_GEMV_ROWS_PER_CTA,
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    return gemv.issue(
        live.select(lane, i32(0)), [gemv.Row(rb, None, codec) for rb in row_bases], H
    )


@flyc.jit
def _retire_proj_gemv_unit(
    ctx,
    rt,
    pages,
    bufs,
    site,
    wave,
    lane,
    pending,
    group,
    sub,
    arrivals,
    is_gate,
    is_sink,
    is_dyn,
    sh0,
    sh1,
    g_h,
    iod_tag,
    stage_f32,
    *,
    include_gate: bool,
    is_global: bool,
    rows: int,
    H: int,
    Hq: int,
    signal_groups: int,
    total_groups: int,
    rows_per_cta: int,
    x_pairs=None,
    acc_override=None,
):
    """Finish ``gemv.Pending``, store wave outputs, arrive on ``ink_gemm_cnt``, and run inline prep epilogue."""
    if fx.const_expr(acc_override is not None):
        acc = acc_override
    elif fx.const_expr(x_pairs is not None):
        acc = _finish_pending_split_regx(pending, x_pairs)
    else:
        acc = _finish_pending_split_lds(
            pending, pages.ink_attn_stage, [i32(b * H) for b in range(rows)]
        )
    side_part_off = rows * total_groups * HEAD_DIM
    rows_per_wave = rows_per_cta // WAVES
    local_r0 = sub * i32(rows_per_cta) + wave * i32(rows_per_wave)

    if lane == i32(0):
        if include_gate and is_gate:
            for b in fx.range_constexpr(rows):
                bufs.ink_gate.vstore(
                    (i32(b * Hq) + g_h) * i32(HEAD_DIM) + local_r0,
                    fx.Vector.from_elements([acc[0][b], acc[1][b]], fx.Float32),
                    2,
                )
        elif is_sink:
            for b in fx.range_constexpr(rows):
                if sh0 < i32(Hq):
                    bufs.ink_sink.store(i32(b * Hq) + sh0, acc[0][b])
                if fx.const_expr(rows_per_wave >= 2):  # noqa: SIM102
                    if sh1 < i32(Hq):
                        bufs.ink_sink.store(i32(b * Hq) + sh1, acc[1][b])
        elif is_dyn:
            for b in fx.range_constexpr(rows):
                at = (
                    i32(side_part_off)
                    + (i32(b * total_groups) + group) * i32(SIDE_MAX)
                    + wave
                )
                bufs.ink_gemm_part.store(at, acc[0][b])
        else:
            for b in fx.range_constexpr(rows):
                at = (i32(b * total_groups) + group) * i32(HEAD_DIM) + local_r0
                if fx.const_expr(rows_per_wave == 4):
                    bufs.ink_gemm_part.vstore(
                        at,
                        fx.Vector.from_elements(
                            [acc[0][b], acc[1][b], acc[2][b], acc[3][b]], fx.Float32
                        ),
                        4,
                    )
                elif fx.const_expr(rows_per_wave == 2):
                    bufs.ink_gemm_part.vstore(
                        at,
                        fx.Vector.from_elements([acc[0][b], acc[1][b]], fx.Float32),
                        2,
                    )
                else:
                    bufs.ink_gemm_part.store(at, acc[0][b])

    cnt_stride = 4 if total_groups * 4 <= max(total_groups, H // ROWS) else 1
    cnt_idx = group * i32(cnt_stride)

    if include_gate and is_gate:
        if fx.const_expr(rt.ink_attn_signal_iod):  # noqa: SIM102
            if tiled.arrive(
                ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx
            ) == arrivals - i32(1):
                if ctx.tid == i32(0):
                    bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    signal_groups * 4,
                    group * i32(4),
                    iod_tag,
                    ctx.tid,
                )
    else:
        if tiled.arrive(
            ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx
        ) == arrivals - i32(1):
            if ctx.tid == i32(0):
                bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
            _prep_group_epilogue(
                ctx,
                rt,
                pages,
                bufs,
                site,
                group,
                stage_f32,
                is_global=is_global,
                from_part_single=True,
            )
            if fx.const_expr((not include_gate) or rt.ink_attn_signal_iod):
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    signal_groups * 4,
                    group * i32(4),
                    iod_tag,
                    ctx.tid,
                )


@flyc.jit
def _run_proj_gemv_body(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    include_gate: bool,
    preloaded=None,
    preloaded_from: int = 0,
    rows_per_cta: int = PROJ_GEMV_ROWS_PER_CTA,
    force_lds_x: bool = False,
    staged_2x2: bool = False,
):
    """Unified wave-owned contiguous-row BF16 GEMV for ``attn_proj_prep`` and Stage-1 ``Q/K/V/R/sink``."""
    rows, H, Hq, Hkv = (
        rt.ink_attn_rows,
        rt.ink_attn_hidden,
        rt.ink_attn_hq,
        rt.ink_attn_hkv,
    )
    layout = _proj_gemv_layout(
        Hq, Hkv, is_global, rows_per_cta, include_gate=include_gate
    )
    qkvrs_groups, total_groups, total_units = layout[2], layout[3], layout[-1]
    signal_groups = total_groups if include_gate else qkvrs_groups

    wid = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    iod_tag = iod.iod_step_pos_tag(step, site, sub_id=0)

    bases = _proj_gemv_bases(rt, site.position, is_global)
    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    xk_base = _u64(bufs.ink_x_k.address(i32(0))) if is_global else xq_base
    xv_base = _u64(bufs.ink_x_v.address(i32(0))) if is_global else xq_base

    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    stage_count = rows * H
    use_regx = (
        (not force_lds_x) and (rows == 1) and (H % (LANES * 8) == 0) and (H <= 4608)
    )
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * HEAD_DIM,), (1,)))
    do_2x2 = staged_2x2 and (rows_per_cta == 16)
    x_offsets = [i32(b * H) for b in range(rows)]

    def _issue_rows(r_bases):
        return gemv.issue(lane, [gemv.Row(rb, None, codec) for rb in r_bases], H)

    def _retire_unit(
        pending,
        group,
        sub,
        arrivals,
        is_gate,
        is_sink,
        is_dyn,
        sh0,
        sh1,
        g_h,
        x_pairs=None,
        acc_ov=None,
    ):
        _retire_proj_gemv_unit(
            ctx,
            rt,
            pages,
            bufs,
            site,
            wave,
            lane,
            pending,
            group,
            sub,
            arrivals,
            is_gate,
            is_sink,
            is_dyn,
            sh0,
            sh1,
            g_h,
            iod_tag,
            stage_f32,
            include_gate=include_gate,
            is_global=is_global,
            rows=rows,
            H=H,
            Hq=Hq,
            signal_groups=signal_groups,
            total_groups=total_groups,
            rows_per_cta=rows_per_cta,
            x_pairs=x_pairs,
            acc_override=acc_ov,
        )

    def _finish_regx(p0, dec, x_pairs):
        group, sub, arrivals, is_gate, is_sink, is_dyn, _, row_bases, sh0, sh1, g_h = (
            dec
        )
        if fx.const_expr(do_2x2):
            a01 = _finish_pending_split_regx(p0, x_pairs)
            a23 = _finish_pending_split_regx(_issue_rows(row_bases[2:]), x_pairs)
            _retire_unit(
                None,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                acc_ov=a01 + a23,
            )
        else:
            _retire_unit(
                p0,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                x_pairs=x_pairs,
            )

    def _finish_lds(p0, dec):
        group, sub, arrivals, is_gate, is_sink, is_dyn, _, row_bases, sh0, sh1, g_h = (
            dec
        )
        if fx.const_expr(do_2x2):
            a01 = _finish_pending_split_lds(p0, pages.ink_attn_stage, x_offsets)
            a23 = _finish_pending_split_lds(
                _issue_rows(row_bases[2:]), pages.ink_attn_stage, x_offsets
            )
            _retire_unit(
                None,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                acc_ov=a01 + a23,
            )
        else:
            _retire_unit(
                p0, group, sub, arrivals, is_gate, is_sink, is_dyn, sh0, sh1, g_h
            )

    def _select_x_base(x_kind):
        return (
            _u64(
                (x_kind == i32(1)).select(
                    xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                )
            )
            if is_global
            else xq_base
        )

    def _issue_first(row_bases):
        return _issue_rows(row_bases[:2] if fx.const_expr(do_2x2) else row_bases)

    if fx.const_expr(preloaded is None):
        if fx.const_expr(use_regx):
            for unit in range(wid, i32(total_units), ctx.workers):
                dec = _proj_gemv_decode(
                    unit,
                    wave,
                    H,
                    Hq,
                    Hkv,
                    is_global,
                    bases,
                    include_gate=include_gate,
                    rows_per_cta=rows_per_cta,
                )
                x_raw = _load_reg_x_proj(lane, _select_x_base(dec[6]), H)
                p0 = _issue_first(dec[7])
                _finish_regx(p0, dec, [_bf16_raw_to_pairs(r) for r in x_raw])
        else:
            staged_kind = i32(-1)
            for unit in range(wid, i32(total_units), ctx.workers):
                dec = _proj_gemv_decode(
                    unit,
                    wave,
                    H,
                    Hq,
                    Hkv,
                    is_global,
                    bases,
                    include_gate=include_gate,
                    rows_per_cta=rows_per_cta,
                )
                if dec[6] != staged_kind:
                    if staged_kind >= i32(0):
                        fx.barrier()
                    x_loads = _stage_x_load(
                        ctx.tid, _select_x_base(dec[6]), stage_count
                    )
                    p0 = _issue_first(dec[7])
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    staged_kind = dec[6]
                    _finish_lds(p0, dec)
                else:
                    _finish_lds(_issue_first(dec[7]), dec)
        return

    start = (
        wid + ctx.workers
    )  # ahead of the first unit: avoids MLIR block-merging into an irreducible loop
    if wid < i32(total_units):
        dec0 = _proj_gemv_decode(
            wid,
            wave,
            H,
            Hq,
            Hkv,
            is_global,
            bases,
            include_gate=include_gate,
            rows_per_cta=rows_per_cta,
        )
        x_base0 = _select_x_base(dec0[6])

        if fx.const_expr(use_regx):
            x_pairs0 = [
                _bf16_raw_to_pairs(r) for r in _load_reg_x_proj(lane, x_base0, H)
            ]
            if fx.const_expr(preloaded_from <= 0):
                _finish_regx(preloaded, dec0, x_pairs0)
            else:
                if wid >= i32(preloaded_from):
                    _finish_regx(preloaded, dec0, x_pairs0)
                else:
                    _finish_regx(_issue_first(dec0[7]), dec0, x_pairs0)

            for unit in range(start, i32(total_units), ctx.workers):
                dec_u = _proj_gemv_decode(
                    unit,
                    wave,
                    H,
                    Hq,
                    Hkv,
                    is_global,
                    bases,
                    include_gate=include_gate,
                    rows_per_cta=rows_per_cta,
                )
                xp_u = (
                    [
                        _bf16_raw_to_pairs(r)
                        for r in _load_reg_x_proj(lane, _select_x_base(dec_u[6]), H)
                    ]
                    if fx.const_expr(is_global)
                    else x_pairs0
                )
                _finish_regx(_issue_first(dec_u[7]), dec_u, xp_u)
        else:
            x_loads = _stage_x_load(ctx.tid, x_base0, stage_count)
            if fx.const_expr(preloaded_from <= 0):
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                _finish_lds(preloaded, dec0)
            else:
                if wid >= i32(preloaded_from):
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _finish_lds(preloaded, dec0)
                else:
                    p0 = _issue_first(dec0[7])
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _finish_lds(p0, dec0)

            staged_kind_pre = dec0[6]
            for unit in range(start, i32(total_units), ctx.workers):
                dec_u = _proj_gemv_decode(
                    unit,
                    wave,
                    H,
                    Hq,
                    Hkv,
                    is_global,
                    bases,
                    include_gate=include_gate,
                    rows_per_cta=rows_per_cta,
                )
                if fx.const_expr(is_global) and (dec_u[6] != staged_kind_pre):
                    fx.barrier()
                    x_loads_u = _stage_x_load(
                        ctx.tid, _select_x_base(dec_u[6]), stage_count
                    )
                    p_u = _issue_first(dec_u[7])
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads_u, stage_count
                    )
                    fx.barrier()
                    staged_kind_pre = dec_u[6]
                    _finish_lds(p_u, dec_u)
                else:
                    _finish_lds(_issue_first(dec_u[7]), dec_u)


@flyc.jit
def _attn_proj_prep_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    preloaded=None,
    preloaded_from: int = 0,
):
    _run_proj_gemv_body(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=is_global,
        include_gate=True,
        preloaded=preloaded,
        preloaded_from=preloaded_from,
        rows_per_cta=PROJ_GEMV_ROWS_PER_CTA,
    )


@flyc.jit
def _store_wide_acc(
    bufs,
    stage_f32,
    acc,
    m0,
    group,
    split,
    wave,
    lane,
    *,
    rows: int,
    m_block: int,
    tiles: int,
    row_stride: int,
    splits: int,
):
    if fx.const_expr(splits > 1):
        for mt in fx.range_constexpr(2):
            out_r = (
                group * i32(HEAD_DIM)
                + (i32(mt * WAVES) + wave) * i32(TILE)
                + (lane // i32(TILE)) * i32(4)
            )
            for t in fx.range_constexpr(tiles):
                m_local = i32(t * TILE) + lane % i32(TILE)
                tok = m0 + m_local
                live_tok = (
                    (tok < i32(rows)) & (m_local < i32(m_block))
                    if (t + 1) * TILE > m_block
                    else (tok < i32(rows))
                )
                if live_tok:
                    bufs.ink_gemm_part.vstore(
                        (split * i32(rows) + tok) * i32(row_stride) + out_r,
                        acc[mt][t],
                        4,
                    )
    else:
        for mt in fx.range_constexpr(2):
            local_r = (i32(mt * WAVES) + wave) * i32(TILE) + (lane // i32(TILE)) * i32(
                4
            )
            for t in fx.range_constexpr(tiles):
                m_local = i32(t * TILE) + lane % i32(TILE)
                live_tok = (
                    (m0 + m_local < i32(rows)) & (m_local < i32(m_block))
                    if (t + 1) * TILE > m_block
                    else (m0 + m_local < i32(rows))
                )
                if live_tok:
                    for e in fx.range_constexpr(4):
                        stage_f32[m_local * i32(HEAD_DIM) + local_r + i32(e)] = acc[mt][
                            t
                        ][e]


def _stage_fused_proj(
    gemm,
    weights,
    source,
    w_base,
    row_tiles,
    side_w_base,
    w_side_row,
    first_chunk,
    per: int,
    H: int,
    m0,
    k_grp,
    wave,
    i,
):
    n = i32(per)
    chunk = first_chunk + (i < n).select(i, n - i32(1))
    xs = gemm.fill(source, chunk, row0=m0)
    w_ops = [weights.issue(w_base, row, chunk, gemm.group) for row in row_tiles]
    s_op = fx.Vector(
        mem.load(
            side_w_base,
            w_side_row * i32(H) + chunk * i32(CHUNK) + k_grp * i32(8) + wave * i32(32),
            fx.BFloat16,
            8,
        )
    )
    return xs, w_ops, s_op


def _multiply_fused_proj(
    gemm, weights, buf, w_cur, s_cur, acc_cur, s_acc_cur, s_row, k_grp, wave, tiles: int
):
    acc_next = [list(r) for r in acc_cur]
    s_next = list(s_acc_cur)
    a_w = [gemm._a_operands(weights, w) for w in w_cur]
    ops = gemm.operands(buf, 0, weights)
    for t in range(tiles):
        b_side = gemm.page.vread(
            ((buf * i32(tiles) + i32(t)) * i32(TILE) + s_row) * i32(tiled.XSTRIDE)
            + k_grp * i32(weights.group_k)
            + wave * i32(weights.slice_k),
            8,
        )
        ahead = gemm.operands(buf, t + 1, weights) if t + 1 < tiles else None
        gemm._multiply_tile(a_w, ops, acc_next, t)
        s_next[t] = tiled.mma(s_cur, b_side, s_next[t])
        ops = ahead
    return acc_next, s_next


def _wide_proj_unrolled(
    gemm,
    weights,
    source,
    w_base,
    row_tiles,
    side_w_base,
    w_side_row,
    first_chunk,
    per: int,
    H: int,
    m0,
    s_row,
    k_grp,
    wave,
    tiles: int,
    acc,
    s_acc,
):
    depth = min(gemm.depth, per)
    staged = [
        _stage_fused_proj(
            gemm,
            weights,
            source,
            w_base,
            row_tiles,
            side_w_base,
            w_side_row,
            first_chunk,
            per,
            H,
            m0,
            k_grp,
            wave,
            i32(i),
        )
        for i in range(depth)
    ]
    gemm.put(i32(0), staged[0][0], source)
    fx.barrier()
    for c in range(per):
        if c + depth < per:
            staged.append(
                _stage_fused_proj(
                    gemm,
                    weights,
                    source,
                    w_base,
                    row_tiles,
                    side_w_base,
                    w_side_row,
                    first_chunk,
                    per,
                    H,
                    m0,
                    k_grp,
                    wave,
                    i32(c + depth),
                )
            )
        acc, s_acc = _multiply_fused_proj(
            gemm,
            weights,
            i32(c % 2),
            staged[c][1],
            staged[c][2],
            acc,
            s_acc,
            s_row,
            k_grp,
            wave,
            tiles,
        )
        if c + 1 < per:
            gemm.put(i32(1 - c % 2), staged[c + 1][0], source)
        fx.barrier()
    return acc, s_acc


@flyc.jit
def _wide_proj_loop(
    gemm,
    weights,
    source,
    w_base,
    row_tiles,
    side_w_base,
    w_side_row,
    first_chunk,
    per: int,
    H: int,
    m0,
    s_row,
    k_grp,
    wave,
    tiles: int,
    acc,
    s_acc,
):
    depth = gemm.depth
    staged = [
        _stage_fused_proj(
            gemm,
            weights,
            source,
            w_base,
            row_tiles,
            side_w_base,
            w_side_row,
            first_chunk,
            per,
            H,
            m0,
            k_grp,
            wave,
            i32(i),
        )
        for i in range(depth)
    ]
    w_cur = staged[0][1]
    s_cur = staged[0][2]
    gemm.put(i32(0), staged[0][0], source)
    ring_xs = [st[0] for st in staged[1:]]
    ring_w = [st[1] for st in staged[1:]]
    ring_s = [st[2] for st in staged[1:]]
    fx.barrier()
    for c in range(i32(0), i32(per), i32(1)):
        new_xs, new_w, new_s = _stage_fused_proj(
            gemm,
            weights,
            source,
            w_base,
            row_tiles,
            side_w_base,
            w_side_row,
            first_chunk,
            per,
            H,
            m0,
            k_grp,
            wave,
            c + i32(depth),
        )
        buf = c % i32(2)
        acc, s_acc = _multiply_fused_proj(
            gemm, weights, buf, w_cur, s_cur, acc, s_acc, s_row, k_grp, wave, tiles
        )
        gemm.put(i32(1) - buf, (ring_xs + [new_xs])[0], source)
        fx.barrier()
        w_cur = (ring_w + [new_w])[0]
        s_cur = (ring_s + [new_s])[0]
        ring_xs = (ring_xs + [new_xs])[1:]
        ring_w = (ring_w + [new_w])[1:]
        ring_s = (ring_s + [new_s])[1:]
    return acc, s_acc


@flyc.jit
def _wide_proj_gemm_with_side(
    gemm,
    weights,
    source,
    w_base,
    row_tiles,
    side_w_base,
    side_row0,
    side_count,
    first_chunk,
    per: int,
    H: int,
    rows: int,
    split,
    group,
    total_groups: int,
    splits: int,
    side_part_off: int,
    gemm_part,
    side_lds,
    m0,
    stage_f32,
    bufs,
    wave,
    lane,
    *,
    m_block: int,
    tiles: int,
    row_stride: int,
):
    """Fused main BF16 MFMA + 4-wave slice-parallel side projection (1 pass over X, pipelined side_w)."""
    s_row = lane % i32(TILE)
    k_grp = lane // i32(TILE)
    w_side_row = side_row0 + (s_row < side_count).select(s_row, i32(0))
    acc = [[tiled.zeros4() for _ in range(tiles)] for _ in range(2)]
    s_acc = [tiled.zeros4() for _ in range(tiles)]

    if fx.const_expr(per <= tiled.UNROLL):
        acc, s_acc = _wide_proj_unrolled(
            gemm,
            weights,
            source,
            w_base,
            row_tiles,
            side_w_base,
            w_side_row,
            first_chunk,
            per,
            H,
            m0,
            s_row,
            k_grp,
            wave,
            tiles,
            acc,
            s_acc,
        )
    else:
        acc, s_acc = _wide_proj_loop(
            gemm,
            weights,
            source,
            w_base,
            row_tiles,
            side_w_base,
            w_side_row,
            first_chunk,
            per,
            H,
            m0,
            s_row,
            k_grp,
            wave,
            tiles,
            acc,
            s_acc,
        )

    red_3d = fx.make_view(
        fx.recast_iter(
            fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
            gemm.page.ptr,
        ),
        fx.make_layout(
            (WAVES, m_block, SIDE_MAX), (m_block * (SIDE_MAX + 1), SIDE_MAX + 1, 1)
        ),
    )
    side_2d = fx.make_view(
        side_lds.ptr, fx.make_layout((m_block, SIDE_MAX), (SIDE_MAX, 1))
    )
    if lane < i32(32):
        s_base = k_grp * i32(4)
        for t in fx.range_constexpr(tiles):
            m_local = i32(t * TILE) + s_row
            live_tok = (
                (m_local < i32(m_block)) & (m0 + m_local < i32(rows))
                if (t + 1) * TILE > m_block
                else (m0 + m_local < i32(rows))
            )
            if live_tok:
                for e in fx.range_constexpr(4):
                    red_3d[wave, m_local, s_base + i32(e)] = s_acc[t][e]
    fx.barrier()
    if (wave < i32(tiles)) & (lane < i32(32)):
        s_base = k_grp * i32(4)
        m_local = wave * i32(TILE) + s_row
        tok = m0 + m_local
        live_tok = (
            (m_local < i32(m_block)) & (tok < i32(rows))
            if m_block < tiles * TILE
            else (tok < i32(rows))
        )
        if live_tok:
            vals = [
                red_3d[i32(0), m_local, s_base + i32(e)]
                + red_3d[i32(1), m_local, s_base + i32(e)]
                + red_3d[i32(2), m_local, s_base + i32(e)]
                + red_3d[i32(3), m_local, s_base + i32(e)]
                for e in range(4)
            ]
            if fx.const_expr(splits > 1):
                at = (
                    i32(side_part_off)
                    + ((split * i32(rows) + tok) * i32(total_groups) + group)
                    * i32(SIDE_MAX)
                    + s_base
                )
                gemm_part.vstore(at, fx.Vector.from_elements(vals, fx.Float32), 4)
            else:
                for e in fx.range_constexpr(4):
                    side_2d[m_local, s_base + i32(e)] = vals[e]
    fx.barrier()
    _store_wide_acc(
        bufs,
        stage_f32,
        acc,
        m0,
        group,
        split,
        wave,
        lane,
        rows=rows,
        m_block=m_block,
        tiles=tiles,
        row_stride=row_stride,
        splits=splits,
    )


@flyc.jit
def _wide_proj_gemm_no_side(
    gemm,
    weights,
    source,
    w_base,
    row_tiles,
    first_chunk,
    per: int,
    m0,
    stage_f32,
    bufs,
    group,
    split,
    wave,
    lane,
    *,
    rows: int,
    m_block: int,
    tiles: int,
    row_stride: int,
    splits: int,
):
    acc_ns = gemm.run(source, weights, w_base, row_tiles, first_chunk, per, row0=m0)
    _store_wide_acc(
        bufs,
        stage_f32,
        acc_ns,
        m0,
        group,
        split,
        wave,
        lane,
        rows=rows,
        m_block=m_block,
        tiles=tiles,
        row_stride=row_stride,
        splits=splits,
    )


@flyc.jit
def _run_proj_tiled_body(
    ctx, rt, pages, bufs, *, site, step, is_global: bool, include_gate: bool
):
    """Unified tiled Split-K BF16 projection + inline prep epilogue for ``attn_proj_prep`` and Stage-1 ``Q/K/V/R/sink``."""
    rows, q_width = rt.ink_attn_rows, rt.ink_attn_q
    H, Hq, Hkv = rt.ink_attn_hidden, rt.ink_attn_hq, rt.ink_attn_hkv
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    active_groups = total_groups if include_gate else qkvrs_groups
    splits = rt.ink_attn_proj_splits
    per = (H // CHUNK) // splits
    wide = rows > TILED_RESIDENT_MAX_BATCH
    resident = (not wide) and (per * 2 <= RESIDENT_MAX_CHUNKS)
    m_block = proj_m_block(rows, q_width)
    m_blocks = -(-rows // m_block) if wide else 1
    if wide and splits == 1 and q_width > TILED_M_BLOCK:
        raise ValueError(
            f"splits == 1 wide projection requires q_width <= {TILED_M_BLOCK}, got {q_width}"
        )
    total_units = active_groups * m_blocks * splits
    group_done_base = total_groups * m_blocks

    k_end, v_end, q_end, r_end = Hkv, 2 * Hkv, 2 * Hkv + Hq, 2 * Hkv + Hq + r_groups
    side_part_off = splits * rows * total_groups * HEAD_DIM

    layer_idx = site.position
    wq_base = _u64(eng.weight(rt, WeightKind.ATTN_Q, layer_idx))
    wk_base = _u64(eng.weight(rt, WeightKind.ATTN_K, layer_idx))
    wv_base = _u64(eng.weight(rt, WeightKind.ATTN_V, layer_idx))
    wr_base = _u64(eng.weight(rt, WeightKind.ATTN_R, layer_idx))
    wgate_base = (
        _u64(eng.weight(rt, WeightKind.ATTN_GATE, layer_idx))
        if include_gate
        else fx.Int64(0)
    )
    wsink_base = _u64(eng.weight(rt, WeightKind.ATTN_SINK, layer_idx))
    k_dyn_base = (
        _u64(eng.weight(rt, WeightKind.K_SCONV_DYN_PROJ, layer_idx))
        if is_global
        else fx.Int64(0)
    )
    v_dyn_base = (
        _u64(eng.weight(rt, WeightKind.V_SCONV_DYN_PROJ, layer_idx))
        if is_global
        else fx.Int64(0)
    )

    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    xk_base = _u64(bufs.ink_x_k.address(i32(0))) if is_global else xq_base
    xv_base = _u64(bufs.ink_x_v.address(i32(0))) if is_global else xq_base

    max_w_rows = max(Hq * HEAD_DIM, Hkv * HEAD_DIM, Hq * D_REL)
    weights = tiled.Weights(wq_base, max_w_rows, H)
    gemm = tiled.Gemm(
        pages.ink_attn_stage,
        rows,
        ctx.tid,
        mtiles=2,
        resident=resident,
        m_block=m_block,
    )
    stage_rows = min(rows, m_block) if wide else rows
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(
        stage_f32_ptr, fx.make_layout((stage_rows * HEAD_DIM,), (1,))
    )

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    iod_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    wid = (
        _rfl(ctx.worker)
        if (wide or include_gate)
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )

    for unit in range(wid, i32(total_units), ctx.workers):
        if fx.const_expr(wide):
            m_blk = _rfl(unit % i32(m_blocks))
            gs = _rfl(unit // i32(m_blocks))
            split = _rfl(gs // i32(active_groups))
            group = _rfl(gs % i32(active_groups))
        else:
            m_blk = i32(0)
            group = _rfl(unit % i32(active_groups))
            split = _rfl(unit // i32(active_groups))

        is_k = group < i32(k_end)
        is_v = (group >= i32(k_end)) & (group < i32(v_end))
        is_q = (group >= i32(v_end)) & (group < i32(q_end))
        is_r = (
            ((group >= i32(q_end)) & (group < i32(r_end)))
            if include_gate
            else (group >= i32(q_end))
        )

        w_base = _u64(
            is_k.select(
                wk_base,
                is_v.select(
                    wv_base,
                    is_q.select(
                        wq_base,
                        is_r.select(wr_base, wgate_base) if include_gate else wr_base,
                    ),
                ),
            )
        )
        local_group = is_k.select(
            group,
            is_v.select(
                group - i32(k_end),
                is_q.select(
                    group - i32(v_end),
                    is_r.select(group - i32(q_end), group - i32(r_end))
                    if include_gate
                    else (group - i32(q_end)),
                ),
            ),
        )
        w_rows = is_k.select(
            i32(Hkv * HEAD_DIM),
            is_v.select(
                i32(Hkv * HEAD_DIM),
                is_q.select(
                    i32(Hq * HEAD_DIM),
                    is_r.select(i32(Hq * D_REL), i32(Hq * HEAD_DIM))
                    if include_gate
                    else i32(Hq * D_REL),
                ),
            ),
        )
        x_base = (
            _u64(is_k.select(xk_base, is_v.select(xv_base, xq_base)))
            if is_global
            else xq_base
        )

        def _src(row, k, _x_base=x_base):
            return fx.Vector(
                mem.load(
                    _x_base, row * i32(H) + k, fx.BFloat16, 8, mem.CachePolicy.AGENT
                )
            )

        row_tiles = [
            (
                (
                    lr := local_group * i32(HEAD_DIM)
                    + (i32(mt * WAVES) + wave) * i32(TILE)
                    + lane % i32(TILE)
                )
                < w_rows
            ).select(lr, w_rows - i32(1))
            for mt in range(2)
        ]

        first_chunk = split * i32(per)
        k_lo, k_hi = first_chunk * i32(CHUNK), (first_chunk + i32(per)) * i32(CHUNK)
        rg_idx = group - i32(q_end)
        r_rem = i32(Hq) - rg_idx * i32(R_HEADS_PER_GROUP)
        r_cnt = (r_rem > i32(R_HEADS_PER_GROUP)).select(i32(R_HEADS_PER_GROUP), r_rem)
        if fx.const_expr(is_global):
            has_side = is_r | is_k | is_v
            side_w = _u64(is_k.select(k_dyn_base, is_v.select(v_dyn_base, wsink_base)))
            side_cnt = is_r.select(r_cnt, i32(4))
            side_r0 = is_k.select(
                group * i32(4),
                is_v.select(
                    (group - i32(k_end)) * i32(4), rg_idx * i32(R_HEADS_PER_GROUP)
                ),
            )
        else:
            has_side, side_w, side_cnt, side_r0 = (
                is_r,
                wsink_base,
                r_cnt,
                rg_idx * i32(R_HEADS_PER_GROUP),
            )

        if fx.const_expr(not wide):
            acc = gemm.run(_src, weights, w_base, row_tiles, split * i32(per), per)

            def _store_part(_part_buf, _group, _split, _acc):
                row_stride = total_groups * HEAD_DIM
                for mt in fx.range_constexpr(2):
                    out_r = (
                        _group * i32(HEAD_DIM)
                        + (i32(mt * WAVES) + wave) * i32(TILE)
                        + (lane // i32(TILE)) * i32(4)
                    )
                    for t in fx.range_constexpr(gemm.tiles):
                        tok = i32(t * TILE) + lane % i32(TILE)
                        if tok < i32(rows):
                            _part_buf.vstore(
                                (_split * i32(rows) + tok) * i32(row_stride) + out_r,
                                _acc[mt][t],
                                4,
                            )

            if fx.const_expr(splits > 1 and resident and (not include_gate)):
                _store_part(bufs.ink_gemm_part, group, split, acc)

            if has_side:
                if fx.const_expr((not include_gate) and resident):
                    mfma_proj.side_proj_slice_mfma_4w(
                        pages.ink_attn_stage,
                        stage_f32,
                        wave,
                        lane,
                        side_w,
                        side_r0,
                        side_cnt,
                        first_chunk,
                        per,
                        gemm.tiles,
                        H,
                        rows,
                        split,
                        group,
                        total_groups,
                        splits,
                        side_part_off,
                        bufs.ink_gemm_part,
                        pages.ink_side_lds,
                        side_max=SIDE_MAX,
                    )
                else:
                    mfma_proj.side_proj_slice(
                        wave,
                        lane,
                        side_w,
                        x_base,
                        side_r0,
                        side_cnt,
                        k_lo,
                        k_hi,
                        H,
                        rows,
                        split,
                        group,
                        total_groups,
                        splits,
                        side_part_off,
                        bufs.ink_gemm_part,
                        pages.ink_side_lds,
                        side_max=SIDE_MAX,
                    )

            if fx.const_expr(splits > 1):
                if fx.const_expr(include_gate or (not resident)):
                    _store_part(bufs.ink_gemm_part, group, split, acc)
                if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group) == i32(
                    splits - 1
                ):
                    if ctx.tid == i32(0):
                        bufs.ink_gemm_cnt.store(group, i32(0))
                    _prep_group_epilogue(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        group,
                        stage_f32,
                        is_global=is_global,
                    )
                    if fx.const_expr(rt.ink_attn_signal_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_KV_READY_BASE,
                            active_groups * 4,
                            group * i32(4),
                            iod_tag,
                            ctx.tid,
                        )
            else:
                if fx.const_expr((not include_gate) and resident):
                    fx.barrier()
                for mt in fx.range_constexpr(2):
                    local_r = (i32(mt * WAVES) + wave) * i32(TILE) + (
                        lane // i32(TILE)
                    ) * i32(4)
                    for t in fx.range_constexpr(gemm.tiles):
                        tok = i32(t * TILE) + lane % i32(TILE)
                        if tok < i32(rows):
                            for e in fx.range_constexpr(4):
                                stage_f32[tok * i32(HEAD_DIM) + local_r + i32(e)] = acc[
                                    mt
                                ][t][e]
                fx.barrier()
                _prep_group_epilogue(
                    ctx, rt, pages, bufs, site, group, stage_f32, is_global=is_global
                )
                fx.barrier()
                if fx.const_expr(rt.ink_attn_signal_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_KV_READY_BASE,
                        active_groups * 4,
                        group * i32(4),
                        iod_tag,
                        ctx.tid,
                    )
        else:
            row_stride = total_groups * HEAD_DIM
            m0 = m_blk * i32(m_block)
            m1 = m0 + i32(m_block)
            row_hi_blk = (m1 < i32(rows)).select(m1, i32(rows))
            if has_side:
                _wide_proj_gemm_with_side(
                    gemm,
                    weights,
                    _src,
                    w_base,
                    row_tiles,
                    side_w,
                    side_r0,
                    side_cnt,
                    first_chunk,
                    per,
                    H,
                    rows,
                    split,
                    group,
                    total_groups,
                    splits,
                    side_part_off,
                    bufs.ink_gemm_part,
                    pages.ink_side_lds,
                    m0,
                    stage_f32,
                    bufs,
                    wave,
                    lane,
                    m_block=m_block,
                    tiles=gemm.tiles,
                    row_stride=row_stride,
                )
            else:
                _wide_proj_gemm_no_side(
                    gemm,
                    weights,
                    _src,
                    w_base,
                    row_tiles,
                    first_chunk,
                    per,
                    m0,
                    stage_f32,
                    bufs,
                    group,
                    split,
                    wave,
                    lane,
                    rows=rows,
                    m_block=m_block,
                    tiles=gemm.tiles,
                    row_stride=row_stride,
                    splits=splits,
                )

            group_done_idx = i32(group_done_base) + group
            if fx.const_expr(splits > 1):
                cnt_idx = group * i32(m_blocks) + m_blk
                if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx) == i32(
                    splits - 1
                ):
                    if ctx.tid == i32(0):
                        bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
                    _prep_group_epilogue(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        group,
                        stage_f32,
                        is_global=is_global,
                        row_lo=m0,
                        row_hi=row_hi_blk,
                    )
                    if fx.const_expr(rt.ink_attn_signal_iod):
                        if m_blocks == 1:
                            iod.signal_iod(
                                rt.sync,
                                iod.INK_IOD_KV_READY_BASE,
                                active_groups * 4,
                                group * i32(4),
                                iod_tag,
                                ctx.tid,
                            )
                        elif tiled.arrive(
                            ctx, pages.arg_idx, bufs.ink_gemm_cnt, group_done_idx
                        ) == i32(m_blocks - 1):
                            if ctx.tid == i32(0):
                                bufs.ink_gemm_cnt.store(group_done_idx, i32(0))
                            iod.signal_iod(
                                rt.sync,
                                iod.INK_IOD_KV_READY_BASE,
                                active_groups * 4,
                                group * i32(4),
                                iod_tag,
                                ctx.tid,
                            )
            else:
                fx.barrier()
                _prep_group_epilogue(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    site,
                    group,
                    stage_f32,
                    is_global=is_global,
                    row_lo=m0,
                    row_hi=row_hi_blk,
                    stage_row_off=m0,
                )
                fx.barrier()
                if fx.const_expr(rt.ink_attn_signal_iod):
                    if m_blocks == 1:
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_KV_READY_BASE,
                            active_groups * 4,
                            group * i32(4),
                            iod_tag,
                            ctx.tid,
                        )
                    elif tiled.arrive(
                        ctx, pages.arg_idx, bufs.ink_gemm_cnt, group_done_idx
                    ) == i32(m_blocks - 1):
                        if ctx.tid == i32(0):
                            bufs.ink_gemm_cnt.store(group_done_idx, i32(0))
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_KV_READY_BASE,
                            active_groups * 4,
                            group * i32(4),
                            iod_tag,
                            ctx.tid,
                        )


@flyc.jit
def _attn_proj_prep_impl(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    preloaded=None,
    preloaded_from: int = 0,
):
    """BF16 attention projections + inline prep epilogue (wave-owned GEMV for ``rows <= 4``, tiled Split-K above)."""
    if fx.const_expr(rt.ink_attn_rows <= GEMV_MAX_BATCH):
        _attn_proj_prep_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_global=is_global,
            preloaded=preloaded,
            preloaded_from=preloaded_from,
        )
        return
    _run_proj_tiled_body(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=is_global,
        include_gate=True,
    )


@flyc.jit
def attn_proj_prep_local(
    ctx, rt, pages, bufs, *, site, step, preloaded=None, preloaded_from: int = 0
):
    _attn_proj_prep_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=False,
        preloaded=preloaded,
        preloaded_from=preloaded_from,
    )


@flyc.jit
def attn_proj_prep_global(
    ctx, rt, pages, bufs, *, site, step, preloaded=None, preloaded_from: int = 0
):
    _attn_proj_prep_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=True,
        preloaded=preloaded,
        preloaded_from=preloaded_from,
    )


def _qkvrs_gemv_rpc(Hq: int, Hkv: int, is_global: bool) -> int:
    """Select rows/CTA (8 or 16) for Stage-1 QKVRS GEMV: promote to 16 when rpc=8 exceeds 256 CTAs (e.g. TP4)."""
    u8 = _proj_gemv_layout(
        Hq, Hkv, is_global, QKVRS_GEMV_ROWS_PER_CTA, include_gate=False
    )[-1]
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    r_last_rows = Hq * D_REL - (r_groups - 1) * HEAD_DIM
    if u8 > MAX_GLOBAL_WORK and r_last_rows % 16 == 0:
        return 16
    return QKVRS_GEMV_ROWS_PER_CTA


def _gate_gemv_rpc(Hq: int) -> int:
    """Select rows/CTA (8 or 16) for Stage-2 gate GEMV: promote to 16 when rpc=8 exceeds 128 CTAs (e.g. TP4)."""
    if Hq * (HEAD_DIM // GATE_GEMV_ROWS_PER_CTA) > 128:
        return 16
    return GATE_GEMV_ROWS_PER_CTA


def qkvrs_gemv_units(Hq: int, Hkv: int, is_global: bool) -> int:
    """Total Stage-1 QKVRS GEMV CTA units under the selected ``_qkvrs_gemv_rpc``."""
    return _proj_gemv_layout(
        Hq, Hkv, is_global, _qkvrs_gemv_rpc(Hq, Hkv, is_global), include_gate=False
    )[-1]


def qkvrs_gemv_preload_rows(Hq: int, Hkv: int, is_global: bool, rows: int) -> int:
    """Number of BF16 weight rows per wave issued by ``preload_attn_proj_qkvrs_first_row``."""
    rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    if rpc == 16 and rows >= 4:
        return 2
    return rpc // WAVES


def _preload_qkvrs_unit(
    ctx, rt, *, site, is_global: bool, unit, rows_per_cta: int, staged_2x2: bool = False
) -> gemv.Pending:
    """Issue Stage-1 Q/K/V/R/sink weight loads for an explicit ``unit in [0, total_units)``."""
    H, Hq, Hkv = rt.ink_attn_hidden, rt.ink_attn_hq, rt.ink_attn_hkv
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, _, row_bases, _, _, _ = _proj_gemv_decode(
        unit,
        wave,
        H,
        Hq,
        Hkv,
        is_global,
        bases,
        include_gate=False,
        rows_per_cta=rows_per_cta,
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    issue_bases = row_bases[:2] if (staged_2x2 and rows_per_cta == 16) else row_bases
    return gemv.issue(lane, [gemv.Row(rb, None, codec) for rb in issue_bases], H)


def preload_attn_proj_qkvrs_first_row(
    ctx, rt, *, site, is_global: bool
) -> gemv.Pending:
    """Issue this CTA's first Stage-1 ``Q/K/V/R/sink`` GEMV unit weight loads for ``run_attn_proj_and_attend_gemv``."""
    H, Hq, Hkv, rows = (
        rt.ink_attn_hidden,
        rt.ink_attn_hq,
        rt.ink_attn_hkv,
        rt.ink_attn_rows,
    )
    rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    staged_2x2 = (rpc == 16) and (rows >= 4)
    total_units = _proj_gemv_layout(Hq, Hkv, is_global, rpc, include_gate=False)[-1]
    wid = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    live = wid < i32(total_units)
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, _, row_bases, _, _, _ = _proj_gemv_decode(
        live.select(wid, i32(0)),
        wave,
        H,
        Hq,
        Hkv,
        is_global,
        bases,
        include_gate=False,
        rows_per_cta=rpc,
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    issue_bases = row_bases[:2] if staged_2x2 else row_bases
    return gemv.issue(
        live.select(lane, i32(0)), [gemv.Row(rb, None, codec) for rb in issue_bases], H
    )


@flyc.jit
def _run_qkvrs_disjoint_preloaded(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    q_wid,
    preloaded,
    rows_per_cta: int,
    force_lds_x: bool = False,
    staged_2x2: bool = False,
):
    """Retire 100%-preloaded Stage-1 Q/K/V/R/sink GEMV unit ``q_wid in [0, total_units)`` (zero un-preloaded branch)."""
    rows, H, Hq, Hkv = (
        rt.ink_attn_rows,
        rt.ink_attn_hidden,
        rt.ink_attn_hq,
        rt.ink_attn_hkv,
    )
    rpc = rows_per_cta
    layout = _proj_gemv_layout(Hq, Hkv, is_global, rpc, include_gate=False)
    qkvrs_groups, total_groups = layout[2], layout[3]

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    iod_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    bases = _proj_gemv_bases(rt, site.position, is_global)
    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    xk_base = _u64(bufs.ink_x_k.address(i32(0))) if is_global else xq_base
    xv_base = _u64(bufs.ink_x_v.address(i32(0))) if is_global else xq_base
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    stage_count = rows * H
    use_regx = (
        (not force_lds_x) and (rows == 1) and (H % (LANES * 8) == 0) and (H <= 4608)
    )
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * HEAD_DIM,), (1,)))

    group, sub, arrivals, is_gate, is_sink, is_dyn, x_kind, row_bases, sh0, sh1, g_h = (
        _proj_gemv_decode(
            q_wid,
            wave,
            H,
            Hq,
            Hkv,
            is_global,
            bases,
            include_gate=False,
            rows_per_cta=rpc,
        )
    )
    x_base = (
        _u64(
            (x_kind == i32(1)).select(
                xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
            )
        )
        if is_global
        else xq_base
    )

    if fx.const_expr(use_regx):
        x_pairs = [_bf16_raw_to_pairs(r) for r in _load_reg_x_proj(lane, x_base, H)]
        if fx.const_expr(staged_2x2 and rpc == 16):
            a01 = _finish_pending_split_regx(preloaded, x_pairs)
            a23 = _finish_pending_split_regx(
                gemv.issue(
                    lane, [gemv.Row(rb, None, codec) for rb in row_bases[2:]], H
                ),
                x_pairs,
            )
            _retire_proj_gemv_unit(
                ctx,
                rt,
                pages,
                bufs,
                site,
                wave,
                lane,
                None,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                iod_tag,
                stage_f32,
                include_gate=False,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                signal_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
                acc_override=a01 + a23,
            )
        else:
            _retire_proj_gemv_unit(
                ctx,
                rt,
                pages,
                bufs,
                site,
                wave,
                lane,
                preloaded,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                iod_tag,
                stage_f32,
                include_gate=False,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                signal_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
                x_pairs=x_pairs,
            )
    else:
        x_loads = _stage_x_load(ctx.tid, x_base, stage_count)
        gemv.stage_write(ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count)
        fx.barrier()
        if fx.const_expr(staged_2x2 and rpc == 16):
            x_offsets = [i32(b * H) for b in range(rows)]
            a01 = _finish_pending_split_lds(preloaded, pages.ink_attn_stage, x_offsets)
            a23 = _finish_pending_split_lds(
                gemv.issue(
                    lane, [gemv.Row(rb, None, codec) for rb in row_bases[2:]], H
                ),
                pages.ink_attn_stage,
                x_offsets,
            )
            _retire_proj_gemv_unit(
                ctx,
                rt,
                pages,
                bufs,
                site,
                wave,
                lane,
                None,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                iod_tag,
                stage_f32,
                include_gate=False,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                signal_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
                acc_override=a01 + a23,
            )
        else:
            _retire_proj_gemv_unit(
                ctx,
                rt,
                pages,
                bufs,
                site,
                wave,
                lane,
                preloaded,
                group,
                sub,
                arrivals,
                is_gate,
                is_sink,
                is_dyn,
                sh0,
                sh1,
                g_h,
                iod_tag,
                stage_f32,
                include_gate=False,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                signal_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
            )


@flyc.jit
def _run_qkvrs_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    preloaded=None,
    preloaded_from: int = 0,
    rows_per_cta: int | None = None,
    force_lds_x: bool = False,
    staged_2x2: bool = False,
):
    """Stage 1 of ``run_attn_proj_and_attend_gemv``: Q/K/V/R/sink (+ global dyn) only, zero ``gate_attn``."""
    rpc = (
        _qkvrs_gemv_rpc(rt.ink_attn_hq, rt.ink_attn_hkv, is_global)
        if rows_per_cta is None
        else rows_per_cta
    )
    _run_proj_gemv_body(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=is_global,
        include_gate=False,
        preloaded=preloaded,
        preloaded_from=preloaded_from,
        rows_per_cta=rpc,
        force_lds_x=force_lds_x,
        staged_2x2=staged_2x2,
    )


@flyc.jit
def _retire_gate_gemv_unit(
    ctx,
    rt,
    pages,
    bufs,
    wave,
    lane,
    pending,
    g_h,
    g_sub,
    gate_tag,
    *,
    rows: int,
    H: int,
    Hq: int,
    qkvrs_groups: int,
    ctas_per_128: int,
    gate_units: int,
    cnt_stride: int,
    rows_per_cta: int,
    x_pairs=None,
    acc_override=None,
):
    """Finish one Stage-2 ``gate_attn`` GEMV unit (1, 2, or 4 rows/wave), store ``ink_gate``, signal IOD."""
    if fx.const_expr(acc_override is not None):
        acc = acc_override
    elif fx.const_expr(x_pairs is not None):
        acc = _finish_pending_split_regx(pending, x_pairs)
    else:
        x_offsets = [i32(b * H) for b in range(rows)]
        acc = _finish_pending_split_lds(pending, pages.ink_attn_stage, x_offsets)
    rows_per_wave = rows_per_cta // WAVES
    local_r0 = g_sub * i32(rows_per_cta) + wave * i32(rows_per_wave)
    if lane == i32(0):
        for b in fx.range_constexpr(rows):
            off = (i32(b * Hq) + g_h) * i32(HEAD_DIM) + local_r0
            if fx.const_expr(rows_per_wave == 4):
                bufs.ink_gate.vstore(
                    off,
                    fx.Vector.from_elements(
                        [acc[0][b], acc[1][b], acc[2][b], acc[3][b]], fx.Float32
                    ),
                    4,
                )
            elif fx.const_expr(rows_per_wave == 2):
                bufs.ink_gate.vstore(
                    off, fx.Vector.from_elements([acc[0][b], acc[1][b]], fx.Float32), 2
                )
            else:
                bufs.ink_gate.store(off, acc[0][b])
    if fx.const_expr(Hq <= 16):
        cnt_idx = (i32(qkvrs_groups) + g_h) * i32(cnt_stride)
        if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx) == i32(
            ctas_per_128 - 1
        ):
            if ctx.tid == i32(0):
                bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
            iod.signal_iod(
                rt.sync,
                iod.INK_IOD_HEAD_DONE_BASE,
                Hq * 4,
                g_h * i32(4),
                gate_tag,
                ctx.tid,
            )
    else:
        cnt_idx = i32(qkvrs_groups * cnt_stride)
        if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx) == i32(
            gate_units - 1
        ):
            if ctx.tid == i32(0):
                bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
            iod.signal_iod(
                rt.sync, iod.INK_IOD_HEAD_DONE_BASE, 4, i32(0), gate_tag, ctx.tid
            )


@flyc.jit
def _run_gate_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    gate_wid,
    gate_workers,
    gate_tag,
    rows_per_cta: int,
    force_lds_x: bool = False,
    staged_2x2: bool = False,
):
    """Concurrent Stage-2 ``gate_attn`` GEMV (1, 2, or 4 rows/wave) writing ``ink_gate`` and signaling IOD."""
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    ctas_per_128 = HEAD_DIM // rows_per_cta
    rows_per_wave = rows_per_cta // WAVES
    gate_units = Hq * ctas_per_128
    cnt_stride = 4 if total_groups * 4 <= max(total_groups, H // ROWS) else 1

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    wgate_base = _u64(eng.weight(rt, WeightKind.ATTN_GATE, site.position))
    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    stage_count = rows * H
    use_regx = (
        (not force_lds_x) and (rows == 1) and (H % (LANES * 8) == 0) and (H <= 4608)
    )
    row_bytes = H * 2

    def _gate_bases(u):
        g_h = _rfl(u // i32(ctas_per_128))
        g_sub = _rfl(u % i32(ctas_per_128))
        r0 = g_h * i32(HEAD_DIM) + g_sub * i32(rows_per_cta) + wave * i32(rows_per_wave)
        r_bases = [
            _u64(wgate_base + fx.Int64(r0 + i32(k)) * fx.Int64(row_bytes))
            for k in range(rows_per_wave)
        ]
        return g_h, g_sub, r_bases

    def _issue_rows(r_bases):
        return gemv.issue(lane, [gemv.Row(rb, None, codec) for rb in r_bases], H)

    if fx.const_expr(use_regx):
        x_raw = _load_reg_x_proj(lane, xq_base, H)
        start_u = (
            gate_wid + gate_workers
        )  # ahead of first unit: avoids MLIR irreducible-loop merging
        if gate_wid < i32(gate_units):
            g_h0, g_sub0, rb0 = _gate_bases(gate_wid)
            if fx.const_expr(staged_2x2 and rows_per_cta == 16):
                p01 = _issue_rows(rb0[:2])
                x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
                a01 = _finish_pending_split_regx(p01, x_pairs)
                a23 = _finish_pending_split_regx(_issue_rows(rb0[2:]), x_pairs)
                _retire_gate_gemv_unit(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    None,
                    g_h0,
                    g_sub0,
                    gate_tag,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    ctas_per_128=ctas_per_128,
                    gate_units=gate_units,
                    cnt_stride=cnt_stride,
                    rows_per_cta=rows_per_cta,
                    acc_override=a01 + a23,
                )
                for u in range(start_u, i32(gate_units), gate_workers):
                    g_h, g_sub, rbu = _gate_bases(u)
                    au01 = _finish_pending_split_regx(_issue_rows(rbu[:2]), x_pairs)
                    au23 = _finish_pending_split_regx(_issue_rows(rbu[2:]), x_pairs)
                    _retire_gate_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        wave,
                        lane,
                        None,
                        g_h,
                        g_sub,
                        gate_tag,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        ctas_per_128=ctas_per_128,
                        gate_units=gate_units,
                        cnt_stride=cnt_stride,
                        rows_per_cta=rows_per_cta,
                        acc_override=au01 + au23,
                    )
            else:
                p0 = _issue_rows(rb0)
                x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
                _retire_gate_gemv_unit(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    p0,
                    g_h0,
                    g_sub0,
                    gate_tag,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    ctas_per_128=ctas_per_128,
                    gate_units=gate_units,
                    cnt_stride=cnt_stride,
                    rows_per_cta=rows_per_cta,
                    x_pairs=x_pairs,
                )
                for u in range(start_u, i32(gate_units), gate_workers):
                    g_h, g_sub, rbu = _gate_bases(u)
                    pu = _issue_rows(rbu)
                    _retire_gate_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        wave,
                        lane,
                        pu,
                        g_h,
                        g_sub,
                        gate_tag,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        ctas_per_128=ctas_per_128,
                        gate_units=gate_units,
                        cnt_stride=cnt_stride,
                        rows_per_cta=rows_per_cta,
                        x_pairs=x_pairs,
                    )
    else:
        start_u = gate_wid + gate_workers
        x_offsets = [i32(b * H) for b in range(rows)]
        if gate_wid < i32(gate_units):
            x_loads = _stage_x_load(ctx.tid, xq_base, stage_count)
            g_h0, g_sub0, rb0 = _gate_bases(gate_wid)
            if fx.const_expr(staged_2x2 and rows_per_cta == 16):
                p01 = _issue_rows(rb0[:2])
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                a01 = _finish_pending_split_lds(p01, pages.ink_attn_stage, x_offsets)
                a23 = _finish_pending_split_lds(
                    _issue_rows(rb0[2:]), pages.ink_attn_stage, x_offsets
                )
                _retire_gate_gemv_unit(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    None,
                    g_h0,
                    g_sub0,
                    gate_tag,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    ctas_per_128=ctas_per_128,
                    gate_units=gate_units,
                    cnt_stride=cnt_stride,
                    rows_per_cta=rows_per_cta,
                    acc_override=a01 + a23,
                )
                for u in range(start_u, i32(gate_units), gate_workers):
                    g_h, g_sub, rbu = _gate_bases(u)
                    au01 = _finish_pending_split_lds(
                        _issue_rows(rbu[:2]), pages.ink_attn_stage, x_offsets
                    )
                    au23 = _finish_pending_split_lds(
                        _issue_rows(rbu[2:]), pages.ink_attn_stage, x_offsets
                    )
                    _retire_gate_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        wave,
                        lane,
                        None,
                        g_h,
                        g_sub,
                        gate_tag,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        ctas_per_128=ctas_per_128,
                        gate_units=gate_units,
                        cnt_stride=cnt_stride,
                        rows_per_cta=rows_per_cta,
                        acc_override=au01 + au23,
                    )
            else:
                p0 = _issue_rows(rb0)
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                _retire_gate_gemv_unit(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    p0,
                    g_h0,
                    g_sub0,
                    gate_tag,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    ctas_per_128=ctas_per_128,
                    gate_units=gate_units,
                    cnt_stride=cnt_stride,
                    rows_per_cta=rows_per_cta,
                )
                for u in range(start_u, i32(gate_units), gate_workers):
                    g_h, g_sub, rbu = _gate_bases(u)
                    pu = _issue_rows(rbu)
                    _retire_gate_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        wave,
                        lane,
                        pu,
                        g_h,
                        g_sub,
                        gate_tag,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        ctas_per_128=ctas_per_128,
                        gate_units=gate_units,
                        cnt_stride=cnt_stride,
                        rows_per_cta=rows_per_cta,
                    )


@flyc.jit
def run_attn_proj_and_attend_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    preloaded=None,
    preloaded_from: int = 0,
    ar_pre_fn=None,
    na: int = 0,
    x_ready_tag=None,
):
    """Fused Island-A ``attn_proj_prep`` + ``attend_relbias`` with spatial ``gate_attn || attend_relbias`` overlap,
    TP4 genuine 4-row/wave ``QKVRS + GATE`` (``rpc=16``), narrow per-group Q/R wait, and optional disjoint
    ``ar_pre (0..na-1) || qkvrs (na..na+qkvrs_units-1)`` preload when ``ar_pre_fn is not None``."""
    rows = rt.ink_attn_rows
    if fx.const_expr(rows > GEMV_MAX_BATCH):
        if fx.const_expr(ar_pre_fn is not None):
            ar_pre_fn()
            iod.poll_iod_range(
                ctx, rt, pages.control, iod.INK_IOD_X_READY_BASE, na, 4, x_ready_tag
            )
        _attn_proj_prep_impl(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_global=is_global,
            preloaded=preloaded,
            preloaded_from=preloaded_from,
        )
        fx.barrier()
        _attend_relbias_impl(
            ctx, rt, pages, bufs, site=site, step=step, is_global=is_global
        )
        return

    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    gqa = rt.ink_attn_gqa
    window = rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    qkvrs_rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    gate_rpc = _gate_gemv_rpc(Hq)
    qkvrs_units = _proj_gemv_layout(Hq, Hkv, is_global, qkvrs_rpc, include_gate=False)[
        -1
    ]
    gate_units = Hq * (HEAD_DIM // gate_rpc)
    qkvrs_force_lds_x = (qkvrs_rpc == 16) and (rows == 1)
    qkvrs_staged_2x2 = (qkvrs_rpc == 16) and (rows >= 4)
    gate_force_lds_x = (gate_rpc == 16) and (rows == 1)
    gate_staged_2x2 = (gate_rpc == 16) and (rows >= 4)
    force_gqa = (qkvrs_rpc == 16) and (rows >= 4)

    max_toks = i32(0)
    total_capped = i32(0)
    for r in fx.range_constexpr(rows):
        p = _rfl(bufs.ink_positions.load(i32(r)))
        if p >= i32(0):
            if fx.const_expr(is_global):
                t_r = p + i32(1)
            else:
                cand = p - i32(window - 1)
                lo_r = (cand > i32(0)).select(cand, i32(0))
                t_r = p - lo_r + i32(1)
            max_toks = (t_r > max_toks).select(t_r, max_toks)
            pair_max = (t_r + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(MIN_TOKS_PER_SPLIT)
            pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
            total_capped = total_capped + pair_max * i32(Hkv)

    active_w = (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
        ctx.workers, i32(MAX_GLOBAL_WORK)
    )
    enable_short = (not force_gqa) and (SHORT_CTX_MAX_TOKS > 0)
    if fx.const_expr(enable_short):
        max_sh = _hp_max_splits(
            rows, Hq, gqa, kv_splits, is_global, gate_units=gate_units
        )
        hp_sh = _hp_choose_splits(max_toks, max_sh)
        hp_cap = SHORT_CTX_MAX_TOKS if max_sh > 1 else min(SHORT_CTX_MAX_TOKS, 128)
        hp_ctas = i32(rows * Hq) * hp_sh
        use_short = (
            (max_toks > i32(0)) & (max_toks <= i32(hp_cap)) & (hp_ctas <= active_w)
        )
    else:
        hp_sh = i32(1)
        hp_ctas = i32(rows * Hq)
        use_short = i32(0) != i32(0)

    if fx.const_expr(is_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        capped_w = (total_capped < active_w).select(total_capped, active_w)
        fallback_w = (i32(rows * Hkv) < ctx.workers).select(
            i32(rows * Hkv), ctx.workers
        )
        split_ctas = (work0_splits > i32(0)).select(
            capped_w, (work0_splits == i32(0)).select(fallback_w, i32(0))
        )
    else:
        static_u = i32(rows * Hkv * kv_splits)
        split_ctas = (static_u < ctx.workers).select(static_u, ctx.workers)

    attend_ctas = (max_toks == i32(0)).select(
        i32(0), use_short.select(hp_ctas, split_ctas)
    )
    fits_stage2 = (attend_ctas + i32(gate_units)) <= ctx.workers
    fits_stage1 = (i32(qkvrs_units + gate_units)) <= ctx.workers

    wid_xcd = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    kv_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    gate_tag = iod.iod_step_pos_tag(step, site, sub_id=1)
    gate_in_stage1 = (~fits_stage2) & fits_stage1
    s2_start = fits_stage2.select(attend_ctas, i32(0))
    s2_workers = fits_stage2.select(
        i32(gate_units),
        (ctx.workers < i32(gate_units)).select(ctx.workers, i32(gate_units)),
    )

    if fx.const_expr(ar_pre_fn is not None):
        # Disjoint ar_pre (0..na-1) || 100%-preloaded qkvrs (na..na+qkvrs_units-1), then unified gate_attn + attend.
        if wid_xcd < i32(na):
            ar_pre_fn()
        elif wid_xcd < i32(na + qkvrs_units):
            q_wid = wid_xcd - i32(na)
            pre_disj = _preload_qkvrs_unit(
                ctx,
                rt,
                site=site,
                is_global=is_global,
                unit=q_wid,
                rows_per_cta=qkvrs_rpc,
                staged_2x2=qkvrs_staged_2x2,
            )
            iod.poll_iod_range(
                ctx, rt, pages.control, iod.INK_IOD_X_READY_BASE, na, 4, x_ready_tag
            )
            _run_qkvrs_disjoint_preloaded(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                q_wid=q_wid,
                preloaded=pre_disj,
                rows_per_cta=qkvrs_rpc,
                force_lds_x=qkvrs_force_lds_x,
                staged_2x2=qkvrs_staged_2x2,
            )
        fx.barrier()

        did_qkvrs = (wid_xcd >= i32(na)) & (wid_xcd < i32(na + qkvrs_units))
        g_wid_s1 = (wid_xcd >= i32(na + qkvrs_units)).select(
            wid_xcd - i32(na + qkvrs_units),
            (ctx.workers - i32(na + qkvrs_units)) + wid_xcd,
        )
        run_gate_s1 = gate_in_stage1 & (~did_qkvrs) & (g_wid_s1 < i32(gate_units))
        run_gate_s2 = (
            (~gate_in_stage1)
            & (wid_xcd >= s2_start)
            & (wid_xcd < s2_start + s2_workers)
        )
        if run_gate_s1 | run_gate_s2:
            if ~did_qkvrs:
                iod.poll_iod_range(
                    ctx, rt, pages.control, iod.INK_IOD_X_READY_BASE, na, 4, x_ready_tag
                )
            g_wid = gate_in_stage1.select(g_wid_s1, wid_xcd - s2_start)
            g_workers = gate_in_stage1.select(i32(gate_units), s2_workers)
            _run_gate_gemv(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=g_wid,
                gate_workers=g_workers,
                gate_tag=gate_tag,
                rows_per_cta=gate_rpc,
                force_lds_x=gate_force_lds_x,
                staged_2x2=gate_staged_2x2,
            )
            if ~fits_stage2:
                fx.barrier()
    else:
        if gate_in_stage1 & (wid_xcd >= i32(qkvrs_units)):
            if wid_xcd < i32(qkvrs_units + gate_units):
                _run_gate_gemv(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    site=site,
                    gate_wid=wid_xcd - i32(qkvrs_units),
                    gate_workers=i32(gate_units),
                    gate_tag=gate_tag,
                    rows_per_cta=gate_rpc,
                    force_lds_x=gate_force_lds_x,
                    staged_2x2=gate_staged_2x2,
                )
        else:
            _run_qkvrs_gemv(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                preloaded=preloaded,
                preloaded_from=preloaded_from,
                rows_per_cta=qkvrs_rpc,
                force_lds_x=qkvrs_force_lds_x,
                staged_2x2=qkvrs_staged_2x2,
            )
        fx.barrier()

        if (
            (~gate_in_stage1)
            & (wid_xcd >= s2_start)
            & (wid_xcd < s2_start + s2_workers)
        ):
            _run_gate_gemv(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=wid_xcd - s2_start,
                gate_workers=s2_workers,
                gate_tag=gate_tag,
                rows_per_cta=gate_rpc,
                force_lds_x=gate_force_lds_x,
                staged_2x2=gate_staged_2x2,
            )
            if ~fits_stage2:
                fx.barrier()

    wid_att = fits_stage2.select(wid_xcd, _rfl(ctx.worker))
    if wid_att < attend_ctas:
        if fx.const_expr(qkvrs_groups <= 31):
            _attend_relbias_core(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                wid=wid_att,
                wait_gate_tag=gate_tag,
                use_short_override=use_short,
                hp_sh_override=hp_sh,
                narrow_iod=True,
                kv_tag=kv_tag,
                qkvrs_groups=qkvrs_groups,
                enable_short=enable_short,
            )
        else:
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_KV_READY_BASE,
                qkvrs_groups,
                4,
                kv_tag,
            )
            _attend_relbias_core(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                wid=wid_att,
                wait_gate_tag=gate_tag,
                use_short_override=use_short,
                hp_sh_override=hp_sh,
            )


@flyc.jit
def _run_qkvrs_tiled(ctx, rt, pages, bufs, *, site, step, is_global: bool):
    """Tiled Split-K projection for ONLY ``Q/K/V/R/sink`` (``qkvrs_groups``, no ``gate_attn``)."""
    _run_proj_tiled_body(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_global=is_global,
        include_gate=False,
    )


@flyc.jit
def _run_gate_tiled(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    gate_wid,
    gate_workers,
    gate_tag,
    gate_splits: int,
):
    """Concurrent tiled Split-K ``gate_attn`` writing ``ink_gate`` and signaling ``INK_IOD_HEAD_DONE_BASE``."""
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    chunks = H // CHUNK
    per = chunks // gate_splits
    wide = rows > TILED_RESIDENT_MAX_BATCH
    resident = (not wide) and (per * 2 <= RESIDENT_MAX_CHUNKS)
    m_block = proj_m_block(rows, rt.ink_attn_q) if wide else None
    m_blocks = -(-rows // m_block) if wide else 1
    gate_units = Hq * m_blocks * gate_splits

    wgate_base = _u64(eng.weight(rt, WeightKind.ATTN_GATE, site.position))
    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    weights = tiled.Weights(wgate_base, Hq * HEAD_DIM, H)
    gemm = tiled.Gemm(
        pages.ink_attn_stage,
        rows,
        ctx.tid,
        mtiles=2,
        resident=resident,
        m_block=m_block,
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    d0 = lane * i32(2)

    def _src(row, k):
        return fx.Vector(
            mem.load(xq_base, row * i32(H) + k, fx.BFloat16, 8, mem.CachePolicy.AGENT)
        )

    row_stride = total_groups * HEAD_DIM
    group_done_base = total_groups * m_blocks
    cnt_all = i32(group_done_base + total_groups) if wide else i32(total_groups)
    for unit in range(gate_wid, i32(gate_units), gate_workers):
        if fx.const_expr(wide):
            m_blk = _rfl(unit % i32(m_blocks))
            gs = _rfl(unit // i32(m_blocks))
            split = _rfl(gs // i32(Hq))
            g_h = _rfl(gs % i32(Hq))
        else:
            m_blk = i32(0)
            g_h = _rfl(unit % i32(Hq))
            split = _rfl(unit // i32(Hq))
        group = i32(qkvrs_groups) + g_h
        row_tiles = [
            g_h * i32(HEAD_DIM)
            + (i32(mt * WAVES) + wave) * i32(TILE)
            + lane % i32(TILE)
            for mt in range(2)
        ]

        if fx.const_expr(not wide):
            acc = gemm.run(_src, weights, wgate_base, row_tiles, split * i32(per), per)

            if fx.const_expr(gate_splits > 1):
                for mt in fx.range_constexpr(2):
                    out_r = (
                        group * i32(HEAD_DIM)
                        + (i32(mt * WAVES) + wave) * i32(TILE)
                        + (lane // i32(TILE)) * i32(4)
                    )
                    for t in fx.range_constexpr(gemm.tiles):
                        tok = i32(t * TILE) + lane % i32(TILE)
                        if tok < i32(rows):
                            bufs.ink_gemm_part.vstore(
                                (split * i32(rows) + tok) * i32(row_stride) + out_r,
                                acc[mt][t],
                                4,
                            )
                seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group)
                if seen == i32(gate_splits - 1):
                    if ctx.tid == i32(0):
                        bufs.ink_gemm_cnt.store(group, i32(0))
                    for b_it in fx.range_constexpr(-(-rows // WAVES)):
                        b = i32(b_it * WAVES) + wave
                        if b < i32(rows):
                            v0, v1 = _fold_pair_val(
                                bufs.ink_gemm_part,
                                None,
                                b,
                                group,
                                d0,
                                rows,
                                total_groups,
                                gate_splits,
                                False,
                            )
                            bufs.ink_gate.vstore(
                                (b * i32(Hq) + g_h) * i32(HEAD_DIM) + d0,
                                fx.Vector.from_elements([v0, v1], fx.Float32),
                                2,
                            )
                    if fx.const_expr(Hq <= 16):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_HEAD_DONE_BASE,
                            Hq * 4,
                            g_h * i32(4),
                            gate_tag,
                            ctx.tid,
                        )
                    else:
                        if tiled.arrive(
                            ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_all
                        ) == i32(Hq - 1):
                            if ctx.tid == i32(0):
                                bufs.ink_gemm_cnt.store(cnt_all, i32(0))
                            iod.signal_iod(
                                rt.sync,
                                iod.INK_IOD_HEAD_DONE_BASE,
                                4,
                                i32(0),
                                gate_tag,
                                ctx.tid,
                            )
            else:
                for mt in fx.range_constexpr(2):
                    local_r = (i32(mt * WAVES) + wave) * i32(TILE) + (
                        lane // i32(TILE)
                    ) * i32(4)
                    for t in fx.range_constexpr(gemm.tiles):
                        tok = i32(t * TILE) + lane % i32(TILE)
                        if tok < i32(rows):
                            bufs.ink_gate.vstore(
                                (tok * i32(Hq) + g_h) * i32(HEAD_DIM) + local_r,
                                acc[mt][t],
                                4,
                            )
                if fx.const_expr(Hq <= 16):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_HEAD_DONE_BASE,
                        Hq * 4,
                        g_h * i32(4),
                        gate_tag,
                        ctx.tid,
                    )
                else:
                    if tiled.arrive(
                        ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_all
                    ) == i32(Hq - 1):
                        if ctx.tid == i32(0):
                            bufs.ink_gemm_cnt.store(cnt_all, i32(0))
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_HEAD_DONE_BASE,
                            4,
                            i32(0),
                            gate_tag,
                            ctx.tid,
                        )
        else:
            m0 = m_blk * i32(m_block)
            m1 = m0 + i32(m_block)
            row_hi_blk = (m1 < i32(rows)).select(m1, i32(rows))
            acc = gemm.run(
                _src, weights, wgate_base, row_tiles, split * i32(per), per, row0=m0
            )
            if fx.const_expr(gate_splits > 1):
                for mt in fx.range_constexpr(2):
                    out_r = (
                        group * i32(HEAD_DIM)
                        + (i32(mt * WAVES) + wave) * i32(TILE)
                        + (lane // i32(TILE)) * i32(4)
                    )
                    for t in fx.range_constexpr(gemm.tiles):
                        m_local = i32(t * TILE) + lane % i32(TILE)
                        tok = m0 + m_local
                        live_tok = (
                            (tok < i32(rows)) & (m_local < i32(m_block))
                            if (t + 1) * TILE > m_block
                            else (tok < i32(rows))
                        )
                        if live_tok:
                            bufs.ink_gemm_part.vstore(
                                (split * i32(rows) + tok) * i32(row_stride) + out_r,
                                acc[mt][t],
                                4,
                            )
                cnt_idx = group * i32(m_blocks) + m_blk
                seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx)
                if seen == i32(gate_splits - 1):
                    if ctx.tid == i32(0):
                        bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
                    for b_it in range(
                        m0 // i32(WAVES),
                        (row_hi_blk + i32(WAVES - 1)) // i32(WAVES),
                        i32(1),
                    ):
                        b = b_it * i32(WAVES) + wave
                        if (b >= m0) & (b < row_hi_blk):
                            v0, v1 = _fold_pair_val(
                                bufs.ink_gemm_part,
                                None,
                                b,
                                group,
                                d0,
                                rows,
                                total_groups,
                                gate_splits,
                                False,
                            )
                            bufs.ink_gate.vstore(
                                (b * i32(Hq) + g_h) * i32(HEAD_DIM) + d0,
                                fx.Vector.from_elements([v0, v1], fx.Float32),
                                2,
                            )
                    group_done_idx = i32(group_done_base) + group
                    if (m_blocks == 1) or (
                        tiled.arrive(
                            ctx, pages.arg_idx, bufs.ink_gemm_cnt, group_done_idx
                        )
                        == i32(m_blocks - 1)
                    ):
                        if (m_blocks > 1) & (ctx.tid == i32(0)):
                            bufs.ink_gemm_cnt.store(group_done_idx, i32(0))
                        if fx.const_expr(Hq <= 16):
                            iod.signal_iod(
                                rt.sync,
                                iod.INK_IOD_HEAD_DONE_BASE,
                                Hq * 4,
                                g_h * i32(4),
                                gate_tag,
                                ctx.tid,
                            )
                        else:
                            if tiled.arrive(
                                ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_all
                            ) == i32(Hq - 1):
                                if ctx.tid == i32(0):
                                    bufs.ink_gemm_cnt.store(cnt_all, i32(0))
                                iod.signal_iod(
                                    rt.sync,
                                    iod.INK_IOD_HEAD_DONE_BASE,
                                    4,
                                    i32(0),
                                    gate_tag,
                                    ctx.tid,
                                )
            else:
                for mt in fx.range_constexpr(2):
                    local_r = (i32(mt * WAVES) + wave) * i32(TILE) + (
                        lane // i32(TILE)
                    ) * i32(4)
                    for t in fx.range_constexpr(gemm.tiles):
                        m_local = i32(t * TILE) + lane % i32(TILE)
                        tok = m0 + m_local
                        live_tok = (
                            (tok < i32(rows)) & (m_local < i32(m_block))
                            if (t + 1) * TILE > m_block
                            else (tok < i32(rows))
                        )
                        if live_tok:
                            bufs.ink_gate.vstore(
                                (tok * i32(Hq) + g_h) * i32(HEAD_DIM) + local_r,
                                acc[mt][t],
                                4,
                            )
                group_done_idx = i32(group_done_base) + group
                if (m_blocks == 1) or (
                    tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group_done_idx)
                    == i32(m_blocks - 1)
                ):
                    if (m_blocks > 1) & (ctx.tid == i32(0)):
                        bufs.ink_gemm_cnt.store(group_done_idx, i32(0))
                    if fx.const_expr(Hq <= 16):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_HEAD_DONE_BASE,
                            Hq * 4,
                            g_h * i32(4),
                            gate_tag,
                            ctx.tid,
                        )
                    else:
                        if tiled.arrive(
                            ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_all
                        ) == i32(Hq - 1):
                            if ctx.tid == i32(0):
                                bufs.ink_gemm_cnt.store(cnt_all, i32(0))
                            iod.signal_iod(
                                rt.sync,
                                iod.INK_IOD_HEAD_DONE_BASE,
                                4,
                                i32(0),
                                gate_tag,
                                ctx.tid,
                            )


@flyc.jit
def run_attn_proj_and_attend_tiled(
    ctx, rt, pages, bufs, *, site, step, is_global: bool
):
    """Fused Island-A tiled Split-K projection + attention with spatial ``gate_attn || attend_relbias`` overlap
    for ``GEMV_MAX_BATCH < rows <= HP_MAX_BATCH`` (e.g. ``B = 8..256`` or ``q = 8`` verify)."""
    rows = rt.ink_attn_rows
    requests = rt.ink_attn_requests
    q_width = rt.ink_attn_q
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    window = rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    wide = rows > TILED_RESIDENT_MAX_BATCH
    m_blocks = -(-rows // proj_m_block(rows, q_width)) if wide else 1
    qkvrs_units = qkvrs_groups * m_blocks * rt.ink_attn_proj_splits
    gate_splits = _choose_gate_tiled_splits(Hq, H, rt.ink_attn_proj_splits, rows=rows)
    gate_units = Hq * m_blocks * gate_splits

    max_toks = i32(0)
    total_capped = i32(0)
    if fx.const_expr(q_width > 1):
        if fx.const_expr(wide):
            for req_i in range(i32(0), i32(requests), i32(1)):
                p_max = i32(-1)
                p_min = i32(0x7FFFFFFF)
                for qi in fx.range_constexpr(q_width):
                    p_q = _rfl(bufs.ink_positions.load(req_i * i32(q_width) + i32(qi)))
                    p_max = (p_q > p_max).select(p_q, p_max)
                    p_min = ((p_q >= i32(0)) & (p_q < p_min)).select(p_q, p_min)
                if p_max >= i32(0):
                    if fx.const_expr(is_global):
                        t_r = p_max + i32(1)
                    else:
                        cand = p_min - i32(window - 1)
                        lo_r = (cand > i32(0)).select(cand, i32(0))
                        t_r = p_max - lo_r + i32(1)
                    max_toks = (t_r > max_toks).select(t_r, max_toks)
                    pair_max = (t_r + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                        MIN_TOKS_PER_SPLIT
                    )
                    pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
                    total_capped = total_capped + pair_max * i32(Hkv)
        else:
            for req_i in fx.range_constexpr(requests):
                p_max = i32(-1)
                p_min = i32(0x7FFFFFFF)
                for qi in fx.range_constexpr(q_width):
                    p_q = _rfl(bufs.ink_positions.load(i32(req_i * q_width + qi)))
                    p_max = (p_q > p_max).select(p_q, p_max)
                    p_min = ((p_q >= i32(0)) & (p_q < p_min)).select(p_q, p_min)
                if p_max >= i32(0):
                    if fx.const_expr(is_global):
                        t_r = p_max + i32(1)
                    else:
                        cand = p_min - i32(window - 1)
                        lo_r = (cand > i32(0)).select(cand, i32(0))
                        t_r = p_max - lo_r + i32(1)
                    max_toks = (t_r > max_toks).select(t_r, max_toks)
                    pair_max = (t_r + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                        MIN_TOKS_PER_SPLIT
                    )
                    pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
                    total_capped = total_capped + pair_max * i32(Hkv)
    elif fx.const_expr(wide):
        lane = ctx.tid % i32(LANES)
        lane_max = i32(0)
        lane_sum = i32(0)
        for r0 in fx.range_constexpr(0, rows, LANES):
            r = i32(r0) + lane
            valid_r = r < i32(rows)
            p = valid_r.select(
                bufs.ink_positions.load(valid_r.select(r, i32(0))), i32(-1)
            )
            live_r = valid_r & (p >= i32(0))
            if fx.const_expr(is_global):
                t_r = p + i32(1)
            else:
                cand = p - i32(window - 1)
                lo_r = (cand > i32(0)).select(cand, i32(0))
                t_r = p - lo_r + i32(1)
            t_live = live_r.select(t_r, i32(0))
            pair_max = (t_r + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(MIN_TOKS_PER_SPLIT)
            pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
            lane_max = (t_live > lane_max).select(t_live, lane_max)
            lane_sum = lane_sum + live_r.select(pair_max * i32(Hkv), i32(0))
        max_toks = _rfl(mem.wave_reduce(lane_max, lambda a, b: fx.max(a, b)))
        total_capped = _rfl(mem.wave_reduce(lane_sum, lambda a, b: a + b))
    else:
        for r in fx.range_constexpr(rows):
            p = _rfl(bufs.ink_positions.load(i32(r)))
            if p >= i32(0):
                if fx.const_expr(is_global):
                    t_r = p + i32(1)
                else:
                    cand = p - i32(window - 1)
                    lo_r = (cand > i32(0)).select(cand, i32(0))
                    t_r = p - lo_r + i32(1)
                max_toks = (t_r > max_toks).select(t_r, max_toks)
                pair_max = (t_r + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                    MIN_TOKS_PER_SPLIT
                )
                pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
                total_capped = total_capped + pair_max * i32(Hkv)

    active_w = (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
        ctx.workers, i32(MAX_GLOBAL_WORK)
    )
    # Above GEMV_MAX_BATCH, split-KV (gqa=6 sharing 1 KV load) beats 1-head-per-CTA head-parallel
    # by 6x KV bandwidth and eliminates 512-tok/CTA tail skew.
    hp_sh = i32(1)
    use_short = i32(0) != i32(0)

    seqs = requests if q_width > 1 else rows
    if fx.const_expr(is_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        capped_w = (total_capped < active_w).select(total_capped, active_w)
        fallback_w = (i32(seqs * Hkv) < ctx.workers).select(
            i32(seqs * Hkv), ctx.workers
        )
        split_ctas = (work0_splits > i32(0)).select(
            capped_w, (work0_splits == i32(0)).select(fallback_w, i32(0))
        )
    else:
        static_u = i32(seqs * Hkv * kv_splits)
        split_ctas = (static_u < ctx.workers).select(static_u, ctx.workers)

    attend_ctas = (max_toks == i32(0)).select(i32(0), split_ctas)
    fits_stage2 = (attend_ctas + i32(gate_units)) <= ctx.workers
    fits_stage1 = (i32(qkvrs_units + gate_units)) <= ctx.workers

    wid_s1 = _rfl(ctx.worker) if wide else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    kv_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    gate_tag = iod.iod_step_pos_tag(step, site, sub_id=1)
    gate_in_stage1 = fits_stage1 if wide else ((~fits_stage2) & fits_stage1)

    # Stage 1: Q/K/V/R/sink (+ concurrent gate_attn on idle CUs).
    if gate_in_stage1 & (wid_s1 >= i32(qkvrs_units)):
        if wid_s1 < i32(qkvrs_units + gate_units):
            _run_gate_tiled(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=wid_s1 - i32(qkvrs_units),
                gate_workers=i32(gate_units),
                gate_tag=gate_tag,
                gate_splits=gate_splits,
            )
    else:
        _run_qkvrs_tiled(
            ctx, rt, pages, bufs, site=site, step=step, is_global=is_global
        )
    fx.barrier()

    # Stage 2: disjoint gate_attn (when not run in Stage 1) + head-parallel / split-KV attend_relbias.
    if ~gate_in_stage1:
        s2_start = fits_stage2.select(attend_ctas, i32(0))
        s2_workers = fits_stage2.select(
            i32(gate_units),
            (ctx.workers < i32(gate_units)).select(ctx.workers, i32(gate_units)),
        )
        if (wid_s1 >= s2_start) & (wid_s1 < s2_start + s2_workers):
            _run_gate_tiled(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=wid_s1 - s2_start,
                gate_workers=s2_workers,
                gate_tag=gate_tag,
                gate_splits=gate_splits,
            )
            if ~fits_stage2:
                fx.barrier()

    wid_att = fits_stage2.select(wid_s1, _rfl(ctx.worker))
    if wid_att < attend_ctas:
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_KV_READY_BASE, qkvrs_groups, 4, kv_tag
        )
        _attend_relbias_core(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_global=is_global,
            wid=wid_att,
            wait_gate_tag=gate_tag,
            use_short_override=use_short,
            hp_sh_override=hp_sh,
        )
