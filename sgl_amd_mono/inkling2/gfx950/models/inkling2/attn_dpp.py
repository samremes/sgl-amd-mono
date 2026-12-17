# SPDX-License-Identifier: Apache-2.0
"""DPP decode attention, head-parallel short-context path, and split-KV dispatch for Inkling-2-Small."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm

from ...blocks import act, kv, mem, tiled
from ...blocks.dpp import halve_sums_dpp as _dpp_halve_sums
from ...blocks.dpp import lane_halving_masks as _lane_halving_masks
from ...blocks.primitives import LANES, WAVES, f32, i32
from . import engine as eng
from . import iod
from .attn_common import (
    D_REL,
    GEMV_MAX_BATCH,
    GLOBAL_WORK_STRIDE,
    HEAD_DIM,
    MAX_GLOBAL_WORK,
    MERGE_FAN,
    NEG_LOG2,
    R_HEADS_PER_GROUP,
    SHORT_CTX_MAX_TOKS,
    _dot2_bf16,
    _exp2,
    _fmax,
    _hp_choose_splits,
    _hp_max_splits,
    _kvh_masks,
    _lds_merge_head,
    _merge_heads_range,
    _merge_slot_range_for_head,
    _poll_gate_ready,
    _rfl,
    _u64,
    _write_gated_head,
    _write_gated_head_loaded,
    use_q1_mfma,
)
from .attn_mfma import _attend_relbias_verify_splitkv, _attend_span_q1_mfma
from .engine import StateKind, WeightKind


def _issue_subtile_16(
    k_pb: fx.Int64,
    v_pb: fx.Int64,
    rel_proj_base: fx.Int64,
    sub_tok_base: fx.Int32,
    in_page_t0: fx.Int32,
    w_tok_off: fx.Int32,
    wave: fx.Int32,
    row_id: fx.Int32,
    r_dim: fx.Int32,
    pos: fx.Int32,
    rel_extent: int,
    tok_stride_elems: int,
    with_relbias: bool,
):
    """Issue 4 contiguous tokens' K, optional 4-row-parallel ``rel_proj``, and V ``CACHED`` loads for a 16-tok subtile."""
    base_off = in_page_t0 * i32(tok_stride_elems) + w_tok_off
    ks = [
        fx.Vector(
            mem.load(
                k_pb,
                base_off + i32(j * tok_stride_elems),
                fx.BFloat16,
                2,
                mem.CachePolicy.CACHED,
            )
        )
        for j in range(4)
    ]
    if with_relbias:
        dist_row = pos - (sub_tok_base + wave * i32(4) + row_id)
        rp_row = mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent) + dist_row)
    else:
        rp_row = f32(0.0)
    vs = [
        fx.Vector(
            mem.load(
                v_pb,
                base_off + i32(j * tok_stride_elems),
                fx.BFloat16,
                2,
                mem.CachePolicy.CACHED,
            )
        )
        for j in range(4)
    ]
    return ks, vs, rp_row


def _qk_scores_4(q_pairs, ks, high_masks, gqa: int):
    """Wave-reduce all ``4 * gqa`` QK dot products in one poison-old DPP halving pass (lane ``h * 4 + j``)."""
    n_items = 4 * gqa
    if n_items <= LANES:
        items = [
            _dot2_bf16(q_pairs[h], ks[j], f32(0.0))
            for h in range(gqa)
            for j in range(4)
        ]
        return _dpp_halve_sums(items, high_masks, depth=6)
    return [
        [mem.wave_sum(_dot2_bf16(q_pairs[h], ks[j], f32(0.0))) for j in range(4)]
        for h in range(gqa)
    ]


def _read_qk_4(packed_qk, h_local: int, gqa: int):
    if 4 * gqa <= LANES:
        return [mem.readlane(packed_qk, h_local * 4 + j) for j in range(4)]
    return packed_qk[h_local]


def _relbias_scores_4(r_vals, rp_row, high_masks, gqa: int):
    """16-lane row-reduce all ``gqa`` RelBias dot products across all 4 rows simultaneously."""
    if gqa <= D_REL:
        return _dpp_halve_sums(
            [r_vals[h] * rp_row for h in range(gqa)], high_masks, depth=4
        )
    return [mem.row_reduce(r_vals[h] * rp_row, lambda a, b: a + b) for h in range(gqa)]


def _qk_scores_1(q_pairs, k_pair, high_masks, gqa: int):
    if gqa <= LANES:
        return _dpp_halve_sums(
            [_dot2_bf16(q_pairs[h], k_pair, f32(0.0)) for h in range(gqa)],
            high_masks,
            depth=6,
        )
    return [mem.wave_sum(_dot2_bf16(q_pairs[h], k_pair, f32(0.0))) for h in range(gqa)]


def _read_qk_1(packed_qk1, h_local: int, gqa: int):
    if gqa <= LANES:
        return mem.readlane(packed_qk1, h_local)
    return packed_qk1[h_local]


def _read_relbias_1(packed_b1, h_local: int, gqa: int):
    if gqa <= D_REL:
        return mem.readlane(packed_b1, h_local)
    return mem.readlane(packed_b1[h_local], 0)


def _read_relbias_4(packed_bias, h_local: int, gqa: int):
    if gqa <= D_REL:
        return [mem.readlane(packed_bias, j * D_REL + h_local) for j in range(4)]
    b_row = packed_bias[h_local]
    return [mem.readlane(b_row, j * D_REL) for j in range(4)]


def _attend_4_tokens(
    q_pairs,
    r_vals,
    ks,
    vs,
    rp_row,
    high_masks,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    scale_log2: float,
    with_relbias: bool,
    *,
    masks=None,
):
    """Consume 4 loaded tokens ``(ks[0..3], vs[0..3])`` with batched DPP reductions and online softmax.

    When ``masks=(v1, v2, v3)`` is provided, token 0 is valid and ``v1..v3`` mask tokens 1..3.
    """
    packed_qk = _qk_scores_4(q_pairs, ks, high_masks, gqa)
    packed_bias = (
        _relbias_scores_4(r_vals, rp_row, high_masks, gqa) if with_relbias else None
    )
    fv = [vs[j].to(fx.Float32) for j in range(4)]

    new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
    for h_local in fx.range_constexpr(gqa):
        qks = _read_qk_4(packed_qk, h_local, gqa)
        if with_relbias:
            biases = _read_relbias_4(packed_bias, h_local, gqa)
            ss = [
                fm.fma(biases[j], f32(act.LOG2E), qks[j] * f32(scale_log2))
                for j in range(4)
            ]
        else:
            ss = [qks[j] * f32(scale_log2) for j in range(4)]
        m_old = ms[h_local]
        if masks is not None:
            v1, v2, v3 = masks
            m_blk = _fmax(
                _fmax(ss[0], v1.select(ss[1], f32(NEG_LOG2))),
                _fmax(v2.select(ss[2], f32(NEG_LOG2)), v3.select(ss[3], f32(NEG_LOG2))),
            )
            m_new = _fmax(m_old, m_blk)
            alpha = _exp2(m_old - m_new)
            p0 = _exp2(ss[0] - m_new)
            p1 = v1.select(_exp2(ss[1] - m_new), f32(0.0))
            p2 = v2.select(_exp2(ss[2] - m_new), f32(0.0))
            p3 = v3.select(_exp2(ss[3] - m_new), f32(0.0))
        else:
            m_blk = _fmax(_fmax(ss[0], ss[1]), _fmax(ss[2], ss[3]))
            m_new = _fmax(m_old, m_blk)
            alpha = _exp2(m_old - m_new)
            p0, p1, p2, p3 = (_exp2(ss[j] - m_new) for j in range(4))
        new_ms.append(m_new)
        new_ls.append(ls[h_local] * alpha + (p0 + p1) + (p2 + p3))
        new_a0s.append(
            fm.fma(
                p3,
                fv[3][0],
                fm.fma(
                    p2,
                    fv[2][0],
                    fm.fma(p1, fv[1][0], fm.fma(p0, fv[0][0], a0s[h_local] * alpha)),
                ),
            )
        )
        new_a1s.append(
            fm.fma(
                p3,
                fv[3][1],
                fm.fma(
                    p2,
                    fv[2][1],
                    fm.fma(p1, fv[1][1], fm.fma(p0, fv[0][1], a1s[h_local] * alpha)),
                ),
            )
        )
    return new_ms, new_ls, new_a0s, new_a1s


@flyc.jit
def _attend_tail_in_page(
    k_pb,
    v_pb,
    rel_proj_base,
    page_tok_base,
    rem_start,
    p_end,
    wave,
    row_id,
    d0,
    r_dim,
    q_pairs,
    r_vals,
    high_masks,
    pos,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    rel_extent: int,
    tok_stride_elems: int,
    scale_log2: float,
    with_relbias: bool,
):
    """Consume ``1..15`` remaining tokens ``[rem_start, p_end)`` inside an already-resolved page ``(k_pb, v_pb)``."""
    t0 = rem_start + wave
    if t0 < p_end:
        t1, t2, t3 = t0 + i32(WAVES), t0 + i32(2 * WAVES), t0 + i32(3 * WAVES)
        v1, v2, v3 = t1 < p_end, t2 < p_end, t3 < p_end
        ts = (t0, v1.select(t1, t0), v2.select(t2, t0), v3.select(t3, t0))
        ks = [
            fx.Vector(
                mem.load(
                    k_pb,
                    ts[j] * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            )
            for j in range(4)
        ]
        if fx.const_expr(with_relbias):
            t_row = t0 + row_id * i32(WAVES)
            s_t_row = (t_row < p_end).select(t_row, t0)
            rp_row = mem.bf16_at(
                rel_proj_base,
                r_dim * i32(rel_extent) + (pos - (page_tok_base + s_t_row)),
            )
        else:
            rp_row = f32(0.0)
        vs = [
            fx.Vector(
                mem.load(
                    v_pb,
                    ts[j] * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            )
            for j in range(4)
        ]
        fx.rocdl.sched_barrier(0)
        ms, ls, a0s, a1s = _attend_4_tokens(
            q_pairs,
            r_vals,
            ks,
            vs,
            rp_row,
            high_masks,
            ms,
            ls,
            a0s,
            a1s,
            gqa,
            scale_log2,
            with_relbias,
            masks=(v1, v2, v3),
        )
    return ms, ls, a0s, a1s


@flyc.jit
def _attend_partial_page(
    lp,
    p_start,
    p_end,
    wave,
    lane,
    row_id,
    d0,
    r_dim,
    q_pairs,
    r_vals,
    kv_req: kv.KvReqView,
    rel_proj_base,
    pos,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
):
    """Attend historical tokens ``[p_start, p_end)`` inside logical page ``lp`` with 1 page lookup and 4-wide bursts."""
    k_pb, v_pb = kv_req.page_bases(kv_req.lookup_page_base_slot(lp, p_start))
    page_tok_base = lp * i32(kv_req.page_tokens)
    high_masks = _lane_halving_masks(lane)
    for base in range(p_start, p_end, i32(WAVES * 4)):
        chunk_end_raw = base + i32(WAVES * 4)
        chunk_end = (chunk_end_raw < p_end).select(chunk_end_raw, p_end)
        ms, ls, a0s, a1s = _attend_tail_in_page(
            k_pb,
            v_pb,
            rel_proj_base,
            page_tok_base,
            base,
            chunk_end,
            wave,
            row_id,
            d0,
            r_dim,
            q_pairs,
            r_vals,
            high_masks,
            pos,
            ms,
            ls,
            a0s,
            a1s,
            gqa,
            rel_extent,
            kv_req.tok_stride_elems,
            scale_log2,
            with_relbias,
        )
    return ms, ls, a0s, a1s


@flyc.jit
def _attend_p1_4toks(
    ts,
    t_row,
    masks,
    d0,
    r_dim,
    q_pairs,
    r_vals,
    kv_req: kv.KvReqView,
    rel_proj_base,
    pos,
    high_masks,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
):
    raw_s = [kv_req.load_raw(ts[j]) for j in range(4)]
    fx.rocdl.sched_barrier(0)
    slots = kv_req.resolve_4_raw(raw_s)
    k_addrs, v_addrs = zip(*(kv_req.token_bases(slots[j]) for j in range(4)))
    ks = [
        fx.Vector(mem.load(k_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED))
        for j in range(4)
    ]
    rp_row = (
        mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent) + (pos - t_row))
        if fx.const_expr(with_relbias)
        else f32(0.0)
    )
    vs = [
        fx.Vector(mem.load(v_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED))
        for j in range(4)
    ]
    fx.rocdl.sched_barrier(0)
    return _attend_4_tokens(
        q_pairs,
        r_vals,
        ks,
        vs,
        rp_row,
        high_masks,
        ms,
        ls,
        a0s,
        a1s,
        gqa,
        scale_log2,
        with_relbias,
        masks=masks,
    )


@flyc.jit
def _attend_hist_range(
    span_start,
    span_end,
    wave,
    lane,
    row_id,
    d0,
    r_dim,
    w_tok_off,
    q_pairs,
    r_vals,
    kv_req: kv.KvReqView,
    rel_proj_base,
    pos,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
    *,
    burst4: bool = False,
):
    """Page-by-page ``CACHED`` historical attention over ``[span_start, span_end)`` (all tokens ``< pos``).

    When ``burst4=True`` (single-head mode), issues 4-subtile / 4-page bursts instead of 1-subtile ping-pong.
    """
    page_tokens = kv_req.page_tokens
    tok_stride_elems = kv_req.tok_stride_elems
    if span_start < span_end:
        if fx.const_expr(page_tokens == 1):
            high_masks = _lane_halving_masks(lane)
            full_end_16 = span_start + ((span_end - span_start) // i32(16)) * i32(16)
            for base in range(span_start, full_end_16, i32(16)):
                t0 = base + wave * i32(4)
                ms, ls, a0s, a1s = _attend_p1_4toks(
                    [t0 + i32(j) for j in range(4)],
                    t0 + row_id,
                    None,
                    d0,
                    r_dim,
                    q_pairs,
                    r_vals,
                    kv_req,
                    rel_proj_base,
                    pos,
                    high_masks,
                    ms,
                    ls,
                    a0s,
                    a1s,
                    gqa,
                    rel_extent,
                    scale_log2,
                    with_relbias,
                )
            if full_end_16 < span_end:
                t0 = full_end_16 + wave
                if t0 < span_end:
                    t1, t2, t3 = (
                        t0 + i32(WAVES),
                        t0 + i32(2 * WAVES),
                        t0 + i32(3 * WAVES),
                    )
                    v1, v2, v3 = t1 < span_end, t2 < span_end, t3 < span_end
                    t_row = t0 + row_id * i32(WAVES)
                    s_t_row = (t_row < span_end).select(t_row, t0)
                    ms, ls, a0s, a1s = _attend_p1_4toks(
                        [t0, v1.select(t1, t0), v2.select(t2, t0), v3.select(t3, t0)],
                        s_t_row,
                        (v1, v2, v3),
                        d0,
                        r_dim,
                        q_pairs,
                        r_vals,
                        kv_req,
                        rel_proj_base,
                        pos,
                        high_masks,
                        ms,
                        ls,
                        a0s,
                        a1s,
                        gqa,
                        rel_extent,
                        scale_log2,
                        with_relbias,
                    )
        elif fx.const_expr(page_tokens > 16 and page_tokens % 16 == 0):
            high_masks_sub = _lane_halving_masks(lane)
            first_lp = span_start // i32(page_tokens)
            last_lp = (span_end - i32(1)) // i32(page_tokens)
            for lp in range(first_lp, last_lp + i32(1)):
                page_tok_base = lp * i32(page_tokens)
                p_start = (span_start > page_tok_base).select(
                    span_start - page_tok_base, i32(0)
                )
                page_tok_end = page_tok_base + i32(page_tokens)
                p_end = (span_end < page_tok_end).select(
                    span_end - page_tok_base, i32(page_tokens)
                )
                k_pb, v_pb = kv_req.page_bases(
                    kv_req.lookup_page_base_slot(lp, p_start)
                )
                n_sub = (p_end - p_start) // i32(16)
                if fx.const_expr(burst4):
                    quad_subs = (n_sub // i32(4)) * i32(4)
                    for s in range(i32(0), quad_subs, i32(4)):
                        burst = [
                            _issue_subtile_16(
                                k_pb,
                                v_pb,
                                rel_proj_base,
                                page_tok_base + p_start + (s + i32(q)) * i32(16),
                                p_start + (s + i32(q)) * i32(16),
                                w_tok_off,
                                wave,
                                row_id,
                                r_dim,
                                pos,
                                rel_extent,
                                tok_stride_elems,
                                with_relbias,
                            )
                            for q in range(4)
                        ]
                        fx.rocdl.sched_barrier(0)
                        for q in fx.range_constexpr(4):
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                *burst[q],
                                high_masks_sub,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                    if quad_subs < n_sub:
                        rem_s = n_sub - quad_subs
                        t0_0 = p_start + quad_subs * i32(16)
                        t0s = [
                            t0_0,
                            (rem_s > i32(1)).select(t0_0 + i32(16), t0_0),
                            (rem_s > i32(2)).select(t0_0 + i32(32), t0_0),
                        ]
                        tail_burst = [
                            _issue_subtile_16(
                                k_pb,
                                v_pb,
                                rel_proj_base,
                                page_tok_base + t0s[q],
                                t0s[q],
                                w_tok_off,
                                wave,
                                row_id,
                                r_dim,
                                pos,
                                rel_extent,
                                tok_stride_elems,
                                with_relbias,
                            )
                            for q in range(3)
                        ]
                        fx.rocdl.sched_barrier(0)
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            *tail_burst[0],
                            high_masks_sub,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            gqa,
                            scale_log2,
                            with_relbias,
                        )
                        if rem_s > i32(1):
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                *tail_burst[1],
                                high_masks_sub,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                        if rem_s > i32(2):
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                *tail_burst[2],
                                high_masks_sub,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                else:
                    if n_sub > i32(0):
                        cur_ks, cur_vs, cur_rp = _issue_subtile_16(
                            k_pb,
                            v_pb,
                            rel_proj_base,
                            page_tok_base + p_start,
                            p_start,
                            w_tok_off,
                            wave,
                            row_id,
                            r_dim,
                            pos,
                            rel_extent,
                            tok_stride_elems,
                            with_relbias,
                        )
                        for s in range(i32(0), n_sub - i32(1)):
                            fx.rocdl.sched_barrier(0)
                            nxt_t0 = p_start + (s + i32(1)) * i32(16)
                            nxt_ks, nxt_vs, nxt_rp = _issue_subtile_16(
                                k_pb,
                                v_pb,
                                rel_proj_base,
                                page_tok_base + nxt_t0,
                                nxt_t0,
                                w_tok_off,
                                wave,
                                row_id,
                                r_dim,
                                pos,
                                rel_extent,
                                tok_stride_elems,
                                with_relbias,
                            )
                            fx.rocdl.sched_barrier(0)
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                cur_ks,
                                cur_vs,
                                cur_rp,
                                high_masks_sub,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                            cur_ks, cur_vs, cur_rp = nxt_ks, nxt_vs, nxt_rp
                        fx.rocdl.sched_barrier(0)
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            cur_ks,
                            cur_vs,
                            cur_rp,
                            high_masks_sub,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            gqa,
                            scale_log2,
                            with_relbias,
                        )
                rem_start = p_start + n_sub * i32(16)
                if rem_start < p_end:
                    ms, ls, a0s, a1s = _attend_tail_in_page(
                        k_pb,
                        v_pb,
                        rel_proj_base,
                        page_tok_base,
                        rem_start,
                        p_end,
                        wave,
                        row_id,
                        d0,
                        r_dim,
                        q_pairs,
                        r_vals,
                        high_masks_sub,
                        pos,
                        ms,
                        ls,
                        a0s,
                        a1s,
                        gqa,
                        rel_extent,
                        tok_stride_elems,
                        scale_log2,
                        with_relbias,
                    )
        else:
            full_start_page = (span_start + i32(page_tokens - 1)) // i32(page_tokens)
            full_end_page = span_end // i32(page_tokens)
            single_page = full_start_page > full_end_page

            lead_lp = span_start // i32(page_tokens)
            lead_base = lead_lp * i32(page_tokens)
            lead_ps = span_start - lead_base
            lead_pe = single_page.select(span_end - lead_base, i32(page_tokens))
            has_lead = single_page | (span_start < full_start_page * i32(page_tokens))

            trail_start_tok = full_end_page * i32(page_tokens)
            has_trail = (full_start_page <= full_end_page) & (
                trail_start_tok < span_end
            )
            trail_pe = span_end - trail_start_tok

            n_partials = has_lead.select(i32(1), i32(0)) + has_trail.select(
                i32(1), i32(0)
            )
            for pi in range(i32(0), n_partials):
                use_lead = has_lead & (pi == i32(0))
                ms, ls, a0s, a1s = _attend_partial_page(
                    use_lead.select(lead_lp, full_end_page),
                    use_lead.select(lead_ps, i32(0)),
                    use_lead.select(lead_pe, trail_pe),
                    wave,
                    lane,
                    row_id,
                    d0,
                    r_dim,
                    q_pairs,
                    r_vals,
                    kv_req,
                    rel_proj_base,
                    pos,
                    ms,
                    ls,
                    a0s,
                    a1s,
                    gqa,
                    rel_extent,
                    scale_log2,
                    with_relbias,
                )

            if full_start_page < full_end_page:
                if fx.const_expr(page_tokens == 16):
                    high_masks_p16 = _lane_halving_masks(lane)
                    if fx.const_expr(burst4):
                        n_full = full_end_page - full_start_page
                        quad_end = full_start_page + (n_full // i32(4)) * i32(4)
                        for lp in range(full_start_page, quad_end, i32(4)):
                            raw_ps = [
                                kv_req.load_raw(kv_req.table_idx(lp + i32(q)))
                                for q in range(4)
                            ]
                            fx.rocdl.sched_barrier(0)
                            base_ps = kv_req.resolve_4_raw(raw_ps)
                            burst = []
                            for q in fx.range_constexpr(4):
                                k_pb, v_pb = kv_req.page_bases(base_ps[q])
                                burst.append(
                                    _issue_subtile_16(
                                        k_pb,
                                        v_pb,
                                        rel_proj_base,
                                        (lp + i32(q)) * i32(16),
                                        i32(0),
                                        w_tok_off,
                                        wave,
                                        row_id,
                                        r_dim,
                                        pos,
                                        rel_extent,
                                        tok_stride_elems,
                                        with_relbias,
                                    )
                                )
                            fx.rocdl.sched_barrier(0)
                            for q in fx.range_constexpr(4):
                                ms, ls, a0s, a1s = _attend_4_tokens(
                                    q_pairs,
                                    r_vals,
                                    *burst[q],
                                    high_masks_p16,
                                    ms,
                                    ls,
                                    a0s,
                                    a1s,
                                    gqa,
                                    scale_log2,
                                    with_relbias,
                                )
                        if quad_end < full_end_page:
                            rem = full_end_page - quad_end
                            lps = [
                                quad_end,
                                (rem > i32(1)).select(quad_end + i32(1), quad_end),
                                (rem > i32(2)).select(quad_end + i32(2), quad_end),
                            ]
                            raws = [
                                kv_req.load_raw(kv_req.table_idx(lps[q]))
                                for q in range(3)
                            ]
                            fx.rocdl.sched_barrier(0)
                            bs = kv_req.resolve_4_raw(
                                [raws[0], raws[1], raws[2], raws[0]]
                            )
                            tail_burst = []
                            for q in fx.range_constexpr(3):
                                k_pb, v_pb = kv_req.page_bases(bs[q])
                                tail_burst.append(
                                    _issue_subtile_16(
                                        k_pb,
                                        v_pb,
                                        rel_proj_base,
                                        lps[q] * i32(16),
                                        i32(0),
                                        w_tok_off,
                                        wave,
                                        row_id,
                                        r_dim,
                                        pos,
                                        rel_extent,
                                        tok_stride_elems,
                                        with_relbias,
                                    )
                                )
                            fx.rocdl.sched_barrier(0)
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                *tail_burst[0],
                                high_masks_p16,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                            if rem > i32(1):
                                ms, ls, a0s, a1s = _attend_4_tokens(
                                    q_pairs,
                                    r_vals,
                                    *tail_burst[1],
                                    high_masks_p16,
                                    ms,
                                    ls,
                                    a0s,
                                    a1s,
                                    gqa,
                                    scale_log2,
                                    with_relbias,
                                )
                            if rem > i32(2):
                                ms, ls, a0s, a1s = _attend_4_tokens(
                                    q_pairs,
                                    r_vals,
                                    *tail_burst[2],
                                    high_masks_p16,
                                    ms,
                                    ls,
                                    a0s,
                                    a1s,
                                    gqa,
                                    scale_log2,
                                    with_relbias,
                                )
                    else:
                        lp0 = full_start_page
                        lp1_safe = (lp0 + i32(1) < full_end_page).select(
                            lp0 + i32(1), lp0
                        )
                        raw_p0 = kv_req.load_raw(kv_req.table_idx(lp0))
                        raw_p1 = kv_req.load_raw(kv_req.table_idx(lp1_safe))
                        fx.rocdl.sched_barrier(0)
                        base_cur = kv_req.resolve_raw(raw_p0, i32(0))
                        base_nxt = kv_req.resolve_raw(raw_p1, i32(0))
                        k_pb, v_pb = kv_req.page_bases(base_cur)
                        cur_ks, cur_vs, cur_rp = _issue_subtile_16(
                            k_pb,
                            v_pb,
                            rel_proj_base,
                            lp0 * i32(16),
                            i32(0),
                            w_tok_off,
                            wave,
                            row_id,
                            r_dim,
                            pos,
                            rel_extent,
                            tok_stride_elems,
                            with_relbias,
                        )
                        for lp in range(full_start_page, full_end_page - i32(1)):
                            fx.rocdl.sched_barrier(0)
                            lp2 = lp + i32(2)
                            raw_p2 = kv_req.load_raw(
                                kv_req.table_idx(
                                    (lp2 < full_end_page).select(lp2, lp + i32(1))
                                )
                            )
                            k_pb_n, v_pb_n = kv_req.page_bases(base_nxt)
                            nxt_ks, nxt_vs, nxt_rp = _issue_subtile_16(
                                k_pb_n,
                                v_pb_n,
                                rel_proj_base,
                                (lp + i32(1)) * i32(16),
                                i32(0),
                                w_tok_off,
                                wave,
                                row_id,
                                r_dim,
                                pos,
                                rel_extent,
                                tok_stride_elems,
                                with_relbias,
                            )
                            fx.rocdl.sched_barrier(0)
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                cur_ks,
                                cur_vs,
                                cur_rp,
                                high_masks_p16,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                gqa,
                                scale_log2,
                                with_relbias,
                            )
                            base_nxt = kv_req.resolve_raw(raw_p2, i32(0))
                            cur_ks, cur_vs, cur_rp = nxt_ks, nxt_vs, nxt_rp
                        fx.rocdl.sched_barrier(0)
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            cur_ks,
                            cur_vs,
                            cur_rp,
                            high_masks_p16,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            gqa,
                            scale_log2,
                            with_relbias,
                        )
                else:
                    for lp in range(full_start_page, full_end_page):
                        ms, ls, a0s, a1s = _attend_partial_page(
                            lp,
                            i32(0),
                            i32(page_tokens),
                            wave,
                            lane,
                            row_id,
                            d0,
                            r_dim,
                            q_pairs,
                            r_vals,
                            kv_req,
                            rel_proj_base,
                            pos,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            gqa,
                            rel_extent,
                            scale_log2,
                            with_relbias,
                        )
    return ms, ls, a0s, a1s


@flyc.jit
def _attend_span(
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    attn_lds,
    row,
    req,
    kvh,
    pos,
    tok_start,
    tok_end,
    Hq: int,
    gqa: int,
    rel_extent: int,
    scale_log2: float,
    has_far_context: bool = True,
    *,
    single_head=None,
    narrow_iod: bool = False,
    ctx=None,
    rt=None,
    pages=None,
    kv_tag=None,
    q_mask=None,
    r_mask=None,
    kv_mask=None,
    qkvrs_groups: int = 0,
):
    """Two-loop (zero-bias far-context + exact RelBias tail) page-pipelined attention over ``[tok_start, tok_end)``.

    When ``single_head`` is provided (head-parallel mode), runs for that single head with 4-wide bursts.
    When ``narrow_iod=True``, polls only own ``Q``/``R``/``KV`` groups via ``poll_iod_mask``.
    """
    is_1h = single_head is not None
    gqa_eff = 1 if is_1h else gqa
    head_base = single_head if is_1h else (kvh * i32(gqa))
    lazy_r = has_far_context and (not is_1h)

    hist_end = (tok_end > pos).select(pos, tok_end)
    hist_end = (hist_end < tok_start).select(tok_start, hist_end)
    if fx.const_expr(has_far_context):
        rel_cut_raw = pos - i32(rel_extent - 1)
        rel_cut = (rel_cut_raw > i32(0)).select(rel_cut_raw, i32(0))
        mid = (rel_cut < tok_start).select(tok_start, rel_cut)
        mid = (mid > tok_end).select(tok_end, mid)
        hist_mid = (mid < hist_end).select(mid, hist_end)
    else:
        mid = tok_start
        hist_mid = tok_start

    polled_r = i32(1)
    has_fresh = (tok_start <= pos) & (pos < tok_end)
    if fx.const_expr(narrow_iod):
        if fx.const_expr(lazy_r):
            has_far_toks = tok_start < hist_mid
            init_mask = has_far_toks.select(q_mask, q_mask | r_mask)
            iod.poll_iod_mask(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_KV_READY_BASE,
                qkvrs_groups,
                4,
                init_mask,
                kv_tag,
            )
            polled_r = has_far_toks.select(i32(0), i32(1))
        else:
            fresh_only = has_fresh & (tok_start == pos)
            init_mask = fresh_only.select(q_mask | r_mask | kv_mask, q_mask | r_mask)
            iod.poll_iod_mask(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_KV_READY_BASE,
                qkvrs_groups,
                4,
                init_mask,
                kv_tag,
            )

    q_pairs = [
        fx.Vector(
            mem.load(
                q_base,
                (row * i32(Hq) + head_base + i32(h)) * i32(HEAD_DIM) + d0,
                fx.BFloat16,
                2,
                mem.CachePolicy.AGENT,
            )
        )
        for h in range(gqa_eff)
    ]
    r_vals = (
        [f32(0.0) for _ in range(gqa_eff)]
        if fx.const_expr(lazy_r)
        else [
            mem.load(
                r_base,
                (row * i32(Hq) + head_base + i32(h)) * i32(D_REL) + r_dim,
                fx.Float32,
                1,
                mem.CachePolicy.AGENT,
            )
            for h in range(gqa_eff)
        ]
    )
    fx.rocdl.sched_barrier(0)

    ms = [f32(NEG_LOG2) for _ in range(gqa_eff)]
    ls = [f32(0.0) for _ in range(gqa_eff)]
    a0s = [f32(0.0) for _ in range(gqa_eff)]
    a1s = [f32(0.0) for _ in range(gqa_eff)]

    kv_req = kv_view.req_view(req, kvh)
    row_id = lane // i32(D_REL)
    w_tok_off = wave * i32(4 * kv_req.tok_stride_elems) + d0

    if fx.const_expr(has_far_context):
        ms, ls, a0s, a1s = _attend_hist_range(
            tok_start,
            hist_mid,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            [f32(0.0) for _ in range(gqa_eff)],
            kv_req,
            rel_proj_base,
            pos,
            ms,
            ls,
            a0s,
            a1s,
            gqa_eff,
            rel_extent,
            scale_log2,
            False,
            burst4=is_1h,
        )

    if mid < tok_end:
        if fx.const_expr(lazy_r):
            if fx.const_expr(narrow_iod):  # noqa: SIM102
                if polled_r == i32(0):
                    iod.poll_iod_mask(
                        ctx,
                        rt,
                        pages.control,
                        iod.INK_IOD_KV_READY_BASE,
                        qkvrs_groups,
                        4,
                        r_mask,
                        kv_tag,
                    )
                    polled_r = i32(1)
            r_near = [
                mem.load(
                    r_base,
                    (row * i32(Hq) + head_base + i32(h)) * i32(D_REL) + r_dim,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                for h in range(gqa_eff)
            ]
            fx.rocdl.sched_barrier(0)
        else:
            r_near = r_vals

        ms, ls, a0s, a1s = _attend_hist_range(
            hist_mid,
            hist_end,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            r_near,
            kv_req,
            rel_proj_base,
            pos,
            ms,
            ls,
            a0s,
            a1s,
            gqa_eff,
            rel_extent,
            scale_log2,
            True,
            burst4=is_1h,
        )

        if has_fresh:
            if fx.const_expr(narrow_iod):
                if fx.const_expr(lazy_r):
                    iod.poll_iod_mask(
                        ctx,
                        rt,
                        pages.control,
                        iod.INK_IOD_KV_READY_BASE,
                        qkvrs_groups,
                        4,
                        kv_mask,
                        kv_tag,
                    )
                else:
                    if tok_start < pos:
                        iod.poll_iod_mask(
                            ctx,
                            rt,
                            pages.control,
                            iod.INK_IOD_KV_READY_BASE,
                            qkvrs_groups,
                            4,
                            kv_mask,
                            kv_tag,
                        )
            if wave == i32(WAVES - 1):
                slot_cur, _ = kv_req.lookup_token_slot_uniform(pos)
                k_cur_base, v_cur_base = kv_req.token_bases(slot_cur)
                k_pair = fx.Vector(
                    mem.load(k_cur_base, d0, fx.BFloat16, 2, mem.CachePolicy.AGENT)
                )
                rp_val = mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent))
                v_pair = fx.Vector(
                    mem.load(v_cur_base, d0, fx.BFloat16, 2, mem.CachePolicy.AGENT)
                )
                fx.rocdl.sched_barrier(0)
                v_vec = v_pair.to(fx.Float32)

                cur_masks = _lane_halving_masks(lane)
                packed_qk1 = _qk_scores_1(q_pairs, k_pair, cur_masks, gqa_eff)
                packed_b1 = _relbias_scores_4(r_near, rp_val, cur_masks, gqa_eff)
                new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
                for h_local in fx.range_constexpr(gqa_eff):
                    qk = _read_qk_1(packed_qk1, h_local, gqa_eff)
                    bias = _read_relbias_1(packed_b1, h_local, gqa_eff)
                    s_log2 = fm.fma(bias, f32(act.LOG2E), qk * f32(scale_log2))
                    m_old = ms[h_local]
                    m_new = _fmax(m_old, s_log2)
                    alpha = _exp2(m_old - m_new)
                    p = _exp2(s_log2 - m_new)
                    new_ms.append(m_new)
                    new_ls.append(ls[h_local] * alpha + p)
                    new_a0s.append(fm.fma(p, v_vec[0], a0s[h_local] * alpha))
                    new_a1s.append(fm.fma(p, v_vec[1], a1s[h_local] * alpha))
                ms, ls, a0s, a1s = new_ms, new_ls, new_a0s, new_a1s

    lds_ml_base = WAVES * gqa_eff * HEAD_DIM
    for h_local in fx.range_constexpr(gqa_eff):
        acc_off = (wave * i32(gqa_eff) + i32(h_local)) * i32(HEAD_DIM) + d0
        attn_lds[acc_off] = a0s[h_local]
        attn_lds[acc_off + i32(1)] = a1s[h_local]
        if lane == i32(0):
            ml_off = i32(lds_ml_base) + (wave * i32(gqa_eff) + i32(h_local)) * i32(2)
            attn_lds[ml_off] = ms[h_local]
            attn_lds[ml_off + i32(1)] = ls[h_local]
    fx.barrier()
    return polled_r


@flyc.jit
def _exec_global_q1_item(
    ctx,
    rt,
    pages,
    bufs,
    *,
    q_base,
    r_base,
    gate_base,
    sink_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    wave,
    lane,
    d0,
    r_dim,
    row,
    kvh,
    tok_start,
    tok_end,
    split_idx,
    row_splits,
    pair_base,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    kv_splits: int,
    scale_log2: float,
    q1_mfma: bool,
    wait_gate_tag=None,
    narrow_iod: bool = False,
    kv_tag=None,
    qkvrs_groups: int = 0,
):
    """Execute one global attention work item (direct store or split-KV partial + 1/2-level merge)."""
    req = _rfl(row // i32(q_width))
    pos = _rfl(bufs.ink_positions.load(row))
    q_mask, r_mask, kv_mask = (
        _kvh_masks(kvh, Hq, Hkv, gqa)
        if fx.const_expr(narrow_iod)
        else (None, None, None)
    )
    if fx.const_expr(q1_mfma):
        _attend_span_q1_mfma(
            wave,
            lane,
            q_base,
            r_base,
            kv_view,
            rel_proj_base,
            pages.ink_attn_lds,
            row,
            req,
            kvh,
            pos,
            tok_start,
            tok_end,
            Hq,
            gqa,
            rel_extent,
            scale_log2,
            True,
            ctx=ctx,
            rt=rt,
            pages=pages,
            kv_tag=kv_tag if narrow_iod else None,
            q_mask=q_mask,
            r_mask=r_mask,
            kv_mask=kv_mask,
            qkvrs_groups=qkvrs_groups,
        )
        polled_r = i32(1)
    else:
        polled_r = _attend_span(
            wave,
            lane,
            d0,
            r_dim,
            q_base,
            r_base,
            kv_view,
            rel_proj_base,
            pages.ink_attn_lds,
            row,
            req,
            kvh,
            pos,
            tok_start,
            tok_end,
            Hq,
            gqa,
            rel_extent,
            scale_log2,
            True,
            narrow_iod=narrow_iod,
            ctx=ctx,
            rt=rt,
            pages=pages,
            kv_tag=kv_tag,
            q_mask=q_mask,
            r_mask=r_mask,
            kv_mask=kv_mask,
            qkvrs_groups=qkvrs_groups,
        )

    def _wait_sg():
        if fx.const_expr(narrow_iod):  # noqa: SIM102
            if polled_r == i32(0):
                iod.poll_iod_mask(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_KV_READY_BASE,
                    qkvrs_groups,
                    4,
                    r_mask,
                    kv_tag,
                )
        if fx.const_expr(wait_gate_tag is not None):
            _poll_gate_ready(
                ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
            )

    if row_splits == i32(1):
        _wait_sg()
        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                head = kvh * i32(gqa) + h_local
                top, den, o0, o1 = _lds_merge_head(pages.ink_attn_lds, h_local, d0, gqa)
                _write_gated_head(
                    bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                )
    else:
        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                top, den, o0, o1 = _lds_merge_head(pages.ink_attn_lds, h_local, d0, gqa)
                slot = (pair_base + split_idx) * i32(gqa) + h_local
                bufs.ink_attn_part.vstore(
                    slot * i32(HEAD_DIM) + d0,
                    fx.Vector.from_elements([o0, o1], fx.Float32),
                    2,
                )
                if lane == i32(0):
                    bufs.ink_attn_ml.vstore(
                        slot * i32(2),
                        fx.Vector.from_elements([top, den], fx.Float32),
                        2,
                    )
        rk = row * i32(Hkv) + kvh
        pair_cnt_idx = i32(MAX_GLOBAL_WORK) + rk
        if row_splits <= i32(MERGE_FAN):
            if tiled.arrive(
                ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
            ) == row_splits - i32(1):
                if ctx.tid == i32(0):
                    bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                _wait_sg()
                _merge_heads_range(
                    bufs,
                    sink_base,
                    gate_base,
                    row,
                    kvh,
                    wave,
                    lane,
                    d0,
                    pair_base,
                    i32(1),
                    row_splits,
                    i32(0),
                    Hq,
                    gqa,
                    kv_splits,
                    is_ragged=True,
                    write_gated=True,
                )
        else:
            grp = split_idx // i32(MERGE_FAN)
            g_wid = pair_base + grp * i32(MERGE_FAN)
            rem = row_splits - grp * i32(MERGE_FAN)
            grp_len = (rem < i32(MERGE_FAN)).select(rem, i32(MERGE_FAN))
            num_groups = (row_splits + i32(MERGE_FAN - 1)) // i32(MERGE_FAN)
            if tiled.arrive(
                ctx, pages.arg_idx, bufs.ink_attn_cnt, g_wid
            ) == grp_len - i32(1):
                if ctx.tid == i32(0):
                    bufs.ink_attn_cnt.store(g_wid, i32(0))
                _merge_heads_range(
                    bufs,
                    sink_base,
                    gate_base,
                    row,
                    kvh,
                    wave,
                    lane,
                    d0,
                    g_wid,
                    i32(1),
                    grp_len,
                    i32(MAX_GLOBAL_WORK) + g_wid,
                    Hq,
                    gqa,
                    kv_splits,
                    is_ragged=True,
                    write_gated=False,
                )
                if tiled.arrive(
                    ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                ) == num_groups - i32(1):
                    if ctx.tid == i32(0):
                        bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                    _wait_sg()
                    _merge_heads_range(
                        bufs,
                        sink_base,
                        gate_base,
                        row,
                        kvh,
                        wave,
                        lane,
                        d0,
                        i32(MAX_GLOBAL_WORK) + pair_base,
                        i32(MERGE_FAN),
                        num_groups,
                        i32(0),
                        Hq,
                        gqa,
                        kv_splits,
                        is_ragged=True,
                        write_gated=True,
                    )


@flyc.jit
def _attend_relbias_splitkv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    is_global: bool,
    wid,
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    gate_base,
    sink_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    scale_log2: float,
    done_tag=None,
    done_tag_l1=None,
    wait_gate_tag=None,
    narrow_iod: bool = False,
    kv_tag=None,
    qkvrs_groups: int = 0,
):
    """Split-KV RelBias decode/verify attention (ragged global or static local)."""
    if fx.const_expr(q_width > 1):
        if fx.const_expr(narrow_iod):
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_KV_READY_BASE,
                qkvrs_groups,
                4,
                kv_tag,
            )
        _attend_relbias_verify_splitkv(
            ctx,
            rt,
            pages,
            bufs,
            is_global=is_global,
            wid=wid,
            wave=wave,
            lane=lane,
            d0=d0,
            q_base=q_base,
            r_base=r_base,
            gate_base=gate_base,
            sink_base=sink_base,
            kv_view=kv_view,
            rel_proj_base=rel_proj_base,
            done_tag=done_tag,
            done_tag_l1=done_tag_l1,
            rows=rows,
            q_width=q_width,
            Hq=Hq,
            Hkv=Hkv,
            gqa=gqa,
            rel_extent=rel_extent,
            window=window,
            kv_splits=kv_splits,
            scale_log2=scale_log2,
            wait_gate_tag=wait_gate_tag,
        )
        return
    q1_mfma = use_q1_mfma(rows, q_width, gqa, kv_view.page_tokens, kv_view.kv_nhd)

    def _run_span(row, req, kvh, pos, tok_start, tok_end, has_far: bool):
        q_mask, r_mask, kv_mask = (
            _kvh_masks(kvh, Hq, Hkv, gqa)
            if fx.const_expr(narrow_iod)
            else (None, None, None)
        )
        if fx.const_expr(q1_mfma):
            _attend_span_q1_mfma(
                wave,
                lane,
                q_base,
                r_base,
                kv_view,
                rel_proj_base,
                pages.ink_attn_lds,
                row,
                req,
                kvh,
                pos,
                tok_start,
                tok_end,
                Hq,
                gqa,
                rel_extent,
                scale_log2,
                has_far,
                ctx=ctx,
                rt=rt,
                pages=pages,
                kv_tag=kv_tag if narrow_iod else None,
                q_mask=q_mask,
                r_mask=r_mask,
                kv_mask=kv_mask,
                qkvrs_groups=qkvrs_groups,
            )
            return i32(1), r_mask
        polled_r = _attend_span(
            wave,
            lane,
            d0,
            r_dim,
            q_base,
            r_base,
            kv_view,
            rel_proj_base,
            pages.ink_attn_lds,
            row,
            req,
            kvh,
            pos,
            tok_start,
            tok_end,
            Hq,
            gqa,
            rel_extent,
            scale_log2,
            has_far,
            narrow_iod=narrow_iod,
            ctx=ctx,
            rt=rt,
            pages=pages,
            kv_tag=kv_tag,
            q_mask=q_mask,
            r_mask=r_mask,
            kv_mask=kv_mask,
            qkvrs_groups=qkvrs_groups,
        )
        return polled_r, r_mask

    def _wait_sink_and_gate(polled_r, r_mask):
        if fx.const_expr(narrow_iod):  # noqa: SIM102
            if polled_r == i32(0):
                iod.poll_iod_mask(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_KV_READY_BASE,
                    qkvrs_groups,
                    4,
                    r_mask,
                    kv_tag,
                )
        if fx.const_expr(wait_gate_tag is not None):
            _poll_gate_ready(
                ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
            )

    def _write_direct_heads(row, kvh):
        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                head = kvh * i32(gqa) + h_local
                top, den, o0, o1 = _lds_merge_head(pages.ink_attn_lds, h_local, d0, gqa)
                _write_gated_head(
                    bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                )

    def _run_item(row, kvh, tok_start, tok_end, split_idx, row_splits, pair_base):
        _exec_global_q1_item(
            ctx,
            rt,
            pages,
            bufs,
            q_base=q_base,
            r_base=r_base,
            gate_base=gate_base,
            sink_base=sink_base,
            kv_view=kv_view,
            rel_proj_base=rel_proj_base,
            wave=wave,
            lane=lane,
            d0=d0,
            r_dim=r_dim,
            row=row,
            kvh=kvh,
            tok_start=tok_start,
            tok_end=tok_end,
            split_idx=split_idx,
            row_splits=row_splits,
            pair_base=pair_base,
            q_width=q_width,
            Hq=Hq,
            Hkv=Hkv,
            gqa=gqa,
            rel_extent=rel_extent,
            kv_splits=kv_splits,
            scale_log2=scale_log2,
            q1_mfma=q1_mfma,
            wait_gate_tag=wait_gate_tag,
            narrow_iod=narrow_iod,
            kv_tag=kv_tag,
            qkvrs_groups=qkvrs_groups,
        )

    if fx.const_expr(is_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        work0_valid = _rfl(bufs.ink_global_work.load(i32(7)))
        if work0_splits > i32(0):
            if wid < i32(MAX_GLOBAL_WORK):
                w_off = wid * i32(GLOBAL_WORK_STRIDE)
                w0 = bufs.ink_global_work.vload(w_off, 4)
                w1 = bufs.ink_global_work.vload(w_off + i32(4), 4)
                row, kvh, tok_start, tok_end = (
                    _rfl(w0[0]),
                    _rfl(w0[1]),
                    _rfl(w0[2]),
                    _rfl(w0[3]),
                )
                split_idx, row_splits, pair_base, valid = (
                    _rfl(w1[0]),
                    _rfl(w1[1]),
                    _rfl(w1[2]),
                    _rfl(w1[3]),
                )
                if valid != i32(0):
                    _run_item(
                        row, kvh, tok_start, tok_end, split_idx, row_splits, pair_base
                    )
        elif (work0_splits == i32(0)) & (work0_valid == i32(2)):
            ws_ctas = _rfl(
                (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
                    ctx.workers, i32(MAX_GLOBAL_WORK)
                )
            )
            if wid < ws_ctas:
                total_work = _rfl(bufs.ink_global_work.load(i32(0)))
                cursor_idx = i32(kv.WS_PART_CAP)
                keep_stealing = i32(1)
                while keep_stealing != i32(0):
                    if ctx.tid == i32(0):
                        pages.arg_idx[0] = bufs.ink_attn_cnt.atomic_add(
                            cursor_idx, i32(1)
                        )
                    fx.barrier()
                    u_claim = _rfl(pages.arg_idx[0])
                    if u_claim < total_work:
                        w_off = (i32(1) + u_claim) * i32(GLOBAL_WORK_STRIDE)
                        w0 = bufs.ink_global_work.vload(w_off, 4)
                        w1 = bufs.ink_global_work.vload(w_off + i32(4), 4)
                        row, kvh, tok_start, tok_end = (
                            _rfl(w0[0]),
                            _rfl(w0[1]),
                            _rfl(w0[2]),
                            _rfl(w0[3]),
                        )
                        split_idx, row_splits, pair_base = (
                            _rfl(w1[0]),
                            _rfl(w1[1]),
                            _rfl(w1[2]),
                        )
                        _run_item(
                            row,
                            kvh,
                            tok_start,
                            tok_end,
                            split_idx,
                            row_splits,
                            pair_base,
                        )
                        fx.barrier()
                    else:
                        if (u_claim == (total_work + ws_ctas - i32(1))) & (
                            ctx.tid == i32(0)
                        ):
                            bufs.ink_attn_cnt.store(cursor_idx, i32(0))
                        keep_stealing = i32(0)
        elif work0_splits == i32(0):
            # Fallback 1-split-per-pair striding when worklist is uninitialized.
            for rk in range(wid, i32(rows * Hkv), ctx.workers):
                row, kvh = _rfl(rk // i32(Hkv)), _rfl(rk % i32(Hkv))
                req = _rfl(row // i32(q_width))
                pos = _rfl(bufs.ink_positions.load(row))
                if pos >= i32(0):
                    polled_r, r_mask = _run_span(
                        row, req, kvh, pos, i32(0), pos + i32(1), True
                    )
                    _wait_sink_and_gate(polled_r, r_mask)
                    _write_direct_heads(row, kvh)
                    fx.barrier()
    else:
        for unit in range(wid, i32(rows * Hkv * kv_splits), ctx.workers):
            split = _rfl(unit % i32(kv_splits))
            rk = _rfl(unit // i32(kv_splits))
            row, kvh = _rfl(rk // i32(Hkv)), _rfl(rk % i32(Hkv))
            req = _rfl(row // i32(q_width))

            pos = _rfl(bufs.ink_positions.load(row))
            live_row = pos >= i32(0)

            cand = pos - i32(window - 1)
            lo = (cand > i32(0)).select(cand, i32(0))
            total_toks = live_row.select(pos - lo + i32(1), i32(0))
            per = (total_toks + i32(kv_splits - 1)) // i32(kv_splits)
            limit = live_row.select(pos + i32(1), lo)
            tok_start = lo + split * per
            tok_start = (tok_start > limit).select(limit, tok_start)
            tok_end = tok_start + per
            tok_end = (tok_end > limit).select(limit, tok_end)

            polled_r, r_mask = _run_span(
                row, req, kvh, pos, tok_start, tok_end, bool(window > rel_extent)
            )

            if fx.const_expr(kv_splits == 1):
                _wait_sink_and_gate(polled_r, r_mask)
                _write_direct_heads(row, kvh)
                fx.barrier()
            else:
                for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                    h_local = i32(h_it * WAVES) + wave
                    if h_local < i32(gqa):
                        head = kvh * i32(gqa) + h_local
                        top, den, o0, o1 = _lds_merge_head(
                            pages.ink_attn_lds, h_local, d0, gqa
                        )
                        slot = (row * i32(Hq) + head) * i32(kv_splits) + split
                        bufs.ink_attn_part.vstore(
                            slot * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([o0, o1], fx.Float32),
                            2,
                        )
                        if lane == i32(0):
                            bufs.ink_attn_ml.vstore(
                                slot * i32(2),
                                fx.Vector.from_elements([top, den], fx.Float32),
                                2,
                            )
                fx.barrier()

                counters = (row * i32(Hkv) + kvh) * i32(MERGE_FAN + 1)
                grp = split // i32(MERGE_FAN)
                first = grp * i32(MERGE_FAN)
                members = min(kv_splits, MERGE_FAN)
                if tiled.arrive(
                    ctx, pages.arg_idx, bufs.ink_attn_cnt, counters + grp
                ) == i32(members - 1):
                    if ctx.tid == i32(0):
                        bufs.ink_attn_cnt.store(counters + grp, i32(0))
                    if fx.const_expr(kv_splits <= MERGE_FAN):
                        _wait_sink_and_gate(polled_r, r_mask)
                    _merge_heads_range(
                        bufs,
                        sink_base,
                        gate_base,
                        row,
                        kvh,
                        wave,
                        lane,
                        d0,
                        first,
                        1,
                        members,
                        i32(0),
                        Hq,
                        gqa,
                        kv_splits,
                        is_ragged=False,
                        write_gated=kv_splits <= MERGE_FAN,
                    )
                    if fx.const_expr(kv_splits > MERGE_FAN):
                        num_groups = kv_splits // MERGE_FAN
                        if tiled.arrive(
                            ctx,
                            pages.arg_idx,
                            bufs.ink_attn_cnt,
                            counters + i32(MERGE_FAN),
                        ) == i32(num_groups - 1):
                            if ctx.tid == i32(0):
                                bufs.ink_attn_cnt.store(
                                    counters + i32(MERGE_FAN), i32(0)
                                )
                            _wait_sink_and_gate(polled_r, r_mask)
                            _merge_heads_range(
                                bufs,
                                sink_base,
                                gate_base,
                                row,
                                kvh,
                                wave,
                                lane,
                                d0,
                                i32(0),
                                MERGE_FAN,
                                num_groups,
                                i32(0),
                                Hq,
                                gqa,
                                kv_splits,
                                is_ragged=False,
                                write_gated=True,
                            )


@flyc.jit
def _merge_1h_and_write(
    bufs, sink_base, gate_base, base_slot, count, row, head, d0, Hq: int
):
    """Merge ``count`` (2..``MERGE_FAN``) contiguous single-head partials and write gated ``ink_attn_o``."""
    sink = mem.load(
        sink_base, row * i32(Hq) + head, fx.Float32, 1, mem.CachePolicy.AGENT
    )
    g_raw = fx.Vector(
        mem.load(
            gate_base,
            (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
            fx.BFloat16,
            2,
            mem.CachePolicy.AGENT,
        )
    )
    top, den, o0, o1 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
    if count == i32(4):
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, i32(4), i32(1), d0, static_count=4
        )
    elif count == i32(2):
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, i32(2), i32(1), d0, static_count=2
        )
    elif count == i32(6):
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, i32(6), i32(1), d0, static_count=6
        )
    elif count == i32(8):
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, i32(8), i32(1), d0, static_count=8
        )
    elif count == i32(MERGE_FAN):
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, i32(MERGE_FAN), i32(1), d0, static_count=MERGE_FAN
        )
    else:
        top, den, o0, o1 = _merge_slot_range_for_head(
            bufs, base_slot, count, i32(1), d0
        )
    _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)


@flyc.jit
def _attend_head_parallel(
    ctx,
    rt,
    pages,
    bufs,
    *,
    is_global: bool,
    wid,
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    gate_base,
    sink_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    sh,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    scale_log2: float,
    wait_gate_tag=None,
    narrow_iod: bool = False,
    kv_tag=None,
    qkvrs_groups: int = 0,
):
    """Head-parallel attention (``S_h = 1`` zero-partial/zero-atomic, ``S_h = 2..16`` 1-head split-KV)."""
    total_hp = i32(rows * Hq) * sh
    if wid < total_hp:
        sp, rh = _rfl(wid % sh), _rfl(wid // sh)
        row, head = _rfl(rh // i32(Hq)), _rfl(rh % i32(Hq))
        kvh, h_local = _rfl(head // i32(gqa)), _rfl(head % i32(gqa))
        req = _rfl(row // i32(q_width))
        pos = _rfl(bufs.ink_positions.load(row))
        if pos >= i32(0):
            if fx.const_expr(narrow_iod):
                q_mask = i32(1) << (i32(2 * Hkv) + head)
                r_mask = i32(1) << (i32(2 * Hkv + Hq) + head // i32(R_HEADS_PER_GROUP))
                kv_mask = (i32(1) << kvh) | (i32(1) << (i32(Hkv) + kvh))
            else:
                q_mask = r_mask = kv_mask = None
            if fx.const_expr(is_global):
                lo = i32(0)
            else:
                cand = pos - i32(window - 1)
                lo = (cand > i32(0)).select(cand, i32(0))
            limit = pos + i32(1)
            total_toks = limit - lo
            has_far_short = bool(is_global and rel_extent < SHORT_CTX_MAX_TOKS) or bool(
                (not is_global) and window > rel_extent
            )
            if sh == i32(1):
                _attend_span(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    kv_view,
                    rel_proj_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    lo,
                    limit,
                    Hq,
                    1,
                    rel_extent,
                    scale_log2,
                    has_far_short,
                    single_head=head,
                    narrow_iod=narrow_iod,
                    ctx=ctx,
                    rt=rt,
                    pages=pages,
                    kv_tag=kv_tag,
                    q_mask=q_mask,
                    r_mask=r_mask,
                    kv_mask=kv_mask,
                    qkvrs_groups=qkvrs_groups,
                )
                if fx.const_expr(wait_gate_tag is not None):
                    _poll_gate_ready(
                        ctx, rt, pages, head, Hq, wait_gate_tag, single_head=True
                    )
                if wave == i32(0):
                    top, den, o0, o1 = _lds_merge_head(
                        pages.ink_attn_lds, i32(0), d0, 1
                    )
                    _write_gated_head(
                        bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                    )
            else:
                n_pages = (total_toks + i32(15)) // i32(16)
                base_p = n_pages // sh
                extra_p = n_pages - base_p * sh
                is_extra = sp < extra_p
                p_start = is_extra.select(sp * (base_p + i32(1)), extra_p + sp * base_p)
                p_cnt = is_extra.select(base_p + i32(1), base_p)
                tok_start = lo + p_start * i32(16)
                tok_start = (tok_start > limit).select(limit, tok_start)
                tok_end = lo + (p_start + p_cnt) * i32(16)
                tok_end = (tok_end > limit).select(limit, tok_end)

                _attend_span(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    kv_view,
                    rel_proj_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    Hq,
                    1,
                    rel_extent,
                    scale_log2,
                    has_far_short,
                    single_head=head,
                    narrow_iod=narrow_iod,
                    ctx=ctx,
                    rt=rt,
                    pages=pages,
                    kv_tag=kv_tag,
                    q_mask=q_mask,
                    r_mask=r_mask,
                    kv_mask=kv_mask,
                    qkvrs_groups=qkvrs_groups,
                )

                if fx.const_expr(is_global):
                    base_slot = rh * sh
                    slot = base_slot + sp
                    cnt_idx = rh
                else:
                    base_slot = rh * i32(kv_splits)
                    slot = base_slot + sp
                    cnt_idx = (row * i32(Hkv) + kvh) * i32(MERGE_FAN + 1) + h_local

                if wave == i32(0):
                    top, den, o0, o1 = _lds_merge_head(
                        pages.ink_attn_lds, i32(0), d0, 1
                    )
                    bufs.ink_attn_part.vstore(
                        slot * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0, o1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            slot * i32(2),
                            fx.Vector.from_elements([top, den], fx.Float32),
                            2,
                        )

                if tiled.arrive(
                    ctx, pages.arg_idx, bufs.ink_attn_cnt, cnt_idx
                ) == sh - i32(1):
                    if ctx.tid == i32(0):
                        bufs.ink_attn_cnt.store(cnt_idx, i32(0))
                    if fx.const_expr(wait_gate_tag is not None):
                        _poll_gate_ready(
                            ctx, rt, pages, head, Hq, wait_gate_tag, single_head=True
                        )
                    if wave == i32(0):
                        _merge_1h_and_write(
                            bufs, sink_base, gate_base, base_slot, sh, row, head, d0, Hq
                        )


@flyc.jit
def _attend_relbias_core(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    wid,
    wait_gate_tag=None,
    use_short_override=None,
    hp_sh_override=None,
    narrow_iod: bool = False,
    kv_tag=None,
    qkvrs_groups: int = 0,
    enable_short: bool = True,
):
    """Core RelBias decode attention with head-parallel short/medium-ctx fast path and optional narrow per-group IOD."""
    rows, q_width = rt.ink_attn_rows, rt.ink_attn_q
    Hq, Hkv, gqa = rt.ink_attn_hq, rt.ink_attn_hkv, rt.ink_attn_gqa
    rel_extent, window = rt.ink_attn_rel_extent, rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    page_tokens, table_width = rt.ink_attn_kv_page_tokens, rt.ink_attn_kv_table_width
    kv_nhd = bool(getattr(rt, "ink_attn_kv_nhd", False))
    kv_direct = bool(getattr(rt, "ink_attn_kv_direct", False))
    use_swa_lut = bool(getattr(rt, "ink_attn_kv_hybrid_swa", False) and (not is_global))
    scale_log2 = rt.ink_attn_scale * act.LOG2E

    layer_idx = site.position
    rel_proj_base = _u64(eng.weight(rt, WeightKind.REL_BIAS_PROJ, layer_idx))
    kv_view = kv.PagedKv(
        _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx)),
        _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx)),
        bufs.ink_kv_table,
        _u64(eng.state(rt, StateKind.KV_REQ_TO_TOKEN, 0)) if kv_direct else fx.Int64(0),
        _u64(eng.state(rt, StateKind.KV_FULL_TO_SWA, 0))
        if use_swa_lut
        else fx.Int64(0),
        requests=rows // q_width,
        Hkv=Hkv,
        page_tokens=page_tokens,
        table_width=table_width,
        kv_nhd=kv_nhd,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
    )
    q_base = (
        _u64(bufs.ink_q.address(i32(0)))
        if hasattr(bufs, "ink_q")
        else _u64(mem.base_i64(rt.ink_q))
    )
    r_base = (
        _u64(bufs.ink_r.address(i32(0)))
        if hasattr(bufs, "ink_r")
        else _u64(mem.base_i64(rt.ink_r))
    )
    gate_base = (
        _u64(bufs.ink_gate.address(i32(0)))
        if hasattr(bufs, "ink_gate")
        else _u64(mem.base_i64(rt.ink_gate))
    )
    sink_base = (
        _u64(bufs.ink_sink.address(i32(0)))
        if hasattr(bufs, "ink_sink")
        else _u64(mem.base_i64(rt.ink_sink))
    )

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    d0, r_dim = lane * i32(2), lane % i32(D_REL)

    def _run_splitkv():
        done_tag = iod.iod_step_pos_tag(step, site, sub_id=4) if q_width > 1 else None
        done_tag_l1 = (
            iod.iod_step_pos_tag(step, site, sub_id=5) if q_width > 1 else None
        )
        _attend_relbias_splitkv(
            ctx,
            rt,
            pages,
            bufs,
            is_global=is_global,
            wid=wid,
            wave=wave,
            lane=lane,
            d0=d0,
            r_dim=r_dim,
            q_base=q_base,
            r_base=r_base,
            gate_base=gate_base,
            sink_base=sink_base,
            kv_view=kv_view,
            rel_proj_base=rel_proj_base,
            rows=rows,
            q_width=q_width,
            Hq=Hq,
            Hkv=Hkv,
            gqa=gqa,
            rel_extent=rel_extent,
            window=window,
            kv_splits=kv_splits,
            scale_log2=scale_log2,
            done_tag=done_tag,
            done_tag_l1=done_tag_l1,
            wait_gate_tag=wait_gate_tag,
            narrow_iod=narrow_iod,
            kv_tag=kv_tag,
            qkvrs_groups=qkvrs_groups,
        )

    use_hp = (
        enable_short
        and (q_width == 1)
        and (rows <= GEMV_MAX_BATCH)
        and (SHORT_CTX_MAX_TOKS > 0)
    )
    if fx.const_expr(use_hp):
        max_sh = _hp_max_splits(rows, Hq, gqa, kv_splits, is_global)
        if fx.const_expr(use_short_override is None):
            max_toks = i32(0)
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
            sh = _hp_choose_splits(max_toks, max_sh)
            hp_cap = SHORT_CTX_MAX_TOKS if max_sh > 1 else min(SHORT_CTX_MAX_TOKS, 128)
            active_w = (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
                ctx.workers, i32(MAX_GLOBAL_WORK)
            )
            use_short = (
                (max_toks > i32(0))
                & (max_toks <= i32(hp_cap))
                & (i32(rows * Hq) * sh <= active_w)
            )
        else:
            use_short, sh = use_short_override, hp_sh_override

        if use_short:
            _attend_head_parallel(
                ctx,
                rt,
                pages,
                bufs,
                is_global=is_global,
                wid=wid,
                wave=wave,
                lane=lane,
                d0=d0,
                r_dim=r_dim,
                q_base=q_base,
                r_base=r_base,
                gate_base=gate_base,
                sink_base=sink_base,
                kv_view=kv_view,
                rel_proj_base=rel_proj_base,
                sh=sh,
                rows=rows,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                scale_log2=scale_log2,
                wait_gate_tag=wait_gate_tag,
                narrow_iod=narrow_iod,
                kv_tag=kv_tag,
                qkvrs_groups=qkvrs_groups,
            )
        else:
            _run_splitkv()
    else:
        _run_splitkv()


@flyc.jit
def _attend_relbias_impl(ctx, rt, pages, bufs, *, site, step, is_global: bool):
    """Split-KV RelBias decode attention (no RoPE) with fused online-softmax merge + sink + gate."""
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    if fx.const_expr(rt.ink_attn_wait_iod):
        r_groups = -(-(Hq * D_REL) // HEAD_DIM)
        total_proj_groups = 2 * Hkv + 2 * Hq + r_groups
        tag = iod.iod_step_pos_tag(step, site, sub_id=0)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_KV_READY_BASE, total_proj_groups, 4, tag
        )

    wid = _rfl(ctx.worker)
    _attend_relbias_core(
        ctx, rt, pages, bufs, site=site, step=step, is_global=is_global, wid=wid
    )


@flyc.jit
def attend_relbias_local(ctx, rt, pages, bufs, *, site, step):
    _attend_relbias_impl(ctx, rt, pages, bufs, site=site, step=step, is_global=False)


@flyc.jit
def attend_relbias_global(ctx, rt, pages, bufs, *, site, step):
    _attend_relbias_impl(ctx, rt, pages, bufs, site=site, step=step, is_global=True)
