# SPDX-License-Identifier: Apache-2.0
"""Shared-KV MFMA attention paths for Inkling-2-Small (``q = 1`` MFMA6 and ``q = 8`` DSpark verify)."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm
from flydsl.expr.typing import T

from ... import runtime_core as rtm
from ...blocks import act, kv, mem, tiled
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...blocks.tiled import TILE
from ...runtime_iod import IodFlags
from . import iod
from .attn_common import (
    D_REL,
    GLOBAL_WORK_STRIDE,
    HEAD_DIM,
    MAX_GLOBAL_WORK,
    MERGE_FAN,
    NEG_LOG2,
    VERIFY_R_STRIDE,
    VERIFY_RP_STRIDE,
    _exp2,
    _fmax,
    _lds_merge_head,
    _merge_slot_range_for_head,
    _poll_gate_ready,
    _rfl,
    _write_gated_head,
    _write_gated_head_loaded,
    attn_lds_count,
)

FAR_KV_POLICY = mem.CachePolicy.NT
VERIFY_FLAG_STRIDE = 16  # 16 i32 = 64B cache-line stride per flag/counter slot


def verify_flag_offsets(
    requests: int,
    hkv: int,
    work_cap: int = MAX_GLOBAL_WORK,
    *,
    is_global: bool,
) -> tuple[int, int]:
    """Return ``(pair_flag_base, l1_flag_base)`` in slot units (stride ``VERIFY_FLAG_STRIDE``) inside ``ink_attn_flags``."""
    return 0, (requests * hkv if is_global else 0)


def verify_attn_flags_count(
    requests: int,
    hkv: int,
    *,
    is_global: bool,
    work_cap: int = MAX_GLOBAL_WORK,
    iod_sync: bool | None = None,
    force_hbm_flags: bool = False,
) -> int:
    """Minimum ``ink_attn_flags`` i32 capacity for pure monotonic 64B-strided HBM flags (``0`` when IOD suffices)."""
    use_iod = (rtm.IOD_SYNC if iod_sync is None else iod_sync) and (not force_hbm_flags)
    pairs = requests * hkv
    if (
        use_iod
        and pairs <= iod.INK_IOD_VERIFY_PAIR_CAP
        and (not is_global or work_cap <= iod.INK_IOD_VERIFY_L1_CAP)
    ):
        return 0
    return (pairs + (work_cap if is_global else 0)) * VERIFY_FLAG_STRIDE


def verify_attn_cnt_count(
    rows: int,
    requests: int,
    hkv: int,
    *,
    is_global: bool,
    kv_splits: int = 1,
    work_cap: int = MAX_GLOBAL_WORK,
) -> int:
    """Minimum ``ink_attn_cnt`` i32 capacity for ``q > 1`` arrival counters (64B-strided pair slots)."""
    pairs = requests * hkv
    if is_global:
        return max(work_cap + rows * hkv, work_cap + pairs * VERIFY_FLAG_STRIDE)
    if kv_splits > 1:
        return max(rows * hkv * (MERGE_FAN + 1), pairs * VERIFY_FLAG_STRIDE)
    return 0


@flyc.jit
def _load_kv_tile_verify_pol(
    tile_j0,
    span_start,
    span_end,
    n,
    g,
    kv_req: kv.KvReqView,
    policy: mem.CachePolicy,
):
    """Load one 16-token KV tile ``[tile_j0 .. tile_j0 + 15]`` with a compile-time ``CachePolicy``."""
    page_tokens = kv_req.page_tokens
    j_tok = tile_j0 + n
    j_valid = (j_tok >= span_start) & (j_tok < span_end)
    fallback_j = (tile_j0 < span_start).select(span_start, tile_j0)
    j_safe = j_valid.select(j_tok, fallback_j)

    if fx.const_expr(page_tokens % 16 == 0):
        lp = tile_j0 // i32(page_tokens)
        in_page_tile = tile_j0 % i32(page_tokens)
        in_page_rep = fallback_j - lp * i32(page_tokens)
        sbuf_ptr = kv_req.make_sbuf_ptr()
        t_idx = _rfl(kv_req.table_idx(lp, in_page_rep))
        page_base_slot = kv_req.resolve_raw(
            kv_req.load_scalar(sbuf_ptr, t_idx), in_page_rep
        )
        k_pb, v_pb = kv_req.page_bases(page_base_slot)
        tok_in_page = in_page_tile + (j_safe - tile_j0)
        row_off = tok_in_page * i32(kv_req.tok_stride_elems) + g * i32(8)
        ks = [
            fx.Vector(mem.load(k_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
            for k in range(4)
        ]
        vs = [
            fx.Vector(mem.load(v_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
            for k in range(4)
        ]
    else:
        slot_n = kv_req.lookup_token_slot_lane(j_safe)
        tok_byte_off = kv_req.token_byte_offset(slot_n)
        col_off = fx.Int64(g * i32(16))
        k_lane_base = kv_req.k_cache_base + tok_byte_off + col_off
        v_lane_base = kv_req.v_cache_base + tok_byte_off + col_off
        ks = [
            kv.gather_bf16_8(k_lane_base + fx.Int64(k * 64), policy) for k in range(4)
        ]
        vs = [
            kv.gather_bf16_8(v_lane_base + fx.Int64(k * 64), policy) for k in range(4)
        ]
    return ks, vs, j_valid


@flyc.jit
def _load_kv_tile_verify(
    tile_j0,
    span_start,
    span_end,
    min_pos,
    n,
    g,
    kv_req: kv.KvReqView,
    dynamic_agent: bool,
):
    """Load one 16-token KV tile using ``NT`` (``FAR_KV_POLICY``) for historical pages and ``AGENT`` on draft pages."""
    if fx.const_expr(not dynamic_agent):
        return _load_kv_tile_verify_pol(
            tile_j0, span_start, span_end, n, g, kv_req, FAR_KV_POLICY
        )
    ks = [tiled.zeros8() for _ in range(4)]
    vs = [tiled.zeros8() for _ in range(4)]
    j_valid = i32(0) != i32(0)
    if (tile_j0 + i32(15)) >= min_pos:
        ks, vs, j_valid = _load_kv_tile_verify_pol(
            tile_j0, span_start, span_end, n, g, kv_req, mem.CachePolicy.AGENT
        )
    else:
        ks, vs, j_valid = _load_kv_tile_verify_pol(
            tile_j0, span_start, span_end, n, g, kv_req, FAR_KV_POLICY
        )
    return ks, vs, j_valid


@flyc.jit
def _merge_ragged_verify_slice(
    bufs,
    sink_base,
    gate_base,
    req,
    kvh,
    wave,
    lane,
    d0,
    start_wid,
    count,
    stride,
    dst_wid,
    split_idx,
    n_merge,
    q_width: int,
    Hq: int,
    gqa: int,
    write_gated: bool,
):
    """Merge this CTA's disjoint slice of ``M_Q = q_width * gqa`` heads across ``count`` strided ragged splits."""
    M_Q = q_width * gqa
    m_step = n_merge * i32(WAVES)
    for m_idx in range(split_idx * i32(WAVES) + wave, i32(M_Q), m_step):
        base_slot = start_wid * i32(M_Q) + m_idx
        slot_step = stride * i32(M_Q)
        if fx.const_expr(write_gated):
            qi, h_local = m_idx // i32(gqa), m_idx % i32(gqa)
            row, head = req * i32(q_width) + qi, kvh * i32(gqa) + h_local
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
            top, den, o0, o1 = _merge_slot_range_for_head(
                bufs, base_slot, count, slot_step, d0, chunk_size=8
            )
            _write_gated_head_loaded(
                bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq
            )
        else:
            top, den, o0, o1 = _merge_slot_range_for_head(
                bufs, base_slot, count, slot_step, d0, chunk_size=8
            )
            l2_slot = dst_wid * i32(M_Q) + m_idx
            bufs.ink_attn_part.vstore(
                l2_slot * i32(HEAD_DIM) + d0,
                fx.Vector.from_elements([o0, o1], fx.Float32),
                2,
            )
            if lane == i32(0):
                bufs.ink_attn_ml.vstore(
                    l2_slot * i32(2), fx.Vector.from_elements([top, den], fx.Float32), 2
                )


def _bpermute_f32(src_lane, val):
    return fx.Int32(
        fx.rocdl.ds_bpermute(
            fx.Int32.ir_type,
            (src_lane * i32(4)).ir_value(),
            val.bitcast(fx.Int32).ir_value(),
        )
    ).bitcast(fx.Float32)


def _zeros4_bf16():
    return fx.Vector.from_elements([fx.BFloat16(0.0)] * 4, dtype=fx.BFloat16)


@flyc.jit
def _relbias_mfma_qi(
    p_qi,
    tile_j0,
    dist_lo,
    span_ok,
    n,
    g4,
    h_safe,
    rp_wave_base,
    rel_proj_base,
    attn_lds_bf16,
    *,
    qi: int,
    gqa: int,
    r_lds_bf16_base: int,
    rel_extent: int,
):
    """Compute RelBias for draft token ``qi`` across all ``gqa`` heads x 16 KV tokens in 1 BF16 16x16x16 MFMA."""
    dist_n = p_qi - (tile_j0 + n)
    ok_n = (p_qi >= i32(0)) & (dist_n >= i32(0)) & (dist_n < i32(rel_extent))
    a_bf16 = _zeros4_bf16()
    if span_ok:
        off_n = ok_n.select(dist_n - dist_lo, i32(0))
        rp_at = rp_wave_base + off_n * i32(VERIFY_RP_STRIDE) + g4
        raw_rp = fx.Vector.from_elements(
            [attn_lds_bf16[rp_at + i32(e)] for e in range(4)], dtype=fx.BFloat16
        )
        a_bf16 = ok_n.select(raw_rp, _zeros4_bf16())
    else:
        d_safe = ok_n.select(dist_n, i32(0))
        a_bf16 = fx.Vector.from_elements(
            [
                ok_n.select(
                    mem.bf16_at(
                        rel_proj_base, (g4 + i32(e)) * i32(rel_extent) + d_safe
                    ),
                    f32(0.0),
                ).to(fx.BFloat16)
                for e in range(4)
            ],
            dtype=fx.BFloat16,
        )
    r_at = i32(r_lds_bf16_base) + (i32(qi * gqa) + h_safe) * i32(VERIFY_R_STRIDE) + g4
    b_bf16 = fx.Vector.from_elements(
        [attn_lds_bf16[r_at + i32(e)] for e in range(4)], dtype=fx.BFloat16
    )
    return fx.Vector(
        fx.rocdl.mfma_f32_16x16x16bf16_1k(
            T.f32x4,
            [
                a_bf16.bitcast(fx.Int16),
                b_bf16.bitcast(fx.Int16),
                tiled.zeros4(),
                0,
                0,
                0,
            ],
        )
    )


def _route_relbias_qt(
    qt: int,
    q_width: int,
    gqa: int,
    pos_qis,
    tile_j0,
    dist_lo,
    span_ok,
    n,
    g,
    g4,
    h_safe,
    rp_wave_base,
    rel_proj_base,
    attn_lds_bf16,
    r_lds_bf16_base: int,
    rel_extent: int,
    cache: dict,
):
    """Pure-Python trace-time helper routing per-``qi`` MFMA RelBias outputs into query tile ``qt``."""
    bias_qt = [f32(0.0)] * 4
    qi_lo = (qt * TILE) // gqa
    qi_hi = min(q_width - 1, (qt * TILE + TILE - 1) // gqa)
    for qi in range(qi_lo, qi_hi + 1):
        if qi in cache:
            c_qi = cache[qi]
        else:
            c_qi = _relbias_mfma_qi(
                pos_qis[qi],
                tile_j0,
                dist_lo,
                span_ok,
                n,
                g4,
                h_safe,
                rp_wave_base,
                rel_proj_base,
                attn_lds_bf16,
                qi=qi,
                gqa=gqa,
                r_lds_bf16_base=r_lds_bf16_base,
                rel_extent=rel_extent,
            )
            cache.clear()
            cache[qi] = c_qi
        m_start = qi * gqa - qt * TILE
        n_lo = max(0, m_start)
        n_hi = min(TILE, m_start + gqa)
        in_seg = (n >= i32(n_lo)) & (n < i32(n_hi))
        if m_start == 0:
            for e in range(4):
                bias_qt[e] = in_seg.select(c_qi[e], bias_qt[e])
        else:
            src_n = (n - i32(m_start)) & i32(15)
            src_lane = g * i32(TILE) + src_n
            for e in range(4):
                moved = _bpermute_f32(src_lane, c_qi[e])
                bias_qt[e] = in_seg.select(moved, bias_qt[e])
    return bias_qt


def _lds_write_bf16_8(v_lds_ptr, elem_off, vec8: fx.Vector):
    """128-bit vectorized LDS store of 8 aligned BF16 elements (``ds_write_b128``)."""
    ptr_i32 = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), v_lds_ptr
    )
    view = fx.make_view(ptr_i32 + (elem_off >> i32(1)), fx.make_layout((4,), (1,)))
    frag = fx.make_rmem_tensor(4, fx.Int32)
    frag.store(vec8.bitcast(fx.Int32))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), frag, view)


def _load_kv_half_16(k_pb, v_pb, row_off, policy: mem.CachePolicy):
    """Load one 16-token K and V tile (4 x 128-bit loads each) from pre-resolved page bases."""
    ks = [
        fx.Vector(mem.load(k_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
        for k in range(4)
    ]
    vs = [
        fx.Vector(mem.load(v_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
        for k in range(4)
    ]
    return ks, vs


@flyc.jit
def _attend_verify_tile_16_tail(
    tile_j0,
    span_start,
    span_end,
    wave,
    lane,
    n,
    g,
    scores,
    pos_ms,
    lo_ms,
    row_lives,
    pos_qis,
    min_pos,
    span_ok,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    ms,
    ls,
    o_acc,
    *,
    n_q_tiles: int,
    q_width: int,
    gqa: int,
    r_lds_bf16_base: int,
    rp_lds_bf16_base: int,
    rel_extent: int,
    scale_log2: float,
    is_global: bool,
    with_relbias: bool,
    all_valid: bool = False,
    kv_req_pf: kv.KvReqView | None = None,
    pf_sbuf=None,
    pf_tidx=None,
):
    """MFMA RelBias (with scalar fallback when ``gqa > TILE``) + online softmax + P@V MFMAs for one 16-token KV tile."""
    if fx.const_expr(with_relbias):
        rp_wave_base = i32(rp_lds_bf16_base) + wave * i32(32 * VERIFY_RP_STRIDE)
        dist_lo = min_pos - (tile_j0 + i32(15))
        d_rp = lane // i32(4)
        c8 = (lane % i32(4)) * i32(8)
        if span_ok:
            in_bounds = (dist_lo >= i32(0)) & (dist_lo + i32(32) <= i32(rel_extent))
            if in_bounds:
                rp8 = fx.Vector(
                    mem.load(
                        rel_proj_base,
                        d_rp * i32(rel_extent) + dist_lo + c8,
                        fx.BFloat16,
                        8,
                        mem.CachePolicy.CACHED,
                    )
                )
                for e in fx.range_constexpr(8):
                    attn_lds_bf16[
                        rp_wave_base + (c8 + i32(e)) * i32(VERIFY_RP_STRIDE) + d_rp
                    ] = rp8[e]
            else:
                for e in fx.range_constexpr(8):
                    d_cur = dist_lo + c8 + i32(e)
                    d_ok = (d_cur >= i32(0)) & (d_cur < i32(rel_extent))
                    d_safe = d_ok.select(d_cur, i32(0))
                    val = d_ok.select(
                        mem.bf16_at(rel_proj_base, d_rp * i32(rel_extent) + d_safe),
                        f32(0.0),
                    )
                    attn_lds_bf16[
                        rp_wave_base + (c8 + i32(e)) * i32(VERIFY_RP_STRIDE) + d_rp
                    ] = val.to(fx.BFloat16)
    else:
        rp_wave_base = i32(0)
        dist_lo = i32(0)

    g4 = g * i32(4)
    h_safe = (n < i32(gqa)).select(n, i32(0))
    use_mfma_rb = (D_REL == 16) and (gqa <= TILE)
    M_Q = q_width * gqa

    new_ms, new_ls, alphas, p_bf16s = [], [], [], []
    rb_cache = {}
    for qt in fx.range_constexpr(n_q_tiles):
        pos_m = pos_ms[qt]
        lo_m = lo_ms[qt]
        if fx.const_expr(with_relbias and use_mfma_rb):
            bias_qt = _route_relbias_qt(
                qt,
                q_width,
                gqa,
                pos_qis,
                tile_j0,
                dist_lo,
                span_ok,
                n,
                g,
                g4,
                h_safe,
                rp_wave_base,
                rel_proj_base,
                attn_lds_bf16,
                r_lds_bf16_base,
                rel_extent,
                rb_cache,
            )
        elif fx.const_expr(with_relbias):
            m_q_id = i32(qt * TILE) + n
            m_safe = (m_q_id < i32(M_Q)).select(m_q_id, i32(0))
            r_row_at = i32(r_lds_bf16_base) + m_safe * i32(VERIFY_R_STRIDE)
            r_vals = [
                attn_lds_bf16[r_row_at + i32(d)].to(fx.Float32) for d in range(D_REL)
            ]
            bias_qt = []
            for e in fx.range_constexpr(4):
                j_e = tile_j0 + g4 + i32(e)
                dist_e = pos_m - j_e
                rel_ok = (
                    (pos_m >= i32(0)) & (dist_e >= i32(0)) & (dist_e < i32(rel_extent))
                )
                acc_b = f32(0.0)
                if span_ok:
                    off_e = rel_ok.select(dist_e - dist_lo, i32(0))
                    rp_row_at = rp_wave_base + off_e * i32(VERIFY_RP_STRIDE)
                    for d in fx.range_constexpr(D_REL):
                        acc_b = fm.fma(
                            r_vals[d],
                            attn_lds_bf16[rp_row_at + i32(d)].to(fx.Float32),
                            acc_b,
                        )
                else:
                    d_safe = rel_ok.select(dist_e, i32(0))
                    for d in fx.range_constexpr(D_REL):
                        acc_b = fm.fma(
                            r_vals[d],
                            mem.bf16_at(rel_proj_base, i32(d * rel_extent) + d_safe),
                            acc_b,
                        )
                bias_qt.append(rel_ok.select(acc_b, f32(0.0)))
        else:
            bias_qt = [f32(0.0)] * 4

        if fx.const_expr((not with_relbias) and all_valid):
            scs = [scores[qt][e] * f32(scale_log2) for e in range(4)]
        else:
            scs = []
            valids = []
            for e in fx.range_constexpr(4):
                j_e = tile_j0 + g4 + i32(e)
                v_e = (
                    (pos_m >= i32(0))
                    & (j_e >= span_start)
                    & (j_e < span_end)
                    & (j_e <= pos_m)
                )
                if fx.const_expr(not is_global):
                    v_e = v_e & (j_e >= lo_m)
                valids.append(v_e)
                if fx.const_expr(with_relbias):
                    s_e = fm.fma(
                        bias_qt[e], f32(act.LOG2E), scores[qt][e] * f32(scale_log2)
                    )
                else:
                    s_e = scores[qt][e] * f32(scale_log2)
                scs.append(v_e.select(s_e, f32(NEG_LOG2)))

        m_blk = _fmax(_fmax(scs[0], scs[1]), _fmax(scs[2], scs[3]))
        m_blk = _fmax(m_blk, fx.shuffle_xor(m_blk, i32(16), i32(LANES)))
        m_blk = _fmax(m_blk, fx.shuffle_xor(m_blk, i32(32), i32(LANES)))

        m_old = ms[qt]
        l_old = ls[qt]
        m_new = _fmax(m_old, m_blk)
        alpha = _exp2(m_old - m_new)
        if fx.const_expr((not with_relbias) and all_valid):
            probs = [_exp2(scs[e] - m_new) for e in range(4)]
        else:
            probs = [
                valids[e].select(_exp2(scs[e] - m_new), f32(0.0)) for e in range(4)
            ]
        p_sum = (probs[0] + probs[1]) + (probs[2] + probs[3])
        p_sum = p_sum + fx.shuffle_xor(p_sum, i32(16), i32(LANES))
        p_sum = p_sum + fx.shuffle_xor(p_sum, i32(32), i32(LANES))

        new_ms.append(m_new)
        new_ls.append(l_old * alpha + p_sum)
        alphas.append(alpha)
        p_bf16s.append(
            fx.Vector.from_elements(probs, dtype=fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int16)
        )

    pf_raw = i32(0)
    new_o_acc = [[None] * 8 for _ in range(n_q_tiles)]
    for mt in fx.range_constexpr(8):
        tr_at = fx.get_scalar(
            fx.crd2idx(
                (
                    wave,
                    i32(2 * mt) + n % i32(4) // i32(2),
                    g4 + n // i32(4),
                    (n % i32(2)) * i32(4),
                ),
                v_layout,
            )
        )
        v_op = fx.Vector(
            fx.rocdl.ds_read_tr16_b64(
                fx.Vector.make_type(4, fx.BFloat16), fx.to_llvm_ptr(v_lds_ptr + tr_at)
            ).result
        ).bitcast(fx.Int16)
        for qt in fx.range_constexpr(n_q_tiles):
            scaled = fx.Vector.from_elements(
                [o_acc[qt][mt][e] * alphas[qt] for e in range(4)], dtype=fx.Float32
            )
            new_o_acc[qt][mt] = fx.Vector(
                fx.rocdl.mfma_f32_16x16x16bf16_1k(
                    T.f32x4, [v_op, p_bf16s[qt], scaled, 0, 0, 0]
                )
            )
            if fx.const_expr((mt == 7) and (qt == 0) and (pf_sbuf is not None)):
                # Issue next page-table SMEM load only after all 8 ds_read_tr16_b64 drained lgkmcnt.
                fx.rocdl.sched_barrier(0)
                pf_raw = kv_req_pf.load_scalar(pf_sbuf, pf_tidx)
                fx.rocdl.sched_barrier(0)
    if fx.const_expr(pf_sbuf is not None):
        return new_ms, new_ls, new_o_acc, pf_raw
    return new_ms, new_ls, new_o_acc


@flyc.jit
def _attend_verify_tile_16_stage1(
    wave,
    n,
    g,
    qs,
    cur_k,
    cur_v,
    cur_valid,
    v_lds_ptr,
    v_layout,
    *,
    n_q_tiles: int,
    all_valid: bool,
):
    """Stage 1 of one 16-token KV tile: K@Q^T MFMAs first, then 128-bit V->LDS stores."""
    scores = [tiled.zeros4() for _ in range(n_q_tiles)]
    for k in fx.range_constexpr(4):
        k_clean = (
            cur_k[k]
            if fx.const_expr(all_valid)
            else cur_valid.select(cur_k[k], tiled.zeros8())
        )
        for qt in fx.range_constexpr(n_q_tiles):
            scores[qt] = tiled.mma(k_clean, qs[qt][k], scores[qt])
    for k in fx.range_constexpr(4):
        v_clean = (
            cur_v[k]
            if fx.const_expr(all_valid)
            else cur_valid.select(cur_v[k], tiled.zeros8())
        )
        v_at = fx.get_scalar(fx.crd2idx((wave, i32(4 * k) + g, n, i32(0)), v_layout))
        _lds_write_bf16_8(v_lds_ptr, v_at, v_clean)
    return scores


@flyc.jit
def _attend_verify_step_16(
    tile_j0,
    span_start,
    span_end,
    wave,
    lane,
    n,
    g,
    qs,
    cur_k,
    cur_v,
    cur_valid,
    pos_ms,
    lo_ms,
    row_lives,
    pos_qis,
    min_pos,
    span_ok,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    ms,
    ls,
    o_acc,
    *,
    n_q_tiles: int,
    q_width: int,
    gqa: int,
    r_lds_bf16_base: int,
    rp_lds_bf16_base: int,
    rel_extent: int,
    scale_log2: float,
    is_global: bool,
    with_relbias: bool,
    all_valid: bool,
    kv_req_pf: kv.KvReqView | None = None,
    pf_sbuf=None,
    pf_tidx=None,
):
    """Consume pre-loaded ``(cur_k, cur_v)``: Stage 1 (K@Q^T + V->LDS) then Stage 2 (Softmax + P@V)."""
    scores = _attend_verify_tile_16_stage1(
        wave,
        n,
        g,
        qs,
        cur_k,
        cur_v,
        cur_valid,
        v_lds_ptr,
        v_layout,
        n_q_tiles=n_q_tiles,
        all_valid=all_valid,
    )
    return _attend_verify_tile_16_tail(
        tile_j0,
        span_start,
        span_end,
        wave,
        lane,
        n,
        g,
        scores,
        pos_ms,
        lo_ms,
        row_lives,
        pos_qis,
        min_pos,
        span_ok,
        rel_proj_base,
        attn_lds_bf16,
        v_lds_ptr,
        v_layout,
        ms,
        ls,
        o_acc,
        n_q_tiles=n_q_tiles,
        q_width=q_width,
        gqa=gqa,
        r_lds_bf16_base=r_lds_bf16_base,
        rp_lds_bf16_base=rp_lds_bf16_base,
        rel_extent=rel_extent,
        scale_log2=scale_log2,
        is_global=is_global,
        with_relbias=with_relbias,
        all_valid=all_valid,
        kv_req_pf=kv_req_pf,
        pf_sbuf=pf_sbuf,
        pf_tidx=pf_tidx,
    )


@flyc.jit
def _attend_verify_general_range(
    span_start,
    span_end,
    wave,
    lane,
    n,
    g,
    qs,
    pos_ms,
    lo_ms,
    row_lives,
    pos_qis,
    min_pos,
    span_ok,
    kv_req: kv.KvReqView,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    ms,
    ls,
    o_acc,
    *,
    n_q_tiles: int,
    q_width: int,
    gqa: int,
    r_lds_bf16_base: int,
    rp_lds_bf16_base: int,
    rel_extent: int,
    scale_log2: float,
    is_global: bool,
    with_relbias: bool,
    dynamic_agent: bool,
):
    """Guarded-prefetch, non-overlapping-KV, MFMA-RelBias 4-wave loop over arbitrary ``[span_start, span_end)``."""
    if span_start < span_end:
        base_j0 = (span_start // i32(16)) * i32(16)
        w_first = base_j0 + wave * i32(16)
        if w_first < span_end:
            n_w_tiles = (span_end - w_first + i32(63)) // i32(64)
            cur_k, cur_v, cur_valid = _load_kv_tile_verify(
                w_first, span_start, span_end, min_pos, n, g, kv_req, dynamic_agent
            )
            for step_i in range(i32(0), n_w_tiles):
                cur_j0 = w_first + step_i * i32(64)
                has_nxt = (step_i + i32(1)) < n_w_tiles

                # Stage 1: K @ Q^T MFMAs first (leaves V in flight), then V -> LDS (frees cur_k & cur_v).
                scores = [tiled.zeros4() for _ in range(n_q_tiles)]
                for k in fx.range_constexpr(4):
                    k_clean = cur_valid.select(cur_k[k], tiled.zeros8())
                    for qt in fx.range_constexpr(n_q_tiles):
                        scores[qt] = tiled.mma(k_clean, qs[qt][k], scores[qt])
                for k in fx.range_constexpr(4):
                    v_clean = cur_valid.select(cur_v[k], tiled.zeros8())
                    v_at = fx.get_scalar(
                        fx.crd2idx((wave, i32(4 * k) + g, n, i32(0)), v_layout)
                    )
                    _lds_write_bf16_8(v_lds_ptr, v_at, v_clean)

                # Guarded prefetch for next tile only when has_nxt (saves 32+ VGPRs and skips tail reloads).
                if has_nxt:
                    cur_k, cur_v, cur_valid = _load_kv_tile_verify(
                        cur_j0 + i32(64),
                        span_start,
                        span_end,
                        min_pos,
                        n,
                        g,
                        kv_req,
                        dynamic_agent,
                    )

                # Stage 2: MFMA RelBias + Softmax + P @ V MFMAs (overlaps nxt KV load latency).
                ms, ls, o_acc = _attend_verify_tile_16_tail(
                    cur_j0,
                    span_start,
                    span_end,
                    wave,
                    lane,
                    n,
                    g,
                    scores,
                    pos_ms,
                    lo_ms,
                    row_lives,
                    pos_qis,
                    min_pos,
                    span_ok,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    ms,
                    ls,
                    o_acc,
                    n_q_tiles=n_q_tiles,
                    q_width=q_width,
                    gqa=gqa,
                    r_lds_bf16_base=r_lds_bf16_base,
                    rp_lds_bf16_base=rp_lds_bf16_base,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    is_global=is_global,
                    with_relbias=with_relbias,
                    all_valid=False,
                )
    return ms, ls, o_acc


@flyc.jit
def _attend_verify_range(
    span_start,
    span_end,
    wave,
    lane,
    n,
    g,
    qs,
    pos_ms,
    lo_ms,
    row_lives,
    pos_qis,
    min_pos,
    span_ok,
    kv_req: kv.KvReqView,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    ms,
    ls,
    o_acc,
    *,
    n_q_tiles: int,
    q_width: int,
    gqa: int,
    r_lds_bf16_base: int,
    rp_lds_bf16_base: int,
    rel_extent: int,
    scale_log2: float,
    is_global: bool,
    with_relbias: bool,
    dynamic_agent: bool,
):
    """4-wave verify attention loop over ``[span_start, span_end)``.

    For far-context global attention (``with_relbias=False, dynamic_agent=False, is_global=True``)
    on 128-token-aligned physical pages (``page_tokens >= 128 and page_tokens % 128 == 0``),
    hoists ``req_to_token`` / page-table lookup once per 128-token block via SMEM
    (``s_buffer_load_dword``, 8x fewer page lookups), runs a 2-half ping-pong ``NT``
    software pipeline over full 128-token blocks with zero per-token masking, and delegates
    any leading/trailing partial blocks to ``_attend_verify_general_range``.
    """
    page_tokens = kv_req.page_tokens
    if fx.const_expr(
        (not with_relbias)
        and (not dynamic_agent)
        and is_global
        and (page_tokens >= 128)
        and (page_tokens % 128 == 0)
    ):
        if span_start < span_end:
            full_start = ((span_start + i32(127)) // i32(128)) * i32(128)
            full_end = (span_end // i32(128)) * i32(128)
            has_full = full_start < full_end
            if has_full:
                sbuf_ptr = kv_req.make_sbuf_ptr()
                tok_stride_elems = kv_req.tok_stride_elems
                base_off_0 = (wave * i32(16) + n) * i32(tok_stride_elems) + g * i32(8)
                half_stride = i32(64 * tok_stride_elems)
                always_ok = i32(1) == i32(1)

                n_blocks = (full_end - full_start) // i32(128)
                blk0_in_page = (
                    i32(0)
                    if fx.const_expr(page_tokens == 128)
                    else (full_start % i32(page_tokens))
                )
                blk0_tidx = (
                    full_start
                    if fx.const_expr(kv_req.kv_direct)
                    else (full_start // i32(page_tokens))
                )
                pb0 = kv_req.resolve_raw(
                    kv_req.load_scalar(sbuf_ptr, blk0_tidx), blk0_in_page
                )
                k_pb, v_pb = kv_req.page_bases(pb0)
                off0 = (
                    base_off_0
                    if fx.const_expr(page_tokens == 128)
                    else (blk0_in_page * i32(tok_stride_elems) + base_off_0)
                )
                k0, v0 = _load_kv_half_16(k_pb, v_pb, off0, FAR_KV_POLICY)
                blk1_j0 = full_start + i32(128)
                blk1_tidx = (
                    blk1_j0
                    if fx.const_expr(kv_req.kv_direct)
                    else (blk1_j0 // i32(page_tokens))
                )
                nxt_raw = kv_req.load_scalar(
                    sbuf_ptr, (n_blocks > i32(1)).select(blk1_tidx, blk0_tidx)
                )

                for b_idx in range(i32(0), n_blocks - i32(1)):
                    blk_j0 = full_start + b_idx * i32(128)
                    nxt_j0 = blk_j0 + i32(128)
                    nxt_in_page = (
                        i32(0)
                        if fx.const_expr(page_tokens == 128)
                        else (nxt_j0 % i32(page_tokens))
                    )
                    k1, v1 = _load_kv_half_16(
                        k_pb, v_pb, off0 + half_stride, FAR_KV_POLICY
                    )

                    scores0 = _attend_verify_tile_16_stage1(
                        wave,
                        n,
                        g,
                        qs,
                        k0,
                        v0,
                        always_ok,
                        v_lds_ptr,
                        v_layout,
                        n_q_tiles=n_q_tiles,
                        all_valid=True,
                    )

                    nxt_k_pb, nxt_v_pb = kv_req.page_bases(
                        kv_req.resolve_raw(nxt_raw, nxt_in_page)
                    )
                    nxt_off0 = (
                        base_off_0
                        if fx.const_expr(page_tokens == 128)
                        else (nxt_in_page * i32(tok_stride_elems) + base_off_0)
                    )
                    k0, v0 = _load_kv_half_16(
                        nxt_k_pb, nxt_v_pb, nxt_off0, FAR_KV_POLICY
                    )

                    ms, ls, o_acc = _attend_verify_tile_16_tail(
                        blk_j0 + wave * i32(16),
                        span_start,
                        span_end,
                        wave,
                        lane,
                        n,
                        g,
                        scores0,
                        pos_ms,
                        lo_ms,
                        row_lives,
                        pos_qis,
                        min_pos,
                        span_ok,
                        rel_proj_base,
                        attn_lds_bf16,
                        v_lds_ptr,
                        v_layout,
                        ms,
                        ls,
                        o_acc,
                        n_q_tiles=n_q_tiles,
                        q_width=q_width,
                        gqa=gqa,
                        r_lds_bf16_base=r_lds_bf16_base,
                        rp_lds_bf16_base=rp_lds_bf16_base,
                        rel_extent=rel_extent,
                        scale_log2=scale_log2,
                        is_global=is_global,
                        with_relbias=False,
                        all_valid=True,
                    )

                    nxt2_j0 = blk_j0 + i32(256)
                    nxt2_tidx_raw = (
                        nxt2_j0
                        if fx.const_expr(kv_req.kv_direct)
                        else (nxt2_j0 // i32(page_tokens))
                    )
                    nxt2_tidx = ((b_idx + i32(2)) < n_blocks).select(
                        nxt2_tidx_raw, blk0_tidx
                    )
                    ms, ls, o_acc, nxt_raw = _attend_verify_step_16(
                        blk_j0 + i32(64) + wave * i32(16),
                        span_start,
                        span_end,
                        wave,
                        lane,
                        n,
                        g,
                        qs,
                        k1,
                        v1,
                        always_ok,
                        pos_ms,
                        lo_ms,
                        row_lives,
                        pos_qis,
                        min_pos,
                        span_ok,
                        rel_proj_base,
                        attn_lds_bf16,
                        v_lds_ptr,
                        v_layout,
                        ms,
                        ls,
                        o_acc,
                        n_q_tiles=n_q_tiles,
                        q_width=q_width,
                        gqa=gqa,
                        r_lds_bf16_base=r_lds_bf16_base,
                        rp_lds_bf16_base=rp_lds_bf16_base,
                        rel_extent=rel_extent,
                        scale_log2=scale_log2,
                        is_global=is_global,
                        with_relbias=False,
                        all_valid=True,
                        kv_req_pf=kv_req,
                        pf_sbuf=sbuf_ptr,
                        pf_tidx=nxt2_tidx,
                    )
                    k_pb, v_pb, off0 = nxt_k_pb, nxt_v_pb, nxt_off0

                last_j0 = full_end - i32(128)
                k1, v1 = _load_kv_half_16(k_pb, v_pb, off0 + half_stride, FAR_KV_POLICY)
                ms, ls, o_acc = _attend_verify_step_16(
                    last_j0 + wave * i32(16),
                    span_start,
                    span_end,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    k0,
                    v0,
                    always_ok,
                    pos_ms,
                    lo_ms,
                    row_lives,
                    pos_qis,
                    min_pos,
                    span_ok,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    ms,
                    ls,
                    o_acc,
                    n_q_tiles=n_q_tiles,
                    q_width=q_width,
                    gqa=gqa,
                    r_lds_bf16_base=r_lds_bf16_base,
                    rp_lds_bf16_base=rp_lds_bf16_base,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    is_global=is_global,
                    with_relbias=False,
                    all_valid=True,
                )
                ms, ls, o_acc = _attend_verify_step_16(
                    last_j0 + i32(64) + wave * i32(16),
                    span_start,
                    span_end,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    k1,
                    v1,
                    always_ok,
                    pos_ms,
                    lo_ms,
                    row_lives,
                    pos_qis,
                    min_pos,
                    span_ok,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    ms,
                    ls,
                    o_acc,
                    n_q_tiles=n_q_tiles,
                    q_width=q_width,
                    gqa=gqa,
                    r_lds_bf16_base=r_lds_bf16_base,
                    rp_lds_bf16_base=rp_lds_bf16_base,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    is_global=is_global,
                    with_relbias=False,
                    all_valid=True,
                )
                for qt in fx.range_constexpr(n_q_tiles):
                    live_q = row_lives[qt]
                    ms[qt] = live_q.select(ms[qt], f32(NEG_LOG2))
                    ls[qt] = live_q.select(ls[qt], f32(0.0))
                    for mt in fx.range_constexpr(8):
                        o_acc[qt][mt] = live_q.select(o_acc[qt][mt], tiled.zeros4())

            seg0_lo, seg0_hi = span_start, has_full.select(full_start, span_end)
            seg1_lo, seg1_hi = has_full.select(full_end, span_end), span_end
            for seg in range(i32(0), i32(2)):
                s_lo = (seg == i32(0)).select(seg0_lo, seg1_lo)
                s_hi = (seg == i32(0)).select(seg0_hi, seg1_hi)
                ms, ls, o_acc = _attend_verify_general_range(
                    s_lo,
                    s_hi,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    pos_ms,
                    lo_ms,
                    row_lives,
                    pos_qis,
                    min_pos,
                    span_ok,
                    kv_req,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    ms,
                    ls,
                    o_acc,
                    n_q_tiles=n_q_tiles,
                    q_width=q_width,
                    gqa=gqa,
                    r_lds_bf16_base=r_lds_bf16_base,
                    rp_lds_bf16_base=rp_lds_bf16_base,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    is_global=is_global,
                    with_relbias=False,
                    dynamic_agent=False,
                )
        return ms, ls, o_acc

    return _attend_verify_general_range(
        span_start,
        span_end,
        wave,
        lane,
        n,
        g,
        qs,
        pos_ms,
        lo_ms,
        row_lives,
        pos_qis,
        min_pos,
        span_ok,
        kv_req,
        rel_proj_base,
        attn_lds_bf16,
        v_lds_ptr,
        v_layout,
        ms,
        ls,
        o_acc,
        n_q_tiles=n_q_tiles,
        q_width=q_width,
        gqa=gqa,
        r_lds_bf16_base=r_lds_bf16_base,
        rp_lds_bf16_base=rp_lds_bf16_base,
        rel_extent=rel_extent,
        scale_log2=scale_log2,
        is_global=is_global,
        with_relbias=with_relbias,
        dynamic_agent=dynamic_agent,
    )


@flyc.jit
def _attend_span_verify_and_store(
    ctx,
    rt,
    pages,
    bufs,
    wave,
    lane,
    d0,
    q_base,
    r_base,
    gate_base,
    sink_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    req,
    kvh,
    tok_start,
    tok_end,
    wid,
    split,
    direct_store,
    *,
    q_width: int,
    Hq: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    scale_log2: float,
    is_global: bool,
    ragged_store: bool,
    wait_gate_tag=None,
):
    """Shared-KV MFMA verify attention for one ``(req, kvh, split)`` across all ``M_Q = q_width * gqa`` queries,
    followed by 16-row-at-a-time 4-wave LDS merge and direct/partial store."""
    M_Q = q_width * gqa
    n_q_tiles = -(-M_Q // TILE)
    n, g = lane % i32(TILE), lane // i32(TILE)
    attn_lds = pages.ink_attn_lds
    lds_f32_count = attn_lds_count(gqa, q_width)
    v_lds_ptr = fx.recast_iter(
        fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16),
        attn_lds.ptr,
    )
    attn_lds_bf16 = fx.make_view(v_lds_ptr, fx.make_layout((lds_f32_count * 2,), (1,)))
    v_layout = fx.make_layout((WAVES, 16, 16, 8), (2048, 128, 8, 1))
    r_lds_bf16_base = WAVES * 16 * HEAD_DIM  # 8192 bf16
    rp_lds_bf16_base = r_lds_bf16_base + M_Q * VERIFY_R_STRIDE

    # Wave-uniform draft positions + min/max for request `req`.
    pos_qis = []
    max_pos = i32(-1)
    min_pos = i32(0x7FFFFFFF)
    for qi in fx.range_constexpr(q_width):
        p_q = _rfl(bufs.ink_positions.load(req * i32(q_width) + i32(qi)))
        pos_qis.append(p_q)
        is_live = p_q >= i32(0)
        max_pos = (is_live & (p_q > max_pos)).select(p_q, max_pos)
        min_pos = (is_live & (p_q < min_pos)).select(p_q, min_pos)
    any_live = max_pos >= i32(0)
    span_ok = any_live & ((max_pos - min_pos) <= i32(16))

    # Load Q tiles into registers and R (BF16, padded stride VERIFY_R_STRIDE) into LDS once per CTA.
    qs, pos_ms, lo_ms, row_lives = [], [], [], []
    for qt in fx.range_constexpr(n_q_tiles):
        m = i32(qt * TILE) + n
        m_ok = m < i32(M_Q)
        m_safe = m_ok.select(m, i32(0))
        qi_m = m_safe // i32(gqa)
        hl_m = m_safe % i32(gqa)
        row_m = req * i32(q_width) + qi_m
        head_m = kvh * i32(gqa) + hl_m
        p_m = m_ok.select(bufs.ink_positions.load(row_m), i32(-1))
        if fx.const_expr(is_global):
            lo_m = i32(0)
        else:
            cand_m = p_m - i32(window - 1)
            lo_m = (cand_m > i32(0)).select(cand_m, i32(0))
        q_row_off = (row_m * i32(Hq) + head_m) * i32(HEAD_DIM) + g * i32(8)
        q_slices = [
            fx.Vector(
                mem.load(
                    q_base,
                    q_row_off + i32(k * 32),
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.AGENT,
                )
            )
            for k in range(4)
        ]
        row_live = p_m >= i32(0)
        q_slices = [row_live.select(q_s, tiled.zeros8()) for q_s in q_slices]
        qs.append(q_slices)
        pos_ms.append(p_m)
        lo_ms.append(lo_m)
        row_lives.append(row_live)

    ms = [f32(NEG_LOG2) for _ in range(n_q_tiles)]
    ls = [f32(0.0) for _ in range(n_q_tiles)]
    o_acc = [[tiled.zeros4() for _ in range(8)] for _ in range(n_q_tiles)]

    if any_live & (tok_start < tok_end):
        kv_req = kv_view.req_view(req, kvh)

        # Partition [tok_start, tok_end) at a 16-token boundary into:
        # 1. Far historical [tok_start, far_end): NT, zero RelBias (32KB V LDS reuses R region)
        # 2. Near + draft [far_end, tok_end): NT (< min_pos) / AGENT (>= min_pos), exact RelBias
        has_far = bool(is_global or window > rel_extent)
        if fx.const_expr(has_far):
            far_raw = min_pos - i32(rel_extent - 1)
            far_cut = (far_raw > i32(0)).select((far_raw // i32(16)) * i32(16), i32(0))
            far_end = (far_cut < tok_start).select(tok_start, far_cut)
            far_end = (far_end > tok_end).select(tok_end, far_end)
            ms, ls, o_acc = _attend_verify_range(
                tok_start,
                far_end,
                wave,
                lane,
                n,
                g,
                qs,
                pos_ms,
                lo_ms,
                row_lives,
                pos_qis,
                min_pos,
                span_ok,
                kv_req,
                rel_proj_base,
                attn_lds_bf16,
                v_lds_ptr,
                v_layout,
                ms,
                ls,
                o_acc,
                n_q_tiles=n_q_tiles,
                q_width=q_width,
                gqa=gqa,
                r_lds_bf16_base=r_lds_bf16_base,
                rp_lds_bf16_base=rp_lds_bf16_base,
                rel_extent=rel_extent,
                scale_log2=scale_log2,
                is_global=is_global,
                with_relbias=False,
                dynamic_agent=False,
            )
        else:
            far_end = tok_start

        if far_end < tok_end:
            fx.barrier()
            for idx in fx.range_constexpr(-(-(M_Q * 4) // THREADS)):
                v_id = i32(idx * THREADS) + ctx.tid
                if v_id < i32(M_Q * 4):
                    m_r = v_id // i32(4)
                    c4 = (v_id % i32(4)) * i32(4)
                    qi_r = m_r // i32(gqa)
                    hl_r = m_r % i32(gqa)
                    row_r = req * i32(q_width) + qi_r
                    head_r = kvh * i32(gqa) + hl_r
                    rv = fx.Vector(
                        mem.load(
                            r_base,
                            (row_r * i32(Hq) + head_r) * i32(D_REL) + c4,
                            fx.Float32,
                            4,
                            mem.CachePolicy.AGENT,
                        )
                    ).to(fx.BFloat16)
                    r_dst = i32(r_lds_bf16_base) + m_r * i32(VERIFY_R_STRIDE) + c4
                    for e in fx.range_constexpr(4):
                        attn_lds_bf16[r_dst + i32(e)] = rv[e]
            fx.barrier()

            ms, ls, o_acc = _attend_verify_range(
                far_end,
                tok_end,
                wave,
                lane,
                n,
                g,
                qs,
                pos_ms,
                lo_ms,
                row_lives,
                pos_qis,
                min_pos,
                span_ok,
                kv_req,
                rel_proj_base,
                attn_lds_bf16,
                v_lds_ptr,
                v_layout,
                ms,
                ls,
                o_acc,
                n_q_tiles=n_q_tiles,
                q_width=q_width,
                gqa=gqa,
                r_lds_bf16_base=r_lds_bf16_base,
                rp_lds_bf16_base=rp_lds_bf16_base,
                rel_extent=rel_extent,
                scale_log2=scale_log2,
                is_global=is_global,
                with_relbias=True,
                dynamic_agent=True,
            )

    # Phase B: 4-wave intra-CTA merge one 16-row query tile at a time (32.5 KiB LDS).
    if fx.const_expr(wait_gate_tag is not None):  # noqa: SIM102
        if direct_store:
            _poll_gate_ready(
                ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
            )

    fx.barrier()
    lds_ml_base = WAVES * TILE * HEAD_DIM
    for qt in fx.range_constexpr(n_q_tiles):
        o_lds_off = (wave * i32(TILE) + n) * i32(HEAD_DIM)
        for mt in fx.range_constexpr(8):
            d4 = i32(mt * 16) + g * i32(4)
            for e in fx.range_constexpr(4):
                attn_lds[o_lds_off + d4 + i32(e)] = o_acc[qt][mt][e]
        if g == i32(0):
            ml_off = i32(lds_ml_base) + (wave * i32(TILE) + n) * i32(2)
            attn_lds[ml_off] = ms[qt]
            attn_lds[ml_off + i32(1)] = ls[qt]
        fx.barrier()

        for r_it in fx.range_constexpr(4):
            local_m = i32(r_it * WAVES) + wave
            m_idx = i32(qt * TILE) + local_m
            if m_idx < i32(M_Q):
                top, den, o0, o1 = _lds_merge_head(attn_lds, local_m, d0, TILE)
                qi = m_idx // i32(gqa)
                h_local = m_idx % i32(gqa)
                row = req * i32(q_width) + qi
                head = kvh * i32(gqa) + h_local
                if direct_store:
                    _write_gated_head(
                        bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                    )
                else:
                    if fx.const_expr(ragged_store):
                        slot = wid * i32(M_Q) + m_idx
                    else:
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
        if fx.const_expr(qt + 1 < n_q_tiles):
            fx.barrier()


@flyc.jit
def _attend_relbias_verify_splitkv(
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
    q_base,
    r_base,
    gate_base,
    sink_base,
    kv_view: kv.PagedKv,
    rel_proj_base,
    done_tag,
    done_tag_l1,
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
):
    """Shared-KV split-KV RelBias verify attention (``q_width > 1``) with parallel head-sliced split-KV merge.

    Zero-rearmed atomic arrival counters stay in ``ink_attn_cnt`` (64B-strided pair slots, reset to ``0``
    by the last arriver before phase exit), while pure monotonic CUDAGraph-safe completion tags live either
    in disjoint ``IodFlags`` regions or in 64B-strided slots inside ``ink_attn_flags`` (zero self-reset):
    - Pair ``done_tag`` (``sub_id=4``): ``INK_IOD_VERIFY_PAIR_BASE`` or ``ink_attn_flags``
    - L1 group ``done_tag_l1`` (``sub_id=5``): ``INK_IOD_VERIFY_L1_BASE`` or ``ink_attn_flags``
    """
    requests = rows // q_width
    M_Q = q_width * gqa
    max_merge_ctas = min(-(-M_Q // WAVES), MERGE_FAN)
    pair_done_cap = iod.INK_IOD_VERIFY_PAIR_CAP
    l1_done_stride = iod.INK_IOD_VERIFY_L1_STRIDE
    l1_done_cap = iod.INK_IOD_VERIFY_L1_CAP
    l1_done_span = min(MAX_GLOBAL_WORK, l1_done_cap) * l1_done_stride

    total_pairs = requests * Hkv
    force_hbm = bool(getattr(rt, "ink_attn_verify_hbm_flags", False))
    use_iod_pair = (
        bool(rtm.IOD_SYNC) and (not force_hbm) and (total_pairs <= pair_done_cap)
    )
    use_iod_l1 = (
        bool(rtm.IOD_SYNC) and (not force_hbm) and (MAX_GLOBAL_WORK <= l1_done_cap)
    )
    pair_cnt_base = MAX_GLOBAL_WORK if is_global else 0
    pair_flag_base, l1_flag_base = verify_flag_offsets(
        requests, Hkv, MAX_GLOBAL_WORK, is_global=is_global
    )

    if fx.const_expr(is_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        work0_valid = _rfl(bufs.ink_global_work.load(i32(7)))
        if work0_splits >= i32(0):
            use_worklist = (work0_splits > i32(0)) | (work0_valid == i32(2))
            work_offset = (work0_valid == i32(2)).select(i32(1), i32(0))
            total_u = use_worklist.select(
                (work0_valid == i32(2)).select(
                    _rfl(bufs.ink_global_work.load(i32(0))), i32(MAX_GLOBAL_WORK)
                ),
                i32(requests * Hkv),
            )
            for u in range(wid, total_u, ctx.workers):
                req = i32(0)
                kvh = i32(0)
                tok_start = i32(0)
                tok_end = i32(0)
                split_idx = i32(0)
                row_splits = i32(1)
                pair_base = i32(0)
                valid = i32(0)
                if use_worklist:
                    w_off = (work_offset + u) * i32(GLOBAL_WORK_STRIDE)
                    w0 = bufs.ink_global_work.vload(w_off, 4)
                    w1 = bufs.ink_global_work.vload(w_off + i32(4), 4)
                    req = _rfl(w0[0])
                    kvh = _rfl(w0[1])
                    tok_start = _rfl(w0[2])
                    tok_end = _rfl(w0[3])
                    split_idx = _rfl(w1[0])
                    row_splits = _rfl(w1[1])
                    pair_base = _rfl(w1[2])
                    valid = _rfl(w1[3])
                else:
                    req = _rfl(u // i32(Hkv))
                    kvh = _rfl(u % i32(Hkv))
                    max_p = i32(-1)
                    for qi in fx.range_constexpr(q_width):
                        p_q = _rfl(
                            bufs.ink_positions.load(req * i32(q_width) + i32(qi))
                        )
                        max_p = (p_q > max_p).select(p_q, max_p)
                    tok_end = max_p + i32(1)
                    valid = (max_p >= i32(0)).select(i32(1), i32(0))

                if valid != i32(0):
                    direct_store = row_splits == i32(1)
                    part_slot_base = pair_base + split_idx
                    _attend_span_verify_and_store(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        wave,
                        lane,
                        d0,
                        q_base,
                        r_base,
                        gate_base,
                        sink_base,
                        kv_view,
                        rel_proj_base,
                        req,
                        kvh,
                        tok_start,
                        tok_end,
                        part_slot_base,
                        i32(0),
                        direct_store,
                        q_width=q_width,
                        Hq=Hq,
                        gqa=gqa,
                        rel_extent=rel_extent,
                        window=window,
                        kv_splits=kv_splits,
                        scale_log2=scale_log2,
                        is_global=True,
                        ragged_store=True,
                        wait_gate_tag=wait_gate_tag,
                    )
                    if ~direct_store:
                        rk = req * i32(Hkv) + kvh
                        pair_cnt_idx = i32(pair_cnt_base) + rk * i32(VERIFY_FLAG_STRIDE)
                        if row_splits <= i32(32):
                            seen = tiled.arrive(
                                ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                            )
                            is_last = seen == (row_splits - i32(1))
                            if is_last:
                                if ctx.tid == i32(0):
                                    bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                                rtm.wait_stores()
                                if fx.const_expr(use_iod_pair):
                                    if ctx.tid == i32(0):
                                        IodFlags(
                                            rt.sync,
                                            iod.INK_IOD_VERIFY_PAIR_BASE,
                                            pair_done_cap,
                                        ).store(rk, done_tag)
                                else:
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_flags.store(
                                            (i32(pair_flag_base) + rk)
                                            * i32(VERIFY_FLAG_STRIDE),
                                            done_tag,
                                        )
                            n_merge = (row_splits < i32(max_merge_ctas)).select(
                                row_splits, i32(max_merge_ctas)
                            )
                            if split_idx < n_merge:
                                if ~is_last:
                                    if fx.const_expr(use_iod_pair):
                                        iod.poll_iod_one(
                                            ctx,
                                            rt,
                                            pages.control,
                                            iod.INK_IOD_VERIFY_PAIR_BASE,
                                            pair_done_cap,
                                            rk,
                                            done_tag,
                                        )
                                    else:
                                        iod.poll_hbm_one(
                                            ctx,
                                            rt,
                                            pages.control,
                                            bufs.ink_attn_flags,
                                            (i32(pair_flag_base) + rk)
                                            * i32(VERIFY_FLAG_STRIDE),
                                            done_tag,
                                        )
                                if (
                                    (i32(1) == i32(1))
                                    if fx.const_expr(
                                        bool(getattr(rt, "stop_on_timeout", False))
                                    )
                                    else (
                                        pages.control[rtm.WorkerWord.ABORTED] == i32(0)
                                    )
                                ):
                                    if fx.const_expr(wait_gate_tag is not None):
                                        _poll_gate_ready(
                                            ctx,
                                            rt,
                                            pages,
                                            i32(0),
                                            Hq,
                                            wait_gate_tag,
                                            single_head=False,
                                        )
                                    _merge_ragged_verify_slice(
                                        bufs,
                                        sink_base,
                                        gate_base,
                                        req,
                                        kvh,
                                        wave,
                                        lane,
                                        d0,
                                        pair_base,
                                        row_splits,
                                        i32(1),
                                        i32(0),
                                        split_idx,
                                        n_merge,
                                        q_width,
                                        Hq,
                                        gqa,
                                        True,
                                    )
                        else:
                            # 2-level parallel merge for row_splits > 32: up to max_merge_ctas per
                            # 16-split group merge L1 in parallel, then max_merge_ctas merge L2 in parallel.
                            grp = split_idx // i32(MERGE_FAN)
                            in_grp = split_idx % i32(MERGE_FAN)
                            g_wid = pair_base + grp * i32(MERGE_FAN)
                            rem = row_splits - grp * i32(MERGE_FAN)
                            grp_len = (rem < i32(MERGE_FAN)).select(rem, i32(MERGE_FAN))
                            num_groups = (row_splits + i32(MERGE_FAN - 1)) // i32(
                                MERGE_FAN
                            )
                            l2_dst_wid = i32(MAX_GLOBAL_WORK) + g_wid

                            last_len = row_splits - (num_groups - i32(1)) * i32(
                                MERGE_FAN
                            )
                            last_l1 = (last_len < i32(max_merge_ctas)).select(
                                last_len, i32(max_merge_ctas)
                            )
                            total_l1_arrivals = (num_groups - i32(1)) * i32(
                                max_merge_ctas
                            ) + last_l1
                            did_l1 = i32(0)
                            if grp_len == i32(1):
                                rtm.wait_stores()
                                fx.barrier()
                                for m_it in fx.range_constexpr(-(-M_Q // WAVES)):
                                    m_idx = i32(m_it * WAVES) + wave
                                    if m_idx < i32(M_Q):
                                        src_slot = g_wid * i32(M_Q) + m_idx
                                        dst_slot = l2_dst_wid * i32(M_Q) + m_idx
                                        pv = bufs.ink_attn_part.vload(
                                            src_slot * i32(HEAD_DIM) + d0, 2
                                        )
                                        bufs.ink_attn_part.vstore(
                                            dst_slot * i32(HEAD_DIM) + d0, pv, 2
                                        )
                                        if lane == i32(0):
                                            ml = bufs.ink_attn_ml.vload(
                                                src_slot * i32(2), 2
                                            )
                                            bufs.ink_attn_ml.vstore(
                                                dst_slot * i32(2), ml, 2
                                            )
                                did_l1 = i32(1)
                            else:
                                seen_g = tiled.arrive(
                                    ctx, pages.arg_idx, bufs.ink_attn_cnt, g_wid
                                )
                                is_last_g = seen_g == (grp_len - i32(1))
                                if is_last_g:
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_cnt.store(g_wid, i32(0))
                                    rtm.wait_stores()
                                    if fx.const_expr(use_iod_l1):
                                        if ctx.tid == i32(0):
                                            IodFlags(
                                                rt.sync,
                                                iod.INK_IOD_VERIFY_L1_BASE,
                                                l1_done_span,
                                            ).store(
                                                g_wid * i32(l1_done_stride), done_tag_l1
                                            )
                                    else:
                                        if ctx.tid == i32(0):
                                            bufs.ink_attn_flags.store(
                                                (i32(l1_flag_base) + g_wid)
                                                * i32(VERIFY_FLAG_STRIDE),
                                                done_tag_l1,
                                            )
                                n_l1 = (grp_len < i32(max_merge_ctas)).select(
                                    grp_len, i32(max_merge_ctas)
                                )
                                if in_grp < n_l1:
                                    if ~is_last_g:
                                        if fx.const_expr(use_iod_l1):
                                            iod.poll_iod_one(
                                                ctx,
                                                rt,
                                                pages.control,
                                                iod.INK_IOD_VERIFY_L1_BASE,
                                                l1_done_span,
                                                g_wid * i32(l1_done_stride),
                                                done_tag_l1,
                                            )
                                        else:
                                            iod.poll_hbm_one(
                                                ctx,
                                                rt,
                                                pages.control,
                                                bufs.ink_attn_flags,
                                                (i32(l1_flag_base) + g_wid)
                                                * i32(VERIFY_FLAG_STRIDE),
                                                done_tag_l1,
                                            )
                                    if (
                                        (i32(1) == i32(1))
                                        if fx.const_expr(
                                            bool(getattr(rt, "stop_on_timeout", False))
                                        )
                                        else (
                                            pages.control[rtm.WorkerWord.ABORTED]
                                            == i32(0)
                                        )
                                    ):
                                        _merge_ragged_verify_slice(
                                            bufs,
                                            sink_base,
                                            gate_base,
                                            req,
                                            kvh,
                                            wave,
                                            lane,
                                            d0,
                                            g_wid,
                                            grp_len,
                                            i32(1),
                                            l2_dst_wid,
                                            in_grp,
                                            n_l1,
                                            q_width,
                                            Hq,
                                            gqa,
                                            False,
                                        )
                                        did_l1 = i32(1)

                            if did_l1 != i32(0):
                                seen_l2 = tiled.arrive(
                                    ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                                )
                                is_last_l2 = seen_l2 == (total_l1_arrivals - i32(1))
                                if is_last_l2:
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                                    rtm.wait_stores()
                                    if fx.const_expr(use_iod_pair):
                                        if ctx.tid == i32(0):
                                            IodFlags(
                                                rt.sync,
                                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                                pair_done_cap,
                                            ).store(rk, done_tag)
                                    else:
                                        if ctx.tid == i32(0):
                                            bufs.ink_attn_flags.store(
                                                (i32(pair_flag_base) + rk)
                                                * i32(VERIFY_FLAG_STRIDE),
                                                done_tag,
                                            )
                                if split_idx < i32(max_merge_ctas):
                                    if ~is_last_l2:
                                        if fx.const_expr(use_iod_pair):
                                            iod.poll_iod_one(
                                                ctx,
                                                rt,
                                                pages.control,
                                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                                pair_done_cap,
                                                rk,
                                                done_tag,
                                            )
                                        else:
                                            iod.poll_hbm_one(
                                                ctx,
                                                rt,
                                                pages.control,
                                                bufs.ink_attn_flags,
                                                (i32(pair_flag_base) + rk)
                                                * i32(VERIFY_FLAG_STRIDE),
                                                done_tag,
                                            )
                                    if (
                                        (i32(1) == i32(1))
                                        if fx.const_expr(
                                            bool(getattr(rt, "stop_on_timeout", False))
                                        )
                                        else (
                                            pages.control[rtm.WorkerWord.ABORTED]
                                            == i32(0)
                                        )
                                    ):
                                        if fx.const_expr(wait_gate_tag is not None):
                                            _poll_gate_ready(
                                                ctx,
                                                rt,
                                                pages,
                                                i32(0),
                                                Hq,
                                                wait_gate_tag,
                                                single_head=False,
                                            )
                                        _merge_ragged_verify_slice(
                                            bufs,
                                            sink_base,
                                            gate_base,
                                            req,
                                            kvh,
                                            wave,
                                            lane,
                                            d0,
                                            i32(MAX_GLOBAL_WORK) + pair_base,
                                            num_groups,
                                            i32(MERGE_FAN),
                                            i32(0),
                                            split_idx,
                                            i32(max_merge_ctas),
                                            q_width,
                                            Hq,
                                            gqa,
                                            True,
                                        )
                    fx.barrier()
    else:
        total_units = requests * Hkv * kv_splits
        n_merge_const = min(kv_splits, max_merge_ctas)
        do_par = ctx.workers >= i32(total_units)
        for unit in range(wid, i32(total_units), ctx.workers):
            split = _rfl(unit % i32(kv_splits))
            rk = _rfl(unit // i32(kv_splits))
            req = _rfl(rk // i32(Hkv))
            kvh = _rfl(rk % i32(Hkv))

            max_pos = i32(-1)
            min_pos = i32(0x7FFFFFFF)
            for qi in fx.range_constexpr(q_width):
                p_q = _rfl(bufs.ink_positions.load(req * i32(q_width) + i32(qi)))
                is_live = p_q >= i32(0)
                max_pos = (is_live & (p_q > max_pos)).select(p_q, max_pos)
                min_pos = (is_live & (p_q < min_pos)).select(p_q, min_pos)
            any_live = max_pos >= i32(0)

            cand = min_pos - i32(window - 1)
            lo_0 = (any_live & (cand > i32(0))).select(cand, i32(0))
            limit = any_live.select(max_pos + i32(1), lo_0)

            # Page-aligned (16-token) interior split boundaries across kv_splits.
            first_page = lo_0 // i32(16)
            last_page_excl = (max_pos // i32(16)) + i32(1)
            n_pages = any_live.select(last_page_excl - first_page, i32(0))
            base_p = n_pages // i32(kv_splits)
            extra_p = n_pages - base_p * i32(kv_splits)
            is_extra = split < extra_p
            p_start = is_extra.select(
                split * (base_p + i32(1)), extra_p + split * base_p
            )
            p_cnt = is_extra.select(base_p + i32(1), base_p)
            raw_start = (first_page + p_start) * i32(16)
            raw_end = (first_page + p_start + p_cnt) * i32(16)
            tok_start = (raw_start > lo_0).select(raw_start, lo_0)
            tok_end = (raw_end < limit).select(raw_end, limit)
            tok_start = (tok_start > tok_end).select(tok_end, tok_start)

            _attend_span_verify_and_store(
                ctx,
                rt,
                pages,
                bufs,
                wave,
                lane,
                d0,
                q_base,
                r_base,
                gate_base,
                sink_base,
                kv_view,
                rel_proj_base,
                req,
                kvh,
                tok_start,
                tok_end,
                wid,
                split,
                i32(kv_splits) == i32(1),
                q_width=q_width,
                Hq=Hq,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                scale_log2=scale_log2,
                is_global=is_global,
                ragged_store=False,
                wait_gate_tag=wait_gate_tag,
            )
            fx.barrier()
            if fx.const_expr(kv_splits > 1):
                cnt_idx = rk * i32(VERIFY_FLAG_STRIDE)
                seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_attn_cnt, cnt_idx)
                is_last = seen == i32(kv_splits - 1)
                if is_last:
                    if ctx.tid == i32(0):
                        bufs.ink_attn_cnt.store(cnt_idx, i32(0))
                    rtm.wait_stores()
                    if fx.const_expr(use_iod_pair):
                        if do_par & (ctx.tid == i32(0)):
                            IodFlags(
                                rt.sync, iod.INK_IOD_VERIFY_PAIR_BASE, pair_done_cap
                            ).store(rk, done_tag)
                    else:
                        if do_par & (ctx.tid == i32(0)):
                            bufs.ink_attn_flags.store(
                                (i32(pair_flag_base) + rk) * i32(VERIFY_FLAG_STRIDE),
                                done_tag,
                            )
                do_merge = do_par.select(split < i32(n_merge_const), is_last)
                if do_merge:
                    if fx.const_expr(use_iod_pair):
                        if do_par & (~is_last):
                            iod.poll_iod_one(
                                ctx,
                                rt,
                                pages.control,
                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                pair_done_cap,
                                rk,
                                done_tag,
                            )
                    else:
                        if do_par & (~is_last):
                            iod.poll_hbm_one(
                                ctx,
                                rt,
                                pages.control,
                                bufs.ink_attn_flags,
                                (i32(pair_flag_base) + rk) * i32(VERIFY_FLAG_STRIDE),
                                done_tag,
                            )
                    if (
                        (i32(1) == i32(1))
                        if fx.const_expr(bool(getattr(rt, "stop_on_timeout", False)))
                        else (pages.control[rtm.WorkerWord.ABORTED] == i32(0))
                    ):
                        if fx.const_expr(wait_gate_tag is not None):
                            _poll_gate_ready(
                                ctx,
                                rt,
                                pages,
                                i32(0),
                                Hq,
                                wait_gate_tag,
                                single_head=False,
                            )
                        m_start = do_par.select(split * i32(WAVES) + wave, wave)
                        m_step = do_par.select(i32(n_merge_const * WAVES), i32(WAVES))
                        for m_idx in range(m_start, i32(M_Q), m_step):
                            qi = m_idx // i32(gqa)
                            h_local = m_idx % i32(gqa)
                            row_q = req * i32(q_width) + qi
                            head = kvh * i32(gqa) + h_local
                            slot_head = (row_q * i32(Hq) + head) * i32(kv_splits)
                            sink = mem.load(
                                sink_base,
                                row_q * i32(Hq) + head,
                                fx.Float32,
                                1,
                                mem.CachePolicy.AGENT,
                            )
                            g_raw = fx.Vector(
                                mem.load(
                                    gate_base,
                                    (row_q * i32(Hq) + head) * i32(HEAD_DIM) + d0,
                                    fx.BFloat16,
                                    2,
                                    mem.CachePolicy.AGENT,
                                )
                            )
                            top, den, o0, o1 = _merge_slot_range_for_head(
                                bufs,
                                slot_head,
                                i32(kv_splits),
                                i32(1),
                                d0,
                                chunk_size=8,
                                static_count=kv_splits,
                            )
                            _write_gated_head_loaded(
                                bufs, row_q, head, d0, top, den, o0, o1, sink, g_raw, Hq
                            )


@flyc.jit
def _attend_q1_mfma_tile_16(
    tile_j0,
    span_start,
    span_end,
    pos,
    wave,
    lane,
    n,
    g,
    qs,
    r_bf16,
    ks,
    vs,
    j_valid,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    rp_lds_ptr,
    rp_layout,
    m_old,
    l_old,
    o_acc,
    *,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
    all_valid: bool = False,
):
    """Process one 16-token KV tile for 1 request x 1 KV head x 6 valid Q rows in ONE 16-row MFMA tile."""
    scores = tiled.zeros4()
    for k in fx.range_constexpr(4):
        v_clean = (
            vs[k] if fx.const_expr(all_valid) else j_valid.select(vs[k], tiled.zeros8())
        )
        v_at = fx.get_scalar(fx.crd2idx((wave, i32(4 * k) + g, n, i32(0)), v_layout))
        _lds_write_bf16_8(v_lds_ptr, v_at, v_clean)
        k_clean = (
            ks[k] if fx.const_expr(all_valid) else j_valid.select(ks[k], tiled.zeros8())
        )
        scores = tiled.mma(k_clean, qs[k], scores)

    if fx.const_expr(with_relbias):
        dist_lo = pos - (tile_j0 + i32(15))
        d_rp = lane // i32(4)
        c4 = (lane % i32(4)) * i32(4)
        j0 = i32(12) - c4
        rp_w_at = fx.get_scalar(
            fx.crd2idx((wave, j0 // i32(8), d_rp, j0 % i32(8)), rp_layout)
        )
        rp_lds_view = fx.make_view(
            rp_lds_ptr, fx.make_layout((WAVES * 16 * D_REL,), (1,))
        )
        in_bounds = (dist_lo >= i32(0)) & (dist_lo + i32(16) <= i32(rel_extent))
        if in_bounds:
            rp4 = fx.Vector(
                mem.load(
                    rel_proj_base,
                    d_rp * i32(rel_extent) + dist_lo + c4,
                    fx.BFloat16,
                    4,
                    mem.CachePolicy.CACHED,
                )
            )
            rp_lds_view[rp_w_at + i32(0)] = rp4[3]
            rp_lds_view[rp_w_at + i32(1)] = rp4[2]
            rp_lds_view[rp_w_at + i32(2)] = rp4[1]
            rp_lds_view[rp_w_at + i32(3)] = rp4[0]
        else:
            for e in fx.range_constexpr(4):
                d_cur = dist_lo + c4 + i32(3 - e)
                d_ok = (d_cur >= i32(0)) & (d_cur < i32(rel_extent))
                d_safe = d_ok.select(d_cur, i32(0))
                val = d_ok.select(
                    mem.bf16_at(rel_proj_base, d_rp * i32(rel_extent) + d_safe),
                    f32(0.0),
                )
                rp_lds_view[rp_w_at + i32(e)] = val.to(fx.BFloat16)

        rp_tr_at = fx.get_scalar(
            fx.crd2idx(
                (
                    wave,
                    (n % i32(4)) // i32(2),
                    i32(4) * g + n // i32(4),
                    (n % i32(2)) * i32(4),
                ),
                rp_layout,
            )
        )
        rp_op = fx.Vector(
            fx.rocdl.ds_read_tr16_b64(
                fx.Vector.make_type(4, fx.BFloat16),
                fx.to_llvm_ptr(rp_lds_ptr + rp_tr_at),
            ).result
        ).bitcast(fx.Int16)
        bias_vec = fx.Vector(
            fx.rocdl.mfma_f32_16x16x16bf16_1k(
                T.f32x4, [rp_op, r_bf16, tiled.zeros4(), 0, 0, 0]
            )
        )
    else:
        bias_vec = tiled.zeros4()

    scs = []
    valids = []
    for e in fx.range_constexpr(4):
        if fx.const_expr(with_relbias):
            s_e = fm.fma(bias_vec[e], f32(act.LOG2E), scores[e] * f32(scale_log2))
        else:
            s_e = scores[e] * f32(scale_log2)
        if fx.const_expr(all_valid):
            scs.append(s_e)
        else:
            j_e = tile_j0 + g * i32(4) + i32(e)
            v_e = (j_e >= span_start) & (j_e < span_end)
            valids.append(v_e)
            scs.append(v_e.select(s_e, f32(NEG_LOG2)))

    m_blk = _fmax(_fmax(scs[0], scs[1]), _fmax(scs[2], scs[3]))
    m_blk = _fmax(m_blk, fx.shuffle_xor(m_blk, i32(16), i32(LANES)))
    m_blk = _fmax(m_blk, fx.shuffle_xor(m_blk, i32(32), i32(LANES)))

    has_prev = l_old > f32(0.0)
    m_new = has_prev.select(_fmax(m_old, m_blk), m_blk)
    alpha = has_prev.select(_exp2(m_old - m_new), f32(0.0))
    if fx.const_expr(all_valid):
        probs = [_exp2(scs[e] - m_new) for e in range(4)]
    else:
        probs = [valids[e].select(_exp2(scs[e] - m_new), f32(0.0)) for e in range(4)]
    p_sum = (probs[0] + probs[1]) + (probs[2] + probs[3])
    p_sum = p_sum + fx.shuffle_xor(p_sum, i32(16), i32(LANES))
    p_sum = p_sum + fx.shuffle_xor(p_sum, i32(32), i32(LANES))
    l_new = l_old * alpha + p_sum
    p_bf16 = (
        fx.Vector.from_elements(probs, dtype=fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int16)
    )

    new_o_acc = [None] * 8
    for mt in fx.range_constexpr(8):
        tr_at = fx.get_scalar(
            fx.crd2idx(
                (
                    wave,
                    i32(2 * mt) + n % i32(4) // i32(2),
                    i32(4) * g + n // i32(4),
                    (n % i32(2)) * i32(4),
                ),
                v_layout,
            )
        )
        v_op = fx.Vector(
            fx.rocdl.ds_read_tr16_b64(
                fx.Vector.make_type(4, fx.BFloat16), fx.to_llvm_ptr(v_lds_ptr + tr_at)
            ).result
        ).bitcast(fx.Int16)
        scaled = fx.Vector.from_elements(
            [o_acc[mt][e] * alpha for e in range(4)], dtype=fx.Float32
        )
        new_o_acc[mt] = fx.Vector(
            fx.rocdl.mfma_f32_16x16x16bf16_1k(T.f32x4, [v_op, p_bf16, scaled, 0, 0, 0])
        )
    return m_new, l_new, new_o_acc


@flyc.jit
def _attend_q1_mfma_general_range(
    span_start,
    span_end,
    pos,
    wave,
    lane,
    n,
    g,
    qs,
    r_bf16,
    kv_req: kv.KvReqView,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    rp_lds_ptr,
    rp_layout,
    m_acc,
    l_acc,
    o_acc,
    *,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
    dynamic_agent: bool,
):
    """Double-buffered 4-wave MFMA loop over arbitrary ``[span_start, span_end)``."""
    if span_start < span_end:
        base_j0 = (span_start // i32(16)) * i32(16)
        w_first = base_j0 + wave * i32(16)
        if w_first < span_end:
            n_w_tiles = (span_end - w_first + i32(63)) // i32(64)
            cur_k, cur_v, cur_valid = _load_kv_tile_verify(
                w_first, span_start, span_end, pos, n, g, kv_req, dynamic_agent
            )
            for step_i in range(i32(0), n_w_tiles):
                cur_j0 = w_first + step_i * i32(64)
                has_nxt = (step_i + i32(1)) < n_w_tiles
                nxt_k = cur_k
                nxt_v = cur_v
                nxt_valid = cur_valid
                if has_nxt:
                    nxt_k, nxt_v, nxt_valid = _load_kv_tile_verify(
                        cur_j0 + i32(64),
                        span_start,
                        span_end,
                        pos,
                        n,
                        g,
                        kv_req,
                        dynamic_agent,
                    )
                m_acc, l_acc, o_acc = _attend_q1_mfma_tile_16(
                    cur_j0,
                    span_start,
                    span_end,
                    pos,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    r_bf16,
                    cur_k,
                    cur_v,
                    cur_valid,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    rp_lds_ptr,
                    rp_layout,
                    m_acc,
                    l_acc,
                    o_acc,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    with_relbias=with_relbias,
                )
                cur_k, cur_v, cur_valid = nxt_k, nxt_v, nxt_valid
    return m_acc, l_acc, o_acc


@flyc.jit
def _attend_q1_mfma_range(
    span_start,
    span_end,
    pos,
    wave,
    lane,
    n,
    g,
    qs,
    r_bf16,
    kv_req: kv.KvReqView,
    rel_proj_base,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    rp_lds_ptr,
    rp_layout,
    m_acc,
    l_acc,
    o_acc,
    *,
    rel_extent: int,
    scale_log2: float,
    with_relbias: bool,
    dynamic_agent: bool,
):
    """Double-buffered 4-wave MFMA loop over ``[span_start, span_end)``.

    For far-context (``with_relbias=False, dynamic_agent=False``) with 128-token-aligned
    physical pages (``page_tokens >= 128 and page_tokens % 128 == 0``), hoists the
    ``req_to_token`` / page-table lookup to once per 128-token block via SMEM
    (``s_buffer_load_dword``, avoiding ``vmcnt(0)`` drains), runs a 2-half ping-pong
    software pipeline with zero per-token validity masking over full 128-token blocks,
    and delegates any leading/trailing partial blocks to the general loop.
    """
    page_tokens = kv_req.page_tokens
    if fx.const_expr(
        (not with_relbias)
        and (not dynamic_agent)
        and (page_tokens >= 128)
        and (page_tokens % 128 == 0)
    ):
        if span_start < span_end:
            full_start = ((span_start + i32(127)) // i32(128)) * i32(128)
            full_end = (span_end // i32(128)) * i32(128)
            has_full = full_start < full_end
            if has_full:
                sbuf_ptr = kv_req.make_sbuf_ptr()
                tok_stride_elems = kv_req.tok_stride_elems
                base_off_0 = (wave * i32(16) + n) * i32(tok_stride_elems) + g * i32(8)
                half_stride = i32(64 * tok_stride_elems)
                always_ok = i32(1) == i32(1)

                n_blocks = (full_end - full_start) // i32(128)
                blk0_in_page = (
                    i32(0)
                    if fx.const_expr(page_tokens == 128)
                    else (full_start % i32(page_tokens))
                )
                blk0_tidx = (
                    full_start
                    if fx.const_expr(kv_req.kv_direct)
                    else (full_start // i32(page_tokens))
                )
                pb0 = kv_req.resolve_raw(
                    kv_req.load_scalar(sbuf_ptr, blk0_tidx), blk0_in_page
                )
                k_pb, v_pb = kv_req.page_bases(pb0)
                off0 = (
                    base_off_0
                    if fx.const_expr(page_tokens == 128)
                    else (blk0_in_page * i32(tok_stride_elems) + base_off_0)
                )
                k0, v0 = _load_kv_half_16(k_pb, v_pb, off0, FAR_KV_POLICY)

                for b_idx in range(i32(0), n_blocks - i32(1)):
                    blk_j0 = full_start + b_idx * i32(128)
                    nxt_j0 = blk_j0 + i32(128)
                    nxt_in_page = (
                        i32(0)
                        if fx.const_expr(page_tokens == 128)
                        else (nxt_j0 % i32(page_tokens))
                    )
                    nxt_tidx = (
                        nxt_j0
                        if fx.const_expr(kv_req.kv_direct)
                        else (nxt_j0 // i32(page_tokens))
                    )
                    # Issue SMEM lookup for next 128-tok page + Half 1 KV loads on current page.
                    nxt_raw = kv_req.load_scalar(sbuf_ptr, nxt_tidx)
                    k1, v1 = _load_kv_half_16(
                        k_pb, v_pb, off0 + half_stride, FAR_KV_POLICY
                    )

                    m_acc, l_acc, o_acc = _attend_q1_mfma_tile_16(
                        blk_j0 + wave * i32(16),
                        span_start,
                        span_end,
                        pos,
                        wave,
                        lane,
                        n,
                        g,
                        qs,
                        r_bf16,
                        k0,
                        v0,
                        always_ok,
                        rel_proj_base,
                        attn_lds_bf16,
                        v_lds_ptr,
                        v_layout,
                        rp_lds_ptr,
                        rp_layout,
                        m_acc,
                        l_acc,
                        o_acc,
                        rel_extent=rel_extent,
                        scale_log2=scale_log2,
                        with_relbias=False,
                        all_valid=True,
                    )

                    nxt_k_pb, nxt_v_pb = kv_req.page_bases(
                        kv_req.resolve_raw(nxt_raw, nxt_in_page)
                    )
                    nxt_off0 = (
                        base_off_0
                        if fx.const_expr(page_tokens == 128)
                        else (nxt_in_page * i32(tok_stride_elems) + base_off_0)
                    )
                    k0, v0 = _load_kv_half_16(
                        nxt_k_pb, nxt_v_pb, nxt_off0, FAR_KV_POLICY
                    )

                    m_acc, l_acc, o_acc = _attend_q1_mfma_tile_16(
                        blk_j0 + i32(64) + wave * i32(16),
                        span_start,
                        span_end,
                        pos,
                        wave,
                        lane,
                        n,
                        g,
                        qs,
                        r_bf16,
                        k1,
                        v1,
                        always_ok,
                        rel_proj_base,
                        attn_lds_bf16,
                        v_lds_ptr,
                        v_layout,
                        rp_lds_ptr,
                        rp_layout,
                        m_acc,
                        l_acc,
                        o_acc,
                        rel_extent=rel_extent,
                        scale_log2=scale_log2,
                        with_relbias=False,
                        all_valid=True,
                    )
                    k_pb, v_pb, off0 = nxt_k_pb, nxt_v_pb, nxt_off0

                # Epilogue: final full 128-token block (Half 0 + Half 1).
                last_j0 = full_end - i32(128)
                k1, v1 = _load_kv_half_16(k_pb, v_pb, off0 + half_stride, FAR_KV_POLICY)
                m_acc, l_acc, o_acc = _attend_q1_mfma_tile_16(
                    last_j0 + wave * i32(16),
                    span_start,
                    span_end,
                    pos,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    r_bf16,
                    k0,
                    v0,
                    always_ok,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    rp_lds_ptr,
                    rp_layout,
                    m_acc,
                    l_acc,
                    o_acc,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    with_relbias=False,
                    all_valid=True,
                )
                m_acc, l_acc, o_acc = _attend_q1_mfma_tile_16(
                    last_j0 + i32(64) + wave * i32(16),
                    span_start,
                    span_end,
                    pos,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    r_bf16,
                    k1,
                    v1,
                    always_ok,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    rp_lds_ptr,
                    rp_layout,
                    m_acc,
                    l_acc,
                    o_acc,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    with_relbias=False,
                    all_valid=True,
                )

            # Single general loop covering leading/trailing partial blocks (or entire span if < 1 full block).
            seg0_lo, seg0_hi = span_start, has_full.select(full_start, span_end)
            seg1_lo, seg1_hi = has_full.select(full_end, span_end), span_end
            for seg in range(i32(0), i32(2)):
                s_lo = (seg == i32(0)).select(seg0_lo, seg1_lo)
                s_hi = (seg == i32(0)).select(seg0_hi, seg1_hi)
                m_acc, l_acc, o_acc = _attend_q1_mfma_general_range(
                    s_lo,
                    s_hi,
                    pos,
                    wave,
                    lane,
                    n,
                    g,
                    qs,
                    r_bf16,
                    kv_req,
                    rel_proj_base,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    rp_lds_ptr,
                    rp_layout,
                    m_acc,
                    l_acc,
                    o_acc,
                    rel_extent=rel_extent,
                    scale_log2=scale_log2,
                    with_relbias=False,
                    dynamic_agent=False,
                )
        return m_acc, l_acc, o_acc

    return _attend_q1_mfma_general_range(
        span_start,
        span_end,
        pos,
        wave,
        lane,
        n,
        g,
        qs,
        r_bf16,
        kv_req,
        rel_proj_base,
        attn_lds_bf16,
        v_lds_ptr,
        v_layout,
        rp_lds_ptr,
        rp_layout,
        m_acc,
        l_acc,
        o_acc,
        rel_extent=rel_extent,
        scale_log2=scale_log2,
        with_relbias=with_relbias,
        dynamic_agent=dynamic_agent,
    )


@flyc.jit
def _attend_span_q1_mfma(
    wave,
    lane,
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
    ctx=None,
    rt=None,
    pages=None,
    kv_tag=None,
    q_mask=None,
    r_mask=None,
    kv_mask=None,
    qkvrs_groups: int = 0,
):
    """Drop-in replacement for ``_attend_span`` using ONE 16-row MFMA tile for ``gqa=6`` heads (``rows >= 4`` ``q=1``)."""
    n, g = lane % i32(TILE), lane // i32(TILE)
    m_ok = n < i32(gqa)
    h_safe = m_ok.select(n, i32(0))
    head_m = kvh * i32(gqa) + h_safe

    if fx.const_expr(has_far_context):
        far_raw = pos - i32(rel_extent - 1)
        far_cut = (far_raw > i32(0)).select((far_raw // i32(16)) * i32(16), i32(0))
        far_end = (far_cut < tok_start).select(tok_start, far_cut)
        far_end = (far_end > tok_end).select(tok_end, far_end)
    else:
        far_end = tok_start

    if fx.const_expr(kv_tag is not None):
        has_fresh = (tok_start <= pos) & (pos < tok_end)
        if fx.const_expr(has_far_context):
            defer_kv = has_fresh & (tok_start < far_end)
            init_mask = (has_fresh & (~defer_kv)).select(
                q_mask | r_mask | kv_mask, q_mask | r_mask
            )
        else:
            defer_kv = i32(0) != i32(0)
            init_mask = has_fresh.select(q_mask | r_mask | kv_mask, q_mask | r_mask)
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

    lds_f32_count = attn_lds_count(gqa, 1, q1_mfma=True)
    v_lds_ptr = fx.recast_iter(
        fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16),
        attn_lds.ptr,
    )
    attn_lds_bf16 = fx.make_view(v_lds_ptr, fx.make_layout((lds_f32_count * 2,), (1,)))
    v_layout = fx.make_layout((WAVES, 16, 16, 8), (2048, 128, 8, 1))
    rp_lds_ptr = v_lds_ptr + i32(WAVES * 16 * HEAD_DIM)
    rp_layout = fx.make_layout((WAVES, 2, 16, 8), (256, 128, 8, 1))

    q_row_off = (row * i32(Hq) + head_m) * i32(HEAD_DIM) + g * i32(8)
    qs = [
        fx.Vector(
            mem.load(
                q_base, q_row_off + i32(k * 32), fx.BFloat16, 8, mem.CachePolicy.AGENT
            )
        )
        for k in range(4)
    ]
    r_off = (row * i32(Hq) + head_m) * i32(D_REL) + g * i32(4)
    r_bf16 = (
        fx.Vector(mem.load(r_base, r_off, fx.Float32, 4, mem.CachePolicy.AGENT))
        .to(fx.BFloat16)
        .bitcast(fx.Int16)
    )
    fx.rocdl.sched_barrier(0)

    m_acc, l_acc = f32(NEG_LOG2), f32(0.0)
    o_acc = [tiled.zeros4() for _ in range(8)]

    if tok_start < tok_end:
        kv_req = kv_view.req_view(req, kvh)
        if fx.const_expr(has_far_context):
            m_acc, l_acc, o_acc = _attend_q1_mfma_range(
                tok_start,
                far_end,
                pos,
                wave,
                lane,
                n,
                g,
                qs,
                r_bf16,
                kv_req,
                rel_proj_base,
                attn_lds_bf16,
                v_lds_ptr,
                v_layout,
                rp_lds_ptr,
                rp_layout,
                m_acc,
                l_acc,
                o_acc,
                rel_extent=rel_extent,
                scale_log2=scale_log2,
                with_relbias=False,
                dynamic_agent=False,
            )
            if fx.const_expr(kv_tag is not None):  # noqa: SIM102
                if defer_kv:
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

        m_acc, l_acc, o_acc = _attend_q1_mfma_range(
            far_end,
            tok_end,
            pos,
            wave,
            lane,
            n,
            g,
            qs,
            r_bf16,
            kv_req,
            rel_proj_base,
            attn_lds_bf16,
            v_lds_ptr,
            v_layout,
            rp_lds_ptr,
            rp_layout,
            m_acc,
            l_acc,
            o_acc,
            rel_extent=rel_extent,
            scale_log2=scale_log2,
            with_relbias=True,
            dynamic_agent=True,
        )

    fx.barrier()
    lds_ml_base = WAVES * gqa * HEAD_DIM
    if m_ok:
        o_lds_off = (wave * i32(gqa) + n) * i32(HEAD_DIM)
        for mt in fx.range_constexpr(8):
            d4 = i32(mt * 16) + g * i32(4)
            for e in fx.range_constexpr(4):
                attn_lds[o_lds_off + d4 + i32(e)] = o_acc[mt][e]
        if g == i32(0):
            ml_off = i32(lds_ml_base) + (wave * i32(gqa) + n) * i32(2)
            attn_lds[ml_off] = m_acc
            attn_lds[ml_off + i32(1)] = l_acc
    fx.barrier()
