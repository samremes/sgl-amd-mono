# SPDX-License-Identifier: Apache-2.0
"""Column-sliced Block Attention Residuals (+ fused ShortConv, commit, and RMSNorm) for Inkling-2-Small.

Runs on ``NA = hidden // 128`` CTAs (``wid in 0 .. NA - 1``; e.g. ``36`` CTAs at
``H = 4608``, ``4`` CTAs at ``H = 512``), leaving all remaining CUs
(``wid >= NA``) completely idle and free for weight preloading.

Key Inkling-2-Small semantics:
- ``attn_res_normalize_values = True``: unweighted RMSNorm (``eps = 1e-6``) on
  both keys and values across ``M <= 9`` sources (``[block_states[0..N_b-1]; partial]``),
  scaled dot-product ``H**-0.5``, FP32 queries.
- Single-read 1-query (``pre`` local, ``post`` MLP, ``final``) and 3-query
  ``(Q, K, V)`` (``pre`` global) variants in one pass over the ``M <= 9`` sources.
- Exact block-boundary commit between attention and MLP: when ``commit_block``
  (``layer % block_size == 0``), writes ``block_residual`` into
  ``block_states[slot]`` and sets ``partial = attn_out``; otherwise
  ``partial = block_residual + attn_out``.
- Optional inline W=4 static ShortConv (``attn_sconv`` / ``mlp_sconv``) via
  ``sconv.static_short_conv_vec8`` with zero extra global memory passes, and
  fused output RMSNorm (``INPUT_NORM`` / ``POST_ATTN_NORM`` / ``FINAL_NORM``).
- Uses ``iod.py`` IOD-local monotonic flags (``INK_IOD_AR_PART_BASE``,
  ``INK_IOD_AR_MSQ_BASE``, ``INK_IOD_X_READY_BASE``) and ``ink_ar_fmb``
  for reduction payloads and single-XCD L2 cohort joins.
"""

from __future__ import annotations

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import math as fm
from flydsl.expr.typing import T

from ... import runtime_core as rtm
from ...blocks import exchange, mem
from ...blocks.dpp import row_sum2_dpp, row_sum4_dpp
from ...blocks.primitives import LANES, THREADS, WAVES
from ...runtime_iod import IodFlags
from ...spec import Buffer, DType, Page, Scope
from . import iod, sconv

COLS = 128

MAX_NA = iod.INK_MAX_AR_CTAS  # 72 CTAs -> supports H up to 9216
ROW_BLOCK = 32
MAX_ROW_BLOCKS = 8
MAX_ROWS = ROW_BLOCK * MAX_ROW_BLOCKS  # 256
MAX_SLOTS = 8
MAX_NS = MAX_SLOTS + 1  # 9 sources (8 completed blocks + 1 running partial)
MAX_Q = 3

FSTRIDE = 16  # 64-byte spacing for single-XCD L2 cohort flags and spatial group completion flags
FLG_SLOTS = 2  # ping-pong flag slots for multi-block single-XCD L2 cohort joins
MAX_PART_ROW_WORDS = (
    72  # 36 (sq + 3Q dots) + 36 (8 hist-partial + 28 hist-hist Gram cross-dots)
)

# Single-XCD row-cohort 1-join Gram AttnRes geometry (up to 8 XCDs x 3 cohorts x 9 CTAs = 216 CTAs, 0 LDS)
XCD_COHORT_XCDS = 8
XCD_COHORT_NC = 9
XCD_COHORT_CTAS = XCD_COHORT_XCDS * XCD_COHORT_NC  # 72 == MAX_NA == iod.INK_MAX_AR_CTAS
XCD_MAX_K = 3
XCD_MAX_CTAS = XCD_COHORT_CTAS * XCD_MAX_K  # 216

# IOD AR_PART/AR_MSQ regions are 576 words each; at stride 4 (keeping AR_MSQ strictly even and
# disjoint from odd INK_IOD_VERIFY_L1_BASE), they hold up to 576 // 4 = 144 CTAs across G <= 4 groups.
MAX_SPATIAL_CTAS = (iod.INK_IOD_AR_MSQ_BASE - iod.INK_IOD_AR_PART_BASE) // 4  # 144

# Fixed reduction payload + single-XCD L2 / spatial done flag layout in ink_ar_fmb (sized for ROW_BLOCK = 32)
FLG_PART = 0
FLG_DONE = FLG_PART + FLG_SLOTS * XCD_MAX_CTAS * FSTRIDE
PAY_PART = FLG_DONE + XCD_MAX_CTAS * FSTRIDE
PAY_MSQ = PAY_PART + MAX_NA * ROW_BLOCK * MAX_PART_ROW_WORDS
AR_FMB_WORDS = ((PAY_MSQ + MAX_SPATIAL_CTAS * ROW_BLOCK * 4 + 3) // 4) * 4

AR_FMB_NAME = "ink_ar_fmb"
AR_LDS_NAME = "ink_ar_lds"

# LDS word offsets (total 1712 i32 words = 6.6875 KiB)
RED_OFF = 4  # up to 1612 words (4..1615) for (sq, dot) partial reduction (fits 32 * 9 * 4 = 1152)
OUT_RRMS_OFF = 1616  # up to 32 * 3 = 96 words (1616..1711) for output rrms
AR_LDS_WORDS = 1712

# Single-pass q > 1 verify ShortConv LDS staging inside ink_ar_lds (disjoint from Join #1 RED_OFF)
# x_bf16: 16 rows x 4 packed i32 words x 16 lane16 = 1024 words at [4..1027] (0 bank conflicts)
# s1, s2: reqs_per_tile x (16 if F32 else 8) words x 16 lane16 + 16 dummy words at [1028..1555]
VERIFY_LDS_X_OFF = 4
VERIFY_LDS_S_OFF = VERIFY_LDS_X_OFF + 1024

# Single-XCD row-cohort 1-join Gram AttnRes constants defined above (XCD_COHORT_*)

X_READY_SUB = {"pre": 0, "post": 1, "final": 2}


def _i(x) -> fx.Int32:
    return fx.Int32(x)


def _f(x) -> fx.Float32:
    return fx.Float32(x)


def _add(a, b):
    return a + b


def _rcp(x: fx.Float32) -> fx.Float32:
    return fx.Float32(fx.rocdl.rcp(T.f32, x.ir_value()))


def _rsq(x: fx.Float32) -> fx.Float32:
    return fx.Float32(fx.rocdl.rsq(T.f32, x.ir_value()))


def _dot8(a: fx.Vector, b: fx.Vector) -> fx.Float32:
    s0 = a[0] * b[0]
    s1 = a[1] * b[1]
    s0 = fm.fma(a[2], b[2], s0)
    s1 = fm.fma(a[3], b[3], s1)
    s0 = fm.fma(a[4], b[4], s0)
    s1 = fm.fma(a[5], b[5], s1)
    s0 = fm.fma(a[6], b[6], s0)
    s1 = fm.fma(a[7], b[7], s1)
    return s0 + s1


def _bf16_pairs(v_bf16: fx.Vector) -> list[fx.Vector]:
    """Unpack an 8-element BF16 vector (16 bytes) into 4 packed ``vec2<bf16>`` pairs for ``v_dot2_f32_bf16``."""
    words = fx.Vector(v_bf16).bitcast(fx.Int32)
    return [
        fx.Vector.from_elements([words[i]], fx.Int32).bitcast(fx.BFloat16)
        for i in range(4)
    ]


def _select_bf16_vec8(cond, a: fx.Vector, b: fx.Vector) -> fx.Vector:
    wa = fx.Vector(a).bitcast(fx.Int32)
    wb = fx.Vector(b).bitcast(fx.Int32)
    return fx.Vector.from_elements(
        [cond.select(wa[i], wb[i]) for i in range(4)], dtype=fx.Int32
    ).bitcast(fx.BFloat16)


def _dot8_bf16(a_pairs: list[fx.Vector], b_pairs: list[fx.Vector]) -> fx.Float32:
    """Exact 8-element BF16 dot product into FP32 in 4 ``v_dot2_f32_bf16`` instructions."""
    acc = _f(0.0)
    for i in range(4):
        acc = fx.Float32(
            fx.rocdl.fdot2_f32_bf16(
                T.f32,
                a_pairs[i].ir_value(),
                b_pairs[i].ir_value(),
                acc.ir_value(),
                clamp=False,
            ).result
        )
    return acc


def _vec8_fma(acc: fx.Vector, x: fx.Vector, s: fx.Float32) -> fx.Vector:
    return fx.Vector.from_elements(
        [fm.fma(x[e], s, acc[e]) for e in range(8)], dtype=fx.Float32
    )


def _bcast_row16(
    val: fx.Float32, src_idx: int, lane: fx.Int32, rows: int
) -> fx.Float32:
    """Broadcast lane ``src_idx`` within each 16-lane row group (SGPR readlane for B=1, ds_bpermute for B>1)."""
    if rows == 1:
        return mem.readlane(val, src_idx)
    bperm_addr = ((lane & _i(-16)) + _i(src_idx)) * _i(4)
    return fx.Int32(
        fx.rocdl.ds_bpermute(
            T.i32, bperm_addr.ir_value(), val.bitcast(fx.Int32).ir_value()
        )
    ).bitcast(fx.Float32)


def _ir_bool(cond):
    return cond.ir_value() if hasattr(cond, "ir_value") else cond


def _scf_if_void(cond, true_fn) -> None:
    """Emit a wave-uniform side-effect-only ``scf.IfOp``."""
    op = scf.IfOp(_ir_bool(cond), [], has_else=False)
    with ir.InsertionPoint(op.then_block):
        true_fn()
        scf.YieldOp([])


def _u64(addr: fx.Int64) -> fx.Int64:
    lo = mem.readfirstlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)))
    hi = mem.readfirstlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _ubase(accessor, offset_elems: int = 0) -> fx.Int64:
    return _u64(accessor.address(_i(offset_elems)))


def _zeros_f32_4() -> fx.Vector:
    return fx.Vector.from_elements([_f(0.0)] * 4, dtype=fx.Float32)


def _zeros_bf16_8() -> fx.Vector:
    return fx.Vector.from_elements([_i(0)] * 4, dtype=fx.Int32).bitcast(fx.BFloat16)


def _zeros_f32_8() -> fx.Vector:
    return fx.Vector.from_elements([_f(0.0)] * 8, dtype=fx.Float32)


def _select_vec8(cond, a: fx.Vector, b: fx.Vector) -> fx.Vector:
    return fx.Vector.from_elements(
        [cond.select(a[e], b[e]) for e in range(8)], dtype=fx.Float32
    )


def _load_f32_8(base: fx.Int64, offset: fx.Int32, extent: int) -> fx.Vector:
    lo = mem.load(base, offset, fx.Float32, 4, mem.CachePolicy.CACHED, extent=extent)
    hi = mem.load(
        base, offset + _i(4), fx.Float32, 4, mem.CachePolicy.CACHED, extent=extent
    )
    return fx.Vector.from_elements(
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]], dtype=fx.Float32
    )


def _scf_if_vecs(cond, count: int, vec_len: int, elem_dtype, true_fn, false_fn):
    """Emit a wave-uniform ``scf.IfOp`` yielding ``count`` vectors without tracing both branches upfront."""
    vec_ty = ir.VectorType.get([vec_len], elem_dtype.ir_type)
    op = scf.IfOp(_ir_bool(cond), [vec_ty] * count, has_else=True)
    with ir.InsertionPoint(op.then_block):
        t_vals = true_fn()
        if len(t_vals) != count:
            raise ValueError(
                f"true_fn returned {len(t_vals)} vectors, expected {count}"
            )
        scf.YieldOp([v.ir_value() for v in t_vals])
    with ir.InsertionPoint(op.else_block):
        f_vals = false_fn()
        if len(f_vals) != count:
            raise ValueError(
                f"false_fn returned {len(f_vals)} vectors, expected {count}"
            )
        scf.YieldOp([v.ir_value() for v in f_vals])
    return [fx.Vector(r) for r in op.results]


def _choose_groups(na: int, unit_tasks: int, max_groups: int = 8) -> int:
    limit = min(na, max_groups, THREADS // unit_tasks)
    for g in range(limit, 0, -1):
        if na % g == 0:
            return g
    return 1


def ar_fmb_buffer() -> Buffer:
    return Buffer(AR_FMB_NAME, DType.I32, Scope.DEVICE, AR_FMB_WORDS)


def ar_lds_page() -> Page:
    return Page(AR_LDS_NAME, DType.I32, AR_LDS_WORDS)


def x_ready_tag(step, site, kind: str) -> fx.Int32:
    """Monotonic IOD handoff tag matching the ``INK_IOD_X_READY_BASE`` store for ``kind``."""
    return iod.iod_step_pos_tag(step, site, sub_id=X_READY_SUB[kind])


def _verify_1pass_tile_rows(q: int, sconv_state_f32: bool) -> int:
    """Whole-request tile row count ``<= 16`` fitting inside ``ink_ar_lds`` below ``OUT_RRMS_OFF``."""
    if q <= 1:
        return 0
    max_reqs = min(16 // q, 2 if sconv_state_f32 else 4)
    return max_reqs * q


def _can_verify_1pass(rows: int, q: int, sconv_state_f32: bool) -> bool:
    """Whether single-pass verify ShortConv fits in ``ink_ar_lds`` below ``OUT_RRMS_OFF`` without splitting a request."""
    if q <= 1 or rows <= 0 or rows % q != 0:
        return False
    tile_rows = _verify_1pass_tile_rows(q, sconv_state_f32)
    if tile_rows <= 0:
        return False
    reqs_per_tile = (rows // q) if rows <= tile_rows else (tile_rows // q)
    s_words = (reqs_per_tile * (16 if sconv_state_f32 else 8) + 1) * 16
    return VERIFY_LDS_S_OFF + s_words <= OUT_RRMS_OFF


def xcd9_cohorts(rows: int) -> int:
    """Active XCD cohorts for single-XCD 1-join Gram AttnRes (4 for ``rows == 4``, else 8)."""
    return 4 if rows == 4 else XCD_COHORT_XCDS


def xcd9_ctas(rows: int) -> int:
    """Total active CTAs for single-XCD 1-join Gram AttnRes (36 for ``rows == 4``, else 72)."""
    return xcd9_cohorts(rows) * XCD_COHORT_NC


def use_xcd9_gram(
    *,
    rows: int,
    hidden: int,
    q: int = 1,
    num_queries: int = 1,
    allow_xcd_gram: bool = True,
) -> bool:
    """Whether single-XCD 1-join Gram AttnRes is active (0 LDS, 0 Join #2):
    4x9=36 CTAs for ``rows == 4`` and 8x9=72 CTAs (x up to 3 spatial cohorts = 216 CTAs) for ``rows in 8..256``."""
    cohorts = xcd9_cohorts(rows)
    return (
        bool(allow_xcd_gram and rtm.IOD_SYNC)
        and q == 1
        and num_queries in (1, 3)
        and cohorts <= rows <= MAX_ROWS
        and (rows % cohorts) == 0
        and (hidden % XCD_COHORT_NC) == 0
        and (hidden // XCD_COHORT_NC) == 512
    )


def x_ready_count(
    *,
    rows: int,
    hidden: int,
    q: int = 1,
    num_queries: int = 1,
    is_l0_peer: bool = False,
    allow_xcd_gram: bool = True,
) -> int:
    """Number of ``INK_IOD_X_READY_BASE`` slots signaled by AttnRes (36 for ``xcd4x9``, 72 for ``xcd8x9``, else ``hidden // 128``)."""
    if not is_l0_peer and use_xcd9_gram(
        rows=rows,
        hidden=hidden,
        q=q,
        num_queries=num_queries,
        allow_xcd_gram=allow_xcd_gram,
    ):
        return xcd9_ctas(rows)
    return hidden // COLS


# ---------------------------------------------------------------------------
# Internal IOD lockstep join & spatial completion helpers
# ---------------------------------------------------------------------------
# Keep INK_IOD_AR_PART_BASE [0..575] and INK_IOD_AR_MSQ_BASE [576..1151] strictly
# disjoint so a fast CTA entering Join #2 can never overwrite a slow CTA's Join #1
# flag before its poll finishes. At total_ctas <= 36 stride 16 (64 B/slot) fits
# 36 * 16 = 576 words; <= 72 uses stride 8; <= 144 (G <= 4 x 36 CTAs) uses stride 4
# (all even offsets, strictly disjoint from odd INK_IOD_VERIFY_L1_BASE = 577 + 2*k).
_IOD_AR_REGION = iod.INK_IOD_AR_MSQ_BASE - iod.INK_IOD_AR_PART_BASE


def _iod_ar_stride(total_ctas: int) -> int:
    if total_ctas * 16 <= _IOD_AR_REGION:
        return 16
    if total_ctas * 8 <= _IOD_AR_REGION:
        return 8
    assert total_ctas * 4 <= _IOD_AR_REGION, (
        f"total_ctas={total_ctas} exceeds IOD AR region"
    )
    return 4


def _ar_join_tag(step, site, sub_id: int, blk: int | fx.Int32 = 0) -> fx.Int32:
    """Monotonic non-zero i32 join tag unique across step (16b), site.position (< 128), sub_id (< 4), and round (< 32)."""
    pos = mem.readfirstlane(fx.Int32(site.position))
    st = mem.readfirstlane(fx.Int32(step)) & fx.Int32(0xFFFF)
    b = mem.readfirstlane(fx.Int32(blk))
    return fx.Int32(0x40000000) | (
        st * fx.Int32(16384) + pos * fx.Int32(128) + fx.Int32(sub_id * 32) + b
    )


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 plain Python trace helpers (zero runtime `if`, only `.select`)
# ---------------------------------------------------------------------------


def _gram_layout(slots: int, part_stride: int):
    """Per-row ``PAY_PART`` layout packing ``(sq, dot)`` and strictly upper-triangular Gram cross-dots.

    Places ``hp_lo`` (``<hist[0..3], partial>``) and the first two ``hh`` chunks immediately after
    ``(sq, dot)`` (16B-aligned), so for ``1Q, slots=8, rows=1`` every ``M <= 5`` (``nb <= 4``)
    source fits inside a single 128-byte cache line (floats ``0..31``).
    """
    ns = slots + 1
    cross_off = ((ns * part_stride + 3) // 4) * 4
    hp_lo_off = cross_off
    cur = cross_off + 4

    hh_pairs = [(m, n) for n in range(1, slots) for m in range(n)]
    raw_chunks = [hh_pairs[i : i + 4] for i in range(0, len(hh_pairs), 4)]
    n_lo = min(2, len(raw_chunks))

    hh_lo_chunks = []
    for ch in raw_chunks[:n_lo]:
        hh_lo_chunks.append((cur, ch))
        cur += 4

    hp_hi_off = None
    if slots > 4:
        hp_hi_off = cur
        cur += 4

    hh_hi_chunks = []
    for ch in raw_chunks[n_lo:]:
        hh_hi_chunks.append((cur, ch))
        cur += 4

    return cur, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks


def _part_row_words(slots: int, part_stride: int, use_gram: bool) -> int:
    if use_gram:
        return _gram_layout(slots, part_stride)[0]
    return (slots + 1) * part_stride


def _cta_part_stride(na: int, rows: int, row_words: int, g_groups: int = 1) -> int:
    """Per-CTA float stride in ``PAY_PART``: 128B-aligned (32 floats) when it fits to eliminate write false sharing."""
    raw = rows * row_words
    padded = ((raw + 31) // 32) * 32
    max_words = PAY_MSQ - PAY_PART
    return padded if g_groups * na * padded <= max_words else raw


def _cta_msq_stride(na: int, rows: int, msq_stride: int, g_groups: int = 1) -> int:
    """Per-CTA float stride in ``PAY_MSQ``: 128B-aligned (32 floats) when it fits to eliminate write false sharing."""
    raw = max(
        rows * msq_stride, 4 if (rows <= 4 and msq_stride == 1) else rows * msq_stride
    )
    padded = ((raw + 31) // 32) * 32
    max_words = MAX_SPATIAL_CTAS * ROW_BLOCK * 4
    return padded if g_groups * na * padded <= max_words else raw


def _apply_sconv_fma(
    dl_f32: fx.Vector,
    s0: list,
    s1: list,
    s2: list,
    w0: list,
    w1: list,
    w2: list,
    w3: list,
    sconv_state_base: fx.Int64,
    st_off_eff: fx.Int32,
    state_total: int,
    state_elem,
    *,
    channels: int = 0,
    max_slots: int = 0,
    col: fx.Int32 | None = None,
    active=None,
    track_slot: fx.Int32 | None = None,
    time_first: bool = False,
    slot_zero_guard: bool = False,
) -> fx.Vector:
    inv_sqrt5 = _f(sconv.INV_SQRT5)
    out = []
    for e in range(8):
        xe = dl_f32[e]
        acc = fm.fma(s0[e], w0[e], xe)
        acc = fm.fma(s1[e], w1[e], acc)
        acc = fm.fma(s2[e], w2[e], acc)
        acc = fm.fma(xe, w3[e], acc)
        out.append(acc * inv_sqrt5)
    sconv.store_sconv_state_vec8(
        sconv_state_base,
        st_off_eff,
        s1,
        s2,
        dl_f32,
        state_total,
        channels=channels,
        max_slots=max_slots,
        col=col,
        active=active,
        track_slot=track_slot,
        state_elem=state_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        policy=mem.CachePolicy.AGENT,
    )
    return fx.Vector.from_elements(out, dtype=fx.Float32)


def _store_aux_tap(
    tap_base: fx.Int64,
    tap_write,
    tap_slot: fx.Int32,
    tap_total: int,
    val_bf16: fx.Vector,
    row_idx: fx.Int32,
    col: fx.Int32,
    active,
    *,
    rows: int,
    hidden: int,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
) -> None:
    if aux_tap_packed:
        off = (row_idx * _i(aux_tap_count) + tap_slot) * _i(hidden) + col
    else:
        off = (tap_slot * _i(rows) + row_idx) * _i(hidden) + col
    at_tap = (active & tap_write).select(off, _i(tap_total))
    mem.store(
        tap_base,
        at_tap,
        val_bf16,
        fx.BFloat16,
        8,
        mem.CachePolicy.AGENT,
        extent=tap_total,
    )


def _load_stage1_queries(
    query_base: fx.Int64,
    col: fx.Int32,
    nb: fx.Int32,
    bypass_attnres,
    *,
    hidden: int,
    num_queries: int,
    col_live=None,
) -> list[fx.Vector]:
    q_total = num_queries * hidden
    q_ok = (~bypass_attnres) & (nb > _i(0))
    if col_live is not None:
        q_ok = col_live & q_ok
    return [
        _load_f32_8(
            query_base, q_ok.select(_i(qq * hidden) + col, _i(q_total)), q_total
        )
        for qq in range(num_queries)
    ]


def _load_norm_vecs(
    norm_base: fx.Int64,
    col: fx.Int32,
    *,
    hidden: int,
    num_queries: int,
    col_live=None,
) -> list[fx.Vector]:
    q_total = num_queries * hidden
    out = []
    for qq in range(num_queries):
        n_off = (
            col_live.select(_i(qq * hidden) + col, _i(q_total))
            if col_live is not None
            else (_i(qq * hidden) + col)
        )
        out.append(
            mem.load(
                norm_base, n_off, fx.BFloat16, 8, mem.CachePolicy.CACHED, extent=q_total
            ).to(fx.Float32)
        )
    return out


@flyc.jit
def _fmb_signal_done(
    fmb_base: fx.Int64,
    flg_word: fx.Int32,
    tag: fx.Int32,
    tid: fx.Int32,
    *,
    single_wave: bool = False,
) -> None:
    if fx.const_expr(single_wave):
        if mem.readfirstlane(fx.Int32(tid)) < _i(LANES):
            rtm.wait_stores()
            if tid == _i(0):
                addr = fmb_base + fx.Int64(flg_word) * fx.Int64(4)
                p = fx.inttoptr(
                    fx.PointerType.get(
                        fx.Int32.ir_type,
                        address_space=fx.AddressSpace.Global,
                        alignment=4,
                    ),
                    addr,
                )
                fx.generic_store(
                    p, tag, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT
                )
    else:
        rtm.wait_stores()
        fx.barrier()
        if tid == _i(0):
            addr = fmb_base + fx.Int64(flg_word) * fx.Int64(4)
            p = fx.inttoptr(
                fx.PointerType.get(
                    fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
                ),
                addr,
            )
            fx.generic_store(p, tag, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT)


@flyc.jit
def _fmb_poll_done(
    ctx,
    rt,
    ctrl_words,
    fmb_base: fx.Int64,
    base_word: fx.Int32,
    count: fx.Int32,
    stride: int,
    tag: fx.Int32,
    *,
    single_wave: bool = False,
) -> None:
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < _i(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)))
    )
    if do_wait:
        lane = fx.Int32(ctx.tid) % _i(LANES)
        valid = lane < count
        safe_off = base_word + valid.select(lane * _i(stride), _i(0))
        poll_addr = fmb_base + fx.Int64(safe_off) * fx.Int64(4)
        p_poll = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            ),
            poll_addr,
        )
        start = rtm.realtime()
        timed_out = _i(0)
        ready = _i(0)
        while (ready == _i(0)) & (timed_out == _i(0)):
            seen = fx.generic_load(
                p_poll, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT
            )
            behind = fx.Int64(
                fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
            )
            ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                timed_out = _i(1)
        if timed_out != _i(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                ctrl_words,
                rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                stop_on_timeout=stop_on_timeout,
            )
    if fx.const_expr(not single_wave):
        fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def _poll_iod_group(
    ctx,
    rt,
    ctrl_words,
    base_word: int,
    total_words: int,
    start_idx: fx.Int32,
    count: int,
    stride: int,
    tag: fx.Int32,
) -> None:
    """Wave-0 parallel poll across ``count`` strided ``IodFlags`` slots starting at ``start_idx``."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < _i(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)))
    )
    if do_wait:
        iod_f = IodFlags(rt.sync, base_word, total_words)
        lane = fx.Int32(ctx.tid) % _i(LANES)
        start = rtm.realtime()
        timed_out = _i(0)
        if fx.const_expr(count <= LANES):
            valid = lane < _i(count)
            safe_off = valid.select((start_idx + lane) * _i(stride), _i(0))
            ready = _i(0)
            while (ready == _i(0)) & (timed_out == _i(0)):
                seen = iod_f.load(safe_off)
                behind = fx.Int64(
                    fx.rocdl.ballot(T.i64, _ir_bool(valid & (seen != tag)))
                )
                ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
                if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                    timed_out = _i(1)
        else:
            for chunk in fx.range_constexpr(0, count, LANES):
                idx = _i(chunk) + lane
                valid = idx < _i(count)
                safe_off = valid.select((start_idx + idx) * _i(stride), _i(0))
                ready = _i(0)
                while (ready == _i(0)) & (timed_out == _i(0)):
                    seen = iod_f.load(safe_off)
                    behind = fx.Int64(
                        fx.rocdl.ballot(T.i64, _ir_bool(valid & (seen != tag)))
                    )
                    ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
                    if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                        timed_out = _i(1)
        if timed_out != _i(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                ctrl_words,
                rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                stop_on_timeout=stop_on_timeout,
            )
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def _group_iod_join(
    ctx,
    rt,
    ctrl_words,
    base: int,
    na: int,
    g_max: int,
    ar_stride: int,
    grp: fx.Int32,
    col_cta: fx.Int32,
    tag: fx.Int32,
    tid: fx.Int32,
    *,
    single_wave: bool,
    barrier_after: bool = True,
) -> None:
    if fx.const_expr(g_max == 1):
        iod.signal_iod(
            rt.sync,
            base,
            na * ar_stride,
            col_cta * _i(ar_stride),
            tag,
            tid,
            single_wave=single_wave,
        )
        iod.poll_iod_range(
            ctx, rt, ctrl_words, base, na, ar_stride, tag, barrier_after=barrier_after
        )
    else:
        slot = (grp * _i(na) + col_cta) * _i(ar_stride)
        iod.signal_iod(
            rt.sync, base, g_max * na * ar_stride, slot, tag, tid, single_wave=False
        )
        _poll_iod_group(
            ctx,
            rt,
            ctrl_words,
            base,
            g_max * na * ar_stride,
            grp * _i(na),
            na,
            ar_stride,
            tag,
        )


@flyc.jit
def _spatial_signal_x_ready(
    ctx,
    rt,
    ctrl_words,
    fmb_buf,
    step,
    site,
    sub_id: int,
    na: int,
    g_max: int,
    g_active: fx.Int32,
    grp: fx.Int32,
    col_cta: fx.Int32,
    tid: fx.Int32,
    *,
    single_wave: bool,
    na_xready: int | None = None,
) -> None:
    x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
    xr_count = na if na_xready is None else na_xready
    if fx.const_expr(g_max > 1):
        fmb_base = _ubase(fmb_buf)
        if grp > _i(0):
            _fmb_signal_done(
                fmb_base,
                _i(FLG_DONE) + (col_cta * _i(g_max) + grp) * _i(FSTRIDE),
                x_tag,
                tid,
            )
        else:
            if g_active > _i(1):
                _fmb_poll_done(
                    ctx,
                    rt,
                    ctrl_words,
                    fmb_base,
                    _i(FLG_DONE) + (col_cta * _i(g_max) + _i(1)) * _i(FSTRIDE),
                    g_active - _i(1),
                    FSTRIDE,
                    x_tag,
                )
            if fx.const_expr(xr_count == na):
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_X_READY_BASE,
                    xr_count * 4,
                    col_cta * _i(4),
                    x_tag,
                    tid,
                    single_wave=False,
                )
            else:
                mult = xr_count // na
                rtm.wait_stores()
                fx.barrier()
                if tid == _i(0):
                    iod_f = IodFlags(rt.sync, iod.INK_IOD_X_READY_BASE, xr_count * 4)
                    for j in fx.range_constexpr(mult):
                        iod_f.store((col_cta * _i(mult) + _i(j)) * _i(4), x_tag)
    else:
        if fx.const_expr(xr_count == na):
            iod.signal_iod(
                rt.sync,
                iod.INK_IOD_X_READY_BASE,
                xr_count * 4,
                col_cta * _i(4),
                x_tag,
                tid,
                single_wave=single_wave,
            )
        else:
            mult = xr_count // na
            if fx.const_expr(single_wave):
                if mem.readfirstlane(fx.Int32(tid)) < _i(LANES):
                    rtm.wait_stores()
                    if tid == _i(0):
                        iod_f = IodFlags(
                            rt.sync, iod.INK_IOD_X_READY_BASE, xr_count * 4
                        )
                        for j in fx.range_constexpr(mult):
                            iod_f.store((col_cta * _i(mult) + _i(j)) * _i(4), x_tag)
            else:
                rtm.wait_stores()
                fx.barrier()
                if tid == _i(0):
                    iod_f = IodFlags(rt.sync, iod.INK_IOD_X_READY_BASE, xr_count * 4)
                    for j in fx.range_constexpr(mult):
                        iod_f.store((col_cta * _i(mult) + _i(j)) * _i(4), x_tag)


def _load_stage1_tile_inputs(
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    safe_r: fx.Int32,
    slot_idx: fx.Int32,
    col: fx.Int32,
    active_col,
    sc_active,
    state_active,
    nb_before: fx.Int32,
    *,
    rows: int,
    hidden: int,
    slots: int,
    slot_extent: int,
    with_delta: bool,
    with_sconv: bool,
    sconv_slots: int,
    state_elem,
    sconv_time_first: bool,
    sconv_slot_zero_guard: bool,
    sconv_track_base: fx.Int64 | None = None,
    delta_peer=None,
):
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    slot_id = track_slot = None
    if with_sconv:
        slot_id = mem.load(
            sconv_slot_base,
            slot_idx,
            fx.Int32,
            1,
            mem.CachePolicy.CACHED,
            extent=slot_extent,
        )
        if sconv_track_base is not None:
            track_slot = mem.load(
                sconv_track_base,
                slot_idx,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=slot_extent,
            )
    old_bf16 = mem.load(
        partial_base,
        active_col.select(safe_r * _i(hidden) + col, _i(row_total)),
        fx.BFloat16,
        8,
        mem.CachePolicy.AGENT,
        extent=row_total,
    )
    raw_hist_bf16 = [
        mem.load(
            blocks_base,
            (active_col & (_i(s) < nb_before)).select(
                (safe_r * _i(slots) + _i(s)) * _i(hidden) + col, _i(hist_total)
            ),
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=hist_total,
        )
        for s in range(slots)
    ]
    dl_bf16 = None
    if with_delta and delta_peer is None:
        dl_bf16 = mem.load(
            delta_base,
            sc_active.select(safe_r * _i(hidden) + col, _i(row_total)),
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=row_total,
        )
    s0 = s1 = s2 = st_off_eff = state_total = None
    if with_sconv:
        s0, s1, s2, st_off_eff, state_total = sconv.load_sconv_state_vec8(
            sconv_state_base,
            slot_id,
            col,
            hidden,
            sconv_slots,
            state_active,
            state_elem=state_elem,
            time_first=sconv_time_first,
            slot_zero_guard=sconv_slot_zero_guard,
            policy=mem.CachePolicy.AGENT,
        )
    return (
        old_bf16,
        raw_hist_bf16,
        dl_bf16,
        track_slot,
        s0,
        s1,
        s2,
        st_off_eff,
        state_total,
    )


def _commit_blocks_and_hist(
    blocks_base: fx.Int64,
    old_bf16: fx.Vector,
    raw_hist_bf16: list[fx.Vector],
    safe_r: fx.Int32,
    col: fx.Int32,
    active_col,
    commit_block,
    commit_slot: fx.Int32,
    *,
    rows: int,
    slots: int,
    hidden: int,
    with_delta: bool,
) -> list[fx.Vector]:
    if not with_delta:
        return raw_hist_bf16
    hist_total = rows * slots * hidden
    at_b_wr = (active_col & commit_block).select(
        (safe_r * _i(slots) + commit_slot) * _i(hidden) + col, _i(hist_total)
    )
    mem.store(
        blocks_base,
        at_b_wr,
        old_bf16,
        fx.BFloat16,
        8,
        mem.CachePolicy.AGENT,
        extent=hist_total,
    )
    return [
        _select_bf16_vec8(
            commit_block & (_i(s) == commit_slot), old_bf16, raw_hist_bf16[s]
        )
        for s in range(slots)
    ]


def _finish_partial_and_store(
    partial_base: fx.Int64,
    old_f32: fx.Vector,
    dl_f32: fx.Vector,
    safe_r: fx.Int32,
    col: fx.Int32,
    sc_active,
    commit_block,
    has_delta,
    *,
    rows: int,
    hidden: int,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
) -> fx.Vector:
    row_total = rows * hidden
    partial_f32 = fx.Vector.from_elements(
        [
            commit_block.select(
                dl_f32[e], has_delta.select(old_f32[e] + dl_f32[e], old_f32[e])
            )
            for e in range(8)
        ],
        dtype=fx.Float32,
    )
    partial_bf16 = partial_f32.to(fx.BFloat16)
    mem.store(
        partial_base,
        sc_active.select(safe_r * _i(hidden) + col, _i(row_total)),
        partial_bf16,
        fx.BFloat16,
        8,
        mem.CachePolicy.AGENT,
        extent=row_total,
    )
    if tap_base is not None and not post_norm_tap:
        _store_aux_tap(
            tap_base,
            tap_write,
            tap_slot,
            tap_total,
            partial_bf16,
            safe_r,
            col,
            sc_active,
            rows=rows,
            hidden=hidden,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
        )
    return partial_bf16


def _gram_softmax_and_mix(
    sources: list[fx.Vector],
    sq_tot: fx.Float32,
    dt_tots: list[fx.Float32],
    lane16: fx.Int32,
    nb: fx.Int32,
    bypass_attnres,
    slots: int,
    num_queries: int,
    hidden: int,
    eps: float,
    *,
    bf16_tiles: bool = False,
):
    ns = slots + 1
    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    sq_all = [mem.readlane(sq_tot, s) for s in range(ns)]
    w_by_q = [
        [mem.readlane(eff_ws[qq], s) for s in range(ns)] for qq in range(num_queries)
    ]
    mixed = _mix_from_weights(
        sources, w_by_q, slots, num_queries, bypass_attnres, bf16_tiles=bf16_tiles
    )
    return mixed, sq_all, w_by_q


def _group_sum2(a0: fx.Float32, a1: fx.Float32, lanes_per_row: int) -> list[fx.Float32]:
    r0, r1 = row_sum2_dpp(a0, a1)
    if lanes_per_row == 32:
        return [
            mem.readlane(r0, 0) + mem.readlane(r0, 16),
            mem.readlane(r1, 0) + mem.readlane(r1, 16),
        ]
    return [
        (mem.readlane(r0, 0) + mem.readlane(r0, 16))
        + (mem.readlane(r0, 32) + mem.readlane(r0, 48)),
        (mem.readlane(r1, 0) + mem.readlane(r1, 16))
        + (mem.readlane(r1, 32) + mem.readlane(r1, 48)),
    ]


def _group_sum4(
    a0: fx.Float32, a1: fx.Float32, a2: fx.Float32, a3: fx.Float32, lanes_per_row: int
) -> list[fx.Float32]:
    rs = row_sum4_dpp(a0, a1, a2, a3)
    if lanes_per_row == 32:
        return [mem.readlane(v, 0) + mem.readlane(v, 16) for v in rs]
    return [
        (mem.readlane(v, 0) + mem.readlane(v, 16))
        + (mem.readlane(v, 32) + mem.readlane(v, 48))
        for v in rs
    ]


def _emit_part_entry(
    pay_part_base: fx.Int64,
    cta_base: fx.Int32,
    lane_ok,
    part_lim: int,
    s: int,
    sv: fx.Vector,
    sv_pairs: list[fx.Vector],
    q_vecs: list[fx.Vector],
    part_stride: int,
    num_queries: int,
    *,
    lanes_per_row: int = 16,
    col_live=None,
) -> None:
    sq_l = _dot8_bf16(sv_pairs, sv_pairs)
    dts_l = [_dot8(sv, q_vecs[qq]) for qq in range(num_queries)]
    if col_live is not None:
        sq_l = col_live.select(sq_l, _f(0.0))
        dts_l = [col_live.select(d, _f(0.0)) for d in dts_l]
    if num_queries == 1:
        vals = (
            _group_sum2(sq_l, dts_l[0], lanes_per_row)
            if lanes_per_row != 16
            else row_sum2_dpp(sq_l, dts_l[0])
        )
    else:
        vals = (
            _group_sum4(sq_l, dts_l[0], dts_l[1], dts_l[2], lanes_per_row)
            if lanes_per_row != 16
            else row_sum4_dpp(sq_l, dts_l[0], dts_l[1], dts_l[2])
        )
    at_part = lane_ok.select(cta_base + _i(s * part_stride), _i(part_lim))
    mem.store(
        pay_part_base,
        at_part,
        fx.Vector.from_elements(vals, fx.Float32),
        fx.Float32,
        part_stride,
        mem.CachePolicy.AGENT,
        extent=part_lim,
    )


def _emit_gram_chunk(
    pay_part_base: fx.Int64,
    cta_base: fx.Int32,
    lane_ok,
    part_lim: int,
    chunk_off: int,
    raw_d: list[fx.Float32],
    conds: list,
    *,
    lanes_per_row: int = 16,
    col_live=None,
) -> None:
    if col_live is not None:
        raw_d = [col_live.select(d, _f(0.0)) for d in raw_d]
    while len(raw_d) < 4:
        raw_d.append(_f(0.0))
    red = (
        _group_sum4(raw_d[0], raw_d[1], raw_d[2], raw_d[3], lanes_per_row)
        if lanes_per_row != 16
        else row_sum4_dpp(raw_d[0], raw_d[1], raw_d[2], raw_d[3])
    )
    elems = [cond.select(red[idx], _f(0.0)) for idx, cond in enumerate(conds)]
    while len(elems) < 4:
        elems.append(_f(0.0))
    mem.store(
        pay_part_base,
        lane_ok.select(cta_base + _i(chunk_off), _i(part_lim)),
        fx.Vector.from_elements(elems, fx.Float32),
        fx.Float32,
        4,
        mem.CachePolicy.AGENT,
        extent=part_lim,
    )


def _emit_gram_hh(
    pay_part_base: fx.Int64,
    cta_base: fx.Int32,
    lane_ok,
    part_lim: int,
    nb: fx.Int32,
    hist_pairs: list[list[fx.Vector]],
    slots: int,
    part_stride: int,
    *,
    lanes_per_row: int = 16,
    col_live=None,
) -> None:
    _, _, _, hh_lo_chunks, hh_hi_chunks = _gram_layout(slots, part_stride)
    for chunk_off, pairs in hh_lo_chunks + hh_hi_chunks:
        min_n = min(n for _, n in pairs)
        _scf_if_void(
            _i(min_n) < nb,
            lambda co=chunk_off, ps=pairs: _emit_gram_chunk(
                pay_part_base,
                cta_base,
                lane_ok,
                part_lim,
                co,
                [_dot8_bf16(hist_pairs[m], hist_pairs[n]) for m, n in ps],
                [_i(n) < nb for _, n in ps],
                lanes_per_row=lanes_per_row,
                col_live=col_live,
            ),
        )


def _emit_gram_hp(
    pay_part_base: fx.Int64,
    cta_base: fx.Int32,
    lane_ok,
    part_lim: int,
    nb: fx.Int32,
    hist_pairs: list[list[fx.Vector]],
    partial_pairs: list[fx.Vector],
    slots: int,
    part_stride: int,
    *,
    lanes_per_row: int = 16,
    col_live=None,
) -> None:
    _, hp_lo_off, hp_hi_off, _, _ = _gram_layout(slots, part_stride)
    ms_lo = list(range(min(4, slots)))
    _scf_if_void(
        _i(0) < nb,
        lambda: _emit_gram_chunk(
            pay_part_base,
            cta_base,
            lane_ok,
            part_lim,
            hp_lo_off,
            [_dot8_bf16(hist_pairs[m], partial_pairs) for m in ms_lo],
            [_i(m) < nb for m in ms_lo],
            lanes_per_row=lanes_per_row,
            col_live=col_live,
        ),
    )
    if hp_hi_off is not None:
        ms_hi = list(range(4, slots))
        _scf_if_void(
            _i(4) < nb,
            lambda: _emit_gram_chunk(
                pay_part_base,
                cta_base,
                lane_ok,
                part_lim,
                hp_hi_off,
                [_dot8_bf16(hist_pairs[m], partial_pairs) for m in ms_hi],
                [_i(m) < nb for m in ms_hi],
                lanes_per_row=lanes_per_row,
                col_live=col_live,
            ),
        )


def _store_msq_entry(
    pay_msq_base: fx.Int64,
    at_msq: fx.Int32,
    mixed: list[fx.Vector],
    num_queries: int,
    msq_stride: int,
    msq_lim: int,
) -> None:
    msq_vals = [
        mem.row_reduce(_dot8(mixed[qq], mixed[qq]), _add) for qq in range(num_queries)
    ]
    if num_queries == 1:
        mem.store(
            pay_msq_base,
            at_msq,
            msq_vals[0],
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )
    else:
        msq_vals.append(_f(0.0))
        mem.store(
            pay_msq_base,
            at_msq,
            fx.Vector.from_elements(msq_vals, fx.Float32),
            fx.Float32,
            4,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )


def _accum_part_slice(
    pay_part_base: fx.Int64,
    g: fx.Int32,
    rr: fx.Int32,
    src_i: fx.Int32,
    s_per_g: int,
    row_words: int,
    part_stride: int,
    cta_pstride: int,
    num_queries: int,
):
    s_batch = min(s_per_g, 12)
    sq_acc = _f(0.0)
    dt_acc = [_f(0.0) for _ in range(num_queries)]
    intra = rr * _i(row_words) + src_i * _i(part_stride)
    for b0 in range(0, s_per_g, s_batch):
        cur_b = min(s_batch, s_per_g - b0)
        loads = [
            mem.load(
                pay_part_base,
                (g * _i(s_per_g) + _i(b0 + k)) * _i(cta_pstride) + intra,
                fx.Float32,
                part_stride,
                mem.CachePolicy.AGENT,
            )
            for k in range(cur_b)
        ]
        for k in range(cur_b):
            sq_acc = sq_acc + loads[k][0]
            for qq in range(num_queries):
                dt_acc[qq] = dt_acc[qq] + loads[k][1 + qq]
    return sq_acc, dt_acc


@flyc.jit
def _reduce_part_to_lds(
    lds,
    tid: fx.Int32,
    pay_part_base: fx.Int64,
    nb: fx.Int32,
    na: int,
    rows: int,
    slots: int,
    num_queries: int,
    part_stride: int,
    row_words: int,
    cta_pstride: int,
    g_part: int,
    nq_tot: int,
) -> None:
    ns = slots + 1
    s_per_g = na // g_part
    n_tasks = g_part * rows * ns
    for task_base in fx.range_constexpr(0, n_tasks, THREADS):
        task = _i(task_base) + tid
        if task < _i(n_tasks):
            g = task // _i(rows * ns)
            rem = task % _i(rows * ns)
            rr = rem // _i(ns)
            src_i = rem % _i(ns)
            src_live = (src_i < nb) | (src_i == _i(slots))
            sq_acc = _f(0.0)
            dt_acc = [_f(0.0) for _ in range(num_queries)]
            if src_live:
                sq_val, dt_vals = _accum_part_slice(
                    pay_part_base,
                    g,
                    rr,
                    src_i,
                    s_per_g,
                    row_words,
                    part_stride,
                    cta_pstride,
                    num_queries,
                )
                sq_acc = sq_val
                for qq in fx.range_constexpr(num_queries):
                    dt_acc[qq] = dt_vals[qq]
            dst_idx = (
                _i(RED_OFF) + g * _i(nq_tot) + (rr * _i(ns) + src_i) * _i(part_stride)
            )
            lds[dst_idx] = sq_acc.bitcast(fx.Int32)
            for qq in fx.range_constexpr(num_queries):
                lds[dst_idx + _i(1 + qq)] = dt_acc[qq].bitcast(fx.Int32)
    fx.barrier()


def _wave_reduce_msq_entry(
    pay_msq_base: fx.Int64,
    rr: fx.Int32,
    lane: fx.Int32,
    na: int,
    msq_stride: int,
    cta_mstride: int,
    msq_lim: int,
    num_queries: int,
):
    """Wave-level reduction of ``pay_msq[0..na-1, rr]`` across CTA-disjoint 128B-aligned slices."""
    intra = rr * _i(msq_stride)
    acc = [_f(0.0) for _ in range(num_queries)]
    for c0 in range(0, na, LANES):
        w_idx = _i(c0) + lane
        w_ok = w_idx < _i(na)
        off = w_ok.select(w_idx * _i(cta_mstride) + intra, _i(msq_lim))
        v = mem.load(
            pay_msq_base,
            off,
            fx.Float32,
            msq_stride,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )
        if num_queries == 1:
            acc[0] = acc[0] + v
        else:
            for qq in range(num_queries):
                acc[qq] = acc[qq] + v[qq]
    return [mem.wave_sum(acc[qq]) for qq in range(num_queries)]


@flyc.jit
def _reduce_msq_to_lds(
    pay_msq_base: fx.Int64,
    lds,
    wave: fx.Int32,
    lane: fx.Int32,
    na: int,
    rows: int,
    msq_stride: int,
    cta_mstride: int,
    msq_lim: int,
    num_queries: int,
    hidden: int,
    eps: float,
    dst_off: int,
) -> None:
    inv_hidden = _f(1.0 / hidden)
    for rr_base in fx.range_constexpr(0, rows, WAVES):
        rr = _i(rr_base) + wave
        if rr < _i(rows):
            tots = _wave_reduce_msq_entry(
                pay_msq_base,
                rr,
                lane,
                na,
                msq_stride,
                cta_mstride,
                msq_lim,
                num_queries,
            )
            if lane == _i(0):
                for qq in fx.range_constexpr(num_queries):
                    lds[_i(dst_off) + rr * _i(num_queries) + _i(qq)] = _rsq(
                        tots[qq] * inv_hidden + _f(eps)
                    ).bitcast(fx.Int32)
    fx.barrier()


def _issue_part_slice(
    pay_part_base: fx.Int64,
    row_off: fx.Int32,
    lane: fx.Int32,
    nb: fx.Int32,
    na_or_nc: int,
    slots: int,
    part_stride: int,
    cta_pstride: int,
    part_lim: int,
):
    ns = slots + 1
    g_w0 = _choose_groups(na_or_nc, ns, max_groups=LANES // ns)
    s_per_g = na_or_nc // g_w0
    g = lane // _i(ns)
    src_i = lane % _i(ns)
    lane_ok = (lane < _i(g_w0 * ns)) & ((src_i < nb) | (src_i == _i(slots)))
    intra = row_off + src_i * _i(part_stride)
    loads = [
        mem.load(
            pay_part_base,
            lane_ok.select(
                (g * _i(s_per_g) + _i(k)) * _i(cta_pstride) + intra, _i(part_lim)
            ),
            fx.Float32,
            part_stride,
            mem.CachePolicy.AGENT,
            extent=part_lim,
        )
        for k in range(s_per_g)
    ]
    return loads, g_w0


def _bperm_tree_reduce(
    sq_acc: fx.Float32, dt_acc: list[fx.Float32], lane: fx.Int32, g_w0: int, ns: int
):
    def _bperm_add(val: fx.Float32, p_addr: fx.Int32, p_ok) -> fx.Float32:
        peer = fx.Int32(
            fx.rocdl.ds_bpermute(
                T.i32, p_addr.ir_value(), val.bitcast(fx.Int32).ir_value()
            )
        ).bitcast(fx.Float32)
        return p_ok.select(val + peer, val)

    active_g = g_w0
    while active_g > 1:
        half = (active_g + 1) // 2
        partner = lane + _i(half * ns)
        p_ok = partner < _i(active_g * ns)
        p_addr = fx.min(partner, _i(LANES - 1)) * _i(4)
        sq_acc = _bperm_add(sq_acc, p_addr, p_ok)
        for qq in range(len(dt_acc)):
            dt_acc[qq] = _bperm_add(dt_acc[qq], p_addr, p_ok)
        active_g = half
    return sq_acc, dt_acc


def _finish_part_row(loads, lane: fx.Int32, g_w0: int, slots: int, num_queries: int):
    ns = slots + 1
    sq_acc = loads[0][0]
    dt_acc = [loads[0][1 + qq] for qq in range(num_queries)]
    for k in range(1, len(loads)):
        sq_acc = sq_acc + loads[k][0]
        for qq in range(num_queries):
            dt_acc[qq] = dt_acc[qq] + loads[k][1 + qq]
    return _bperm_tree_reduce(sq_acc, dt_acc, lane, g_w0, ns)


def _wave0_reduce_part_row0(
    pay_part_base: fx.Int64,
    lane: fx.Int32,
    nb: fx.Int32,
    na: int,
    slots: int,
    num_queries: int,
    part_stride: int,
    cta_pstride: int,
):
    """Zero-LDS, zero-barrier Wave-0 reduction of ``pay_part`` for ``rows == 1`` into lanes ``0..ns-1``."""
    ns = slots + 1
    g_w0 = _choose_groups(na, ns, max_groups=LANES // ns)
    s_per_g = na // g_w0
    part_lim = na * cta_pstride
    if s_per_g <= 12:
        loads, _ = _issue_part_slice(
            pay_part_base,
            _i(0),
            lane,
            nb,
            na,
            slots,
            part_stride,
            cta_pstride,
            part_lim,
        )
        return _finish_part_row(loads, lane, g_w0, slots, num_queries)

    g = lane // _i(ns)
    src_i = lane % _i(ns)
    lane_ok = (lane < _i(g_w0 * ns)) & ((src_i < nb) | (src_i == _i(slots)))
    intra = src_i * _i(part_stride)
    sq_acc = _f(0.0)
    dt_acc = [_f(0.0) for _ in range(num_queries)]
    for b0 in range(0, s_per_g, 12):
        cur_b = min(12, s_per_g - b0)
        loads = [
            mem.load(
                pay_part_base,
                lane_ok.select(
                    (g * _i(s_per_g) + _i(b0 + k)) * _i(cta_pstride) + intra,
                    _i(part_lim),
                ),
                fx.Float32,
                part_stride,
                mem.CachePolicy.AGENT,
                extent=part_lim,
            )
            for k in range(cur_b)
        ]
        for k in range(cur_b):
            sq_acc = sq_acc + loads[k][0]
            for qq in range(num_queries):
                dt_acc[qq] = dt_acc[qq] + loads[k][1 + qq]
    return _bperm_tree_reduce(sq_acc, dt_acc, lane, g_w0, ns)


def _softmax_eff_weights(
    sq_tot: fx.Float32,
    dt_tots: list[fx.Float32],
    lane16: fx.Int32,
    nb: fx.Int32,
    slots: int,
    num_queries: int,
    hidden: int,
    eps: float,
) -> list[fx.Float32]:
    """Run 16-lane DPP softmax on per-lane ``(sq_tot, dt_tots)`` and return per-query ``eff_w_lane = alpha * rrms``."""
    valid_src = (lane16 < nb) | (lane16 == _i(slots))
    rrms_lane = valid_src.select(_rsq(sq_tot * _f(1.0 / hidden) + _f(eps)), _f(0.0))
    rrms_scale = rrms_lane * _f(hidden**-0.5)
    eff_ws = []
    for qq in range(num_queries):
        score = valid_src.select(dt_tots[qq] * rrms_scale, _f(-math.inf))
        m = mem.row_reduce(score, fx.max)
        ex = valid_src.select(
            fm.exp(valid_src.select(score - m, _f(0.0)), fastmath="afn"), _f(0.0)
        )
        den = mem.row_reduce(ex, _add)
        eff_ws.append(valid_src.select(ex * _rcp(den) * rrms_lane, _f(0.0)))
    return eff_ws


def _mix_from_weights(
    sources: list[fx.Vector],
    w_by_q: list[list[fx.Float32]],
    slots: int,
    num_queries: int,
    bypass_attnres,
    *,
    bf16_tiles: bool = False,
) -> list[fx.Vector]:
    partial_f32 = sources[slots].to(fx.Float32) if bf16_tiles else sources[slots]
    mixed = [partial_f32 * w_by_q[qq][slots] for qq in range(num_queries)]
    for s in range(slots):
        src_f32 = sources[s].to(fx.Float32) if bf16_tiles else sources[s]
        for qq in range(num_queries):
            mixed[qq] = _vec8_fma(mixed[qq], src_f32, w_by_q[qq][s])
    return [
        _select_vec8(bypass_attnres, partial_f32, mixed[qq])
        for qq in range(num_queries)
    ]


def _read_lds_part_totals(
    lds,
    rr: fx.Int32,
    lane16: fx.Int32,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
):
    ns = slots + 1
    part_stride = 2 if num_queries == 1 else 4
    src_clamped = fx.min(lane16, _i(ns - 1))
    pair_off = (rr * _i(ns) + src_clamped) * _i(part_stride)
    sq_tot = _f(0.0)
    dt_tots = [_f(0.0) for _ in range(num_queries)]
    for g in range(g_part):
        base_g = _i(RED_OFF + g * nq_tot) + pair_off
        sq_tot = sq_tot + lds[base_g].bitcast(fx.Float32)
        for qq in range(num_queries):
            dt_tots[qq] = dt_tots[qq] + lds[base_g + _i(1 + qq)].bitcast(fx.Float32)
    return sq_tot, dt_tots


def _mix_normalized_sources(
    sources: list[fx.Vector],
    lds,
    safe_r: fx.Int32,
    lane: fx.Int32,
    lane16: fx.Int32,
    nb: fx.Int32,
    rows: int,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
    hidden: int,
    eps: float,
    bypass_attnres,
    *,
    bf16_tiles: bool = False,
) -> list[fx.Vector]:
    """Sum ``g_part`` partial reductions in LDS, run 16-lane DPP softmax, fuse ``eff_w = wt * rrms``, and mix."""
    ns = slots + 1
    sq_tot, dt_tots = _read_lds_part_totals(
        lds, safe_r, lane16, slots, num_queries, g_part, nq_tot
    )
    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    w_by_q = [
        [_bcast_row16(eff_ws[qq], s, lane, rows) for s in range(ns)]
        for qq in range(num_queries)
    ]
    return _mix_from_weights(
        sources, w_by_q, slots, num_queries, bypass_attnres, bf16_tiles=bf16_tiles
    )


def _issue_cross_slice(
    pay_part_base: fx.Int64,
    row_off: fx.Int32,
    c_idx: fx.Int32,
    nb: fx.Int32,
    na_or_nc: int,
    cta_pstride: int,
    part_lim: int,
    slots: int,
    part_stride: int,
):
    """Issue ``f32x4`` Gram cross-dot loads for CTA ``c_idx`` (skipping ``M > 5`` chunks when ``nb <= 4``)."""
    _, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(
        slots, part_stride
    )
    c_ok = c_idx < _i(na_or_nc)
    base_c = c_idx * _i(cta_pstride) + row_off

    def _ld4(off: int, active):
        return mem.load(
            pay_part_base,
            (c_ok & active).select(base_c + _i(off), _i(part_lim)),
            fx.Float32,
            4,
            mem.CachePolicy.AGENT,
            extent=part_lim,
        )

    hp_lo_v = _ld4(hp_lo_off, _i(0) < nb)
    hh_lo_vs = [
        _ld4(off, _i(min(n for _, n in pairs)) < nb) for off, pairs in hh_lo_chunks
    ]

    hp_hi_v = None
    hh_hi_vs = []
    if hp_hi_off is not None:
        n_hi = 1 + len(hh_hi_chunks)

        def _load_hi():
            out = [_ld4(hp_hi_off, _i(4) < nb)]
            for off, pairs in hh_hi_chunks:
                out.append(_ld4(off, _i(min(n for _, n in pairs)) < nb))
            return out

        hi_vecs = _scf_if_vecs(
            _i(4) < nb,
            n_hi,
            4,
            fx.Float32,
            _load_hi,
            lambda: [_zeros_f32_4() for _ in range(n_hi)],
        )
        hp_hi_v = hi_vecs[0]
        hh_hi_vs = hi_vecs[1:]

    return hp_lo_v, hh_lo_vs, hp_hi_v, hh_hi_vs


def _accum_cross_slice(
    cross_accs: list[fx.Float32],
    w_by_q: list[list[fx.Float32]],
    loaded,
    slots: int,
    part_stride: int,
    num_queries: int,
) -> list[fx.Float32]:
    """Accumulate CTA ``c_idx``'s contribution to ``sum_{m<n} (w_m * w_n) * cross[m, n]`` per query."""
    _, _, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(slots, part_stride)
    hp_lo_v, hh_lo_vs, hp_hi_v, hh_hi_vs = loaded
    out = list(cross_accs)
    for qq in range(num_queries):
        w = w_by_q[qq]
        acc = out[qq]
        for idx, m in enumerate(range(min(4, slots))):
            acc = fm.fma(w[m] * w[slots], hp_lo_v[idx], acc)
        for v4, (_, pairs) in zip(hh_lo_vs, hh_lo_chunks):
            for idx, (m, n) in enumerate(pairs):
                acc = fm.fma(w[m] * w[n], v4[idx], acc)
        if hp_hi_off is not None:
            for idx, m in enumerate(range(4, slots)):
                acc = fm.fma(w[m] * w[slots], hp_hi_v[idx], acc)
            for v4, (_, pairs) in zip(hh_hi_vs, hh_hi_chunks):
                for idx, (m, n) in enumerate(pairs):
                    acc = fm.fma(w[m] * w[n], v4[idx], acc)
        out[qq] = acc
    return out


def _gram_out_rrms(
    sq_all: list[fx.Float32],
    w_by_q: list[list[fx.Float32]],
    cross_lane_accs: list[fx.Float32],
    bypass_attnres,
    slots: int,
    num_queries: int,
    hidden: int,
    eps: float,
) -> list[fx.Float32]:
    """Compute exact ``out_rrms[q] = rsq(max(0, ||x_mixed[q]||^2) / H + eps)`` via the Gram identity."""
    inv_hidden = _f(1.0 / hidden)
    rrms_out = []
    for qq in range(num_queries):
        w = w_by_q[qq]
        diag = (w[slots] * w[slots]) * sq_all[slots]
        for m in range(slots):
            diag = fm.fma(w[m] * w[m], sq_all[m], diag)
        cross_tot = mem.wave_sum(cross_lane_accs[qq])
        gram_sum = fx.max(_f(0.0), fm.fma(_f(2.0), cross_tot, diag))
        tot_msq = bypass_attnres.select(sq_all[slots], gram_sum)
        rrms_out.append(_rsq(tot_msq * inv_hidden + _f(eps)))
    return rrms_out


def _wave_gram_row_rrms(
    pay_part_base: fx.Int64,
    lds,
    rr: fx.Int32,
    lane: fx.Int32,
    nb: fx.Int32,
    na: int,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
    row_words: int,
    part_stride: int,
    cta_pstride: int,
    hidden: int,
    eps: float,
    bypass_attnres,
) -> list[fx.Float32]:
    """Compute ``out_rrms[0..Q-1]`` for one row ``rr`` on a full 64-lane wave using ``lds[RED_OFF]`` + ``PAY_PART``."""
    ns = slots + 1
    part_lim = na * cta_pstride
    lane16 = lane % _i(16)
    sq_tot, dt_tots = _read_lds_part_totals(
        lds, rr, lane16, slots, num_queries, g_part, nq_tot
    )
    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    sq_all = [mem.readlane(sq_tot, s) for s in range(ns)]
    w_by_q = [
        [mem.readlane(eff_ws[qq], s) for s in range(ns)] for qq in range(num_queries)
    ]

    row_off = rr * _i(row_words)
    cross_accs = [_f(0.0) for _ in range(num_queries)]
    for c0 in range(0, na, LANES):
        loaded = _issue_cross_slice(
            pay_part_base,
            row_off,
            _i(c0) + lane,
            nb,
            na,
            cta_pstride,
            part_lim,
            slots,
            part_stride,
        )
        cross_accs = _accum_cross_slice(
            cross_accs, w_by_q, loaded, slots, part_stride, num_queries
        )

    return _gram_out_rrms(
        sq_all, w_by_q, cross_accs, bypass_attnres, slots, num_queries, hidden, eps
    )


def _w0_mix_and_row0_gram(
    sources: list[fx.Vector],
    pay_part_base: fx.Int64,
    lds,
    safe_r: fx.Int32,
    lane: fx.Int32,
    lane16: fx.Int32,
    nb: fx.Int32,
    na: int,
    rows: int,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
    part_stride: int,
    cta_pstride: int,
    part_lim: int,
    hidden: int,
    eps: float,
    bypass_attnres,
) -> list[fx.Vector]:
    ns = slots + 1
    sq_tot, dt_tots = _read_lds_part_totals(
        lds, safe_r, lane16, slots, num_queries, g_part, nq_tot
    )
    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    # Issue row-0 Gram cross-dot loads BEFORE mixing so L2 latency hides behind mixed FMAs!
    loaded0 = _issue_cross_slice(
        pay_part_base, _i(0), lane, nb, na, cta_pstride, part_lim, slots, part_stride
    )
    w_by_q = [
        [_bcast_row16(eff_ws[qq], s, lane, rows) for s in range(ns)]
        for qq in range(num_queries)
    ]
    mixed = _mix_from_weights(sources, w_by_q, slots, num_queries, bypass_attnres)
    sq_all0 = [mem.readlane(sq_tot, s) for s in range(ns)]
    w_by_q0 = [
        [mem.readlane(eff_ws[qq], s) for s in range(ns)] for qq in range(num_queries)
    ]
    cross0 = _accum_cross_slice(
        [_f(0.0) for _ in range(num_queries)],
        w_by_q0,
        loaded0,
        slots,
        part_stride,
        num_queries,
    )
    rrms0 = _gram_out_rrms(
        sq_all0, w_by_q0, cross0, bypass_attnres, slots, num_queries, hidden, eps
    )
    _scf_if_void(
        lane == _i(0),
        lambda: [
            lds.__setitem__(_i(OUT_RRMS_OFF + qq), rrms0[qq].bitcast(fx.Int32))
            for qq in range(num_queries)
        ],
    )
    return mixed


def _other_waves_gram(
    pay_part_base: fx.Int64,
    lds,
    wave: fx.Int32,
    lane: fx.Int32,
    nb: fx.Int32,
    na: int,
    rows: int,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
    row_words: int,
    part_stride: int,
    cta_pstride: int,
    hidden: int,
    eps: float,
    bypass_attnres,
) -> list[fx.Vector]:
    def _do_row():
        rrms_r = _wave_gram_row_rrms(
            pay_part_base,
            lds,
            wave,
            lane,
            nb,
            na,
            slots,
            num_queries,
            g_part,
            nq_tot,
            row_words,
            part_stride,
            cta_pstride,
            hidden,
            eps,
            bypass_attnres,
        )
        _scf_if_void(
            lane == _i(0),
            lambda: [
                lds.__setitem__(
                    _i(OUT_RRMS_OFF) + wave * _i(num_queries) + _i(qq),
                    rrms_r[qq].bitcast(fx.Int32),
                )
                for qq in range(num_queries)
            ],
        )

    _scf_if_void(wave < _i(rows), _do_row)
    return [_zeros_f32_8() for _ in range(num_queries)]


def _store_normed_output(
    mixed: list[fx.Vector],
    norm_vecs: list[fx.Vector],
    out_rrms_list: list[fx.Float32],
    safe_r: fx.Int32,
    col: fx.Int32,
    row_live,
    rows: int,
    hidden: int,
    num_queries: int,
    out_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...] | None = None,
    *,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
) -> None:
    row_total = rows * hidden
    out_total = rows * num_queries * hidden
    for qq in range(num_queries):
        out_bf16 = (mixed[qq] * (out_rrms_list[qq] * norm_vecs[qq])).to(fx.BFloat16)
        if out_bases is not None:
            at_out = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
            mem.store(
                out_bases[qq],
                at_out,
                out_bf16,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )
        else:
            at_out = row_live.select(
                (safe_r * _i(num_queries) + _i(qq)) * _i(hidden) + col, _i(out_total)
            )
            mem.store(
                out_base,
                at_out,
                out_bf16,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=out_total,
            )
        if tap_base is not None and post_norm_tap and qq == 0:
            _store_aux_tap(
                tap_base,
                tap_write,
                tap_slot,
                tap_total,
                out_bf16,
                safe_r,
                col,
                row_live,
                rows=rows,
                hidden=hidden,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
            )


def _stage2_msq_join2(
    ctx,
    rt,
    pages,
    step,
    site,
    col_cta: fx.Int32,
    grp: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    nb: fx.Int32,
    bypass_attnres,
    tiles_sources: list[list[fx.Vector]],
    norm_base: fx.Int64,
    out_base: fx.Int64,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    bf16_tiles: bool,
    g_max: int = 1,
    tile_rows: int = 16,
    out_bases: tuple[fx.Int64, ...] | None = None,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int | None = None,
    r0: fx.Int32 | None = None,
    blk: int | fx.Int32 = 0,
) -> None:
    """Shared Stage 2 for ``rows >= 5`` / ``q > 1``: LDS part reduce, softmax+mix, Join #2 MSQ norm, and store."""
    na = hidden // COLS
    ns = slots + 1
    lds = pages.ink_ar_lds
    blk_rows_eff = rows if blk_rows is None else blk_rows
    r0_eff = _i(0) if r0 is None else r0
    num_row_tiles = (blk_rows_eff + tile_rows - 1) // tile_rows
    active_waves = WAVES if bf16_tiles else (blk_rows_eff + 3) // 4
    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na, blk_rows_eff, row_words, g_groups=g_max)
    nq_tot = blk_rows_eff * ns * part_stride
    max_g_lds = max(1, (OUT_RRMS_OFF - RED_OFF) // nq_tot)
    g_part = _choose_groups(na, blk_rows_eff * ns, max_groups=min(12, max_g_lds))

    _reduce_part_to_lds(
        lds,
        tid,
        pay_part_base_grp,
        nb,
        na,
        blk_rows_eff,
        slots,
        num_queries,
        part_stride,
        row_words,
        cta_pstride,
        g_part,
        nq_tot,
    )

    msq_stride = 1 if num_queries == 1 else 4
    cta_mstride = _cta_msq_stride(na, blk_rows_eff, msq_stride, g_groups=g_max)
    assert g_max * na * cta_mstride <= MAX_SPATIAL_CTAS * ROW_BLOCK * 4
    msq_lim = na * cta_mstride
    tiles_mixed = []
    for tile_idx in range(num_row_tiles):
        local_r_t = _i(tile_idx * tile_rows) + r16
        in_tile_t = (
            (_i(1) == _i(1))
            if fx.const_expr(tile_rows == 16)
            else (r16 < _i(tile_rows))
        )
        safe_local_r_t = in_tile_t.select(
            fx.min(local_r_t, _i(blk_rows_eff - 1)), _i(0)
        )
        global_r_t = r0_eff + local_r_t
        row_live_t = in_tile_t & (global_r_t < _i(rows))
        if (not bf16_tiles) and (active_waves < WAVES):

            def _do_mix(
                _tile_src=tiles_sources[tile_idx],
                _safe_r=safe_local_r_t,
                _row_live=row_live_t,
            ):
                m_t = _mix_normalized_sources(
                    _tile_src,
                    lds,
                    _safe_r,
                    lane,
                    lane16,
                    nb,
                    blk_rows_eff,
                    slots,
                    num_queries,
                    g_part,
                    nq_tot,
                    hidden,
                    eps,
                    bypass_attnres,
                    bf16_tiles=False,
                )
                at_m = (_row_live & (lane16 == _i(0))).select(
                    col_cta * _i(cta_mstride) + _safe_r * _i(msq_stride), _i(msq_lim)
                )
                _store_msq_entry(
                    pay_msq_base_grp, at_m, m_t, num_queries, msq_stride, msq_lim
                )
                return m_t

            mixed_t = _scf_if_vecs(
                wave < _i(active_waves),
                num_queries,
                8,
                fx.Float32,
                _do_mix,
                lambda: [_zeros_f32_8() for _ in range(num_queries)],
            )
        else:
            mixed_t = _mix_normalized_sources(
                tiles_sources[tile_idx],
                lds,
                safe_local_r_t,
                lane,
                lane16,
                nb,
                blk_rows_eff,
                slots,
                num_queries,
                g_part,
                nq_tot,
                hidden,
                eps,
                bypass_attnres,
                bf16_tiles=bf16_tiles,
            )
            at_m = (row_live_t & (lane16 == _i(0))).select(
                col_cta * _i(cta_mstride) + safe_local_r_t * _i(msq_stride), _i(msq_lim)
            )
            _store_msq_entry(
                pay_msq_base_grp, at_m, mixed_t, num_queries, msq_stride, msq_lim
            )
        tiles_mixed.append(mixed_t)

    ar_stride = _iod_ar_stride(g_max * na)
    msq_tag = _ar_join_tag(step, site, sub_id, blk)
    _group_iod_join(
        ctx,
        rt,
        pages.control,
        iod.INK_IOD_AR_MSQ_BASE,
        na,
        g_max,
        ar_stride,
        grp,
        col_cta,
        msq_tag,
        tid,
        single_wave=False,
        barrier_after=True,
    )

    _reduce_msq_to_lds(
        pay_msq_base_grp,
        lds,
        wave,
        lane,
        na,
        blk_rows_eff,
        msq_stride,
        cta_mstride,
        msq_lim,
        num_queries,
        hidden,
        eps,
        OUT_RRMS_OFF,
    )

    # Reload norm weights in Stage 2 (3.25 KiB L1D-cached) so they stay dead across Stage 1 and both joins.
    norm_vecs = _load_norm_vecs(norm_base, col, hidden=hidden, num_queries=num_queries)
    for tile_idx in range(num_row_tiles):
        local_r_t = _i(tile_idx * tile_rows) + r16
        in_tile_t = (
            (_i(1) == _i(1))
            if fx.const_expr(tile_rows == 16)
            else (r16 < _i(tile_rows))
        )
        safe_local_r_t = in_tile_t.select(
            fx.min(local_r_t, _i(blk_rows_eff - 1)), _i(0)
        )
        global_r_t = r0_eff + local_r_t
        row_live_t = in_tile_t & (global_r_t < _i(rows))
        safe_global_r_t = row_live_t.select(global_r_t, _i(0))

        def _emit_tile(
            mt=tiles_mixed[tile_idx],
            slr=safe_local_r_t,
            sgr=safe_global_r_t,
            rl=row_live_t,
        ):
            rrms_l = [
                lds[_i(OUT_RRMS_OFF) + slr * _i(num_queries) + _i(qq)].bitcast(
                    fx.Float32
                )
                for qq in range(num_queries)
            ]
            _store_normed_output(
                mt,
                norm_vecs,
                rrms_l,
                sgr,
                col,
                rl,
                rows,
                hidden,
                num_queries,
                out_base,
                out_bases=out_bases,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
            )

        if (not bf16_tiles) and (active_waves < WAVES):
            _scf_if_void(wave < _i(active_waves), _emit_tile)
        else:
            _emit_tile()

    if fx.const_expr(blk_rows is not None):
        fx.barrier()


# ---------------------------------------------------------------------------
# Single-pass q > 1 verify ShortConv + Block AttnRes (+ RMSNorm) helpers
# ---------------------------------------------------------------------------


def _store_x_lds(lds, r_local: fx.Int32, lane16: fx.Int32, x_f32: fx.Vector) -> None:
    packed = x_f32.to(fx.BFloat16).bitcast(fx.Int32)
    base = r_local * _i(16) + lane16
    for k in range(4):
        lds[_i(VERIFY_LDS_X_OFF + k * 256) + base] = packed[k]


def _load_x_lds(lds, r_local: fx.Int32, lane16: fx.Int32) -> fx.Vector:
    base = r_local * _i(16) + lane16
    words = [lds[_i(VERIFY_LDS_X_OFF + k * 256) + base] for k in range(4)]
    return (
        fx.Vector.from_elements(words, dtype=fx.Int32)
        .bitcast(fx.BFloat16)
        .to(fx.Float32)
    )


def _store_s12_lds(
    lds,
    req_local: fx.Int32,
    lane16: fx.Int32,
    is_qi0,
    s1: list,
    s2: list,
    *,
    reqs_per_tile: int,
    state_f32: bool,
) -> None:
    if state_f32:
        dummy_off = _i(VERIFY_LDS_S_OFF + reqs_per_tile * 256) + lane16
        for e in range(8):
            dst1 = _i(VERIFY_LDS_S_OFF) + (req_local * _i(16) + _i(e)) * _i(16) + lane16
            dst2 = (
                _i(VERIFY_LDS_S_OFF)
                + (req_local * _i(16) + _i(8 + e)) * _i(16)
                + lane16
            )
            lds[is_qi0.select(dst1, dummy_off)] = fx.Float32(s1[e]).bitcast(fx.Int32)
            lds[is_qi0.select(dst2, dummy_off)] = fx.Float32(s2[e]).bitcast(fx.Int32)
    else:
        p1 = (
            fx.Vector.from_elements(s1, dtype=fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)
        )
        p2 = (
            fx.Vector.from_elements(s2, dtype=fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)
        )
        dummy_off = _i(VERIFY_LDS_S_OFF + reqs_per_tile * 128) + lane16
        for k in range(4):
            dst1 = _i(VERIFY_LDS_S_OFF) + (req_local * _i(8) + _i(k)) * _i(16) + lane16
            dst2 = (
                _i(VERIFY_LDS_S_OFF) + (req_local * _i(8) + _i(4 + k)) * _i(16) + lane16
            )
            lds[is_qi0.select(dst1, dummy_off)] = p1[k]
            lds[is_qi0.select(dst2, dummy_off)] = p2[k]


def _load_s12_lds(lds, req_local: fx.Int32, lane16: fx.Int32, *, state_f32: bool):
    if state_f32:
        ls1 = [
            lds[
                _i(VERIFY_LDS_S_OFF) + (req_local * _i(16) + _i(e)) * _i(16) + lane16
            ].bitcast(fx.Float32)
            for e in range(8)
        ]
        ls2 = [
            lds[
                _i(VERIFY_LDS_S_OFF)
                + (req_local * _i(16) + _i(8 + e)) * _i(16)
                + lane16
            ].bitcast(fx.Float32)
            for e in range(8)
        ]
        return ls1, ls2
    w1 = [
        lds[_i(VERIFY_LDS_S_OFF) + (req_local * _i(8) + _i(k)) * _i(16) + lane16]
        for k in range(4)
    ]
    w2 = [
        lds[_i(VERIFY_LDS_S_OFF) + (req_local * _i(8) + _i(4 + k)) * _i(16) + lane16]
        for k in range(4)
    ]
    v1 = fx.Vector.from_elements(w1, dtype=fx.Int32).bitcast(fx.BFloat16).to(fx.Float32)
    v2 = fx.Vector.from_elements(w2, dtype=fx.Int32).bitcast(fx.BFloat16).to(fx.Float32)
    return [v1[e] for e in range(8)], [v2[e] for e in range(8)]


def _store_verify_window_1row(
    win_base: fx.Int64 | None,
    req: fx.Int32,
    qi: fx.Int32,
    is_qi0,
    t1: list,
    t2: list,
    x_vec: fx.Vector,
    col: fx.Int32,
    channels: int,
    max_reqs: int,
    q: int,
    active,
    *,
    state_elem,
    dedup: bool,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> None:
    if win_base is None:
        return
    win_ok = active & (win_base != fx.Int64(0)) & (req >= _i(0)) & (req < _i(max_reqs))
    safe_req = win_ok.select(req, _i(0))
    if dedup:
        win_total = max_reqs * (q + 2) * channels
        req_base = safe_req * _i(q + 2)
        ok0 = win_ok & is_qi0
        v1 = fx.Vector.from_elements(t1, dtype=fx.Float32)
        v2 = fx.Vector.from_elements(t2, dtype=fx.Float32)
        off0 = ok0.select(req_base * _i(channels) + col, _i(win_total))
        off1 = ok0.select((req_base + _i(1)) * _i(channels) + col, _i(win_total))
        sconv._store_vec8_f32(win_base, off0, v1, state_elem, win_total, policy)
        sconv._store_vec8_f32(win_base, off1, v2, state_elem, win_total, policy)
        off_x = win_ok.select(
            (req_base + _i(2) + qi) * _i(channels) + col, _i(win_total)
        )
        sconv._store_vec8_f32(win_base, off_x, x_vec, state_elem, win_total, policy)
        return

    win_total = max_reqs * q * 3 * channels
    v1 = fx.Vector.from_elements(t1, dtype=fx.Float32)
    v2 = fx.Vector.from_elements(t2, dtype=fx.Float32)
    base_off = win_ok.select(
        ((safe_req * _i(q) + qi) * _i(3)) * _i(channels) + col, _i(win_total)
    )
    sconv._store_vec8_f32(win_base, base_off, v1, state_elem, win_total, policy)
    sconv._store_vec8_f32(
        win_base, base_off + _i(channels), v2, state_elem, win_total, policy
    )
    sconv._store_vec8_f32(
        win_base, base_off + _i(2 * channels), x_vec, state_elem, win_total, policy
    )


def _compute_1pass_verify_sconv_tile(
    lds,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    req: fx.Int32,
    qi: fx.Int32,
    req_local: fx.Int32,
    is_qi0,
    store_s12_ok,
    x_f32: fx.Vector,
    s0: list,
    s1: list,
    s2: list,
    sconv_w_base: fx.Int64,
    has_delta,
    sconv_window_base: fx.Int64 | None,
    sc_active,
    *,
    q: int,
    reqs_per_tile: int,
    hidden: int,
    sconv_window_reqs: int,
    sconv_state_f32: bool,
    weight_elem,
    sconv_window_dedup: bool,
    win_policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> fx.Vector:
    """Stage ``x`` + ``(s1, s2)`` in ``ink_ar_lds``, sync once, compute causal W=4 FIR ShortConv + window store."""
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16

    _store_x_lds(lds, r16, lane16, x_f32)
    _store_s12_lds(
        lds,
        req_local,
        lane16,
        store_s12_ok,
        s1,
        s2,
        reqs_per_tile=reqs_per_tile,
        state_f32=sconv_state_f32,
    )
    fx.barrier()

    req_r0 = req_local * _i(q)
    r_m1 = req_r0 + fx.max(qi - _i(1), _i(0))
    r_m2 = req_r0 + fx.max(qi - _i(2), _i(0))
    r_m3 = req_r0 + fx.max(qi - _i(3), _i(0))
    xm1 = _load_x_lds(lds, r_m1, lane16)
    xm2 = _load_x_lds(lds, r_m2, lane16)
    xm3 = _load_x_lds(lds, r_m3, lane16)
    ls1, ls2 = _load_s12_lds(lds, req_local, lane16, state_f32=sconv_state_f32)

    is_qi1 = qi == _i(1)
    is_qi2 = qi == _i(2)
    ge_qi1 = qi >= _i(1)

    t0_list, t1_list, t2_list = [], [], []
    for e in range(8):
        t2e = ge_qi1.select(xm1[e], s2[e])
        t1e = is_qi0.select(s1[e], is_qi1.select(ls2[e], xm2[e]))
        t0e = is_qi0.select(s0[e], is_qi1.select(ls1[e], is_qi2.select(ls2[e], xm3[e])))
        t0_list.append(t0e)
        t1_list.append(t1e)
        t2_list.append(t2e)

    # Load ShortConv weights AFTER tap selection so s0..s2/xm1..xm3/ls1..ls2 die before 32 weight VGPRs go live.
    w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
        sconv_w_base, col, hidden, has_delta, weight_elem=weight_elem
    )
    inv_sqrt5 = _f(sconv.INV_SQRT5)
    y_out = []
    for e in range(8):
        xe = x_f32[e]
        acc = fm.fma(t0_list[e], w0[e], xe)
        acc = fm.fma(t1_list[e], w1[e], acc)
        acc = fm.fma(t2_list[e], w2[e], acc)
        acc = fm.fma(xe, w3[e], acc)
        y_out.append(acc * inv_sqrt5)

    _store_verify_window_1row(
        sconv_window_base,
        req,
        qi,
        is_qi0,
        t1_list,
        t2_list,
        x_f32,
        col,
        hidden,
        sconv_window_reqs,
        q,
        sc_active,
        state_elem=state_elem,
        dedup=sconv_window_dedup,
        policy=mem.CachePolicy.AGENT | mem.CachePolicy.NT,
    )
    return fx.Vector.from_elements(y_out, dtype=fx.Float32)


def _load_peer_vec8(
    peer, codec: exchange.LineCodec, rows: int, safe_r, col, peer_two_shot_gpr: int = 0
):
    if peer_two_shot_gpr > 0:
        return exchange.peer_load_ag(
            peer, codec, rows, [(safe_r, col)], groups_per_rank=peer_two_shot_gpr
        )[0]()
    return exchange.peer_sums(peer, codec, rows, [(safe_r, col)])[0]()


def _stage1_verify_1pass(
    lds,
    col_cta: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    pay_part_base_grp: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    g_max: int = 1,
    tile_rows: int = 16,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int | None = None,
    r0: fx.Int32 | None = None,
):
    """Single-pass ``q > 1`` verify Stage 1: parallel ShortConv + window + commit + ``PAY_PART`` in 1 or 2 tiles."""
    na = hidden // COLS
    blk_rows_eff = rows if blk_rows is None else blk_rows
    r0_eff = _i(0) if r0 is None else r0
    num_row_tiles = (blk_rows_eff + tile_rows - 1) // tile_rows
    bf16_tiles = (num_row_tiles > 1) or (blk_rows_eff > 16)
    active_waves = WAVES if bf16_tiles else (blk_rows_eff + 3) // 4
    requests = rows // q
    reqs_per_tile = (blk_rows_eff // q) if num_row_tiles == 1 else (tile_rows // q)
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na, blk_rows_eff, row_words, g_groups=g_max)
    assert g_max * na * cta_pstride <= PAY_MSQ - PAY_PART
    part_lim = na * cta_pstride
    nb_before = commit_block.select(commit_slot, nb)

    tiles_sources: list[list[fx.Vector]] = []

    for tile_idx in range(num_row_tiles):
        local_r = _i(tile_idx * tile_rows) + r16
        in_tile = (
            (_i(1) == _i(1))
            if fx.const_expr(tile_rows == 16)
            else (r16 < _i(tile_rows))
        )
        safe_local_r = in_tile.select(fx.min(local_r, _i(blk_rows_eff - 1)), _i(0))
        row_t = r0_eff + local_r
        row_live = in_tile & (row_t < _i(rows))
        safe_r = row_live.select(row_t, _i(0))
        sc_active = row_live & has_delta
        req = safe_r // _i(q)
        qi = safe_r % _i(q)
        req_local = fx.min(r16 // _i(q), _i(reqs_per_tile - 1))
        is_qi0 = qi == _i(0)
        store_s12_ok = row_live & is_qi0

        old_bf16, raw_hist_bf16, dl_bf16, _, _, _, _, _, _ = _load_stage1_tile_inputs(
            blocks_base,
            partial_base,
            delta_base,
            sconv_state_base,
            sconv_slot_base,
            safe_r,
            req,
            col,
            row_live,
            sc_active,
            sc_active & is_qi0,
            nb_before,
            rows=rows,
            hidden=hidden,
            slots=slots,
            slot_extent=requests,
            with_delta=True,
            with_sconv=False,
            sconv_slots=sconv_slots,
            state_elem=state_elem,
            sconv_time_first=sconv_time_first,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            delta_peer=delta_peer,
        )

        part_lane_ok = row_live & (lane16 == _i(0))
        cta_base = col_cta * _i(cta_pstride) + safe_local_r * _i(row_words)
        hist_bf16 = _commit_blocks_and_hist(
            blocks_base,
            old_bf16,
            raw_hist_bf16,
            safe_r,
            col,
            row_live,
            commit_block,
            commit_slot,
            rows=rows,
            slots=slots,
            hidden=hidden,
            with_delta=True,
        )

        q_vecs = _load_stage1_queries(
            query_base, col, nb, bypass_attnres, hidden=hidden, num_queries=num_queries
        )
        for s in range(slots):
            _scf_if_void(
                _i(s) < nb,
                lambda s=s, hb=hist_bf16, cb=cta_base, pok=part_lane_ok, qv=q_vecs: (
                    _emit_part_entry(
                        pay_part_base_grp,
                        cb,
                        pok,
                        part_lim,
                        s,
                        hb[s].to(fx.Float32),
                        _bf16_pairs(hb[s]),
                        qv,
                        part_stride,
                        num_queries,
                    )
                ),
            )

        slot_id = mem.load(
            sconv_slot_base, req, fx.Int32, 1, mem.CachePolicy.CACHED, extent=requests
        )
        s0, s1, s2, _, _ = sconv.load_sconv_state_vec8(
            sconv_state_base,
            slot_id,
            col,
            hidden,
            sconv_slots,
            sc_active & is_qi0,
            state_elem=state_elem,
            time_first=sconv_time_first,
            slot_zero_guard=sconv_slot_zero_guard,
            policy=mem.CachePolicy.AGENT,
        )
        if delta_peer is not None:
            if active_waves < WAVES:
                x_f32 = _scf_if_vecs(
                    wave < _i(active_waves),
                    1,
                    8,
                    fx.Float32,
                    lambda sr=safe_r: [
                        _load_peer_vec8(
                            delta_peer, codec, rows, sr, col, peer_two_shot_gpr
                        )
                    ],
                    lambda: [_zeros_f32_8()],
                )[0]
            else:
                x_f32 = _load_peer_vec8(
                    delta_peer, codec, rows, safe_r, col, peer_two_shot_gpr
                )
        else:
            x_f32 = dl_bf16.to(fx.Float32)

        y_f32 = _compute_1pass_verify_sconv_tile(
            lds,
            r16,
            lane16,
            col,
            req,
            qi,
            req_local,
            is_qi0,
            store_s12_ok,
            x_f32,
            s0,
            s1,
            s2,
            sconv_w_base,
            has_delta,
            sconv_window_base,
            sc_active,
            q=q,
            reqs_per_tile=reqs_per_tile,
            hidden=hidden,
            sconv_window_reqs=sconv_window_reqs,
            sconv_state_f32=sconv_state_f32,
            weight_elem=weight_elem,
            sconv_window_dedup=sconv_window_dedup,
        )
        partial_bf16 = _finish_partial_and_store(
            partial_base,
            old_bf16.to(fx.Float32),
            y_f32,
            safe_r,
            col,
            sc_active,
            commit_block,
            has_delta,
            rows=rows,
            hidden=hidden,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        q_vecs_p = _load_stage1_queries(
            query_base, col, nb, bypass_attnres, hidden=hidden, num_queries=num_queries
        )
        _emit_part_entry(
            pay_part_base_grp,
            cta_base,
            part_lane_ok,
            part_lim,
            slots,
            partial_bf16.to(fx.Float32),
            _bf16_pairs(partial_bf16),
            q_vecs_p,
            part_stride,
            num_queries,
        )

        if bf16_tiles:
            tiles_sources.append(hist_bf16 + [partial_bf16])
            if tile_idx + 1 < num_row_tiles:
                fx.barrier()
        else:
            tiles_sources.append(
                [v.to(fx.Float32) for v in hist_bf16] + [partial_bf16.to(fx.Float32)]
            )

    return tiles_sources, bf16_tiles


def _verify_1pass_run_block(
    ctx,
    rt,
    pages,
    step,
    site,
    lds,
    wid_ignored: fx.Int32,
    col_cta: fx.Int32,
    grp: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    g_max: int,
    tile_rows: int,
    ar_stride: int,
    na: int,
    out_bases: tuple[fx.Int64, ...] | None,
    delta_peer,
    codec: exchange.LineCodec,
    peer_two_shot_gpr: int,
    tap_base: fx.Int64 | None,
    tap_write,
    tap_slot: fx.Int32 | None,
    tap_total: int,
    aux_tap_packed: bool,
    aux_tap_count: int,
    post_norm_tap: bool,
    blk_rows: int | None,
    r0: fx.Int32 | None,
    join_round: int | fx.Int32,
) -> None:
    tiles_sources, bf16_tiles = _stage1_verify_1pass(
        lds,
        col_cta,
        wave,
        r16,
        lane16,
        col,
        blocks_base,
        partial_base,
        delta_base,
        query_base,
        sconv_state_base,
        sconv_w_base,
        sconv_slot_base,
        sconv_window_base,
        pay_part_base_grp,
        nb,
        commit_block,
        commit_slot,
        bypass_attnres,
        has_delta,
        rows=rows,
        q=q,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        sconv_slots=sconv_slots,
        sconv_state_f32=sconv_state_f32,
        sconv_weight_f32=sconv_weight_f32,
        sconv_time_first=sconv_time_first,
        sconv_window_reqs=sconv_window_reqs,
        sconv_window_dedup=sconv_window_dedup,
        sconv_slot_zero_guard=sconv_slot_zero_guard,
        g_max=g_max,
        tile_rows=tile_rows,
        delta_peer=delta_peer,
        codec=codec,
        peer_two_shot_gpr=peer_two_shot_gpr,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
    )

    part_tag = _ar_join_tag(step, site, sub_id, join_round)
    _group_iod_join(
        ctx,
        rt,
        pages.control,
        iod.INK_IOD_AR_PART_BASE,
        na,
        g_max,
        ar_stride,
        grp,
        col_cta,
        part_tag,
        tid,
        single_wave=False,
        barrier_after=True,
    )

    _stage2_msq_join2(
        ctx,
        rt,
        pages,
        step,
        site,
        col_cta,
        grp,
        tid,
        lane,
        wave,
        r16,
        lane16,
        col,
        pay_part_base_grp,
        pay_msq_base_grp,
        nb,
        bypass_attnres,
        tiles_sources,
        norm_base,
        out_base,
        rows=rows,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        eps=eps,
        sub_id=sub_id,
        bf16_tiles=bf16_tiles,
        g_max=g_max,
        tile_rows=tile_rows,
        out_bases=out_bases,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
        blk=join_round,
    )


def _load_peer_vec8s(
    peer,
    codec: exchange.LineCodec,
    rows: int,
    safe_r,
    cols: list,
    peer_two_shot_gpr: int = 0,
):
    pieces = [(safe_r, c) for c in cols]
    if peer_two_shot_gpr > 0:
        return exchange.peer_load_ag(
            peer, codec, rows, pieces, groups_per_rank=peer_two_shot_gpr
        )
    return exchange.peer_sums(peer, codec, rows, pieces)


def _emit_part_vals(
    pay_part_base: fx.Int64,
    cta_base: fx.Int32,
    lane_ok,
    part_lim: int,
    s: int,
    sq_l: fx.Float32,
    dts_l: list[fx.Float32],
    part_stride: int,
    num_queries: int,
) -> None:
    vals = (
        row_sum2_dpp(sq_l, dts_l[0])
        if num_queries == 1
        else row_sum4_dpp(sq_l, dts_l[0], dts_l[1], dts_l[2])
    )
    at_part = lane_ok.select(cta_base + _i(s * part_stride), _i(part_lim))
    mem.store(
        pay_part_base,
        at_part,
        fx.Vector.from_elements(vals, fx.Float32),
        fx.Float32,
        part_stride,
        mem.CachePolicy.AGENT,
        extent=part_lim,
    )


def _stage1_verify_1pass_wide(
    lds,
    col_cta: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col_base: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    pay_part_base_grp: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    na_col: int,
    col_subs: int,
    g_max: int,
    tile_rows: int,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int,
    r0: fx.Int32,
    r_end: fx.Int32,
):
    """Multi-subtile Stage 1 for wide 1-pass verify (``col_subs`` x 128-col slices per CTA)."""
    num_row_tiles = (blk_rows + tile_rows - 1) // tile_rows
    requests = rows // q
    reqs_per_tile = (blk_rows // q) if num_row_tiles == 1 else (tile_rows // q)
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na_col, blk_rows, row_words, g_groups=g_max)
    assert g_max * na_col * cta_pstride <= PAY_MSQ - PAY_PART
    part_lim = na_col * cta_pstride
    nb_before = commit_block.select(commit_slot, nb)

    cols = [col_base + _i(sub * COLS) + lane16 * _i(8) for sub in range(col_subs)]
    tiles_sources: list[list[fx.Vector]] = []

    for tile_idx in range(num_row_tiles):

        def _do_tile(_ti=tile_idx):
            local_r = _i(_ti * tile_rows) + r16
            in_tile = (
                (_i(1) == _i(1))
                if fx.const_expr(tile_rows == 16)
                else (r16 < _i(tile_rows))
            )
            safe_local_r = in_tile.select(fx.min(local_r, _i(blk_rows - 1)), _i(0))
            row_t = r0 + local_r
            row_live = in_tile & (row_t < r_end)
            safe_r = row_live.select(row_t, _i(0))
            sc_active = row_live & has_delta
            req = safe_r // _i(q)
            qi = safe_r % _i(q)
            req_local = fx.min(r16 // _i(q), _i(reqs_per_tile - 1))
            is_qi0 = qi == _i(0)
            store_s12_ok = row_live & is_qi0
            part_lane_ok = row_live & (lane16 == _i(0))
            cta_base = col_cta * _i(cta_pstride) + safe_local_r * _i(row_words)

            sq_h = [_f(0.0) for _ in range(slots)]
            dt_h = [[_f(0.0) for _ in range(num_queries)] for _ in range(slots)]
            sq_p = _f(0.0)
            dt_p = [_f(0.0) for _ in range(num_queries)]
            hist_subs: list[list[fx.Vector]] = []
            partial_subs: list[fx.Vector] = []
            slot_id = mem.load(
                sconv_slot_base,
                req,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=requests,
            )
            peer_fns = (
                _load_peer_vec8s(
                    delta_peer, codec, rows, safe_r, cols, peer_two_shot_gpr
                )
                if delta_peer is not None
                else None
            )
            row_total = rows * hidden

            for sub in range(col_subs):
                c_s = cols[sub]
                old_bf16, raw_hist_bf16, _, _, _, _, _, _, _ = _load_stage1_tile_inputs(
                    blocks_base,
                    partial_base,
                    delta_base,
                    sconv_state_base,
                    sconv_slot_base,
                    safe_r,
                    req,
                    c_s,
                    row_live,
                    sc_active,
                    sc_active & is_qi0,
                    nb_before,
                    rows=rows,
                    hidden=hidden,
                    slots=slots,
                    slot_extent=requests,
                    with_delta=False,
                    with_sconv=False,
                    sconv_slots=sconv_slots,
                    state_elem=state_elem,
                    sconv_time_first=sconv_time_first,
                    sconv_slot_zero_guard=sconv_slot_zero_guard,
                )
                hist_bf16 = _commit_blocks_and_hist(
                    blocks_base,
                    old_bf16,
                    raw_hist_bf16,
                    safe_r,
                    c_s,
                    row_live,
                    commit_block,
                    commit_slot,
                    rows=rows,
                    slots=slots,
                    hidden=hidden,
                    with_delta=True,
                )
                q_vecs = _load_stage1_queries(
                    query_base,
                    c_s,
                    nb,
                    bypass_attnres,
                    hidden=hidden,
                    num_queries=num_queries,
                )
                for s in range(slots):
                    hp = _bf16_pairs(hist_bf16[s])
                    sv = hist_bf16[s].to(fx.Float32)
                    sq_h[s] = sq_h[s] + _dot8_bf16(hp, hp)
                    for qq in range(num_queries):
                        dt_h[s][qq] = dt_h[s][qq] + _dot8(sv, q_vecs[qq])

                s0, s1, s2, _, _ = sconv.load_sconv_state_vec8(
                    sconv_state_base,
                    slot_id,
                    c_s,
                    hidden,
                    sconv_slots,
                    sc_active & is_qi0,
                    state_elem=state_elem,
                    time_first=sconv_time_first,
                    slot_zero_guard=sconv_slot_zero_guard,
                    policy=mem.CachePolicy.AGENT,
                )
                if peer_fns is not None:
                    x_f32 = peer_fns[sub]()
                else:
                    dl_bf16 = mem.load(
                        delta_base,
                        sc_active.select(safe_r * _i(hidden) + c_s, _i(row_total)),
                        fx.BFloat16,
                        8,
                        mem.CachePolicy.AGENT,
                        extent=row_total,
                    )
                    x_f32 = dl_bf16.to(fx.Float32)

                if sub > 0:
                    fx.barrier()
                y_f32 = _compute_1pass_verify_sconv_tile(
                    lds,
                    r16,
                    lane16,
                    c_s,
                    req,
                    qi,
                    req_local,
                    is_qi0,
                    store_s12_ok,
                    x_f32,
                    s0,
                    s1,
                    s2,
                    sconv_w_base,
                    has_delta,
                    sconv_window_base,
                    sc_active,
                    q=q,
                    reqs_per_tile=reqs_per_tile,
                    hidden=hidden,
                    sconv_window_reqs=sconv_window_reqs,
                    sconv_state_f32=sconv_state_f32,
                    weight_elem=weight_elem,
                    sconv_window_dedup=sconv_window_dedup,
                )
                partial_bf16 = _finish_partial_and_store(
                    partial_base,
                    old_bf16.to(fx.Float32),
                    y_f32,
                    safe_r,
                    c_s,
                    sc_active,
                    commit_block,
                    has_delta,
                    rows=rows,
                    hidden=hidden,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                )
                pp = _bf16_pairs(partial_bf16)
                ps = partial_bf16.to(fx.Float32)
                sq_p = sq_p + _dot8_bf16(pp, pp)
                for qq in range(num_queries):
                    dt_p[qq] = dt_p[qq] + _dot8(ps, q_vecs[qq])
                hist_subs.append(hist_bf16)
                partial_subs.append(partial_bf16)

            for s in range(slots):
                _scf_if_void(
                    _i(s) < nb,
                    lambda s=s, cb=cta_base, pok=part_lane_ok, sh=sq_h[s], dh=dt_h[s]: (
                        _emit_part_vals(
                            pay_part_base_grp,
                            cb,
                            pok,
                            part_lim,
                            s,
                            sh,
                            dh,
                            part_stride,
                            num_queries,
                        )
                    ),
                )
            _emit_part_vals(
                pay_part_base_grp,
                cta_base,
                part_lane_ok,
                part_lim,
                slots,
                sq_p,
                dt_p,
                part_stride,
                num_queries,
            )
            flat_sources = []
            for sub in range(col_subs):
                flat_sources.extend(hist_subs[sub])
                flat_sources.append(partial_subs[sub])
            return flat_sources

        if tile_idx == 0:
            flat_t = _do_tile(tile_idx)
        else:
            tile_live = (r0 + _i(tile_idx * tile_rows)) < r_end
            flat_t = _scf_if_vecs(
                tile_live,
                col_subs * (slots + 1),
                8,
                fx.BFloat16,
                lambda _ti=tile_idx, fn=_do_tile: fn(_ti),
                lambda: [_zeros_bf16_8() for _ in range(col_subs * (slots + 1))],
            )
        tiles_sources.append(flat_t)
        if tile_idx + 1 < num_row_tiles:
            fx.barrier()

    return tiles_sources


def _stage2_msq_join2_wide(
    ctx,
    rt,
    pages,
    step,
    site,
    col_cta: fx.Int32,
    cohort_idx: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col_base: fx.Int32,
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    fmb_base: fx.Int64,
    nb: fx.Int32,
    bypass_attnres,
    tiles_sources: list[list[fx.Vector]],
    norm_base: fx.Int64,
    out_base: fx.Int64,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    na_col: int,
    col_subs: int,
    g_max: int,
    tile_rows: int,
    out_bases: tuple[fx.Int64, ...] | None = None,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int,
    r0: fx.Int32,
    r_end: fx.Int32,
    join_round: int | fx.Int32 = 0,
) -> None:
    """Multi-subtile Stage 2 for wide 1-pass verify with XCD-local L2 MSQ join."""
    ns = slots + 1
    lds = pages.ink_ar_lds
    num_row_tiles = (blk_rows + tile_rows - 1) // tile_rows
    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na_col, blk_rows, row_words, g_groups=g_max)
    nq_tot = blk_rows * ns * part_stride
    max_g_lds = max(1, (OUT_RRMS_OFF - RED_OFF) // nq_tot)
    g_part = _choose_groups(na_col, blk_rows * ns, max_groups=min(12, max_g_lds))

    _reduce_part_to_lds(
        lds,
        tid,
        pay_part_base_grp,
        nb,
        na_col,
        blk_rows,
        slots,
        num_queries,
        part_stride,
        row_words,
        cta_pstride,
        g_part,
        nq_tot,
    )

    cols = [col_base + _i(sub * COLS) + lane16 * _i(8) for sub in range(col_subs)]
    msq_stride = 1 if num_queries == 1 else 4
    cta_mstride = _cta_msq_stride(na_col, blk_rows, msq_stride, g_groups=g_max)
    assert g_max * na_col * cta_mstride <= MAX_SPATIAL_CTAS * ROW_BLOCK * 4
    msq_lim = na_col * cta_mstride
    tiles_mixed = []

    for tile_idx in range(num_row_tiles):

        def _do_mix(_ti=tile_idx):
            local_r_t = _i(_ti * tile_rows) + r16
            in_tile_t = (
                (_i(1) == _i(1))
                if fx.const_expr(tile_rows == 16)
                else (r16 < _i(tile_rows))
            )
            safe_local_r_t = in_tile_t.select(
                fx.min(local_r_t, _i(blk_rows - 1)), _i(0)
            )
            row_live_t = in_tile_t & ((r0 + local_r_t) < r_end)

            sq_tot, dt_tots = _read_lds_part_totals(
                lds, safe_local_r_t, lane16, slots, num_queries, g_part, nq_tot
            )
            eff_ws = _softmax_eff_weights(
                sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
            )
            w_by_q = [
                [_bcast_row16(eff_ws[qq], s, lane, blk_rows) for s in range(ns)]
                for qq in range(num_queries)
            ]

            flat_src = tiles_sources[_ti]
            mixed_flat: list[fx.Vector] = []
            msq_acc = [_f(0.0) for _ in range(num_queries)]
            for sub in range(col_subs):
                sub_src = flat_src[sub * ns : (sub + 1) * ns]
                m_sub = _mix_from_weights(
                    sub_src, w_by_q, slots, num_queries, bypass_attnres, bf16_tiles=True
                )
                for qq in range(num_queries):
                    msq_acc[qq] = msq_acc[qq] + _dot8(m_sub[qq], m_sub[qq])
                mixed_flat.extend(m_sub)

            msq_vals = [mem.row_reduce(msq_acc[qq], _add) for qq in range(num_queries)]
            at_m = (row_live_t & (lane16 == _i(0))).select(
                col_cta * _i(cta_mstride) + safe_local_r_t * _i(msq_stride), _i(msq_lim)
            )
            if num_queries == 1:
                mem.store(
                    pay_msq_base_grp,
                    at_m,
                    msq_vals[0],
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=msq_lim,
                )
            else:
                msq_vals.append(_f(0.0))
                mem.store(
                    pay_msq_base_grp,
                    at_m,
                    fx.Vector.from_elements(msq_vals, fx.Float32),
                    fx.Float32,
                    4,
                    mem.CachePolicy.AGENT,
                    extent=msq_lim,
                )
            return mixed_flat

        if tile_idx == 0:
            mixed_t = _do_mix(tile_idx)
        else:
            tile_live = (r0 + _i(tile_idx * tile_rows)) < r_end
            mixed_t = _scf_if_vecs(
                tile_live,
                col_subs * num_queries,
                8,
                fx.Float32,
                lambda _ti=tile_idx, fn=_do_mix: fn(_ti),
                lambda: [_zeros_f32_8() for _ in range(col_subs * num_queries)],
            )
        tiles_mixed.append(mixed_t)

    msq_tag = _ar_join_tag(step, site, sub_id, join_round)
    _xcd_l2_join(
        ctx,
        rt,
        pages.control,
        fmb_base,
        FLG_PART + g_max * na_col * FSTRIDE,
        cohort_idx,
        col_cta,
        na_col,
        msq_tag,
        tid,
        False,
    )

    _reduce_msq_to_lds(
        pay_msq_base_grp,
        lds,
        wave,
        lane,
        na_col,
        blk_rows,
        msq_stride,
        cta_mstride,
        msq_lim,
        num_queries,
        hidden,
        eps,
        OUT_RRMS_OFF,
    )

    for sub in range(col_subs):
        c_s = cols[sub]
        norm_vecs = _load_norm_vecs(
            norm_base, c_s, hidden=hidden, num_queries=num_queries
        )
        for tile_idx in range(num_row_tiles):

            def _emit_sub_tile(_ti=tile_idx, _sub=sub, _nv=norm_vecs, _cs=c_s):
                local_r_t = _i(_ti * tile_rows) + r16
                in_tile_t = (
                    (_i(1) == _i(1))
                    if fx.const_expr(tile_rows == 16)
                    else (r16 < _i(tile_rows))
                )
                safe_local_r_t = in_tile_t.select(
                    fx.min(local_r_t, _i(blk_rows - 1)), _i(0)
                )
                global_r_t = r0 + local_r_t
                row_live_t = in_tile_t & (global_r_t < r_end)
                safe_global_r_t = row_live_t.select(global_r_t, _i(0))
                rrms_l = [
                    lds[
                        _i(OUT_RRMS_OFF) + safe_local_r_t * _i(num_queries) + _i(qq)
                    ].bitcast(fx.Float32)
                    for qq in range(num_queries)
                ]
                m_sub = tiles_mixed[_ti][_sub * num_queries : (_sub + 1) * num_queries]
                _store_normed_output(
                    m_sub,
                    _nv,
                    rrms_l,
                    safe_global_r_t,
                    _cs,
                    row_live_t,
                    rows,
                    hidden,
                    num_queries,
                    out_base,
                    out_bases=out_bases,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                )

            if tile_idx == 0:
                _emit_sub_tile(tile_idx, sub, norm_vecs, c_s)
            else:
                tile_live = (r0 + _i(tile_idx * tile_rows)) < r_end
                _scf_if_void(
                    tile_live,
                    lambda _ti=tile_idx, _sub=sub, _nv=norm_vecs, _cs=c_s, fn=_emit_sub_tile: (
                        fn(_ti, _sub, _nv, _cs)
                    ),
                )

    fx.barrier()


def _verify_1pass_run_block_wide(
    ctx,
    rt,
    pages,
    step,
    site,
    lds,
    col_cta: fx.Int32,
    cohort_idx: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col_base: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    fmb_base: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    na_col: int,
    col_subs: int,
    g_max: int,
    tile_rows: int,
    out_bases: tuple[fx.Int64, ...] | None,
    delta_peer,
    codec: exchange.LineCodec,
    peer_two_shot_gpr: int,
    tap_base: fx.Int64 | None,
    tap_write,
    tap_slot: fx.Int32 | None,
    tap_total: int,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int,
    r0: fx.Int32,
    r_end: fx.Int32,
    join_round: int | fx.Int32,
) -> None:
    tiles_sources = _stage1_verify_1pass_wide(
        lds,
        col_cta,
        wave,
        r16,
        lane16,
        col_base,
        blocks_base,
        partial_base,
        delta_base,
        query_base,
        sconv_state_base,
        sconv_w_base,
        sconv_slot_base,
        sconv_window_base,
        pay_part_base_grp,
        nb,
        commit_block,
        commit_slot,
        bypass_attnres,
        has_delta,
        rows=rows,
        q=q,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        sconv_slots=sconv_slots,
        sconv_state_f32=sconv_state_f32,
        sconv_weight_f32=sconv_weight_f32,
        sconv_time_first=sconv_time_first,
        sconv_window_reqs=sconv_window_reqs,
        sconv_window_dedup=sconv_window_dedup,
        sconv_slot_zero_guard=sconv_slot_zero_guard,
        na_col=na_col,
        col_subs=col_subs,
        g_max=g_max,
        tile_rows=tile_rows,
        delta_peer=delta_peer,
        codec=codec,
        peer_two_shot_gpr=peer_two_shot_gpr,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
        r_end=r_end,
    )

    part_tag = _ar_join_tag(step, site, sub_id, join_round)
    _xcd_l2_join(
        ctx,
        rt,
        pages.control,
        fmb_base,
        FLG_PART,
        cohort_idx,
        col_cta,
        na_col,
        part_tag,
        tid,
        False,
    )

    _stage2_msq_join2_wide(
        ctx,
        rt,
        pages,
        step,
        site,
        col_cta,
        cohort_idx,
        tid,
        lane,
        wave,
        r16,
        lane16,
        col_base,
        pay_part_base_grp,
        pay_msq_base_grp,
        fmb_base,
        nb,
        bypass_attnres,
        tiles_sources,
        norm_base,
        out_base,
        rows=rows,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        eps=eps,
        sub_id=sub_id,
        na_col=na_col,
        col_subs=col_subs,
        g_max=g_max,
        tile_rows=tile_rows,
        out_bases=out_bases,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
        r_end=r_end,
        join_round=join_round,
    )


def _use_wide_xcd_1pass(
    rows: int, q: int, hidden: int, num_queries: int, sconv_state_f32: bool
) -> bool:
    """Use XCD-local wide 1-pass verify (16x9x512 for 1Q, 8x18x256 for 3Q) on H=4608, rows > 32."""
    if hidden != 4608 or rows <= 32:
        return False
    tile_rows = _verify_1pass_tile_rows(q, sconv_state_f32)
    if num_queries == 1:
        return ((rows + tile_rows - 1) // tile_rows) >= 2
    return ((rows + 2 * tile_rows - 1) // (2 * tile_rows)) >= 2


@flyc.jit
def _fused_verify_attnres_1pass_wide(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    kind: str,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    signal_x_ready: bool,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """XCD-local wide 1-pass verify: 16x9 (512 cols, 1 tile) for 1Q and 8x18 (256 cols, 2 tiles) for 3Q."""
    tile_rows = _verify_1pass_tile_rows(q, sconv_state_f32)
    na_xready = hidden // COLS
    sub_id = X_READY_SUB[kind]
    lds = pages.ink_ar_lds
    part_stride = 2 if num_queries == 1 else 4
    msq_stride = 1 if num_queries == 1 else 4

    is_16x9 = num_queries == 1
    na_col = 9 if is_16x9 else 18
    col_subs = 4 if is_16x9 else 2
    col_stride = 512 if is_16x9 else 256
    blk_rows_eff = tile_rows if is_16x9 else (2 * tile_rows)
    num_row_blocks = (rows + blk_rows_eff - 1) // blk_rows_eff
    g_max = min(num_row_blocks, 16 if is_16x9 else 8)

    cta_pstride = _cta_part_stride(
        na_col, blk_rows_eff, _part_row_words(slots, part_stride, False), g_groups=g_max
    )
    cta_mstride = _cta_msq_stride(na_col, blk_rows_eff, msq_stride, g_groups=g_max)
    fmb_base = _ubase(fmb_buf)

    active_xcds = min(num_row_blocks, 8) if is_16x9 else g_max
    k_max = 1 if (not is_16x9 or num_row_blocks <= 8) else 2
    req_per_xcd = na_col * k_max

    xcd_ok = _i(1) == _i(1)
    for xx in fx.range_constexpr(active_xcds):
        cnt_x = pages.control[rtm.WorkerWord.XCD_COUNT_BASE + xx]
        xcd_ok = xcd_ok & (cnt_x >= _i(req_per_xcd))
    if ~xcd_ok:
        if ctx.tid == _i(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                pages.control,
                rtm.ExitStatus.RESIDENCY_TIMEOUT,
                stop_on_timeout=bool(getattr(rt, "stop_on_timeout", False)),
            )
        fx.barrier()

    xcd = mem.readfirstlane(fx.Int32(ctx.xcd_id))
    c_rank = mem.readfirstlane(fx.Int32(ctx.xcd_rank))
    cohort_k = (
        _i(0)
        if fx.const_expr(k_max == 1)
        else mem.readfirstlane(fx.Int32(c_rank // _i(na_col)))
    )
    col_cta = (
        c_rank
        if fx.const_expr(k_max == 1)
        else mem.readfirstlane(fx.Int32(c_rank % _i(na_col)))
    )
    grp = (cohort_k * _i(active_xcds) + xcd) if fx.const_expr(k_max > 1) else xcd
    cohort_idx = (xcd * _i(k_max) + cohort_k) if fx.const_expr(k_max > 1) else xcd
    g_active = _i(g_max)

    if (
        xcd_ok
        & (xcd < _i(active_xcds))
        & (c_rank < _i(req_per_xcd))
        & (grp < _i(g_max))
    ):
        tid = ctx.tid
        pay_part_base_grp = _ubase(fmb_buf, PAY_PART) + fx.Int64(
            grp * _i(na_col * cta_pstride) * _i(4)
        )
        pay_msq_base_grp = _ubase(fmb_buf, PAY_MSQ) + fx.Int64(
            grp * _i(na_col * cta_mstride) * _i(4)
        )

        if fx.const_expr(num_row_blocks <= g_max):
            r0 = grp * _i(blk_rows_eff)
            r_end = fx.min(r0 + _i(blk_rows_eff), _i(rows))
            lane_b = tid % _i(LANES)
            wave_b = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
            r16_b = tid // _i(16)
            lane16_b = tid % _i(16)
            col_base_b = col_cta * _i(col_stride)
            _verify_1pass_run_block_wide(
                ctx,
                rt,
                pages,
                step,
                site,
                lds,
                col_cta,
                cohort_idx,
                tid,
                lane_b,
                wave_b,
                r16_b,
                lane16_b,
                col_base_b,
                blocks_base,
                partial_base,
                delta_base,
                query_base,
                norm_base,
                out_base,
                sconv_state_base,
                sconv_w_base,
                sconv_slot_base,
                sconv_window_base,
                pay_part_base_grp,
                pay_msq_base_grp,
                fmb_base,
                nb,
                commit_block,
                commit_slot,
                bypass_attnres,
                has_delta,
                rows=rows,
                q=q,
                hidden=hidden,
                slots=slots,
                num_queries=num_queries,
                eps=eps,
                sub_id=sub_id,
                sconv_slots=sconv_slots,
                sconv_state_f32=sconv_state_f32,
                sconv_weight_f32=sconv_weight_f32,
                sconv_time_first=sconv_time_first,
                sconv_window_reqs=sconv_window_reqs,
                sconv_window_dedup=sconv_window_dedup,
                sconv_slot_zero_guard=sconv_slot_zero_guard,
                na_col=na_col,
                col_subs=col_subs,
                g_max=g_max,
                tile_rows=tile_rows,
                out_bases=out_bases,
                delta_peer=delta_peer,
                codec=codec,
                peer_two_shot_gpr=peer_two_shot_gpr,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
                blk_rows=blk_rows_eff,
                r0=r0,
                r_end=r_end,
                join_round=0,
            )
        else:
            for blk in range(grp, _i(num_row_blocks), g_active):
                blk_i = _i(blk)
                r0 = blk_i * _i(blk_rows_eff)
                r_end = fx.min(r0 + _i(blk_rows_eff), _i(rows))
                join_round = blk_i // g_active
                tid_b = rtm._launder_tid(tid)
                lane_b = tid_b % _i(LANES)
                wave_b = mem.readfirstlane(fx.Int32(tid_b // _i(LANES)))
                r16_b = tid_b // _i(16)
                lane16_b = tid_b % _i(16)
                col_base_b = col_cta * _i(col_stride)
                _verify_1pass_run_block_wide(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    lds,
                    col_cta,
                    cohort_idx,
                    tid_b,
                    lane_b,
                    wave_b,
                    r16_b,
                    lane16_b,
                    col_base_b,
                    blocks_base,
                    partial_base,
                    delta_base,
                    query_base,
                    norm_base,
                    out_base,
                    sconv_state_base,
                    sconv_w_base,
                    sconv_slot_base,
                    sconv_window_base,
                    pay_part_base_grp,
                    pay_msq_base_grp,
                    fmb_base,
                    nb,
                    commit_block,
                    commit_slot,
                    bypass_attnres,
                    has_delta,
                    rows=rows,
                    q=q,
                    hidden=hidden,
                    slots=slots,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    sconv_slots=sconv_slots,
                    sconv_state_f32=sconv_state_f32,
                    sconv_weight_f32=sconv_weight_f32,
                    sconv_time_first=sconv_time_first,
                    sconv_window_reqs=sconv_window_reqs,
                    sconv_window_dedup=sconv_window_dedup,
                    sconv_slot_zero_guard=sconv_slot_zero_guard,
                    na_col=na_col,
                    col_subs=col_subs,
                    g_max=g_max,
                    tile_rows=tile_rows,
                    out_bases=out_bases,
                    delta_peer=delta_peer,
                    codec=codec,
                    peer_two_shot_gpr=peer_two_shot_gpr,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                    blk_rows=blk_rows_eff,
                    r0=r0,
                    r_end=r_end,
                    join_round=join_round,
                )

        if fx.const_expr(signal_x_ready):
            _spatial_signal_x_ready(
                ctx,
                rt,
                pages.control,
                fmb_buf,
                step,
                site,
                sub_id,
                na_col,
                g_max,
                g_active,
                grp,
                col_cta,
                tid,
                single_wave=False,
                na_xready=na_xready,
            )


@flyc.jit
def _fused_verify_attnres_1pass(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    kind: str,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    signal_x_ready: bool,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-pass ``q > 1`` verify ``sconv+window -> residual/commit -> BlockAttnRes -> RMSNorm``."""
    if fx.const_expr(
        _use_wide_xcd_1pass(rows, q, hidden, num_queries, sconv_state_f32)
    ):
        _fused_verify_attnres_1pass_wide(
            ctx,
            rt,
            pages,
            fmb_buf,
            step,
            site,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            out_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            sconv_window_base,
            nb,
            commit_block,
            commit_slot,
            bypass_attnres,
            has_delta,
            rows=rows,
            q=q,
            hidden=hidden,
            slots=slots,
            num_queries=num_queries,
            eps=eps,
            kind=kind,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_window_reqs=sconv_window_reqs,
            sconv_window_dedup=sconv_window_dedup,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            signal_x_ready=signal_x_ready,
            out_bases=out_bases,
            delta_peer=delta_peer,
            codec=codec,
            peer_two_shot_gpr=peer_two_shot_gpr,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        return

    na = hidden // COLS
    tile_rows = _verify_1pass_tile_rows(q, sconv_state_f32)
    max_blk_rows = 2 * tile_rows
    num_row_blocks = (rows + max_blk_rows - 1) // max_blk_rows
    g_max = min(num_row_blocks, MAX_SPATIAL_CTAS // na)
    assert g_max >= 1

    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    g_active = (
        _i(1)
        if fx.const_expr(g_max == 1)
        else mem.readfirstlane(fx.max(_i(1), fx.min(_i(g_max), ctx.workers // _i(na))))
    )
    if wid < g_active * _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        grp = (
            _i(0)
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid // _i(na)))
        )
        col_cta = (
            wid
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid % _i(na)))
        )
        col = col_cta * _i(COLS) + lane16 * _i(8)

        sub_id = X_READY_SUB[kind]
        lds = pages.ink_ar_lds
        ar_stride = _iod_ar_stride(g_max * na)
        blk_rows_eff = rows if num_row_blocks == 1 else max_blk_rows
        part_stride = 2 if num_queries == 1 else 4
        cta_pstride = _cta_part_stride(
            na, blk_rows_eff, _part_row_words(slots, part_stride, False), g_groups=g_max
        )
        msq_stride = 1 if num_queries == 1 else 4
        cta_mstride = _cta_msq_stride(na, blk_rows_eff, msq_stride, g_groups=g_max)
        pay_part_base_grp = _ubase(fmb_buf, PAY_PART) + fx.Int64(
            grp * _i(na * cta_pstride) * _i(4)
        )
        pay_msq_base_grp = _ubase(fmb_buf, PAY_MSQ) + fx.Int64(
            grp * _i(na * cta_mstride) * _i(4)
        )

        if fx.const_expr(num_row_blocks == 1):
            _verify_1pass_run_block(
                ctx,
                rt,
                pages,
                step,
                site,
                lds,
                wid,
                col_cta,
                grp,
                tid,
                lane,
                wave,
                r16,
                lane16,
                col,
                blocks_base,
                partial_base,
                delta_base,
                query_base,
                norm_base,
                out_base,
                sconv_state_base,
                sconv_w_base,
                sconv_slot_base,
                sconv_window_base,
                pay_part_base_grp,
                pay_msq_base_grp,
                nb,
                commit_block,
                commit_slot,
                bypass_attnres,
                has_delta,
                rows=rows,
                q=q,
                hidden=hidden,
                slots=slots,
                num_queries=num_queries,
                eps=eps,
                sub_id=sub_id,
                sconv_slots=sconv_slots,
                sconv_state_f32=sconv_state_f32,
                sconv_weight_f32=sconv_weight_f32,
                sconv_time_first=sconv_time_first,
                sconv_window_reqs=sconv_window_reqs,
                sconv_window_dedup=sconv_window_dedup,
                sconv_slot_zero_guard=sconv_slot_zero_guard,
                g_max=g_max,
                tile_rows=tile_rows,
                ar_stride=ar_stride,
                na=na,
                out_bases=out_bases,
                delta_peer=delta_peer,
                codec=codec,
                peer_two_shot_gpr=peer_two_shot_gpr,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
                blk_rows=None,
                r0=None,
                join_round=0,
            )
        else:
            for blk in range(grp, _i(num_row_blocks), g_active):
                blk_i = _i(blk)
                r0 = blk_i * _i(max_blk_rows)
                join_round = blk_i // g_active
                tid_b = rtm._launder_tid(tid)
                lane_b = tid_b % _i(LANES)
                wave_b = mem.readfirstlane(fx.Int32(tid_b // _i(LANES)))
                r16_b = tid_b // _i(16)
                lane16_b = tid_b % _i(16)
                col_b = col_cta * _i(COLS) + lane16_b * _i(8)
                _verify_1pass_run_block(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    lds,
                    wid,
                    col_cta,
                    grp,
                    tid_b,
                    lane_b,
                    wave_b,
                    r16_b,
                    lane16_b,
                    col_b,
                    blocks_base,
                    partial_base,
                    delta_base,
                    query_base,
                    norm_base,
                    out_base,
                    sconv_state_base,
                    sconv_w_base,
                    sconv_slot_base,
                    sconv_window_base,
                    pay_part_base_grp,
                    pay_msq_base_grp,
                    nb,
                    commit_block,
                    commit_slot,
                    bypass_attnres,
                    has_delta,
                    rows=rows,
                    q=q,
                    hidden=hidden,
                    slots=slots,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    sconv_slots=sconv_slots,
                    sconv_state_f32=sconv_state_f32,
                    sconv_weight_f32=sconv_weight_f32,
                    sconv_time_first=sconv_time_first,
                    sconv_window_reqs=sconv_window_reqs,
                    sconv_window_dedup=sconv_window_dedup,
                    sconv_slot_zero_guard=sconv_slot_zero_guard,
                    g_max=g_max,
                    tile_rows=tile_rows,
                    ar_stride=ar_stride,
                    na=na,
                    out_bases=out_bases,
                    delta_peer=delta_peer,
                    codec=codec,
                    peer_two_shot_gpr=peer_two_shot_gpr,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                    blk_rows=max_blk_rows,
                    r0=r0,
                    join_round=join_round,
                )

        if fx.const_expr(signal_x_ready):
            _spatial_signal_x_ready(
                ctx,
                rt,
                pages.control,
                fmb_buf,
                step,
                site,
                sub_id,
                na,
                g_max,
                g_active,
                grp,
                col_cta,
                tid,
                single_wave=False,
            )


# ---------------------------------------------------------------------------
# Single-XCD 8x9=72-CTA 1-join Gram AttnRes (q == 1, B in {8, 16, 24, 32}, 0 LDS)
# ---------------------------------------------------------------------------


@flyc.jit
def _xcd_l2_join(
    ctx,
    rt,
    ctrl_words,
    fmb_base: fx.Int64,
    flg_base_word: int | fx.Int32,
    cohort_idx: fx.Int32,
    c: fx.Int32,
    nc: int,
    tag: fx.Int32,
    tid: fx.Int32,
    single_wave: bool,
):
    """Single-XCD lockstep join across ``nc`` CTAs on ``cohort_idx`` (``AGENT`` flags and ``AGENT`` L2 payload)."""
    xcd_flg_word = _i(flg_base_word) + cohort_idx * _i(nc * FSTRIDE)
    if fx.const_expr(single_wave):
        if mem.readfirstlane(fx.Int32(tid)) < _i(LANES):
            rtm.wait_stores()
            if tid == _i(0):
                addr = fmb_base + fx.Int64(xcd_flg_word + c * _i(FSTRIDE)) * fx.Int64(4)
                p = fx.inttoptr(
                    fx.PointerType.get(
                        fx.Int32.ir_type,
                        address_space=fx.AddressSpace.Global,
                        alignment=4,
                    ),
                    addr,
                )
                fx.generic_store(
                    p, tag, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT
                )
    else:
        rtm.wait_stores()
        fx.barrier()
        if tid == _i(0):
            addr = fmb_base + fx.Int64(xcd_flg_word + c * _i(FSTRIDE)) * fx.Int64(4)
            p = fx.inttoptr(
                fx.PointerType.get(
                    fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
                ),
                addr,
            )
            fx.generic_store(p, tag, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT)

    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(tid)) < _i(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)))
    )
    if do_wait:
        lane = fx.Int32(tid) % _i(LANES)
        valid = lane < _i(nc)
        safe_off = xcd_flg_word + valid.select(lane * _i(FSTRIDE), _i(0))
        poll_addr = fmb_base + fx.Int64(safe_off) * fx.Int64(4)
        p_poll = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            ),
            poll_addr,
        )
        start = rtm.realtime()
        timed_out = _i(0)
        ready = _i(0)
        while (ready == _i(0)) & (timed_out == _i(0)):
            seen = fx.generic_load(
                p_poll, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT
            )
            behind = fx.Int64(
                fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
            )
            ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                timed_out = _i(1)
        if timed_out != _i(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                ctrl_words,
                rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                stop_on_timeout=stop_on_timeout,
            )

    if fx.const_expr(not single_wave):
        fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


def _stage1_xcd_cohort(
    c: fx.Int32,
    lane: fx.Int32,
    col: fx.Int32,
    col_live,
    safe_local_r: fx.Int32,
    safe_r: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    xcd_pay_part_base: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    lanes_per_row: int,
    part_stride: int,
    row_words: int,
    cta_pstride: int,
    xcd_part_lim: int,
    with_delta: bool,
    with_sconv: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_slot_zero_guard: bool,
    sconv_track_base: fx.Int64 | None,
    delta_peer,
    codec: exchange.LineCodec,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    pay_local_r: fx.Int32 | None = None,
):
    sc_active = col_live & has_delta
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    nb_before = commit_block.select(commit_slot, nb) if with_delta else nb
    old_bf16, raw_hist_bf16, dl_bf16, _, _, _, _, _, _ = _load_stage1_tile_inputs(
        blocks_base,
        partial_base,
        delta_base,
        sconv_state_base,
        sconv_slot_base,
        safe_r,
        safe_r,
        col,
        col_live,
        sc_active,
        sc_active,
        nb_before,
        rows=rows,
        hidden=hidden,
        slots=slots,
        slot_extent=rows,
        with_delta=with_delta,
        with_sconv=False,
        sconv_slots=sconv_slots,
        state_elem=state_elem,
        sconv_time_first=sconv_time_first,
        sconv_slot_zero_guard=sconv_slot_zero_guard,
        sconv_track_base=sconv_track_base,
        delta_peer=delta_peer,
    )

    old_f32 = old_bf16.to(fx.Float32)
    hist_bf16 = _commit_blocks_and_hist(
        blocks_base,
        old_bf16,
        raw_hist_bf16,
        safe_r,
        col,
        col_live,
        commit_block,
        commit_slot,
        rows=rows,
        slots=slots,
        hidden=hidden,
        with_delta=with_delta,
    )
    hist_pairs = [_bf16_pairs(v) for v in hist_bf16]

    lane0_ok = lane == _i(0)
    pay_r = safe_local_r if pay_local_r is None else pay_local_r
    cta_base = c * _i(cta_pstride) + pay_r * _i(row_words)

    q_vecs = _load_stage1_queries(
        query_base,
        col,
        nb,
        bypass_attnres,
        hidden=hidden,
        num_queries=num_queries,
        col_live=col_live,
    )
    for s in range(slots):
        _scf_if_void(
            _i(s) < nb,
            lambda s=s: _emit_part_entry(
                xcd_pay_part_base,
                cta_base,
                lane0_ok,
                xcd_part_lim,
                s,
                hist_bf16[s].to(fx.Float32),
                hist_pairs[s],
                q_vecs,
                part_stride,
                num_queries,
                lanes_per_row=lanes_per_row,
                col_live=col_live,
            ),
        )
    _emit_gram_hh(
        xcd_pay_part_base,
        cta_base,
        lane0_ok,
        xcd_part_lim,
        nb,
        hist_pairs,
        slots,
        part_stride,
        lanes_per_row=lanes_per_row,
        col_live=col_live,
    )

    if with_delta:
        dl_f32 = (
            _load_peer_vec8(delta_peer, codec, rows, safe_r, col, peer_two_shot_gpr)
            if delta_peer is not None
            else dl_bf16.to(fx.Float32)
        )
        if with_sconv:
            slot_id = mem.load(
                sconv_slot_base,
                safe_r,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=rows,
            )
            track_slot = (
                mem.load(
                    sconv_track_base,
                    safe_r,
                    fx.Int32,
                    1,
                    mem.CachePolicy.CACHED,
                    extent=rows,
                )
                if sconv_track_base is not None
                else None
            )
            s0, s1, s2, st_off_eff, state_total = sconv.load_sconv_state_vec8(
                sconv_state_base,
                slot_id,
                col,
                hidden,
                sconv_slots,
                sc_active,
                state_elem=state_elem,
                time_first=sconv_time_first,
                slot_zero_guard=sconv_slot_zero_guard,
                policy=mem.CachePolicy.AGENT,
            )
            w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
                sconv_w_base, col, hidden, sc_active, weight_elem=weight_elem
            )
            dl_f32 = _apply_sconv_fma(
                dl_f32,
                s0,
                s1,
                s2,
                w0,
                w1,
                w2,
                w3,
                sconv_state_base,
                st_off_eff,
                state_total,
                state_elem,
                channels=hidden,
                max_slots=sconv_slots,
                col=col,
                active=sc_active,
                track_slot=track_slot,
                time_first=sconv_time_first,
                slot_zero_guard=sconv_slot_zero_guard,
            )
        partial_bf16 = _finish_partial_and_store(
            partial_base,
            old_f32,
            dl_f32,
            safe_r,
            col,
            sc_active,
            commit_block,
            has_delta,
            rows=rows,
            hidden=hidden,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        partial_src = partial_bf16.to(fx.Float32)
        q_vecs_p = _load_stage1_queries(
            query_base,
            col,
            nb,
            bypass_attnres,
            hidden=hidden,
            num_queries=num_queries,
            col_live=col_live,
        )
    else:
        partial_bf16 = old_bf16
        partial_src = old_f32
        q_vecs_p = q_vecs

    partial_pairs = _bf16_pairs(partial_bf16)
    _emit_part_entry(
        xcd_pay_part_base,
        cta_base,
        lane0_ok,
        xcd_part_lim,
        slots,
        partial_src,
        partial_pairs,
        q_vecs_p,
        part_stride,
        num_queries,
        lanes_per_row=lanes_per_row,
        col_live=col_live,
    )
    _emit_gram_hp(
        xcd_pay_part_base,
        cta_base,
        lane0_ok,
        xcd_part_lim,
        nb,
        hist_pairs,
        partial_pairs,
        slots,
        part_stride,
        lanes_per_row=lanes_per_row,
        col_live=col_live,
    )

    return hist_bf16 + [partial_bf16]


def _xcd9_run_block(
    ctx,
    rt,
    pages,
    step,
    site,
    fmb_base: fx.Int64,
    cohort_idx: fx.Int32,
    c: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    col: fx.Int32,
    col_live,
    col_live_row,
    row_live,
    safe_local_r: fx.Int32,
    safe_r: fx.Int32,
    pay_local_r: fx.Int32,
    xcd_pay_part_base: fx.Int64,
    flg_word: int | fx.Int32,
    join_round: int | fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    lanes_per_row: int,
    part_stride: int,
    row_words: int,
    cta_pstride: int,
    xcd_part_lim: int,
    with_delta: bool,
    with_sconv: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_slot_zero_guard: bool,
    sconv_track_base: fx.Int64 | None,
    out_bases: tuple[fx.Int64, ...] | None,
    delta_peer,
    codec: exchange.LineCodec,
    peer_two_shot_gpr: int,
    tap_base: fx.Int64 | None,
    tap_write,
    tap_slot: fx.Int32 | None,
    tap_total: int,
    aux_tap_packed: bool,
    aux_tap_count: int,
    post_norm_tap: bool,
    even_rows: bool,
    single_wave: bool,
) -> None:
    ns = slots + 1

    def _do_stage1():
        return _stage1_xcd_cohort(
            c,
            lane,
            col,
            col_live_row,
            safe_local_r,
            safe_r,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            xcd_pay_part_base,
            nb,
            commit_block,
            commit_slot,
            bypass_attnres,
            has_delta,
            rows=rows,
            hidden=hidden,
            slots=slots,
            num_queries=num_queries,
            lanes_per_row=lanes_per_row,
            part_stride=part_stride,
            row_words=row_words,
            cta_pstride=cta_pstride,
            xcd_part_lim=xcd_part_lim,
            with_delta=with_delta,
            with_sconv=with_sconv,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            sconv_track_base=sconv_track_base,
            delta_peer=delta_peer,
            codec=codec,
            peer_two_shot_gpr=peer_two_shot_gpr,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
            pay_local_r=pay_local_r,
        )

    if fx.const_expr(even_rows):
        sources = _do_stage1()
    else:
        sources = _scf_if_vecs(
            row_live,
            ns,
            8,
            fx.BFloat16,
            _do_stage1,
            lambda: [_zeros_bf16_8() for _ in range(ns)],
        )

    part_tag = _ar_join_tag(step, site, sub_id, join_round)
    _xcd_l2_join(
        ctx,
        rt,
        pages.control,
        fmb_base,
        flg_word,
        cohort_idx,
        c,
        XCD_COHORT_NC,
        part_tag,
        tid,
        single_wave,
    )

    def _do_stage2():
        part_loads, g_w0 = _issue_part_slice(
            xcd_pay_part_base,
            pay_local_r * _i(row_words),
            lane,
            nb,
            XCD_COHORT_NC,
            slots,
            part_stride,
            cta_pstride,
            xcd_part_lim,
        )
        loaded_cross = _issue_cross_slice(
            xcd_pay_part_base,
            pay_local_r * _i(row_words),
            lane,
            nb,
            XCD_COHORT_NC,
            cta_pstride,
            xcd_part_lim,
            slots,
            part_stride,
        )
        sq_tot, dt_tots = _finish_part_row(part_loads, lane, g_w0, slots, num_queries)
        mixed, sq_all, w_by_q = _gram_softmax_and_mix(
            sources,
            sq_tot,
            dt_tots,
            lane % _i(16),
            nb,
            bypass_attnres,
            slots,
            num_queries,
            hidden,
            eps,
            bf16_tiles=True,
        )
        cross_accs = _accum_cross_slice(
            [_f(0.0) for _ in range(num_queries)],
            w_by_q,
            loaded_cross,
            slots,
            part_stride,
            num_queries,
        )
        out_rrms_list = _gram_out_rrms(
            sq_all, w_by_q, cross_accs, bypass_attnres, slots, num_queries, hidden, eps
        )
        norm_vecs = _load_norm_vecs(
            norm_base,
            col,
            hidden=hidden,
            num_queries=num_queries,
            col_live=col_live_row,
        )
        _store_normed_output(
            mixed,
            norm_vecs,
            out_rrms_list,
            safe_r,
            col,
            col_live_row,
            rows,
            hidden,
            num_queries,
            out_base,
            out_bases=out_bases,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )

    if fx.const_expr(even_rows):
        _do_stage2()
    else:
        _scf_if_void(row_live, _do_stage2)


@flyc.jit
def _fused_attnres_xcd9_gram(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    kind: str,
    with_delta: bool,
    with_sconv: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_slot_zero_guard: bool,
    sconv_track_base: fx.Int64 | None,
    signal_x_ready: bool,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-XCD 1-join Gram AttnRes+RMSNorm (4x9=36 CTAs at B=4, 8x9xK<=216 CTAs at B=8..256; 0 LDS, AGENT payload)."""
    xcd_cohorts = xcd9_cohorts(rows)
    cohort_ctas = xcd_cohorts * XCD_COHORT_NC
    r_xcd = rows // xcd_cohorts
    r_xcd_blk = min(r_xcd, WAVES)
    num_xcd_blocks = (r_xcd + WAVES - 1) // WAVES
    k_max = min(XCD_MAX_K, num_xcd_blocks)

    xcd_ok = _i(1) == _i(1)
    min_xcd_cnt = pages.control[rtm.WorkerWord.XCD_COUNT_BASE]
    for xx in fx.range_constexpr(xcd_cohorts):
        cnt_x = pages.control[rtm.WorkerWord.XCD_COUNT_BASE + xx]
        xcd_ok = xcd_ok & (cnt_x >= _i(XCD_COHORT_NC))
        if fx.const_expr(xx > 0):
            min_xcd_cnt = fx.min(min_xcd_cnt, cnt_x)
    if ~xcd_ok:
        if ctx.tid == _i(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                pages.control,
                rtm.ExitStatus.RESIDENCY_TIMEOUT,
                stop_on_timeout=bool(getattr(rt, "stop_on_timeout", False)),
            )
        fx.barrier()

    if fx.const_expr(k_max == 1):
        k_active = _i(1)
    elif fx.const_expr(k_max == 2):
        k_active = mem.readfirstlane(
            (min_xcd_cnt >= _i(2 * XCD_COHORT_NC)).select(_i(2), _i(1))
        )
    else:
        k_active = mem.readfirstlane(
            (min_xcd_cnt >= _i(3 * XCD_COHORT_NC)).select(
                _i(3), (min_xcd_cnt >= _i(2 * XCD_COHORT_NC)).select(_i(2), _i(1))
            )
        )

    xcd = mem.readfirstlane(fx.Int32(ctx.xcd_id))
    c_rank = mem.readfirstlane(fx.Int32(ctx.xcd_rank))
    cohort_k = (
        _i(0)
        if fx.const_expr(k_max == 1)
        else mem.readfirstlane(fx.Int32(c_rank // _i(XCD_COHORT_NC)))
    )
    c = (
        c_rank
        if fx.const_expr(k_max == 1)
        else mem.readfirstlane(fx.Int32(c_rank % _i(XCD_COHORT_NC)))
    )
    cohort_ok = (
        (c_rank < _i(XCD_COHORT_NC))
        if fx.const_expr(k_max == 1)
        else (cohort_k < k_active)
    )

    if xcd_ok & (xcd < _i(xcd_cohorts)) & cohort_ok:
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        cols_per_cta = hidden // XCD_COHORT_NC
        lanes_per_row = cols_per_cta // 8
        single_wave = r_xcd == 1
        sub_id = X_READY_SUB[kind]
        part_stride = 2 if num_queries == 1 else 4

        lane_clamped = fx.min(lane, _i(lanes_per_row - 1))
        col_live = lane < _i(lanes_per_row)
        col = c * _i(cols_per_cta) + lane_clamped * _i(8)

        row_words = _part_row_words(slots, part_stride, True)
        cta_pstride = ((r_xcd_blk * row_words + 31) // 32) * 32
        xcd_part_lim = XCD_COHORT_NC * cta_pstride
        # Fixed per-cohort scratch stride sized for max num_queries=3 (part_stride=4) so 1Q and 3Q
        # phases never shift XCD scratch ownership across generations.
        max_row_words = _part_row_words(slots, 4, True)
        max_cta_pstride = ((r_xcd_blk * max_row_words + 31) // 32) * 32
        xcd_part_stride = XCD_COHORT_NC * max_cta_pstride
        slot_part_words = xcd_cohorts * k_max * xcd_part_stride
        n_flg_slots = FLG_SLOTS if num_xcd_blocks > 1 else 1
        assert n_flg_slots * slot_part_words <= PAY_MSQ - PAY_PART
        assert (
            n_flg_slots * xcd_cohorts * k_max * XCD_COHORT_NC * FSTRIDE
            <= FLG_DONE - FLG_PART
        )
        fmb_base = _ubase(fmb_buf)

        if fx.const_expr(num_xcd_blocks == 1):
            safe_local_r = fx.min(wave, _i(r_xcd - 1))
            safe_r = xcd * _i(r_xcd) + safe_local_r
            even_rows = r_xcd >= WAVES
            row_live = wave < _i(r_xcd)
            col_live_row = (
                col_live if fx.const_expr(even_rows) else (col_live & row_live)
            )
            xcd_pay_part_base = _ubase(fmb_buf, PAY_PART) + fx.Int64(
                xcd * _i(xcd_part_stride) * _i(4)
            )
            _xcd9_run_block(
                ctx,
                rt,
                pages,
                step,
                site,
                fmb_base,
                xcd,
                c,
                tid,
                lane,
                wave,
                col,
                col_live,
                col_live_row,
                row_live,
                safe_local_r,
                safe_r,
                safe_local_r,
                xcd_pay_part_base,
                FLG_PART,
                0,
                blocks_base,
                partial_base,
                delta_base,
                query_base,
                norm_base,
                out_base,
                sconv_state_base,
                sconv_w_base,
                sconv_slot_base,
                nb,
                commit_block,
                commit_slot,
                bypass_attnres,
                has_delta,
                rows=rows,
                hidden=hidden,
                slots=slots,
                num_queries=num_queries,
                eps=eps,
                sub_id=sub_id,
                lanes_per_row=lanes_per_row,
                part_stride=part_stride,
                row_words=row_words,
                cta_pstride=cta_pstride,
                xcd_part_lim=xcd_part_lim,
                with_delta=with_delta,
                with_sconv=with_sconv,
                sconv_slots=sconv_slots,
                sconv_state_f32=sconv_state_f32,
                sconv_weight_f32=sconv_weight_f32,
                sconv_time_first=sconv_time_first,
                sconv_slot_zero_guard=sconv_slot_zero_guard,
                sconv_track_base=sconv_track_base,
                out_bases=out_bases,
                delta_peer=delta_peer,
                codec=codec,
                peer_two_shot_gpr=peer_two_shot_gpr,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
                even_rows=even_rows,
                single_wave=single_wave,
            )
        else:
            even_xcd_rows = (r_xcd % WAVES) == 0
            cohort_global = xcd * _i(k_max) + cohort_k
            for blk in range(cohort_k, _i(num_xcd_blocks), k_active):
                blk_i = _i(blk)
                round_idx = blk_i // k_active
                pay_slot = round_idx & _i(1)
                xcd_pay_part_base = _ubase(fmb_buf, PAY_PART) + fx.Int64(
                    (
                        pay_slot * _i(slot_part_words)
                        + cohort_global * _i(xcd_part_stride)
                    )
                    * _i(4)
                )
                flg_word = _i(FLG_PART) + pay_slot * _i(
                    xcd_cohorts * k_max * XCD_COHORT_NC * FSTRIDE
                )
                tid_b = rtm._launder_tid(tid)
                lane_b = tid_b % _i(LANES)
                wave_b = mem.readfirstlane(fx.Int32(tid_b // _i(LANES)))
                lane_clamped_b = fx.min(lane_b, _i(lanes_per_row - 1))
                col_live_b = lane_b < _i(lanes_per_row)
                col_b = c * _i(cols_per_cta) + lane_clamped_b * _i(8)
                local_r = blk_i * _i(WAVES) + wave_b
                row_live = local_r < _i(r_xcd)
                safe_local_r = fx.min(local_r, _i(r_xcd - 1))
                safe_r = xcd * _i(r_xcd) + safe_local_r
                col_live_row = (
                    col_live_b
                    if fx.const_expr(even_xcd_rows)
                    else (col_live_b & row_live)
                )
                _xcd9_run_block(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    fmb_base,
                    cohort_global,
                    c,
                    tid_b,
                    lane_b,
                    wave_b,
                    col_b,
                    col_live_b,
                    col_live_row,
                    row_live,
                    safe_local_r,
                    safe_r,
                    wave_b,
                    xcd_pay_part_base,
                    flg_word,
                    round_idx,
                    blocks_base,
                    partial_base,
                    delta_base,
                    query_base,
                    norm_base,
                    out_base,
                    sconv_state_base,
                    sconv_w_base,
                    sconv_slot_base,
                    nb,
                    commit_block,
                    commit_slot,
                    bypass_attnres,
                    has_delta,
                    rows=rows,
                    hidden=hidden,
                    slots=slots,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    lanes_per_row=lanes_per_row,
                    part_stride=part_stride,
                    row_words=row_words,
                    cta_pstride=cta_pstride,
                    xcd_part_lim=xcd_part_lim,
                    with_delta=with_delta,
                    with_sconv=with_sconv,
                    sconv_slots=sconv_slots,
                    sconv_state_f32=sconv_state_f32,
                    sconv_weight_f32=sconv_weight_f32,
                    sconv_time_first=sconv_time_first,
                    sconv_slot_zero_guard=sconv_slot_zero_guard,
                    sconv_track_base=sconv_track_base,
                    out_bases=out_bases,
                    delta_peer=delta_peer,
                    codec=codec,
                    peer_two_shot_gpr=peer_two_shot_gpr,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                    even_rows=even_xcd_rows,
                    single_wave=False,
                )

        if fx.const_expr(signal_x_ready):
            x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
            slot_idx = xcd * _i(XCD_COHORT_NC) + c
            if fx.const_expr(k_max > 1):
                if cohort_k > _i(0):
                    _fmb_signal_done(
                        fmb_base,
                        _i(FLG_DONE) + (slot_idx * _i(k_max) + cohort_k) * _i(FSTRIDE),
                        x_tag,
                        tid,
                    )
                else:
                    if k_active > _i(1):
                        _fmb_poll_done(
                            ctx,
                            rt,
                            pages.control,
                            fmb_base,
                            _i(FLG_DONE) + (slot_idx * _i(k_max) + _i(1)) * _i(FSTRIDE),
                            k_active - _i(1),
                            FSTRIDE,
                            x_tag,
                        )
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_X_READY_BASE,
                        cohort_ctas * 4,
                        slot_idx * _i(4),
                        x_tag,
                        tid,
                        single_wave=False,
                    )
            else:
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_X_READY_BASE,
                    cohort_ctas * 4,
                    slot_idx * _i(4),
                    x_tag,
                    tid,
                    single_wave=single_wave,
                )
        if fx.const_expr(single_wave):
            fx.barrier()


def _stage1_active(
    col_cta: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    pay_part_base_grp: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    with_delta: bool,
    with_sconv: bool,
    bf16_tiles: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool = False,
    sconv_slot_zero_guard: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    g_max: int = 1,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    blk_rows: int | None = None,
    r0: fx.Int32 | None = None,
):
    """Unified Stage 1: load + compute + ``PAY_PART`` (FP32 for ``rows <= 16``, packed BF16 for ``rows > 16``)."""
    na = hidden // COLS
    blk_rows_eff = rows if blk_rows is None else blk_rows
    r0_eff = _i(0) if r0 is None else r0
    num_row_tiles = (blk_rows_eff + 15) // 16
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    use_gram = blk_rows_eff <= 4
    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, use_gram)
    cta_pstride = _cta_part_stride(na, blk_rows_eff, row_words, g_groups=g_max)
    assert g_max * na * cta_pstride <= PAY_MSQ - PAY_PART
    part_lim = na * cta_pstride
    nb_before = commit_block.select(commit_slot, nb) if with_delta else nb

    tiles_sources: list[list[fx.Vector]] = []
    for tile_idx in range(num_row_tiles):
        local_r = _i(tile_idx * 16) + r16
        safe_local_r = fx.min(local_r, _i(blk_rows_eff - 1))
        row_t = r0_eff + local_r
        row_live = row_t < _i(rows)
        safe_r = fx.min(row_t, _i(rows - 1))
        sc_active = row_live & has_delta

        old_bf16, raw_hist_bf16, dl_bf16, _, _, _, _, _, _ = _load_stage1_tile_inputs(
            blocks_base,
            partial_base,
            delta_base,
            sconv_state_base,
            sconv_slot_base,
            safe_r,
            safe_r,
            col,
            row_live,
            sc_active,
            sc_active,
            nb_before,
            rows=rows,
            hidden=hidden,
            slots=slots,
            slot_extent=rows,
            with_delta=with_delta,
            with_sconv=False,
            sconv_slots=sconv_slots,
            state_elem=state_elem,
            sconv_time_first=sconv_time_first,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            sconv_track_base=sconv_track_base,
            delta_peer=delta_peer,
        )

        old_f32 = old_bf16.to(fx.Float32)
        hist_bf16 = _commit_blocks_and_hist(
            blocks_base,
            old_bf16,
            raw_hist_bf16,
            safe_r,
            col,
            row_live,
            commit_block,
            commit_slot,
            rows=rows,
            slots=slots,
            hidden=hidden,
            with_delta=with_delta,
        )
        hist_pairs = [_bf16_pairs(v) for v in hist_bf16]
        hist_sources = None if bf16_tiles else [v.to(fx.Float32) for v in hist_bf16]
        part_lane_ok = row_live & (lane16 == _i(0))
        cta_base = col_cta * _i(cta_pstride) + safe_local_r * _i(row_words)

        q_vecs = _load_stage1_queries(
            query_base, col, nb, bypass_attnres, hidden=hidden, num_queries=num_queries
        )
        for s in range(slots):
            sv = hist_bf16[s].to(fx.Float32) if bf16_tiles else hist_sources[s]
            _scf_if_void(
                _i(s) < nb,
                lambda s=s, sv=sv, hp=hist_pairs[s], cb=cta_base, pok=part_lane_ok, qv=q_vecs: (
                    _emit_part_entry(
                        pay_part_base_grp,
                        cb,
                        pok,
                        part_lim,
                        s,
                        sv,
                        hp,
                        qv,
                        part_stride,
                        num_queries,
                    )
                ),
            )

        if use_gram:
            _emit_gram_hh(
                pay_part_base_grp,
                cta_base,
                part_lane_ok,
                part_lim,
                nb,
                hist_pairs,
                slots,
                part_stride,
            )

        if with_delta:
            dl_f32 = (
                _load_peer_vec8(delta_peer, codec, rows, safe_r, col, peer_two_shot_gpr)
                if delta_peer is not None
                else dl_bf16.to(fx.Float32)
            )
            if with_sconv:
                slot_id = mem.load(
                    sconv_slot_base,
                    safe_r,
                    fx.Int32,
                    1,
                    mem.CachePolicy.CACHED,
                    extent=rows,
                )
                track_slot = (
                    mem.load(
                        sconv_track_base,
                        safe_r,
                        fx.Int32,
                        1,
                        mem.CachePolicy.CACHED,
                        extent=rows,
                    )
                    if sconv_track_base is not None
                    else None
                )
                s0, s1, s2, st_off_eff, state_total = sconv.load_sconv_state_vec8(
                    sconv_state_base,
                    slot_id,
                    col,
                    hidden,
                    sconv_slots,
                    sc_active,
                    state_elem=state_elem,
                    time_first=sconv_time_first,
                    slot_zero_guard=sconv_slot_zero_guard,
                    policy=mem.CachePolicy.AGENT,
                )
                w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
                    sconv_w_base, col, hidden, has_delta, weight_elem=weight_elem
                )
                dl_f32 = _apply_sconv_fma(
                    dl_f32,
                    s0,
                    s1,
                    s2,
                    w0,
                    w1,
                    w2,
                    w3,
                    sconv_state_base,
                    st_off_eff,
                    state_total,
                    state_elem,
                    channels=hidden,
                    max_slots=sconv_slots,
                    col=col,
                    active=sc_active,
                    track_slot=track_slot,
                    time_first=sconv_time_first,
                    slot_zero_guard=sconv_slot_zero_guard,
                )
            partial_bf16 = _finish_partial_and_store(
                partial_base,
                old_f32,
                dl_f32,
                safe_r,
                col,
                sc_active,
                commit_block,
                has_delta,
                rows=rows,
                hidden=hidden,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
            )
            partial_src = partial_bf16.to(fx.Float32)
            q_vecs_p = _load_stage1_queries(
                query_base,
                col,
                nb,
                bypass_attnres,
                hidden=hidden,
                num_queries=num_queries,
            )
        else:
            partial_bf16 = old_bf16
            partial_src = old_f32
            q_vecs_p = q_vecs

        partial_pairs = _bf16_pairs(partial_bf16)
        _emit_part_entry(
            pay_part_base_grp,
            cta_base,
            part_lane_ok,
            part_lim,
            slots,
            partial_src,
            partial_pairs,
            q_vecs_p,
            part_stride,
            num_queries,
        )

        if use_gram:
            _emit_gram_hp(
                pay_part_base_grp,
                cta_base,
                part_lane_ok,
                part_lim,
                nb,
                hist_pairs,
                partial_pairs,
                slots,
                part_stride,
            )

        tiles_sources.append(
            (hist_bf16 + [partial_bf16])
            if bf16_tiles
            else (hist_sources + [partial_src])
        )

    return tiles_sources if bf16_tiles else tiles_sources[0]


def _generic_run_block(
    ctx,
    rt,
    pages,
    step,
    site,
    lds,
    col_cta: fx.Int32,
    grp: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    with_delta: bool,
    with_sconv: bool,
    bf16_tiles: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_slot_zero_guard: bool,
    sconv_track_base: fx.Int64 | None,
    g_max: int,
    ar_stride: int,
    na: int,
    out_bases: tuple[fx.Int64, ...] | None,
    delta_peer,
    codec: exchange.LineCodec,
    peer_two_shot_gpr: int,
    tap_base: fx.Int64 | None,
    tap_write,
    tap_slot: fx.Int32 | None,
    tap_total: int,
    aux_tap_packed: bool,
    aux_tap_count: int,
    post_norm_tap: bool,
    blk_rows: int | None,
    r0: fx.Int32 | None,
    join_round: int | fx.Int32,
) -> None:
    tiles_sources = _stage1_active(
        col_cta,
        r16,
        lane16,
        col,
        blocks_base,
        partial_base,
        delta_base,
        query_base,
        sconv_state_base,
        sconv_w_base,
        sconv_slot_base,
        pay_part_base_grp,
        nb,
        commit_block,
        commit_slot,
        bypass_attnres,
        has_delta,
        rows=rows,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        with_delta=with_delta,
        with_sconv=with_sconv,
        bf16_tiles=bf16_tiles,
        sconv_slots=sconv_slots,
        sconv_state_f32=sconv_state_f32,
        sconv_weight_f32=sconv_weight_f32,
        sconv_time_first=sconv_time_first,
        sconv_slot_zero_guard=sconv_slot_zero_guard,
        sconv_track_base=sconv_track_base,
        g_max=g_max,
        delta_peer=delta_peer,
        codec=codec,
        peer_two_shot_gpr=peer_two_shot_gpr,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
    )

    part_tag = _ar_join_tag(step, site, sub_id, join_round)
    _group_iod_join(
        ctx,
        rt,
        pages.control,
        iod.INK_IOD_AR_PART_BASE,
        na,
        g_max,
        ar_stride,
        grp,
        col_cta,
        part_tag,
        tid,
        single_wave=False,
        barrier_after=True,
    )

    _stage2_msq_join2(
        ctx,
        rt,
        pages,
        step,
        site,
        col_cta,
        grp,
        tid,
        lane,
        wave,
        r16,
        lane16,
        col,
        pay_part_base_grp,
        pay_msq_base_grp,
        nb,
        bypass_attnres,
        tiles_sources,
        norm_base,
        out_base,
        rows=rows,
        hidden=hidden,
        slots=slots,
        num_queries=num_queries,
        eps=eps,
        sub_id=sub_id,
        bf16_tiles=bf16_tiles,
        g_max=g_max,
        out_bases=out_bases,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        aux_tap_packed=aux_tap_packed,
        aux_tap_count=aux_tap_count,
        post_norm_tap=post_norm_tap,
        blk_rows=blk_rows,
        r0=r0,
        blk=join_round,
    )


# ---------------------------------------------------------------------------
# Core @flyc.jit fused Block AttnRes (+ optional ShortConv, commit, RMSNorm)
# ---------------------------------------------------------------------------


@flyc.jit
def fused_sconv_attnres_norm(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    out_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    nb: fx.Int32,
    commit_block,
    commit_slot: fx.Int32,
    bypass_attnres,
    has_delta,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    kind: str,
    with_delta: bool,
    with_sconv: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    signal_x_ready: bool = False,
    sconv_time_first: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    q: int = 1,
    sconv_window_base: fx.Int64 | None = None,
    sconv_window_reqs: int = 0,
    sconv_window_dedup: bool = True,
    sconv_slot_zero_guard: bool = False,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    aux_tap_post_norm: bool = False,
    allow_xcd_gram: bool = True,
):
    """Run ``[sconv ->] [residual/commit ->] BlockAttnRes -> RMSNorm`` on ``wid < hidden // 128`` (or spatial group) CTAs.

    Workers outside the active CTA set execute zero instructions and issue zero memory ops,
    leaving them free for cross-phase weight preloading in Island A / Island B at small ``rows``.
    """
    if fx.const_expr(rows <= 0 or rows > MAX_ROWS):
        raise ValueError(f"rows ({rows}) must be in [1, {MAX_ROWS}]")
    if fx.const_expr(q <= 0 or rows % q != 0):
        raise ValueError(f"rows ({rows}) must be a positive multiple of q ({q})")
    if fx.const_expr(peer_two_shot_gpr < 0):
        raise ValueError(
            f"peer_two_shot_gpr ({peer_two_shot_gpr}) must be non-negative"
        )
    if fx.const_expr(not (rtm.IOD_SYNC and hasattr(rt, "sync"))):
        raise ValueError("fused_sconv_attnres_norm requires IOD_SYNC=1 and rt.sync")

    post_norm_tap = bool(aux_tap_post_norm)

    if fx.const_expr(
        use_xcd9_gram(
            rows=rows,
            hidden=hidden,
            q=q,
            num_queries=num_queries,
            allow_xcd_gram=allow_xcd_gram,
        )
    ):
        _fused_attnres_xcd9_gram(
            ctx,
            rt,
            pages,
            fmb_buf,
            step,
            site,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            out_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            nb,
            commit_block,
            commit_slot,
            bypass_attnres,
            has_delta,
            rows=rows,
            hidden=hidden,
            slots=slots,
            num_queries=num_queries,
            eps=eps,
            kind=kind,
            with_delta=with_delta,
            with_sconv=with_sconv,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            sconv_track_base=sconv_track_base,
            signal_x_ready=signal_x_ready,
            out_bases=out_bases,
            delta_peer=delta_peer,
            codec=codec,
            peer_two_shot_gpr=peer_two_shot_gpr,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        return

    if fx.const_expr(with_delta and with_sconv and q > 1):
        if fx.const_expr(not _can_verify_1pass(rows, q, sconv_state_f32)):
            raise ValueError(
                f"1-pass verify unsupported for rows={rows}, q={q}, sconv_state_f32={sconv_state_f32}"
            )
        _fused_verify_attnres_1pass(
            ctx,
            rt,
            pages,
            fmb_buf,
            step,
            site,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            out_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            sconv_window_base,
            nb,
            commit_block,
            commit_slot,
            bypass_attnres,
            has_delta,
            rows=rows,
            q=q,
            hidden=hidden,
            slots=slots,
            num_queries=num_queries,
            eps=eps,
            kind=kind,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_window_reqs=sconv_window_reqs,
            sconv_window_dedup=sconv_window_dedup,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            signal_x_ready=signal_x_ready,
            out_bases=out_bases,
            delta_peer=delta_peer,
            codec=codec,
            peer_two_shot_gpr=peer_two_shot_gpr,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        return

    na = hidden // COLS
    num_row_blocks = (rows + ROW_BLOCK - 1) // ROW_BLOCK
    g_max = 1 if rows <= ROW_BLOCK else min(num_row_blocks, MAX_SPATIAL_CTAS // na)
    assert g_max >= 1

    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    g_active = (
        _i(1)
        if fx.const_expr(g_max == 1)
        else mem.readfirstlane(fx.max(_i(1), fx.min(_i(g_max), ctx.workers // _i(na))))
    )
    if wid < g_active * _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        grp = (
            _i(0)
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid // _i(na)))
        )
        col_cta = (
            wid
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid % _i(na)))
        )
        col = col_cta * _i(COLS) + lane16 * _i(8)

        ns = slots + 1
        sub_id = X_READY_SUB[kind]
        lds = pages.ink_ar_lds
        ar_stride = _iod_ar_stride(g_max * na)
        blk_rows_eff = rows if num_row_blocks == 1 else ROW_BLOCK
        part_stride = 2 if num_queries == 1 else 4
        use_gram = rows <= 4
        row_words = _part_row_words(slots, part_stride, use_gram)
        cta_pstride = _cta_part_stride(na, blk_rows_eff, row_words, g_groups=g_max)
        msq_stride = 1 if num_queries == 1 else 4
        cta_mstride = _cta_msq_stride(na, blk_rows_eff, msq_stride, g_groups=g_max)
        pay_part_base_grp = _ubase(fmb_buf, PAY_PART) + fx.Int64(
            grp * _i(na * cta_pstride) * _i(4)
        )
        pay_msq_base_grp = _ubase(fmb_buf, PAY_MSQ) + fx.Int64(
            grp * _i(na * cta_mstride) * _i(4)
        )

        if fx.const_expr(rows <= ROW_BLOCK):
            bf16_tiles = rows > 16
            active_waves = WAVES if bf16_tiles else (rows + 3) // 4
            single_wave = (not bf16_tiles) and (active_waves == 1)
            row_live = r16 < _i(rows)
            safe_r = fx.min(r16, _i(rows - 1))

            if fx.const_expr(use_gram):

                def _call_stage1_gram():
                    return _stage1_active(
                        col_cta,
                        r16,
                        lane16,
                        col,
                        blocks_base,
                        partial_base,
                        delta_base,
                        query_base,
                        sconv_state_base,
                        sconv_w_base,
                        sconv_slot_base,
                        pay_part_base_grp,
                        nb,
                        commit_block,
                        commit_slot,
                        bypass_attnres,
                        has_delta,
                        rows=rows,
                        hidden=hidden,
                        slots=slots,
                        num_queries=num_queries,
                        with_delta=with_delta,
                        with_sconv=with_sconv,
                        bf16_tiles=False,
                        sconv_slots=sconv_slots,
                        sconv_state_f32=sconv_state_f32,
                        sconv_weight_f32=sconv_weight_f32,
                        sconv_time_first=sconv_time_first,
                        sconv_slot_zero_guard=sconv_slot_zero_guard,
                        sconv_track_base=sconv_track_base,
                        g_max=1,
                        delta_peer=delta_peer,
                        codec=codec,
                        peer_two_shot_gpr=peer_two_shot_gpr,
                        tap_base=tap_base,
                        tap_write=tap_write,
                        tap_slot=tap_slot,
                        tap_total=tap_total,
                        aux_tap_packed=aux_tap_packed,
                        aux_tap_count=aux_tap_count,
                        post_norm_tap=post_norm_tap,
                    )

                if fx.const_expr(active_waves < WAVES):
                    sources = _scf_if_vecs(
                        wave < _i(active_waves),
                        ns,
                        8,
                        fx.Float32,
                        _call_stage1_gram,
                        lambda: [_zeros_f32_8() for _ in range(ns)],
                    )
                else:
                    sources = _call_stage1_gram()

                part_tag = _ar_join_tag(step, site, sub_id, 0)
                _group_iod_join(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_PART_BASE,
                    na,
                    1,
                    ar_stride,
                    grp,
                    col_cta,
                    part_tag,
                    tid,
                    single_wave=single_wave,
                    barrier_after=(rows > 1),
                )

                part_lim = na * cta_pstride
                if fx.const_expr(rows == 1):
                    # B=1 zero-LDS, zero-barrier Wave-0 register reduction + single-join Gram norm!
                    if wave == _i(0):
                        g_w0 = _choose_groups(na, ns, max_groups=LANES // ns)
                        s_per_g = na // g_w0
                        if fx.const_expr(na <= LANES and s_per_g <= 12):
                            part_loads, _ = _issue_part_slice(
                                pay_part_base_grp,
                                _i(0),
                                lane,
                                nb,
                                na,
                                slots,
                                part_stride,
                                cta_pstride,
                                part_lim,
                            )
                            loaded0 = _issue_cross_slice(
                                pay_part_base_grp,
                                _i(0),
                                lane,
                                nb,
                                na,
                                cta_pstride,
                                part_lim,
                                slots,
                                part_stride,
                            )
                            sq_tot, dt_tots = _finish_part_row(
                                part_loads, lane, g_w0, slots, num_queries
                            )
                            mixed_vecs, sq_all, w_by_q = _gram_softmax_and_mix(
                                sources,
                                sq_tot,
                                dt_tots,
                                lane16,
                                nb,
                                bypass_attnres,
                                slots,
                                num_queries,
                                hidden,
                                eps,
                            )
                            cross_accs = _accum_cross_slice(
                                [_f(0.0) for _ in range(num_queries)],
                                w_by_q,
                                loaded0,
                                slots,
                                part_stride,
                                num_queries,
                            )
                        else:
                            sq_tot, dt_tots = _wave0_reduce_part_row0(
                                pay_part_base_grp,
                                lane,
                                nb,
                                na,
                                slots,
                                num_queries,
                                part_stride,
                                cta_pstride,
                            )
                            mixed_vecs, sq_all, w_by_q = _gram_softmax_and_mix(
                                sources,
                                sq_tot,
                                dt_tots,
                                lane16,
                                nb,
                                bypass_attnres,
                                slots,
                                num_queries,
                                hidden,
                                eps,
                            )
                            cross_accs = [_f(0.0) for _ in range(num_queries)]
                            for c0 in fx.range_constexpr(0, na, LANES):
                                loaded = _issue_cross_slice(
                                    pay_part_base_grp,
                                    _i(0),
                                    _i(c0) + lane,
                                    nb,
                                    na,
                                    cta_pstride,
                                    part_lim,
                                    slots,
                                    part_stride,
                                )
                                cross_accs = _accum_cross_slice(
                                    cross_accs,
                                    w_by_q,
                                    loaded,
                                    slots,
                                    part_stride,
                                    num_queries,
                                )
                        out_rrms_list = _gram_out_rrms(
                            sq_all,
                            w_by_q,
                            cross_accs,
                            bypass_attnres,
                            slots,
                            num_queries,
                            hidden,
                            eps,
                        )
                        norm_vecs = _load_norm_vecs(
                            norm_base, col, hidden=hidden, num_queries=num_queries
                        )
                        _store_normed_output(
                            mixed_vecs,
                            norm_vecs,
                            out_rrms_list,
                            safe_r,
                            col,
                            row_live,
                            1,
                            hidden,
                            num_queries,
                            out_base,
                            out_bases=out_bases,
                            tap_base=tap_base,
                            tap_write=tap_write,
                            tap_slot=tap_slot,
                            tap_total=tap_total,
                            aux_tap_packed=aux_tap_packed,
                            aux_tap_count=aux_tap_count,
                            post_norm_tap=post_norm_tap,
                        )
                else:
                    nq_tot = rows * ns * part_stride
                    max_g_lds = max(1, (OUT_RRMS_OFF - RED_OFF) // nq_tot)
                    g_part = _choose_groups(
                        na, rows * ns, max_groups=min(12, max_g_lds)
                    )
                    _reduce_part_to_lds(
                        lds,
                        tid,
                        pay_part_base_grp,
                        nb,
                        na,
                        rows,
                        slots,
                        num_queries,
                        part_stride,
                        row_words,
                        cta_pstride,
                        g_part,
                        nq_tot,
                    )
                    if fx.const_expr(na <= LANES):
                        mixed_vecs = _scf_if_vecs(
                            wave == _i(0),
                            num_queries,
                            8,
                            fx.Float32,
                            lambda: _w0_mix_and_row0_gram(
                                sources,
                                pay_part_base_grp,
                                lds,
                                safe_r,
                                lane,
                                lane16,
                                nb,
                                na,
                                rows,
                                slots,
                                num_queries,
                                g_part,
                                nq_tot,
                                part_stride,
                                cta_pstride,
                                part_lim,
                                hidden,
                                eps,
                                bypass_attnres,
                            ),
                            lambda: _other_waves_gram(
                                pay_part_base_grp,
                                lds,
                                wave,
                                lane,
                                nb,
                                na,
                                rows,
                                slots,
                                num_queries,
                                g_part,
                                nq_tot,
                                row_words,
                                part_stride,
                                cta_pstride,
                                hidden,
                                eps,
                                bypass_attnres,
                            ),
                        )
                        fx.barrier()
                    else:
                        mixed_vecs = _scf_if_vecs(
                            wave == _i(0),
                            num_queries,
                            8,
                            fx.Float32,
                            lambda: _mix_normalized_sources(
                                sources,
                                lds,
                                safe_r,
                                lane,
                                lane16,
                                nb,
                                rows,
                                slots,
                                num_queries,
                                g_part,
                                nq_tot,
                                hidden,
                                eps,
                                bypass_attnres,
                            ),
                            lambda: [_zeros_f32_8() for _ in range(num_queries)],
                        )
                        for rr_base in fx.range_constexpr(0, rows, WAVES):
                            rr = _i(rr_base) + wave
                            if rr < _i(rows):
                                rrms_r = _wave_gram_row_rrms(
                                    pay_part_base_grp,
                                    lds,
                                    rr,
                                    lane,
                                    nb,
                                    na,
                                    slots,
                                    num_queries,
                                    g_part,
                                    nq_tot,
                                    row_words,
                                    part_stride,
                                    cta_pstride,
                                    hidden,
                                    eps,
                                    bypass_attnres,
                                )
                                if lane == _i(0):
                                    for qq in fx.range_constexpr(num_queries):
                                        lds[
                                            _i(OUT_RRMS_OFF)
                                            + rr * _i(num_queries)
                                            + _i(qq)
                                        ] = rrms_r[qq].bitcast(fx.Int32)
                        fx.barrier()

                    if wave == _i(0):
                        out_rrms_list = [
                            lds[
                                _i(OUT_RRMS_OFF) + safe_r * _i(num_queries) + _i(qq)
                            ].bitcast(fx.Float32)
                            for qq in range(num_queries)
                        ]
                        norm_vecs = _load_norm_vecs(
                            norm_base, col, hidden=hidden, num_queries=num_queries
                        )
                        _store_normed_output(
                            mixed_vecs,
                            norm_vecs,
                            out_rrms_list,
                            safe_r,
                            col,
                            row_live,
                            rows,
                            hidden,
                            num_queries,
                            out_base,
                            out_bases=out_bases,
                            tap_base=tap_base,
                            tap_write=tap_write,
                            tap_slot=tap_slot,
                            tap_total=tap_total,
                            aux_tap_packed=aux_tap_packed,
                            aux_tap_count=aux_tap_count,
                            post_norm_tap=post_norm_tap,
                        )
            else:

                def _call_stage1_msq():
                    return _stage1_active(
                        col_cta,
                        r16,
                        lane16,
                        col,
                        blocks_base,
                        partial_base,
                        delta_base,
                        query_base,
                        sconv_state_base,
                        sconv_w_base,
                        sconv_slot_base,
                        pay_part_base_grp,
                        nb,
                        commit_block,
                        commit_slot,
                        bypass_attnres,
                        has_delta,
                        rows=rows,
                        hidden=hidden,
                        slots=slots,
                        num_queries=num_queries,
                        with_delta=with_delta,
                        with_sconv=with_sconv,
                        bf16_tiles=bf16_tiles,
                        sconv_slots=sconv_slots,
                        sconv_state_f32=sconv_state_f32,
                        sconv_weight_f32=sconv_weight_f32,
                        sconv_time_first=sconv_time_first,
                        sconv_slot_zero_guard=sconv_slot_zero_guard,
                        sconv_track_base=sconv_track_base,
                        g_max=g_max,
                        delta_peer=delta_peer,
                        codec=codec,
                        peer_two_shot_gpr=peer_two_shot_gpr,
                        tap_base=tap_base,
                        tap_write=tap_write,
                        tap_slot=tap_slot,
                        tap_total=tap_total,
                        aux_tap_packed=aux_tap_packed,
                        aux_tap_count=aux_tap_count,
                        post_norm_tap=post_norm_tap,
                    )

                if fx.const_expr(bf16_tiles):
                    tiles_sources = _call_stage1_msq()
                else:
                    if fx.const_expr(active_waves < WAVES):
                        tiles_sources = [
                            _scf_if_vecs(
                                wave < _i(active_waves),
                                ns,
                                8,
                                fx.Float32,
                                _call_stage1_msq,
                                lambda: [_zeros_f32_8() for _ in range(ns)],
                            )
                        ]
                    else:
                        tiles_sources = [_call_stage1_msq()]

                part_tag = _ar_join_tag(step, site, sub_id, 0)
                _group_iod_join(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_PART_BASE,
                    na,
                    g_max,
                    ar_stride,
                    grp,
                    col_cta,
                    part_tag,
                    tid,
                    single_wave=False,
                    barrier_after=True,
                )
                _stage2_msq_join2(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    col_cta,
                    grp,
                    tid,
                    lane,
                    wave,
                    r16,
                    lane16,
                    col,
                    pay_part_base_grp,
                    pay_msq_base_grp,
                    nb,
                    bypass_attnres,
                    tiles_sources,
                    norm_base,
                    out_base,
                    rows=rows,
                    hidden=hidden,
                    slots=slots,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    bf16_tiles=bf16_tiles,
                    g_max=g_max,
                    out_bases=out_bases,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                )
        else:
            single_wave = False
            for blk in range(grp, _i(num_row_blocks), g_active):
                blk_i = _i(blk)
                r0 = blk_i * _i(ROW_BLOCK)
                join_round = blk_i // g_active
                tid_b = rtm._launder_tid(tid)
                lane_b = tid_b % _i(LANES)
                wave_b = mem.readfirstlane(fx.Int32(tid_b // _i(LANES)))
                r16_b = tid_b // _i(16)
                lane16_b = tid_b % _i(16)
                col_b = col_cta * _i(COLS) + lane16_b * _i(8)
                _generic_run_block(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    lds,
                    col_cta,
                    grp,
                    tid_b,
                    lane_b,
                    wave_b,
                    r16_b,
                    lane16_b,
                    col_b,
                    blocks_base,
                    partial_base,
                    delta_base,
                    query_base,
                    norm_base,
                    out_base,
                    sconv_state_base,
                    sconv_w_base,
                    sconv_slot_base,
                    pay_part_base_grp,
                    pay_msq_base_grp,
                    nb,
                    commit_block,
                    commit_slot,
                    bypass_attnres,
                    has_delta,
                    rows=rows,
                    hidden=hidden,
                    slots=slots,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    with_delta=with_delta,
                    with_sconv=with_sconv,
                    bf16_tiles=True,
                    sconv_slots=sconv_slots,
                    sconv_state_f32=sconv_state_f32,
                    sconv_weight_f32=sconv_weight_f32,
                    sconv_time_first=sconv_time_first,
                    sconv_slot_zero_guard=sconv_slot_zero_guard,
                    sconv_track_base=sconv_track_base,
                    g_max=g_max,
                    ar_stride=ar_stride,
                    na=na,
                    out_bases=out_bases,
                    delta_peer=delta_peer,
                    codec=codec,
                    peer_two_shot_gpr=peer_two_shot_gpr,
                    tap_base=tap_base,
                    tap_write=tap_write,
                    tap_slot=tap_slot,
                    tap_total=tap_total,
                    aux_tap_packed=aux_tap_packed,
                    aux_tap_count=aux_tap_count,
                    post_norm_tap=post_norm_tap,
                    blk_rows=ROW_BLOCK,
                    r0=r0,
                    join_round=join_round,
                )

        if fx.const_expr(signal_x_ready):
            _spatial_signal_x_ready(
                ctx,
                rt,
                pages.control,
                fmb_buf,
                step,
                site,
                sub_id,
                na,
                g_max,
                g_active,
                grp,
                col_cta,
                tid,
                single_wave=single_wave,
            )
        if fx.const_expr(single_wave):
            fx.barrier()


def _embed_l0_run_block(
    ctx,
    rt,
    pages,
    step,
    site,
    lds,
    col_cta: fx.Int32,
    grp: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    embed_peer,
    embed_norm_base: fx.Int64,
    input_norm_base: fx.Int64,
    partial_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...],
    pay_part_base_grp: fx.Int64,
    pay_msq_base_grp: fx.Int64,
    *,
    rows: int,
    hidden: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    codec: exchange.LineCodec,
    g_max: int,
    ar_stride: int,
    na: int,
    cta_mstride: int,
    msq_lim: int,
    blk_rows: int | None,
    r0: fx.Int32 | None,
    join_round: int | fx.Int32,
    peer_two_shot_gpr: int = 0,
) -> None:
    blk_rows_eff = rows if blk_rows is None else blk_rows
    r0_eff = _i(0) if r0 is None else r0
    num_row_tiles = (blk_rows_eff + 15) // 16
    multi_tile = blk_rows_eff > 16
    active_waves = WAVES if multi_tile else (blk_rows_eff + 3) // 4
    single_wave = (blk_rows is None) and (not multi_tile) and (active_waves == 1)
    row_total = rows * hidden
    q_total = num_queries * hidden
    inv_hidden = _f(1.0 / hidden)

    def _stage1():
        emb_tiles = []
        for tile_idx in fx.range_constexpr(num_row_tiles):
            local_r_t = _i(tile_idx * 16) + r16
            row_t = r0_eff + local_r_t
            row_live_t = row_t < _i(rows)
            safe_r_t = fx.min(row_t, _i(rows - 1))
            safe_local_r_t = fx.min(local_r_t, _i(blk_rows_eff - 1))
            emb_t = _load_peer_vec8(
                embed_peer, codec, rows, safe_r_t, col, peer_two_shot_gpr
            )
            sq1 = mem.row_reduce(_dot8(emb_t, emb_t), _add)
            at_sq = (row_live_t & (lane16 == _i(0))).select(
                col_cta * _i(cta_mstride) + safe_local_r_t, _i(msq_lim)
            )
            mem.store(
                pay_part_base_grp,
                at_sq,
                sq1,
                fx.Float32,
                1,
                mem.CachePolicy.AGENT,
                extent=msq_lim,
            )
            emb_tiles.append(emb_t)
        return emb_tiles

    if fx.const_expr(active_waves < WAVES):
        emb_tiles = _scf_if_vecs(
            wave < _i(active_waves),
            num_row_tiles,
            8,
            fx.Float32,
            _stage1,
            lambda: [_zeros_f32_8() for _ in range(num_row_tiles)],
        )
    else:
        emb_tiles = _stage1()

    tag1 = _ar_join_tag(step, site, sub_id, join_round)
    _group_iod_join(
        ctx,
        rt,
        pages.control,
        iod.INK_IOD_AR_PART_BASE,
        na,
        g_max,
        ar_stride,
        grp,
        col_cta,
        tag1,
        tid,
        single_wave=single_wave,
        barrier_after=(blk_rows_eff > 1),
    )

    if fx.const_expr(blk_rows_eff > 1):
        _reduce_msq_to_lds(
            pay_part_base_grp,
            lds,
            wave,
            lane,
            na,
            blk_rows_eff,
            1,
            cta_mstride,
            msq_lim,
            1,
            hidden,
            eps,
            RED_OFF,
        )

    def _stage2():
        en_w = mem.load(
            embed_norm_base, col, fx.BFloat16, 8, mem.CachePolicy.CACHED, extent=hidden
        ).to(fx.Float32)
        if fx.const_expr(blk_rows_eff == 1):
            tot_sq1 = _wave_reduce_msq_entry(
                pay_part_base_grp, _i(0), lane, na, 1, cta_mstride, msq_lim, 1
            )[0]
            rrms1_0 = _rsq(tot_sq1 * inv_hidden + _f(eps))
        p_tiles = []
        for tile_idx in fx.range_constexpr(num_row_tiles):
            local_r_t = _i(tile_idx * 16) + r16
            row_t = r0_eff + local_r_t
            row_live_t = row_t < _i(rows)
            safe_r_t = fx.min(row_t, _i(rows - 1))
            safe_local_r_t = fx.min(local_r_t, _i(blk_rows_eff - 1))
            rrms1 = (
                rrms1_0
                if blk_rows_eff == 1
                else lds[_i(RED_OFF) + safe_local_r_t].bitcast(fx.Float32)
            )
            partial_bf16 = (emb_tiles[tile_idx] * (rrms1 * en_w)).to(fx.BFloat16)
            at_p = row_live_t.select(safe_r_t * _i(hidden) + col, _i(row_total))
            mem.store(
                partial_base,
                at_p,
                partial_bf16,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )
            p_f32 = partial_bf16.to(fx.Float32)
            sq2 = mem.row_reduce(_dot8(p_f32, p_f32), _add)
            at_sq = (row_live_t & (lane16 == _i(0))).select(
                col_cta * _i(cta_mstride) + safe_local_r_t, _i(msq_lim)
            )
            mem.store(
                pay_msq_base_grp,
                at_sq,
                sq2,
                fx.Float32,
                1,
                mem.CachePolicy.AGENT,
                extent=msq_lim,
            )
            p_tiles.append(p_f32)
        return p_tiles

    if fx.const_expr(active_waves < WAVES):
        p_tiles = _scf_if_vecs(
            wave < _i(active_waves),
            num_row_tiles,
            8,
            fx.Float32,
            _stage2,
            lambda: [_zeros_f32_8() for _ in range(num_row_tiles)],
        )
    else:
        p_tiles = _stage2()

    tag2 = _ar_join_tag(step, site, sub_id, join_round)
    _group_iod_join(
        ctx,
        rt,
        pages.control,
        iod.INK_IOD_AR_MSQ_BASE,
        na,
        g_max,
        ar_stride,
        grp,
        col_cta,
        tag2,
        tid,
        single_wave=single_wave,
        barrier_after=(blk_rows_eff > 1),
    )

    if fx.const_expr(blk_rows_eff == 1):

        def _write_single_row():
            in_ws = [
                mem.load(
                    input_norm_base,
                    _i(qq * hidden) + col,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                ).to(fx.Float32)
                for qq in range(num_queries)
            ]
            tot_sq2 = _wave_reduce_msq_entry(
                pay_msq_base_grp, _i(0), lane, na, 1, cta_mstride, msq_lim, 1
            )[0]
            rrms2 = _rsq(tot_sq2 * inv_hidden + _f(eps))
            for qq in fx.range_constexpr(num_queries):
                out_bf16 = (p_tiles[0] * (rrms2 * in_ws[qq])).to(fx.BFloat16)
                mem.store(
                    out_bases[qq],
                    col,
                    out_bf16,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.AGENT,
                    extent=row_total,
                )

        _scf_if_void(wave == _i(0), _write_single_row)
    else:
        _reduce_msq_to_lds(
            pay_msq_base_grp,
            lds,
            wave,
            lane,
            na,
            blk_rows_eff,
            1,
            cta_mstride,
            msq_lim,
            1,
            hidden,
            eps,
            RED_OFF,
        )

        def _write_multi_rows():
            in_ws = [
                mem.load(
                    input_norm_base,
                    _i(qq * hidden) + col,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                ).to(fx.Float32)
                for qq in range(num_queries)
            ]
            for tile_idx in fx.range_constexpr(num_row_tiles):
                local_r_t = _i(tile_idx * 16) + r16
                row_t = r0_eff + local_r_t
                row_live_t = row_t < _i(rows)
                safe_r_t = fx.min(row_t, _i(rows - 1))
                safe_local_r_t = fx.min(local_r_t, _i(blk_rows_eff - 1))
                rrms2 = lds[_i(RED_OFF) + safe_local_r_t].bitcast(fx.Float32)
                at_out = row_live_t.select(safe_r_t * _i(hidden) + col, _i(row_total))
                for qq in fx.range_constexpr(num_queries):
                    out_bf16 = (p_tiles[tile_idx] * (rrms2 * in_ws[qq])).to(fx.BFloat16)
                    mem.store(
                        out_bases[qq],
                        at_out,
                        out_bf16,
                        fx.BFloat16,
                        8,
                        mem.CachePolicy.AGENT,
                        extent=row_total,
                    )

        if fx.const_expr(active_waves < WAVES):
            _scf_if_void(wave < _i(active_waves), _write_multi_rows)
        else:
            _write_multi_rows()
        if fx.const_expr(blk_rows is not None):
            fx.barrier()


@flyc.jit
def embed_peer_norm_l0(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    embed_peer,
    embed_norm_base: fx.Int64,
    input_norm_base: fx.Int64,
    partial_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...],
    *,
    rows: int,
    hidden: int,
    num_queries: int,
    eps: float,
    signal_x_ready: bool = False,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    peer_two_shot_gpr: int = 0,
):
    """Layer-0 TP>1 entry: ``PeerLines(embed) -> EMBED_NORM -> ar_partial -> INPUT_NORM -> out_bases``."""
    if fx.const_expr(rows <= 0 or rows > MAX_ROWS):
        raise ValueError(f"rows ({rows}) must be in [1, {MAX_ROWS}]")
    if fx.const_expr(peer_two_shot_gpr < 0):
        raise ValueError(
            f"peer_two_shot_gpr ({peer_two_shot_gpr}) must be non-negative"
        )
    if fx.const_expr(not (rtm.IOD_SYNC and hasattr(rt, "sync"))):
        raise ValueError("embed_peer_norm_l0 requires IOD_SYNC=1 and rt.sync")
    na = hidden // COLS
    num_row_blocks = (rows + ROW_BLOCK - 1) // ROW_BLOCK
    g_max = 1 if rows <= ROW_BLOCK else min(num_row_blocks, MAX_SPATIAL_CTAS // na)
    assert g_max >= 1

    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    g_active = (
        _i(1)
        if fx.const_expr(g_max == 1)
        else mem.readfirstlane(fx.max(_i(1), fx.min(_i(g_max), ctx.workers // _i(na))))
    )
    if wid < g_active * _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        grp = (
            _i(0)
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid // _i(na)))
        )
        col_cta = (
            wid
            if fx.const_expr(g_max == 1)
            else mem.readfirstlane(fx.Int32(wid % _i(na)))
        )
        col = col_cta * _i(COLS) + lane16 * _i(8)
        sub_id = X_READY_SUB["pre"]

        lds = pages.ink_ar_lds
        ar_stride = _iod_ar_stride(g_max * na)
        blk_rows_eff = rows if num_row_blocks == 1 else ROW_BLOCK
        cta_mstride = _cta_msq_stride(na, blk_rows_eff, 1, g_groups=g_max)
        assert g_max * na * cta_mstride <= PAY_MSQ - PAY_PART
        assert g_max * na * cta_mstride <= MAX_SPATIAL_CTAS * ROW_BLOCK * 4
        msq_lim = na * cta_mstride
        pay_part_base_grp = _ubase(fmb_buf, PAY_PART) + fx.Int64(
            grp * _i(na * cta_mstride) * _i(4)
        )
        pay_msq_base_grp = _ubase(fmb_buf, PAY_MSQ) + fx.Int64(
            grp * _i(na * cta_mstride) * _i(4)
        )

        if fx.const_expr(rows <= ROW_BLOCK):
            single_wave = rows <= 4
            _embed_l0_run_block(
                ctx,
                rt,
                pages,
                step,
                site,
                lds,
                col_cta,
                grp,
                tid,
                lane,
                wave,
                r16,
                lane16,
                col,
                embed_peer,
                embed_norm_base,
                input_norm_base,
                partial_base,
                out_bases,
                pay_part_base_grp,
                pay_msq_base_grp,
                rows=rows,
                hidden=hidden,
                num_queries=num_queries,
                eps=eps,
                sub_id=sub_id,
                codec=codec,
                g_max=g_max,
                ar_stride=ar_stride,
                na=na,
                cta_mstride=cta_mstride,
                msq_lim=msq_lim,
                blk_rows=None,
                r0=None,
                join_round=0,
                peer_two_shot_gpr=peer_two_shot_gpr,
            )
        else:
            single_wave = False
            for blk in range(grp, _i(num_row_blocks), g_active):
                blk_i = _i(blk)
                r0 = blk_i * _i(ROW_BLOCK)
                join_round = blk_i // g_active
                tid_b = rtm._launder_tid(tid)
                lane_b = tid_b % _i(LANES)
                wave_b = mem.readfirstlane(fx.Int32(tid_b // _i(LANES)))
                r16_b = tid_b // _i(16)
                lane16_b = tid_b % _i(16)
                col_b = col_cta * _i(COLS) + lane16_b * _i(8)
                _embed_l0_run_block(
                    ctx,
                    rt,
                    pages,
                    step,
                    site,
                    lds,
                    col_cta,
                    grp,
                    tid_b,
                    lane_b,
                    wave_b,
                    r16_b,
                    lane16_b,
                    col_b,
                    embed_peer,
                    embed_norm_base,
                    input_norm_base,
                    partial_base,
                    out_bases,
                    pay_part_base_grp,
                    pay_msq_base_grp,
                    rows=rows,
                    hidden=hidden,
                    num_queries=num_queries,
                    eps=eps,
                    sub_id=sub_id,
                    codec=codec,
                    g_max=g_max,
                    ar_stride=ar_stride,
                    na=na,
                    cta_mstride=cta_mstride,
                    msq_lim=msq_lim,
                    blk_rows=ROW_BLOCK,
                    r0=r0,
                    join_round=join_round,
                    peer_two_shot_gpr=peer_two_shot_gpr,
                )

        if fx.const_expr(signal_x_ready):
            _spatial_signal_x_ready(
                ctx,
                rt,
                pages.control,
                fmb_buf,
                step,
                site,
                sub_id,
                na,
                g_max,
                g_active,
                grp,
                col_cta,
                tid,
                single_wave=single_wave,
            )
        if fx.const_expr(single_wave):
            fx.barrier()
