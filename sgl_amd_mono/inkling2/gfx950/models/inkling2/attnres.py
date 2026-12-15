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
  optional fused output RMSNorm (``INPUT_NORM`` / ``POST_ATTN_NORM`` / ``FINAL_NORM``).
- Uses ``iod.py`` IOD-local monotonic flags (``INK_IOD_AR_PART_BASE``,
  ``INK_IOD_AR_MSQ_BASE``, ``INK_IOD_X_READY_BASE``) when ``use_iod_flags=True``,
  with a device-buffer fallback in ``ink_ar_fmb`` when ``use_iod_flags=False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import math as fm
from flydsl.expr.typing import T

from ... import runtime_core as rtm
from ...blocks import exchange, mem
from ...blocks.pages import CONTROL
from ...runtime_iod import IodFlags
from ...spec import Buffer, DType, LayerSpec, Page, Phase, Scope, Sync
from . import engine as ink_engine
from . import iod, sconv
from .engine import StateKind, WeightKind

THREADS = 256
LANES = 64
WAVES = THREADS // LANES
COLS = 128

MAX_NA = iod.INK_MAX_AR_CTAS  # 72 CTAs -> supports H up to 9216
MAX_ROWS = 32
MAX_SLOTS = 8
MAX_NS = MAX_SLOTS + 1  # 9 sources (8 completed blocks + 1 running partial)
MAX_Q = 3

FSTRIDE = 16  # 64-byte spacing for device fallback flags
EPOCH_MASK = (1 << 30) - 1

MAX_PART_ROW_WORDS = (
    72  # 36 (sq + 3Q dots) + 36 (8 hist-partial + 28 hist-hist Gram cross-dots)
)

# Fixed multi-width device mailbox / reduction layout in ink_ar_fmb
OFF_EPOCH = 0
OFF_EXIT = OFF_EPOCH + FSTRIDE
FLG_PART = OFF_EXIT + FSTRIDE
FLG_MSQ = FLG_PART + MAX_NA * FSTRIDE
FLG_X_READY = FLG_MSQ + MAX_NA * FSTRIDE
PAY_PART = FLG_X_READY + MAX_NA * FSTRIDE
PAY_MSQ = PAY_PART + MAX_NA * MAX_ROWS * MAX_PART_ROW_WORDS
AR_FMB_WORDS = ((PAY_MSQ + MAX_NA * MAX_ROWS * 4 + 3) // 4) * 4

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

# Single-XCD row-cohort 1-join Gram AttnRes geometry (8 XCDs x 9 CTAs/XCD = 72 CTAs, 0 LDS)
XCD_COHORT_XCDS = 8
XCD_COHORT_NC = 9
XCD_COHORT_CTAS = XCD_COHORT_XCDS * XCD_COHORT_NC  # 72 == MAX_NA == iod.INK_MAX_AR_CTAS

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


def _row_sum2_dpp(a0: fx.Float32, a1: fx.Float32) -> list[fx.Float32]:
    """16-lane row sum of 2 FP32 values via interleaved ``v_add_f32_dpp`` (8 VALUs vs 16 for 2x ``mem.row_reduce``)."""
    f32_t = ir.F32Type.get()
    ret_t = llvm.StructType.get_literal([f32_t, f32_t])
    # Leading s_nop 3 satisfies CDNA4 v_dot2c -> DPP VGPR read hazard since LLVM treats inline asm as opaque.
    asm = (
        "s_nop 3\n"
        "v_add_f32_dpp $0, $2, $2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $3, $3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_mirror row_mask:0xf bank_mask:0xf"
    )
    res = llvm.InlineAsmOp(
        ret_t,
        [a0.ir_value(), a1.ir_value()],
        asm,
        "=&v,=&v,v,v",
        has_side_effects=False,
    ).res
    return [fx.Float32(llvm.extractvalue(f32_t, res, [i])) for i in range(2)]


def _row_sum4_dpp(
    a0: fx.Float32, a1: fx.Float32, a2: fx.Float32, a3: fx.Float32
) -> list[fx.Float32]:
    """16-lane row sum of 4 FP32 values via 16 interleaved ``v_add_f32_dpp`` (zero inter-stage ``s_nop``)."""
    f32_t = ir.F32Type.get()
    ret_t = llvm.StructType.get_literal([f32_t, f32_t, f32_t, f32_t])
    # Leading s_nop 3 satisfies CDNA4 v_dot2c -> DPP VGPR read hazard; 3 intervening VALUs cover inter-stage hazards.
    asm = (
        "s_nop 3\n"
        "v_add_f32_dpp $0, $4, $4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $5, $5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $6, $6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $7, $7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 row_mirror row_mask:0xf bank_mask:0xf"
    )
    res = llvm.InlineAsmOp(
        ret_t,
        [a0.ir_value(), a1.ir_value(), a2.ir_value(), a3.ir_value()],
        asm,
        "=&v,=&v,=&v,=&v,v,v,v,v",
        has_side_effects=False,
    ).res
    return [fx.Float32(llvm.extractvalue(f32_t, res, [i])) for i in range(4)]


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


def _scf_if_void(cond, true_fn) -> None:
    """Emit a wave-uniform side-effect-only ``scf.IfOp``."""
    op = scf.IfOp(cond.ir_value(), [], has_else=False)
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
    op = scf.IfOp(cond.ir_value(), [vec_ty] * count, has_else=True)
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


def _can_verify_1pass(rows: int, q: int, sconv_state_f32: bool) -> bool:
    """Whether single-pass verify ShortConv fits in ``ink_ar_lds`` without splitting a request across 16-row tiles."""
    if q <= 1 or rows % q != 0:
        return False
    if rows > 16 and (16 % q) != 0:
        return False
    reqs_per_tile = (rows // q) if rows <= 16 else (16 // q)
    s_words = (reqs_per_tile * (16 if sconv_state_f32 else 8) + 1) * 16
    return VERIFY_LDS_S_OFF + s_words <= AR_LDS_WORDS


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
    with_norm: bool = True,
    use_iod_flags: bool = True,
    allow_xcd_gram: bool = True,
) -> bool:
    """Whether single-XCD 1-join Gram AttnRes is active (0 LDS, 0 Join #2):
    4x9=36 CTAs for ``rows == 4`` and 8x9=72 CTAs for ``rows in {8, 16, 24, 32}``."""
    cohorts = xcd9_cohorts(rows)
    return (
        bool(allow_xcd_gram and use_iod_flags and rtm.IOD_SYNC)
        and q == 1
        and with_norm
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
    with_norm: bool = True,
    use_iod_flags: bool = True,
    is_l0_peer: bool = False,
    allow_xcd_gram: bool = True,
) -> int:
    """Number of ``INK_IOD_X_READY_BASE`` slots signaled by AttnRes (36 for ``xcd4x9``, 72 for ``xcd8x9``, else ``hidden // 128``)."""
    if not is_l0_peer and use_xcd9_gram(
        rows=rows,
        hidden=hidden,
        q=q,
        num_queries=num_queries,
        with_norm=with_norm,
        use_iod_flags=use_iod_flags,
        allow_xcd_gram=allow_xcd_gram,
    ):
        return xcd9_ctas(rows)
    return hidden // COLS


# ---------------------------------------------------------------------------
# Internal IOD lockstep join helpers (64B stride on disjoint PART/MSQ regions)
# ---------------------------------------------------------------------------
# Keep INK_IOD_AR_PART_BASE [0..575] and INK_IOD_AR_MSQ_BASE [576..1151] strictly
# disjoint so a fast CTA entering Join #2 can never overwrite a slow CTA's Join #1
# flag before its poll finishes. At na <= 36 (H <= 4608), stride 16 (64 B/slot)
# fits 36 * 16 = 576 words per region; for 36 < na <= 72, fall back to stride 8.
_IOD_AR_REGION = iod.INK_IOD_AR_MSQ_BASE - iod.INK_IOD_AR_PART_BASE


def _iod_ar_stride(na: int) -> int:
    return 16 if na * 16 <= _IOD_AR_REGION else 8


@flyc.jit
def _signal_iod_fast(sync, base: int, count: int, slot, tag, tid, single_wave: bool):
    """Release-order IOD store; skips workgroup barrier when only wave 0 issued stores."""
    if fx.const_expr(single_wave):
        if mem.readfirstlane(fx.Int32(tid)) < _i(LANES):
            rtm.wait_stores()
            if tid == _i(0):
                IodFlags(sync, base, count).store(slot, tag)
    else:
        rtm.wait_stores()
        fx.barrier()
        if tid == _i(0):
            IodFlags(sync, base, count).store(slot, tag)


@flyc.jit
def _poll_iod_fast(
    ctx, rt, ctrl_words, base: int, count: int, stride: int, tag, barrier_after: bool
):
    """Wave-0 parallel IOD poll with optional trailing workgroup barrier."""
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < _i(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)):
        iod_f = IodFlags(rt.sync, base, count * stride)
        lane = fx.Int32(ctx.tid) % _i(LANES)
        start = rtm.realtime()
        timed_out = _i(0)
        for chunk in fx.range_constexpr(0, count, LANES):
            idx = _i(chunk) + lane
            valid = idx < _i(count)
            safe_off = valid.select(idx * _i(stride), _i(0))
            ready = _i(0)
            while (ready == _i(0)) & (timed_out == _i(0)):
                seen = iod_f.load(safe_off)
                behind = fx.Int64(
                    fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
                )
                ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
                if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                    timed_out = _i(1)
        if timed_out != _i(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = _i(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    if fx.const_expr(barrier_after):
        fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


# ---------------------------------------------------------------------------
# Device fallback flag helpers (when use_iod_flags=False)
# ---------------------------------------------------------------------------


@flyc.jit
def _release_flag_device(
    fmb_base: fx.Int64, flag_word_offset: fx.Int32, tid: fx.Int32, tag: fx.Int32
):
    rtm.wait_stores()
    fx.barrier()
    if tid == _i(0):
        addr = fmb_base + fx.Int64(flag_word_offset) * fx.Int64(4)
        p = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            ),
            addr,
        )
        fx.generic_store(p, tag, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT)


@flyc.jit
def _poll_range_device(
    ctx,
    rt,
    ctrl_words,
    fmb_base: fx.Int64,
    base_word: int,
    count: int,
    stride: int,
    tag: fx.Int32,
):
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < _i(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)):
        lane = fx.Int32(ctx.tid) % _i(LANES)
        start = rtm.realtime()
        timed_out = _i(0)
        for chunk in fx.range_constexpr(0, count, LANES):
            idx = _i(chunk) + lane
            valid = idx < _i(count)
            safe_off = valid.select(_i(base_word) + idx * _i(stride), _i(base_word))
            addr = fmb_base + fx.Int64(safe_off) * fx.Int64(4)
            p = fx.inttoptr(
                fx.PointerType.get(
                    fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
                ),
                addr,
            )
            ready = _i(0)
            while (ready == _i(0)) & (timed_out == _i(0)):
                seen = fx.generic_load(
                    p, memory_order=rtm.MONOTONIC, syncscope=rtm.AGENT
                )
                behind = fx.Int64(
                    fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
                )
                ready = (behind == fx.Int64(0)).select(_i(1), _i(0))
                if (rtm.realtime() - start > rt.timeout_ticks) & (ready == _i(0)):
                    timed_out = _i(1)
        if timed_out != _i(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = _i(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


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


def _cta_part_stride(na: int, rows: int, row_words: int) -> int:
    """Per-CTA float stride in ``PAY_PART``: 128B-aligned (32 floats) when it fits to eliminate write false sharing."""
    raw = rows * row_words
    padded = ((raw + 31) // 32) * 32
    max_words = MAX_NA * MAX_ROWS * MAX_PART_ROW_WORDS
    return padded if na * padded <= max_words else raw


def _cta_msq_stride(na: int, rows: int, msq_stride: int) -> int:
    """Per-CTA float stride in ``PAY_MSQ``: 128B-aligned (32 floats) when it fits to eliminate write false sharing."""
    raw = max(
        rows * msq_stride, 4 if (rows <= 4 and msq_stride == 1) else rows * msq_stride
    )
    padded = ((raw + 31) // 32) * 32
    max_words = MAX_NA * MAX_ROWS * 4
    return padded if na * padded <= max_words else raw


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
    x_f32: fx.Vector,
    s0: list,
    s1: list,
    s2: list,
    w0: list,
    w1: list,
    w2: list,
    w3: list,
    sconv_window_base: fx.Int64 | None,
    sc_active,
    *,
    q: int,
    reqs_per_tile: int,
    hidden: int,
    sconv_window_reqs: int,
    sconv_state_f32: bool,
    sconv_window_dedup: bool,
) -> fx.Vector:
    """Stage ``x`` + ``(s1, s2)`` in ``ink_ar_lds``, sync once, compute causal W=4 FIR ShortConv + window store."""
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16

    _store_x_lds(lds, r16, lane16, x_f32)
    _store_s12_lds(
        lds,
        req_local,
        lane16,
        is_qi0,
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

    inv_sqrt5 = _f(sconv.INV_SQRT5)
    t1_list = []
    t2_list = []
    y_out = []
    for e in range(8):
        xe = x_f32[e]
        t2e = ge_qi1.select(xm1[e], s2[e])
        t1e = is_qi0.select(s1[e], is_qi1.select(ls2[e], xm2[e]))
        t0e = is_qi0.select(s0[e], is_qi1.select(ls1[e], is_qi2.select(ls2[e], xm3[e])))
        acc = fm.fma(t0e, w0[e], xe)
        acc = fm.fma(t1e, w1[e], acc)
        acc = fm.fma(t2e, w2[e], acc)
        acc = fm.fma(xe, w3[e], acc)
        y_out.append(acc * inv_sqrt5)
        t1_list.append(t1e)
        t2_list.append(t2e)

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
        policy=mem.CachePolicy.AGENT,
    )
    return fx.Vector.from_elements(y_out, dtype=fx.Float32)


def _stage1_verify_1pass(
    lds,
    wid: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    pay_part_base: fx.Int64,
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
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-pass ``q > 1`` verify Stage 1: parallel ShortConv + window + commit + ``PAY_PART`` in 1 or 2 16-row tiles."""
    na = hidden // COLS
    multi_tile = rows > 16
    active_waves = WAVES if multi_tile else (rows + 3) // 4
    requests = rows // q
    reqs_per_tile = requests if not multi_tile else (16 // q)
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    q_total = num_queries * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na, rows, row_words)
    part_lim = na * cta_pstride
    nb_before = commit_block.select(commit_slot, nb)

    q_ok = (~bypass_attnres) & (nb > _i(0))
    q_vecs = []
    for qq in range(num_queries):
        q_off = q_ok.select(_i(qq * hidden) + col, _i(q_total))
        q_vecs.append(_load_f32_8(query_base, q_off, q_total))

    norm_bf16 = []
    if with_norm:
        for qq in range(num_queries):
            norm_bf16.append(
                mem.load(
                    norm_base,
                    _i(qq * hidden) + col,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                )
            )

    w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
        sconv_w_base, col, hidden, has_delta, weight_elem=weight_elem
    )

    num_row_tiles = (rows + 15) // 16
    tiles_sources_bf16: list[list[fx.Vector]] = []
    single_tile_sources_f32: list[fx.Vector] = []

    for tile_idx in range(num_row_tiles):
        r_base = tile_idx * 16
        row_t = _i(r_base) + r16
        row_live = row_t < _i(rows)
        safe_r = fx.min(row_t, _i(rows - 1))
        sc_active = row_live & has_delta
        req = safe_r // _i(q)
        qi = safe_r % _i(q)
        req_local = fx.min(r16 // _i(q), _i(reqs_per_tile - 1))
        is_qi0 = qi == _i(0)
        qi0_active = sc_active & is_qi0

        slot_id = mem.load(
            sconv_slot_base, req, fx.Int32, 1, mem.CachePolicy.CACHED, extent=requests
        )
        at_old = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
        old_bf16 = mem.load(
            partial_base,
            at_old,
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=row_total,
        )

        raw_hist_bf16 = []
        for s in range(slots):
            src_ok = row_live & (_i(s) < nb_before)
            at_hr = src_ok.select(
                (safe_r * _i(slots) + _i(s)) * _i(hidden) + col, _i(hist_total)
            )
            raw_hist_bf16.append(
                mem.load(
                    blocks_base,
                    at_hr,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.AGENT,
                    extent=hist_total,
                )
            )

        dl_bf16 = None
        if delta_peer is None:
            at_dl = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
            dl_bf16 = mem.load(
                delta_base,
                at_dl,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )

        s0, s1, s2, _, _ = sconv.load_sconv_state_vec8(
            sconv_state_base,
            slot_id,
            col,
            hidden,
            sconv_slots,
            qi0_active,
            state_elem=state_elem,
            time_first=sconv_time_first,
            slot_zero_guard=sconv_slot_zero_guard,
            policy=mem.CachePolicy.AGENT,
        )

        part_lane_ok = row_live & (lane16 == _i(0))
        cta_base = wid * _i(cta_pstride) + safe_r * _i(row_words)

        def _emit_part_bf16(
            s: int, sv_bf16: fx.Vector, cta_b=cta_base, p_ok=part_lane_ok
        ) -> None:
            sv_pairs = _bf16_pairs(sv_bf16)
            sq_l = _dot8_bf16(sv_pairs, sv_pairs)
            sv = sv_bf16.to(fx.Float32)
            at_part = p_ok.select(cta_b + _i(s * part_stride), _i(part_lim))
            if num_queries == 1:
                dt0_l = _dot8(sv, q_vecs[0])
                sq, dt0 = _row_sum2_dpp(sq_l, dt0_l)
                mem.store(
                    pay_part_base,
                    at_part,
                    fx.Vector.from_elements([sq, dt0], fx.Float32),
                    fx.Float32,
                    2,
                    mem.CachePolicy.AGENT,
                    extent=part_lim,
                )
            else:
                dt0_l = _dot8(sv, q_vecs[0])
                dt1_l = _dot8(sv, q_vecs[1])
                dt2_l = _dot8(sv, q_vecs[2])
                sq, dt0, dt1, dt2 = _row_sum4_dpp(sq_l, dt0_l, dt1_l, dt2_l)
                mem.store(
                    pay_part_base,
                    at_part,
                    fx.Vector.from_elements([sq, dt0, dt1, dt2], fx.Float32),
                    fx.Float32,
                    4,
                    mem.CachePolicy.AGENT,
                    extent=part_lim,
                )

        at_b_wr = (row_live & commit_block).select(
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
        hist_bf16 = [
            _select_bf16_vec8(
                commit_block & (_i(s) == commit_slot), old_bf16, raw_hist_bf16[s]
            )
            for s in range(slots)
        ]

        for s in range(slots):
            _scf_if_void(
                _i(s) < nb, lambda s=s, hb=hist_bf16, fn=_emit_part_bf16: fn(s, hb[s])
            )

        if delta_peer is not None:
            if active_waves < WAVES:
                x_f32 = _scf_if_vecs(
                    wave < _i(active_waves),
                    1,
                    8,
                    fx.Float32,
                    lambda sr=safe_r: [
                        exchange.peer_sums(delta_peer, codec, rows, [(sr, col)])[0]()
                    ],
                    lambda: [_zeros_f32_8()],
                )[0]
            else:
                x_f32 = exchange.peer_sums(delta_peer, codec, rows, [(safe_r, col)])[
                    0
                ]()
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
            x_f32,
            s0,
            s1,
            s2,
            w0,
            w1,
            w2,
            w3,
            sconv_window_base,
            sc_active,
            q=q,
            reqs_per_tile=reqs_per_tile,
            hidden=hidden,
            sconv_window_reqs=sconv_window_reqs,
            sconv_state_f32=sconv_state_f32,
            sconv_window_dedup=sconv_window_dedup,
        )

        old_f32 = old_bf16.to(fx.Float32)
        partial_f32 = fx.Vector.from_elements(
            [
                commit_block.select(
                    y_f32[e], has_delta.select(old_f32[e] + y_f32[e], old_f32[e])
                )
                for e in range(8)
            ],
            dtype=fx.Float32,
        )
        partial_bf16 = partial_f32.to(fx.BFloat16)
        at_p_wr = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        mem.store(
            partial_base,
            at_p_wr,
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

        _emit_part_bf16(slots, partial_bf16)

        if multi_tile:
            tiles_sources_bf16.append(hist_bf16 + [partial_bf16])
            if tile_idx + 1 < num_row_tiles:
                fx.barrier()
        else:
            single_tile_sources_f32 = [v.to(fx.Float32) for v in hist_bf16] + [
                partial_bf16.to(fx.Float32)
            ]

    return tiles_sources_bf16, single_tile_sources_f32, norm_bf16


def _stage2_mix_and_msq_1pass(
    tiles_sources_bf16: list[list[fx.Vector]],
    single_tile_sources_f32: list[fx.Vector],
    lds,
    wid: fx.Int32,
    r16: fx.Int32,
    lane: fx.Int32,
    lane16: fx.Int32,
    nb: fx.Int32,
    bypass_attnres,
    pay_msq_base: fx.Int64,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    g_part: int,
    nq_tot: int,
    msq_stride: int,
    cta_mstride: int,
    msq_lim: int,
):
    multi_tile = rows > 16
    num_row_tiles = (rows + 15) // 16
    if multi_tile:
        tiles_mixed = []
        for tile_idx in range(num_row_tiles):
            r_base = tile_idx * 16
            row_t = _i(r_base) + r16
            row_live_t = row_t < _i(rows)
            safe_r_t = fx.min(row_t, _i(rows - 1))
            mixed_t = _mix_normalized_sources_bf16(
                tiles_sources_bf16[tile_idx],
                lds,
                safe_r_t,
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
            )
            at_msq = (row_live_t & (lane16 == _i(0))).select(
                wid * _i(cta_mstride) + safe_r_t * _i(msq_stride), _i(msq_lim)
            )
            if num_queries == 1:
                msq0 = mem.row_reduce(_dot8(mixed_t[0], mixed_t[0]), _add)
                mem.store(
                    pay_msq_base,
                    at_msq,
                    msq0,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=msq_lim,
                )
            else:
                msq_vals = [
                    mem.row_reduce(_dot8(mixed_t[qq], mixed_t[qq]), _add)
                    for qq in range(num_queries)
                ]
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
            tiles_mixed.append(mixed_t)
        return tiles_mixed, []

    row_live_0 = r16 < _i(rows)
    safe_r_0 = fx.min(r16, _i(rows - 1))
    mixed_0 = _mix_normalized_sources(
        single_tile_sources_f32,
        lds,
        safe_r_0,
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
    )
    at_msq = (row_live_0 & (lane16 == _i(0))).select(
        wid * _i(cta_mstride) + safe_r_0 * _i(msq_stride), _i(msq_lim)
    )
    if num_queries == 1:
        msq0 = mem.row_reduce(_dot8(mixed_0[0], mixed_0[0]), _add)
        mem.store(
            pay_msq_base,
            at_msq,
            msq0,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )
    else:
        msq_vals = [
            mem.row_reduce(_dot8(mixed_0[qq], mixed_0[qq]), _add)
            for qq in range(num_queries)
        ]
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
    return [], mixed_0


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
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool,
    sconv_window_reqs: int,
    sconv_window_dedup: bool,
    sconv_slot_zero_guard: bool,
    use_iod: bool,
    signal_x_ready: bool,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-pass ``q > 1`` verify ``sconv+window -> residual/commit -> BlockAttnRes [-> RMSNorm]``."""
    na = hidden // COLS
    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    if wid < _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        col = wid * _i(COLS) + lane16 * _i(8)

        ns = slots + 1
        multi_tile = rows > 16
        active_waves = WAVES if multi_tile else (rows + 3) // 4
        sub_id = X_READY_SUB[kind]

        fmb_base = _ubase(fmb_buf)
        lds = pages.ink_ar_lds
        dev_tag = _i(0)
        if fx.const_expr(not use_iod):
            if tid == _i(0):
                lds[0] = fmb_buf.load(_i(OFF_EPOCH)) + _i(1)
            fx.barrier()
            dev_tag = mem.readfirstlane(fx.Int32(lds[0]))

        pay_part_base = _ubase(fmb_buf, PAY_PART)
        pay_msq_base = _ubase(fmb_buf, PAY_MSQ)
        inv_hidden = _f(1.0 / hidden)
        part_stride = 2 if num_queries == 1 else 4
        row_words = _part_row_words(slots, part_stride, False)
        cta_pstride = _cta_part_stride(na, rows, row_words)
        num_row_tiles = (rows + 15) // 16

        tiles_sources_bf16, single_tile_sources_f32, norm_bf16 = _stage1_verify_1pass(
            lds,
            wid,
            wave,
            r16,
            lane16,
            col,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            sconv_window_base,
            pay_part_base,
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
            with_norm=with_norm,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_window_reqs=sconv_window_reqs,
            sconv_window_dedup=sconv_window_dedup,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            delta_peer=delta_peer,
            codec=codec,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )

        # ---- Join #1: all NA CTAs have published PAY_PART ----
        if fx.const_expr(use_iod):
            ar_stride = _iod_ar_stride(na)
            part_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
            _signal_iod_fast(
                rt.sync,
                iod.INK_IOD_AR_PART_BASE,
                na * ar_stride,
                wid * _i(ar_stride),
                part_tag,
                tid,
                False,
            )
            _poll_iod_fast(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_AR_PART_BASE,
                na,
                ar_stride,
                part_tag,
                True,
            )
        else:
            _release_flag_device(
                fmb_base, _i(FLG_PART) + wid * _i(FSTRIDE), tid, dev_tag
            )
            _poll_range_device(
                ctx, rt, pages.control, fmb_base, FLG_PART, na, FSTRIDE, dev_tag
            )

        nq_tot = rows * ns * part_stride
        lds_red_cap = (OUT_RRMS_OFF if with_norm else AR_LDS_WORDS) - RED_OFF
        max_g_lds = max(1, lds_red_cap // nq_tot)
        g_part = _choose_groups(na, rows * ns, max_groups=min(12, max_g_lds))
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
                dt_acc0 = _f(0.0)
                dt_acc1 = _f(0.0)
                dt_acc2 = _f(0.0)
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
                    dt_acc0 = dt_vals[0]
                    if fx.const_expr(num_queries == 3):
                        dt_acc1 = dt_vals[1]
                        dt_acc2 = dt_vals[2]
                dst_idx = (
                    _i(RED_OFF)
                    + g * _i(nq_tot)
                    + (rr * _i(ns) + src_i) * _i(part_stride)
                )
                lds[dst_idx] = sq_acc.bitcast(fx.Int32)
                lds[dst_idx + _i(1)] = dt_acc0.bitcast(fx.Int32)
                if fx.const_expr(num_queries == 3):
                    lds[dst_idx + _i(2)] = dt_acc1.bitcast(fx.Int32)
                    lds[dst_idx + _i(3)] = dt_acc2.bitcast(fx.Int32)
        fx.barrier()

        if fx.const_expr(not with_norm):
            if fx.const_expr(multi_tile):
                for tile_idx in fx.range_constexpr(num_row_tiles):
                    r_base = tile_idx * 16
                    row_t = _i(r_base) + r16
                    row_live_t = row_t < _i(rows)
                    safe_r_t = fx.min(row_t, _i(rows - 1))
                    mixed_t = _mix_normalized_sources_bf16(
                        tiles_sources_bf16[tile_idx],
                        lds,
                        safe_r_t,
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
                    )
                    _store_mixed_vecs(
                        mixed_t,
                        safe_r_t,
                        col,
                        row_live_t,
                        num_queries,
                        hidden,
                        rows,
                        out_base,
                        out_bases=out_bases,
                    )
            else:
                row_live_0 = r16 < _i(rows)
                safe_r_0 = fx.min(r16, _i(rows - 1))
                if wave < _i(active_waves):
                    _store_mixed_direct(
                        single_tile_sources_f32,
                        lds,
                        safe_r_0,
                        lane,
                        lane16,
                        nb,
                        col,
                        row_live_0,
                        slots,
                        num_queries,
                        g_part,
                        nq_tot,
                        hidden,
                        eps,
                        rows,
                        bypass_attnres,
                        out_base,
                        out_bases=out_bases,
                    )
        else:
            msq_stride = 1 if num_queries == 1 else 4
            cta_mstride = _cta_msq_stride(na, rows, msq_stride)
            msq_lim = na * cta_mstride
            tiles_mixed, mixed_0 = _stage2_mix_and_msq_1pass(
                tiles_sources_bf16,
                single_tile_sources_f32,
                lds,
                wid,
                r16,
                lane,
                lane16,
                nb,
                bypass_attnres,
                pay_msq_base,
                rows=rows,
                hidden=hidden,
                slots=slots,
                num_queries=num_queries,
                eps=eps,
                g_part=g_part,
                nq_tot=nq_tot,
                msq_stride=msq_stride,
                cta_mstride=cta_mstride,
                msq_lim=msq_lim,
            )

            if fx.const_expr(use_iod):
                ar_stride = _iod_ar_stride(na)
                msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na * ar_stride,
                    wid * _i(ar_stride),
                    msq_tag,
                    tid,
                    False,
                )
                _poll_iod_fast(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na,
                    ar_stride,
                    msq_tag,
                    True,
                )
            else:
                _release_flag_device(
                    fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                )
                _poll_range_device(
                    ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
                )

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
                            lds[_i(OUT_RRMS_OFF) + rr * _i(num_queries) + _i(qq)] = (
                                _rsq(tots[qq] * inv_hidden + _f(eps)).bitcast(fx.Int32)
                            )
            fx.barrier()

            norm_vecs = [v.to(fx.Float32) for v in norm_bf16]
            if fx.const_expr(multi_tile):
                for tile_idx in fx.range_constexpr(num_row_tiles):
                    r_base = tile_idx * 16
                    row_t = _i(r_base) + r16
                    row_live_t = row_t < _i(rows)
                    safe_r_t = fx.min(row_t, _i(rows - 1))
                    out_rrms_list = [
                        lds[
                            _i(OUT_RRMS_OFF) + safe_r_t * _i(num_queries) + _i(qq)
                        ].bitcast(fx.Float32)
                        for qq in range(num_queries)
                    ]
                    _store_normed_output(
                        tiles_mixed[tile_idx],
                        norm_vecs,
                        out_rrms_list,
                        safe_r_t,
                        col,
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
            else:
                row_live_0 = r16 < _i(rows)
                safe_r_0 = fx.min(r16, _i(rows - 1))
                if wave < _i(active_waves):
                    out_rrms_list = [
                        lds[
                            _i(OUT_RRMS_OFF) + safe_r_0 * _i(num_queries) + _i(qq)
                        ].bitcast(fx.Float32)
                        for qq in range(num_queries)
                    ]
                    _store_normed_output(
                        mixed_0,
                        norm_vecs,
                        out_rrms_list,
                        safe_r_0,
                        col,
                        row_live_0,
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

        if fx.const_expr(use_iod):
            if fx.const_expr(signal_x_ready):
                x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_X_READY_BASE,
                    na * 4,
                    wid * _i(4),
                    x_tag,
                    tid,
                    False,
                )
        else:
            if fx.const_expr(signal_x_ready):
                _release_flag_device(
                    fmb_base, _i(FLG_X_READY) + wid * _i(FSTRIDE), tid, dev_tag
                )
            else:
                rtm.wait_stores()
                fx.barrier()
            if (tid == _i(0)) & (pages.control[rtm.WorkerWord.ABORTED] == _i(0)):
                finished = fmb_buf.atomic_add(_i(OFF_EXIT), _i(1))
                if finished == _i(na - 1):
                    fmb_buf.store(_i(OFF_EXIT), _i(0))
                    fmb_buf.store(_i(OFF_EPOCH), dev_tag & _i(EPOCH_MASK))
                    rtm.wait_stores()


# ---------------------------------------------------------------------------
# Single-XCD 8x9=72-CTA 1-join Gram AttnRes (q == 1, B in {8, 16, 24, 32}, 0 LDS)
# ---------------------------------------------------------------------------


@flyc.jit
def _xcd_l2_join(
    ctx,
    rt,
    ctrl_words,
    fmb_base: fx.Int64,
    flg_base_word: int,
    xcd: fx.Int32,
    c: fx.Int32,
    nc: int,
    tag: fx.Int32,
    tid: fx.Int32,
    single_wave: bool,
):
    """Single-XCD lockstep join across ``nc`` CTAs on ``xcd`` (``AGENT`` flags and ``AGENT`` L2 payload)."""
    xcd_flg_word = _i(flg_base_word) + xcd * _i(nc * FSTRIDE)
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

    wave0 = mem.readfirstlane(fx.Int32(tid)) < _i(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == _i(0)):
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
            ctrl_words[rtm.WorkerWord.ABORTED] = _i(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)

    if fx.const_expr(not single_wave):
        fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


def _group_sum2(a0: fx.Float32, a1: fx.Float32, lanes_per_row: int) -> list[fx.Float32]:
    r0, r1 = _row_sum2_dpp(a0, a1)
    if lanes_per_row == 32:
        return [
            mem.readlane(r0, 0) + mem.readlane(r0, 16),
            mem.readlane(r1, 0) + mem.readlane(r1, 16),
        ]
    s0 = (mem.readlane(r0, 0) + mem.readlane(r0, 16)) + (
        mem.readlane(r0, 32) + mem.readlane(r0, 48)
    )
    s1 = (mem.readlane(r1, 0) + mem.readlane(r1, 16)) + (
        mem.readlane(r1, 32) + mem.readlane(r1, 48)
    )
    return [s0, s1]


def _group_sum4(
    a0: fx.Float32, a1: fx.Float32, a2: fx.Float32, a3: fx.Float32, lanes_per_row: int
) -> list[fx.Float32]:
    rs = _row_sum4_dpp(a0, a1, a2, a3)
    if lanes_per_row == 32:
        return [mem.readlane(v, 0) + mem.readlane(v, 16) for v in rs]
    return [
        (mem.readlane(v, 0) + mem.readlane(v, 16))
        + (mem.readlane(v, 32) + mem.readlane(v, 48))
        for v in rs
    ]


def _wave_reduce_xcd_part(
    xcd_pay_base: fx.Int64,
    local_r: fx.Int32,
    lane: fx.Int32,
    nb: fx.Int32,
    nc: int,
    slots: int,
    part_stride: int,
    row_words: int,
    cta_pstride: int,
    xcd_lim: int,
):
    """Zero-LDS wave reduction of ``nc`` CTAs' ``(sq, dot_0..dot_{Q-1})`` from XCD L2 (``CachePolicy.AGENT``)."""
    ns = slots + 1
    g_w0 = _choose_groups(nc, ns, max_groups=LANES // ns)
    s_per_g = nc // g_w0
    g = lane // _i(ns)
    src_i = lane % _i(ns)
    lane_ok = (lane < _i(g_w0 * ns)) & ((src_i < nb) | (src_i == _i(slots)))
    intra = local_r * _i(row_words) + src_i * _i(part_stride)
    loads = [
        mem.load(
            xcd_pay_base,
            lane_ok.select(
                (g * _i(s_per_g) + _i(k)) * _i(cta_pstride) + intra, _i(xcd_lim)
            ),
            fx.Float32,
            part_stride,
            mem.CachePolicy.AGENT,
            extent=xcd_lim,
        )
        for k in range(s_per_g)
    ]
    return loads, g_w0


def _issue_xcd_cross(
    xcd_pay_base: fx.Int64,
    row_off: fx.Int32,
    c_idx: fx.Int32,
    nb: fx.Int32,
    nc: int,
    cta_pstride: int,
    xcd_lim: int,
    slots: int,
    part_stride: int,
):
    """Issue XCD-L2 (``AGENT``) Gram cross-dot ``f32x4`` loads for CTA ``c_idx``."""
    _, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(
        slots, part_stride
    )
    c_ok = c_idx < _i(nc)
    base_c = c_idx * _i(cta_pstride) + row_off

    def _ld4(off: int, active):
        return mem.load(
            xcd_pay_base,
            (c_ok & active).select(base_c + _i(off), _i(xcd_lim)),
            fx.Float32,
            4,
            mem.CachePolicy.AGENT,
            extent=xcd_lim,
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
    tap_base: fx.Int64 | None,
    tap_write,
    tap_slot: fx.Int32 | None,
    tap_total: int,
    aux_tap_packed: bool,
    aux_tap_count: int,
    post_norm_tap: bool,
):
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    q_total = num_queries * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16
    sc_active = col_live & has_delta
    norm_in_s1 = num_queries == 1

    slot_id = None
    track_slot = None
    if with_delta and with_sconv:
        slot_id = mem.load(
            sconv_slot_base, safe_r, fx.Int32, 1, mem.CachePolicy.CACHED, extent=rows
        )
        if sconv_track_base is not None:
            track_slot = mem.load(
                sconv_track_base,
                safe_r,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=rows,
            )

    q_ok = col_live & (~bypass_attnres) & (nb > _i(0))
    q_vecs = [
        _load_f32_8(
            query_base, q_ok.select(_i(qq * hidden) + col, _i(q_total)), q_total
        )
        for qq in range(num_queries)
    ]

    norm_bf16 = None
    if norm_in_s1:
        norm_bf16 = mem.load(
            norm_base,
            col_live.select(col, _i(hidden)),
            fx.BFloat16,
            8,
            mem.CachePolicy.CACHED,
            extent=hidden,
        )

    w0 = w1 = w2 = w3 = None
    if with_delta and with_sconv:
        w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
            sconv_w_base, col, hidden, sc_active, weight_elem=weight_elem
        )

    nb_before = commit_block.select(commit_slot, nb) if with_delta else nb
    at_old = col_live.select(safe_r * _i(hidden) + col, _i(row_total))
    old_bf16 = mem.load(
        partial_base, at_old, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
    )

    raw_hist_bf16 = []
    for s in range(slots):
        src_ok = col_live & (_i(s) < nb_before)
        at_hr = src_ok.select(
            (safe_r * _i(slots) + _i(s)) * _i(hidden) + col, _i(hist_total)
        )
        raw_hist_bf16.append(
            mem.load(
                blocks_base,
                at_hr,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=hist_total,
            )
        )

    dl_bf16 = None
    if with_delta and delta_peer is None:
        at_dl = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        dl_bf16 = mem.load(
            delta_base, at_dl, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
        )

    s0 = s1 = s2 = st_off_eff = state_total = None
    if with_delta and with_sconv:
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

    old_f32 = old_bf16.to(fx.Float32)
    raw_hist = [v.to(fx.Float32) for v in raw_hist_bf16]
    norm_vec = norm_bf16.to(fx.Float32) if norm_in_s1 else None

    if with_delta:
        at_b_wr = (col_live & commit_block).select(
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
        hist_sources = [
            _select_vec8(commit_block & (_i(s) == commit_slot), old_f32, raw_hist[s])
            for s in range(slots)
        ]
        hist_bf16 = [
            _select_bf16_vec8(
                commit_block & (_i(s) == commit_slot), old_bf16, raw_hist_bf16[s]
            )
            for s in range(slots)
        ]
    else:
        hist_sources = raw_hist
        hist_bf16 = raw_hist_bf16
    hist_pairs = [_bf16_pairs(v) for v in hist_bf16]

    lane0_ok = lane == _i(0)
    cta_base = c * _i(cta_pstride) + safe_local_r * _i(row_words)

    def _emit_part_xcd(s: int, sv: fx.Vector, sv_pairs: list[fx.Vector]) -> None:
        sq_l = col_live.select(_dot8_bf16(sv_pairs, sv_pairs), _f(0.0))
        at_part = lane0_ok.select(cta_base + _i(s * part_stride), _i(xcd_part_lim))
        if num_queries == 1:
            dt0_l = col_live.select(_dot8(sv, q_vecs[0]), _f(0.0))
            sq, dt0 = _group_sum2(sq_l, dt0_l, lanes_per_row)
            mem.store(
                xcd_pay_part_base,
                at_part,
                fx.Vector.from_elements([sq, dt0], fx.Float32),
                fx.Float32,
                2,
                mem.CachePolicy.AGENT,
                extent=xcd_part_lim,
            )
        else:
            dt0_l = col_live.select(_dot8(sv, q_vecs[0]), _f(0.0))
            dt1_l = col_live.select(_dot8(sv, q_vecs[1]), _f(0.0))
            dt2_l = col_live.select(_dot8(sv, q_vecs[2]), _f(0.0))
            sq, dt0, dt1, dt2 = _group_sum4(sq_l, dt0_l, dt1_l, dt2_l, lanes_per_row)
            mem.store(
                xcd_pay_part_base,
                at_part,
                fx.Vector.from_elements([sq, dt0, dt1, dt2], fx.Float32),
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=xcd_part_lim,
            )

    for s in range(slots):
        _scf_if_void(
            _i(s) < nb, lambda s=s: _emit_part_xcd(s, hist_sources[s], hist_pairs[s])
        )

    _, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(
        slots, part_stride
    )

    def _emit_hh(chunk_off: int, pairs: list[tuple[int, int]]) -> None:
        raw_d = [
            col_live.select(_dot8_bf16(hist_pairs[m], hist_pairs[n]), _f(0.0))
            for m, n in pairs
        ]
        while len(raw_d) < 4:
            raw_d.append(_f(0.0))
        red = _group_sum4(raw_d[0], raw_d[1], raw_d[2], raw_d[3], lanes_per_row)
        elems = [
            (_i(n) < nb).select(red[idx], _f(0.0)) for idx, (_, n) in enumerate(pairs)
        ]
        while len(elems) < 4:
            elems.append(_f(0.0))
        mem.store(
            xcd_pay_part_base,
            lane0_ok.select(cta_base + _i(chunk_off), _i(xcd_part_lim)),
            fx.Vector.from_elements(elems, fx.Float32),
            fx.Float32,
            4,
            mem.CachePolicy.AGENT,
            extent=xcd_part_lim,
        )

    for chunk_off, pairs in hh_lo_chunks + hh_hi_chunks:
        min_n = min(n for _, n in pairs)
        _scf_if_void(_i(min_n) < nb, lambda co=chunk_off, ps=pairs: _emit_hh(co, ps))

    if with_delta:
        if delta_peer is not None:
            dl_f32 = exchange.peer_sums(delta_peer, codec, rows, [(safe_r, col)])[0]()
        else:
            dl_f32 = dl_bf16.to(fx.Float32)
        if with_sconv:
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
        at_p_wr = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        mem.store(
            partial_base,
            at_p_wr,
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
        partial_src = partial_bf16.to(fx.Float32)
    else:
        partial_bf16 = old_bf16
        partial_src = old_f32

    partial_pairs = _bf16_pairs(partial_bf16)
    _emit_part_xcd(slots, partial_src, partial_pairs)

    def _emit_hp(chunk_off: int, m_start: int, m_end: int) -> None:
        ms = list(range(m_start, m_end))
        raw_d = [
            col_live.select(_dot8_bf16(hist_pairs[m], partial_pairs), _f(0.0))
            for m in ms
        ]
        while len(raw_d) < 4:
            raw_d.append(_f(0.0))
        red = _group_sum4(raw_d[0], raw_d[1], raw_d[2], raw_d[3], lanes_per_row)
        elems = [(_i(m) < nb).select(red[idx], _f(0.0)) for idx, m in enumerate(ms)]
        while len(elems) < 4:
            elems.append(_f(0.0))
        mem.store(
            xcd_pay_part_base,
            lane0_ok.select(cta_base + _i(chunk_off), _i(xcd_part_lim)),
            fx.Vector.from_elements(elems, fx.Float32),
            fx.Float32,
            4,
            mem.CachePolicy.AGENT,
            extent=xcd_part_lim,
        )

    _scf_if_void(_i(0) < nb, lambda: _emit_hp(hp_lo_off, 0, min(4, slots)))
    if hp_hi_off is not None:
        _scf_if_void(_i(4) < nb, lambda: _emit_hp(hp_hi_off, 4, slots))

    if norm_in_s1:
        return hist_sources + [partial_src, norm_vec]
    return hist_sources + [partial_src]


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
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-XCD 1-join Gram AttnRes+RMSNorm (4x9=36 CTAs at B=4, 8x9=72 CTAs at B=8..32; 0 LDS, AGENT payload)."""
    xcd_cohorts = xcd9_cohorts(rows)
    cohort_ctas = xcd_cohorts * XCD_COHORT_NC
    xcd_ok = _i(1) == _i(1)
    for xx in fx.range_constexpr(xcd_cohorts):
        xcd_ok = xcd_ok & (
            pages.control[rtm.WorkerWord.XCD_COUNT_BASE + xx] >= _i(XCD_COHORT_NC)
        )
    if ~xcd_ok:
        if ctx.tid == _i(0):
            pages.control[rtm.WorkerWord.ABORTED] = _i(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.RESIDENCY_TIMEOUT)
        fx.barrier()

    xcd = mem.readfirstlane(fx.Int32(ctx.xcd_id))
    c = mem.readfirstlane(fx.Int32(ctx.xcd_rank))
    if xcd_ok & (xcd < _i(xcd_cohorts)) & (c < _i(XCD_COHORT_NC)):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r_xcd = rows // xcd_cohorts
        cols_per_cta = hidden // XCD_COHORT_NC
        lanes_per_row = cols_per_cta // 8
        single_wave = r_xcd == 1
        ns = slots + 1
        sub_id = X_READY_SUB[kind]
        part_stride = 2 if num_queries == 1 else 4
        q_total = num_queries * hidden

        lane_clamped = fx.min(lane, _i(lanes_per_row - 1))
        col_live = lane < _i(lanes_per_row)
        col = c * _i(cols_per_cta) + lane_clamped * _i(8)
        safe_local_r = fx.min(wave, _i(r_xcd - 1))
        safe_r = xcd * _i(r_xcd) + safe_local_r

        row_words = _part_row_words(slots, part_stride, True)
        cta_pstride = ((r_xcd * row_words + 31) // 32) * 32
        xcd_part_lim = XCD_COHORT_NC * cta_pstride
        # Fixed per-XCD scratch stride sized for max num_queries=3 (part_stride=4) so 1Q and 3Q
        # phases never shift XCD scratch ownership across generations.
        max_row_words = _part_row_words(slots, 4, True)
        max_cta_pstride = ((r_xcd * max_row_words + 31) // 32) * 32
        xcd_part_stride = XCD_COHORT_NC * max_cta_pstride
        assert xcd_cohorts * xcd_part_stride <= PAY_MSQ - PAY_PART
        fmb_base = _ubase(fmb_buf)
        xcd_pay_part_base = _ubase(fmb_buf, PAY_PART) + fx.Int64(
            xcd * _i(xcd_part_stride) * _i(4)
        )

        norm_in_s1 = num_queries == 1
        n_carried = ns + (1 if norm_in_s1 else 0)

        def _do_stage1():
            return _stage1_xcd_cohort(
                c,
                lane,
                col,
                col_live,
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
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
            )

        if fx.const_expr(r_xcd < WAVES):
            carried = _scf_if_vecs(
                wave < _i(r_xcd),
                n_carried,
                8,
                fx.Float32,
                _do_stage1,
                lambda: [_zeros_f32_8() for _ in range(n_carried)],
            )
        else:
            carried = _do_stage1()

        sources = carried[:ns]

        part_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
        _xcd_l2_join(
            ctx,
            rt,
            pages.control,
            fmb_base,
            FLG_PART,
            xcd,
            c,
            XCD_COHORT_NC,
            part_tag,
            tid,
            single_wave,
        )

        if wave < _i(r_xcd):
            part_loads, g_w0 = _wave_reduce_xcd_part(
                xcd_pay_part_base,
                safe_local_r,
                lane,
                nb,
                XCD_COHORT_NC,
                slots,
                part_stride,
                row_words,
                cta_pstride,
                xcd_part_lim,
            )
            loaded_cross = _issue_xcd_cross(
                xcd_pay_part_base,
                safe_local_r * _i(row_words),
                lane,
                nb,
                XCD_COHORT_NC,
                cta_pstride,
                xcd_part_lim,
                slots,
                part_stride,
            )
            if fx.const_expr(not norm_in_s1):
                norm_bf16 = [
                    mem.load(
                        norm_base,
                        col_live.select(_i(qq * hidden) + col, _i(q_total)),
                        fx.BFloat16,
                        8,
                        mem.CachePolicy.CACHED,
                        extent=q_total,
                    )
                    for qq in range(num_queries)
                ]
            sq_tot, dt_tots = _wave0_finish_part_row0(
                part_loads, lane, g_w0, slots, num_queries
            )
            lane16 = lane % _i(16)
            eff_ws = _softmax_eff_weights(
                sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
            )
            sq_all = [mem.readlane(sq_tot, s) for s in range(ns)]
            w_by_q = [
                [mem.readlane(eff_ws[qq], s) for s in range(ns)]
                for qq in range(num_queries)
            ]
            mixed = _mix_from_weights(
                sources, w_by_q, slots, num_queries, bypass_attnres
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
                sq_all,
                w_by_q,
                cross_accs,
                bypass_attnres,
                slots,
                num_queries,
                hidden,
                eps,
            )
            norm_vecs = (
                [carried[ns]] if norm_in_s1 else [v.to(fx.Float32) for v in norm_bf16]
            )
            _store_normed_output(
                mixed,
                norm_vecs,
                out_rrms_list,
                safe_r,
                col,
                col_live,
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

        if fx.const_expr(signal_x_ready):
            x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
            slot_idx = xcd * _i(XCD_COHORT_NC) + c
            _signal_iod_fast(
                rt.sync,
                iod.INK_IOD_X_READY_BASE,
                cohort_ctas * 4,
                slot_idx * _i(4),
                x_tag,
                tid,
                single_wave,
            )
        if fx.const_expr(single_wave):
            fx.barrier()


def _stage1_verify_sconv_prepass(
    r16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    sconv_window_base: fx.Int64 | None,
    commit_block,
    commit_slot: fx.Int32,
    *,
    rows: int,
    q: int,
    hidden: int,
    slots: int,
    sconv_slots: int,
    sconv_window_reqs: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool = False,
    sconv_window_dedup: bool = True,
    sconv_slot_zero_guard: bool = False,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
) -> None:
    """Read-only-cache causal ``q > 1`` verify ShortConv + residual/commit pre-pass.

    Runs one 16-lane row-group per request (``requests = rows // q <= 16``), updates
    ``blocks_base`` (on ``commit_block``) and ``partial_base``, and optionally writes
    the rollback window and pre-norm aux tap. Disjoint from Stage 1 live ranges so
    both stay well under 256 VGPRs with zero scratch spills.
    """
    requests = rows // q
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    req_live = r16 < _i(requests)
    safe_req = fx.min(r16, _i(requests - 1))
    slot = mem.load(
        sconv_slot_base, safe_req, fx.Int32, 1, mem.CachePolicy.CACHED, extent=requests
    )

    if delta_peer is not None:
        pieces = [(safe_req * _i(q) + _i(qi), col) for qi in range(q)]
        decoders = exchange.peer_sums(delta_peer, codec, rows, pieces)
        x_vecs = [dec() for dec in decoders]
    else:
        x_vecs = [
            mem.load(
                delta_base,
                req_live.select(
                    (safe_req * _i(q) + _i(qi)) * _i(hidden) + col, _i(row_total)
                ),
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            ).to(fx.Float32)
            for qi in range(q)
        ]

    y_vecs = sconv.static_short_conv_verify_vec8(
        x_vecs,
        sconv_state_base,
        sconv_window_base,
        slot,
        safe_req,
        col,
        sconv_w_base,
        hidden,
        sconv_slots,
        sconv_window_reqs,
        req_live,
        state_elem=state_elem,
        weight_elem=weight_elem,
        time_first=sconv_time_first,
        slot_zero_guard=sconv_slot_zero_guard,
        dedup=sconv_window_dedup,
        policy=mem.CachePolicy.AGENT,
    )

    for qi in range(q):
        r_idx = safe_req * _i(q) + _i(qi)
        at_r = req_live.select(r_idx * _i(hidden) + col, _i(row_total))
        old_bf16 = mem.load(
            partial_base, at_r, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
        )
        at_b_wr = (req_live & commit_block).select(
            (r_idx * _i(slots) + commit_slot) * _i(hidden) + col, _i(hist_total)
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
        old_f32 = old_bf16.to(fx.Float32)
        yv = y_vecs[qi]
        partial_f32 = fx.Vector.from_elements(
            [commit_block.select(yv[e], old_f32[e] + yv[e]) for e in range(8)],
            dtype=fx.Float32,
        )
        partial_bf16 = partial_f32.to(fx.BFloat16)
        mem.store(
            partial_base,
            at_r,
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
                r_idx,
                col,
                req_live,
                rows=rows,
                hidden=hidden,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
            )


def _stage1_active_bf16_tiles(
    wid: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    pay_part_base: fx.Int64,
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
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool = False,
    sconv_slot_zero_guard: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Two-tile Stage 1 for ``17 <= rows <= 32``: keeps sources in packed BF16 (72 VGPRs total)."""
    na = hidden // COLS
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    q_total = num_queries * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16

    q_ok = ~bypass_attnres
    q_vecs = []
    for qq in range(num_queries):
        q_off = q_ok.select(_i(qq * hidden) + col, _i(q_total))
        q_vecs.append(_load_f32_8(query_base, q_off, q_total))

    norm_bf16 = []
    if with_norm:
        for qq in range(num_queries):
            norm_bf16.append(
                mem.load(
                    norm_base,
                    _i(qq * hidden) + col,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                )
            )

    w0 = w1 = w2 = w3 = None
    if with_delta and with_sconv:
        w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
            sconv_w_base, col, hidden, has_delta, weight_elem=weight_elem
        )

    part_stride = 2 if num_queries == 1 else 4
    row_words = _part_row_words(slots, part_stride, False)
    cta_pstride = _cta_part_stride(na, rows, row_words)
    part_lim = na * cta_pstride
    nb_before = commit_block.select(commit_slot, nb) if with_delta else nb

    tiles_sources_bf16: list[list[fx.Vector]] = []
    for r_base in range(0, rows, 16):
        row_t = _i(r_base) + r16
        row_live = row_t < _i(rows)
        safe_r = fx.min(row_t, _i(rows - 1))
        sc_active = row_live & has_delta

        slot_id = None
        track_slot = None
        if with_delta and with_sconv:
            slot_id = mem.load(
                sconv_slot_base,
                safe_r,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=rows,
            )
            if sconv_track_base is not None:
                track_slot = mem.load(
                    sconv_track_base,
                    safe_r,
                    fx.Int32,
                    1,
                    mem.CachePolicy.CACHED,
                    extent=rows,
                )

        at_old = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
        old_bf16 = mem.load(
            partial_base,
            at_old,
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=row_total,
        )

        raw_hist_bf16 = []
        for s in range(slots):
            src_ok = row_live & (_i(s) < nb_before)
            at_hr = src_ok.select(
                (safe_r * _i(slots) + _i(s)) * _i(hidden) + col, _i(hist_total)
            )
            raw_hist_bf16.append(
                mem.load(
                    blocks_base,
                    at_hr,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.AGENT,
                    extent=hist_total,
                )
            )

        dl_bf16 = None
        if with_delta and delta_peer is None:
            at_dl = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
            dl_bf16 = mem.load(
                delta_base,
                at_dl,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )

        s0 = s1 = s2 = st_off_eff = state_total = None
        if with_delta and with_sconv:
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

        part_lane_ok = row_live & (lane16 == _i(0))
        cta_base = wid * _i(cta_pstride) + safe_r * _i(row_words)

        def _emit_part_bf16(
            s: int, sv_bf16: fx.Vector, cta_b=cta_base, p_ok=part_lane_ok
        ) -> None:
            sv_pairs = _bf16_pairs(sv_bf16)
            sq_l = _dot8_bf16(sv_pairs, sv_pairs)
            sv = sv_bf16.to(fx.Float32)
            at_part = p_ok.select(cta_b + _i(s * part_stride), _i(part_lim))
            if num_queries == 1:
                dt0_l = _dot8(sv, q_vecs[0])
                sq, dt0 = _row_sum2_dpp(sq_l, dt0_l)
                mem.store(
                    pay_part_base,
                    at_part,
                    fx.Vector.from_elements([sq, dt0], fx.Float32),
                    fx.Float32,
                    2,
                    mem.CachePolicy.AGENT,
                    extent=part_lim,
                )
            else:
                dt0_l = _dot8(sv, q_vecs[0])
                dt1_l = _dot8(sv, q_vecs[1])
                dt2_l = _dot8(sv, q_vecs[2])
                sq, dt0, dt1, dt2 = _row_sum4_dpp(sq_l, dt0_l, dt1_l, dt2_l)
                mem.store(
                    pay_part_base,
                    at_part,
                    fx.Vector.from_elements([sq, dt0, dt1, dt2], fx.Float32),
                    fx.Float32,
                    4,
                    mem.CachePolicy.AGENT,
                    extent=part_lim,
                )

        if with_delta:
            at_b_wr = (row_live & commit_block).select(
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
            hist_bf16 = [
                _select_bf16_vec8(
                    commit_block & (_i(s) == commit_slot), old_bf16, raw_hist_bf16[s]
                )
                for s in range(slots)
            ]
        else:
            hist_bf16 = raw_hist_bf16

        for s in range(slots):
            _scf_if_void(
                _i(s) < nb, lambda s=s, hb=hist_bf16, fn=_emit_part_bf16: fn(s, hb[s])
            )

        if with_delta:
            old_f32 = old_bf16.to(fx.Float32)
            if delta_peer is not None:
                dl_f32 = exchange.peer_sums(delta_peer, codec, rows, [(safe_r, col)])[
                    0
                ]()
            else:
                dl_f32 = dl_bf16.to(fx.Float32)
            if with_sconv:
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
            at_p_wr = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
            mem.store(
                partial_base,
                at_p_wr,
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
        else:
            partial_bf16 = old_bf16

        _emit_part_bf16(slots, partial_bf16)
        tiles_sources_bf16.append(hist_bf16 + [partial_bf16])

    return tiles_sources_bf16, norm_bf16


def _stage1_active(
    wid: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    safe_r: fx.Int32,
    row_live,
    blocks_base: fx.Int64,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    query_base: fx.Int64,
    norm_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    pay_part_base: fx.Int64,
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
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool = False,
    sconv_slot_zero_guard: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Single-read Stage 1: issue all weight/source/sconv loads in one upfront burst, then compute & publish."""
    na = hidden // COLS
    row_total = rows * hidden
    hist_total = rows * slots * hidden
    q_total = num_queries * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16
    sc_active = row_live & has_delta

    # 1. Upfront load burst: issue sconv_slot FIRST (address dependency for sconv_state), then
    #    CACHED weights (query, norm, sconv_w) + AGENT inputs (old_bf16, raw_hist, delta) + sconv_state,
    #    all BEFORE any BF16->F32 conversions, peer_sums waits, or VALU compute.
    slot_id = None
    track_slot = None
    if with_delta and with_sconv:
        slot_id = mem.load(
            sconv_slot_base, safe_r, fx.Int32, 1, mem.CachePolicy.CACHED, extent=rows
        )
        if sconv_track_base is not None:
            track_slot = mem.load(
                sconv_track_base,
                safe_r,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=rows,
            )

    q_ok = row_live & (~bypass_attnres)
    q_vecs = []
    for qq in range(num_queries):
        q_off = q_ok.select(_i(qq * hidden) + col, _i(q_total))
        q_vecs.append(_load_f32_8(query_base, q_off, q_total))

    norm_bf16 = []
    if with_norm:
        for qq in range(num_queries):
            n_off = row_live.select(_i(qq * hidden) + col, _i(q_total))
            norm_bf16.append(
                mem.load(
                    norm_base,
                    n_off,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                )
            )

    w0 = w1 = w2 = w3 = None
    if with_delta and with_sconv:
        w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
            sconv_w_base, col, hidden, sc_active, weight_elem=weight_elem
        )

    nb_before = commit_block.select(commit_slot, nb) if with_delta else nb
    at_old = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
    old_bf16 = mem.load(
        partial_base, at_old, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
    )

    raw_hist_bf16 = []
    for s in range(slots):
        src_ok = row_live & (_i(s) < nb_before)
        at_hr = src_ok.select(
            (safe_r * _i(slots) + _i(s)) * _i(hidden) + col, _i(hist_total)
        )
        raw_hist_bf16.append(
            mem.load(
                blocks_base,
                at_hr,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=hist_total,
            )
        )

    dl_bf16 = None
    if with_delta and delta_peer is None:
        at_dl = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        dl_bf16 = mem.load(
            delta_base, at_dl, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
        )

    s0 = s1 = s2 = st_off_eff = state_total = None
    if with_delta and with_sconv:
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

    # 2. Convert already-loaded history/old/norm values; overlap history sq/dot reductions and
    #    block-boundary commit store with in-flight sconv_state / delta / delta_peer latency!
    old_f32 = old_bf16.to(fx.Float32)
    raw_hist = [v.to(fx.Float32) for v in raw_hist_bf16]
    norm_vecs = [v.to(fx.Float32) for v in norm_bf16]

    part_stride = 2 if num_queries == 1 else 4
    use_gram = with_norm and (rows <= 4)
    row_words = _part_row_words(slots, part_stride, use_gram)
    cta_pstride = _cta_part_stride(na, rows, row_words)
    part_lim = na * cta_pstride
    part_lane_ok = row_live & (lane16 == _i(0))
    cta_base = wid * _i(cta_pstride) + safe_r * _i(row_words)

    def _emit_part_vec(s: int, sv: fx.Vector, sv_pairs: list[fx.Vector]) -> None:
        sq_l = _dot8_bf16(sv_pairs, sv_pairs)
        at_part = part_lane_ok.select(cta_base + _i(s * part_stride), _i(part_lim))
        if num_queries == 1:
            dt0_l = _dot8(sv, q_vecs[0])
            sq, dt0 = _row_sum2_dpp(sq_l, dt0_l)
            mem.store(
                pay_part_base,
                at_part,
                fx.Vector.from_elements([sq, dt0], fx.Float32),
                fx.Float32,
                2,
                mem.CachePolicy.AGENT,
                extent=part_lim,
            )
        else:
            dt0_l = _dot8(sv, q_vecs[0])
            dt1_l = _dot8(sv, q_vecs[1])
            dt2_l = _dot8(sv, q_vecs[2])
            sq, dt0, dt1, dt2 = _row_sum4_dpp(sq_l, dt0_l, dt1_l, dt2_l)
            mem.store(
                pay_part_base,
                at_part,
                fx.Vector.from_elements([sq, dt0, dt1, dt2], fx.Float32),
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=part_lim,
            )

    if with_delta:
        at_b_wr = (row_live & commit_block).select(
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
        hist_sources = [
            _select_vec8(commit_block & (_i(s) == commit_slot), old_f32, raw_hist[s])
            for s in range(slots)
        ]
        hist_bf16 = [
            _select_bf16_vec8(
                commit_block & (_i(s) == commit_slot), old_bf16, raw_hist_bf16[s]
            )
            for s in range(slots)
        ]
    else:
        hist_sources = raw_hist
        hist_bf16 = raw_hist_bf16

    hist_pairs = [_bf16_pairs(v) for v in hist_bf16]

    for s in range(slots):
        _scf_if_void(
            _i(s) < nb, lambda s=s: _emit_part_vec(s, hist_sources[s], hist_pairs[s])
        )

    # Overlap hist-hist Gram cross-dots (4x v_dot2_f32_bf16 + 16-inst interleaved DPP) with sconv/delta loads!
    if use_gram:
        _, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(
            slots, part_stride
        )

        def _emit_hh_chunk(chunk_off: int, pairs: list[tuple[int, int]]) -> None:
            raw_d = [_dot8_bf16(hist_pairs[m], hist_pairs[n]) for m, n in pairs]
            while len(raw_d) < 4:
                raw_d.append(_f(0.0))
            red = _row_sum4_dpp(raw_d[0], raw_d[1], raw_d[2], raw_d[3])
            elems = [
                (_i(n) < nb).select(red[idx], _f(0.0))
                for idx, (_, n) in enumerate(pairs)
            ]
            while len(elems) < 4:
                elems.append(_f(0.0))
            mem.store(
                pay_part_base,
                part_lane_ok.select(cta_base + _i(chunk_off), _i(part_lim)),
                fx.Vector.from_elements(elems, fx.Float32),
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=part_lim,
            )

        for chunk_off, pairs in hh_lo_chunks + hh_hi_chunks:
            min_n = min(n for _, n in pairs)
            _scf_if_void(
                _i(min_n) < nb, lambda co=chunk_off, ps=pairs: _emit_hh_chunk(co, ps)
            )

    # 3. Optional inline ShortConv + residual add / commit for the running partial source.
    if with_delta:
        if delta_peer is not None:
            dl_f32 = exchange.peer_sums(delta_peer, codec, rows, [(safe_r, col)])[0]()
        else:
            dl_f32 = dl_bf16.to(fx.Float32)
        if with_sconv:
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

        at_p_wr = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        mem.store(
            partial_base,
            at_p_wr,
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

        partial_src = partial_bf16.to(fx.Float32)
    else:
        partial_bf16 = old_bf16
        partial_src = old_f32

    partial_pairs = _bf16_pairs(partial_bf16)
    _emit_part_vec(slots, partial_src, partial_pairs)

    if use_gram:

        def _emit_hp_chunk(chunk_off: int, m_start: int, m_end: int) -> None:
            ms = list(range(m_start, m_end))
            raw_d = [_dot8_bf16(hist_pairs[m], partial_pairs) for m in ms]
            while len(raw_d) < 4:
                raw_d.append(_f(0.0))
            red = _row_sum4_dpp(raw_d[0], raw_d[1], raw_d[2], raw_d[3])
            elems = [(_i(m) < nb).select(red[idx], _f(0.0)) for idx, m in enumerate(ms)]
            while len(elems) < 4:
                elems.append(_f(0.0))
            mem.store(
                pay_part_base,
                part_lane_ok.select(cta_base + _i(chunk_off), _i(part_lim)),
                fx.Vector.from_elements(elems, fx.Float32),
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=part_lim,
            )

        _scf_if_void(_i(0) < nb, lambda: _emit_hp_chunk(hp_lo_off, 0, min(4, slots)))
        if hp_hi_off is not None:
            _scf_if_void(_i(4) < nb, lambda: _emit_hp_chunk(hp_hi_off, 4, slots))

    sources = hist_sources + [partial_src]
    return sources + norm_vecs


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


def _wave0_reduce_msq_small_batch(
    pay_msq_base: fx.Int64,
    safe_r: fx.Int32,
    lane: fx.Int32,
    na: int,
    rows: int,
    msq_stride: int,
    cta_mstride: int,
    msq_lim: int,
    num_queries: int,
) -> list[fx.Float32]:
    """Zero-LDS, zero-barrier Wave-0 ``pay_msq`` reduction for ``rows <= 4``; returns per-lane row totals."""
    if rows == 1:
        return _wave_reduce_msq_entry(
            pay_msq_base, _i(0), lane, na, msq_stride, cta_mstride, msq_lim, num_queries
        )

    # Burst-load all rows (same 128B cache line per CTA): 1x f32x4 for 1Q, rows x f32x4 for 3Q.
    if msq_stride == 1:
        acc_r = [_f(0.0) for _ in range(rows)]
        for c0 in range(0, na, LANES):
            w_idx = _i(c0) + lane
            w_ok = w_idx < _i(na)
            off = w_ok.select(w_idx * _i(cta_mstride), _i(msq_lim))
            v4 = mem.load(
                pay_msq_base, off, fx.Float32, 4, mem.CachePolicy.AGENT, extent=msq_lim
            )
            for r in range(rows):
                acc_r[r] = acc_r[r] + v4[r]
        tots = [mem.wave_sum(acc_r[r]) for r in range(rows)]
        my_tot = tots[0]
        for r in range(1, rows):
            my_tot = (safe_r == _i(r)).select(tots[r], my_tot)
        return [my_tot]

    acc_rq = [[_f(0.0) for _ in range(num_queries)] for _ in range(rows)]
    for c0 in range(0, na, LANES):
        w_idx = _i(c0) + lane
        w_ok = w_idx < _i(na)
        base_off = w_idx * _i(cta_mstride)
        loads_r = [
            mem.load(
                pay_msq_base,
                w_ok.select(base_off + _i(r * msq_stride), _i(msq_lim)),
                fx.Float32,
                msq_stride,
                mem.CachePolicy.AGENT,
                extent=msq_lim,
            )
            for r in range(rows)
        ]
        for r in range(rows):
            for qq in range(num_queries):
                acc_rq[r][qq] = acc_rq[r][qq] + loads_r[r][qq]

    out_q = []
    for qq in range(num_queries):
        tots = [mem.wave_sum(acc_rq[r][qq]) for r in range(rows)]
        my_tot = tots[0]
        for r in range(1, rows):
            my_tot = (safe_r == _i(r)).select(tots[r], my_tot)
        out_q.append(my_tot)
    return out_q


def _wave0_issue_part_row0(
    pay_part_base: fx.Int64,
    lane: fx.Int32,
    nb: fx.Int32,
    na: int,
    slots: int,
    part_stride: int,
    cta_pstride: int,
):
    """Issue Wave-0 ``pay_part`` loads for ``rows == 1`` (split from reduce so Gram cross-loads can overlap)."""
    ns = slots + 1
    g_w0 = _choose_groups(na, ns, max_groups=LANES // ns)
    s_per_g = na // g_w0
    part_lim = na * cta_pstride
    g = lane // _i(ns)
    src_i = lane % _i(ns)
    lane_ok = (lane < _i(g_w0 * ns)) & ((src_i < nb) | (src_i == _i(slots)))
    intra = src_i * _i(part_stride)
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


def _wave0_finish_part_row0(
    loads, lane: fx.Int32, g_w0: int, slots: int, num_queries: int
):
    """Sum issued Wave-0 ``pay_part`` loads and tree-reduce ``g = 0 .. g_w0 - 1`` into lanes ``0..ns-1``."""
    ns = slots + 1
    sq_acc = loads[0][0]
    dt_acc = [loads[0][1 + qq] for qq in range(num_queries)]
    for k in range(1, len(loads)):
        sq_acc = sq_acc + loads[k][0]
        for qq in range(num_queries):
            dt_acc[qq] = dt_acc[qq] + loads[k][1 + qq]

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
        for qq in range(num_queries):
            dt_acc[qq] = _bperm_add(dt_acc[qq], p_addr, p_ok)
        active_g = half

    return sq_acc, dt_acc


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
    if s_per_g <= 12:
        loads, _ = _wave0_issue_part_row0(
            pay_part_base, lane, nb, na, slots, part_stride, cta_pstride
        )
        return _wave0_finish_part_row0(loads, lane, g_w0, slots, num_queries)

    part_lim = na * cta_pstride
    g = lane // _i(ns)
    src_i = lane % _i(ns)
    lane_ok = (lane < _i(g_w0 * ns)) & ((src_i < nb) | (src_i == _i(slots)))
    intra = src_i * _i(part_stride)
    s_batch = 12
    sq_acc = _f(0.0)
    dt_acc = [_f(0.0) for _ in range(num_queries)]
    for b0 in range(0, s_per_g, s_batch):
        cur_b = min(s_batch, s_per_g - b0)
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
        for qq in range(num_queries):
            dt_acc[qq] = _bperm_add(dt_acc[qq], p_addr, p_ok)
        active_g = half

    return sq_acc, dt_acc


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
) -> list[fx.Vector]:
    mixed = []
    for qq in range(num_queries):
        w_all = w_by_q[qq]
        acc = sources[slots] * w_all[slots]
        for s in range(slots):
            acc = _vec8_fma(acc, sources[s], w_all[s])
        mixed.append(_select_vec8(bypass_attnres, sources[slots], acc))
    return mixed


def _issue_cross_slice(
    pay_part_base: fx.Int64,
    row_off: fx.Int32,
    c_idx: fx.Int32,
    nb: fx.Int32,
    na: int,
    cta_pstride: int,
    part_lim: int,
    slots: int,
    part_stride: int,
):
    """Issue ``f32x4`` Gram cross-dot loads for one lane's CTA ``c_idx`` (skipping ``M > 5`` chunks when ``nb <= 4``)."""
    _, hp_lo_off, hp_hi_off, hh_lo_chunks, hh_hi_chunks = _gram_layout(
        slots, part_stride
    )
    c_ok = c_idx < _i(na)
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
    src_clamped = fx.min(lane16, _i(ns - 1))
    pair_off = (rr * _i(ns) + src_clamped) * _i(part_stride)
    sq_tot = _f(0.0)
    dt_tots = [_f(0.0) for _ in range(num_queries)]
    for g in range(g_part):
        base_g = _i(RED_OFF + g * nq_tot) + pair_off
        sq_tot = sq_tot + lds[base_g].bitcast(fx.Float32)
        for qq in range(num_queries):
            dt_tots[qq] = dt_tots[qq] + lds[base_g + _i(1 + qq)].bitcast(fx.Float32)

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
    src_clamped = fx.min(lane16, _i(ns - 1))
    pair_off = (safe_r * _i(ns) + src_clamped) * _i(part_stride)
    sq_tot = _f(0.0)
    dt_tots = [_f(0.0) for _ in range(num_queries)]
    for g in range(g_part):
        base_g = _i(RED_OFF + g * nq_tot) + pair_off
        sq_tot = sq_tot + lds[base_g].bitcast(fx.Float32)
        for qq in range(num_queries):
            dt_tots[qq] = dt_tots[qq] + lds[base_g + _i(1 + qq)].bitcast(fx.Float32)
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


def _mix_from_totals(
    sources: list[fx.Vector],
    sq_tot: fx.Float32,
    dt_tots: list[fx.Float32],
    lane: fx.Int32,
    lane16: fx.Int32,
    nb: fx.Int32,
    rows: int,
    slots: int,
    num_queries: int,
    hidden: int,
    eps: float,
    bypass_attnres,
) -> list[fx.Vector]:
    """Run 16-lane DPP softmax on per-lane ``(sq_tot, dt_tots)``, fuse ``eff_w = wt * rrms``, and mix."""
    ns = slots + 1
    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    w_by_q = [
        [_bcast_row16(eff_ws[qq], s, lane, rows) for s in range(ns)]
        for qq in range(num_queries)
    ]
    return _mix_from_weights(sources, w_by_q, slots, num_queries, bypass_attnres)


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
) -> list[fx.Vector]:
    """Sum ``g_part`` partial reductions in LDS, run 16-lane DPP softmax, fuse ``eff_w = wt * rrms``, and mix."""
    ns = slots + 1
    part_stride = 2 if num_queries == 1 else 4
    src_clamped = fx.min(lane16, _i(ns - 1))
    pair_off = (safe_r * _i(ns) + src_clamped) * _i(part_stride)

    sq_tot = _f(0.0)
    dt_tots = [_f(0.0) for _ in range(num_queries)]
    for g in range(g_part):
        base_g = _i(RED_OFF + g * nq_tot) + pair_off
        sq_tot = sq_tot + lds[base_g].bitcast(fx.Float32)
        for qq in range(num_queries):
            dt_tots[qq] = dt_tots[qq] + lds[base_g + _i(1 + qq)].bitcast(fx.Float32)

    return _mix_from_totals(
        sources,
        sq_tot,
        dt_tots,
        lane,
        lane16,
        nb,
        rows,
        slots,
        num_queries,
        hidden,
        eps,
        bypass_attnres,
    )


def _mix_from_weights_bf16(
    sources_bf16: list[fx.Vector],
    w_by_q: list[list[fx.Float32]],
    slots: int,
    num_queries: int,
    bypass_attnres,
) -> list[fx.Vector]:
    partial_f32 = sources_bf16[slots].to(fx.Float32)
    mixed = [partial_f32 * w_by_q[qq][slots] for qq in range(num_queries)]
    for s in range(slots):
        src_f32 = sources_bf16[s].to(fx.Float32)
        for qq in range(num_queries):
            mixed[qq] = _vec8_fma(mixed[qq], src_f32, w_by_q[qq][s])
    return [
        _select_vec8(bypass_attnres, partial_f32, mixed[qq])
        for qq in range(num_queries)
    ]


def _mix_normalized_sources_bf16(
    sources_bf16: list[fx.Vector],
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
) -> list[fx.Vector]:
    """Sum ``g_part`` partial reductions in LDS, run 16-lane DPP softmax, and mix packed BF16 sources."""
    ns = slots + 1
    part_stride = 2 if num_queries == 1 else 4
    src_clamped = fx.min(lane16, _i(ns - 1))
    pair_off = (safe_r * _i(ns) + src_clamped) * _i(part_stride)

    sq_tot = _f(0.0)
    dt_tots = [_f(0.0) for _ in range(num_queries)]
    for g in range(g_part):
        base_g = _i(RED_OFF + g * nq_tot) + pair_off
        sq_tot = sq_tot + lds[base_g].bitcast(fx.Float32)
        for qq in range(num_queries):
            dt_tots[qq] = dt_tots[qq] + lds[base_g + _i(1 + qq)].bitcast(fx.Float32)

    eff_ws = _softmax_eff_weights(
        sq_tot, dt_tots, lane16, nb, slots, num_queries, hidden, eps
    )
    w_by_q = [
        [_bcast_row16(eff_ws[qq], s, lane, rows) for s in range(ns)]
        for qq in range(num_queries)
    ]
    return _mix_from_weights_bf16(
        sources_bf16, w_by_q, slots, num_queries, bypass_attnres
    )


def _store_mixed_vecs(
    mixed: list[fx.Vector],
    safe_r: fx.Int32,
    col: fx.Int32,
    row_live,
    num_queries: int,
    hidden: int,
    rows: int,
    out_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...] | None = None,
) -> None:
    if out_bases is not None:
        row_total = rows * hidden
        at_out = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
        for qq in range(num_queries):
            mem.store(
                out_bases[qq],
                at_out,
                mixed[qq].to(fx.BFloat16),
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )
        return
    out_total = rows * num_queries * hidden
    for qq in range(num_queries):
        at_out = row_live.select(
            (safe_r * _i(num_queries) + _i(qq)) * _i(hidden) + col, _i(out_total)
        )
        mem.store(
            out_base,
            at_out,
            mixed[qq].to(fx.BFloat16),
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
            extent=out_total,
        )


def _store_mixed_direct(
    sources: list[fx.Vector],
    lds,
    safe_r: fx.Int32,
    lane: fx.Int32,
    lane16: fx.Int32,
    nb: fx.Int32,
    col: fx.Int32,
    row_live,
    slots: int,
    num_queries: int,
    g_part: int,
    nq_tot: int,
    hidden: int,
    eps: float,
    rows: int,
    bypass_attnres,
    out_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...] | None = None,
) -> None:
    mixed = _mix_normalized_sources(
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
    )
    _store_mixed_vecs(
        mixed,
        safe_r,
        col,
        row_live,
        num_queries,
        hidden,
        rows,
        out_base,
        out_bases=out_bases,
    )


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


def _stage1_fast_1src(
    wid: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    safe_r: fx.Int32,
    row_live,
    partial_base: fx.Int64,
    delta_base: fx.Int64,
    norm_base: fx.Int64,
    sconv_state_base: fx.Int64,
    sconv_w_base: fx.Int64,
    sconv_slot_base: fx.Int64,
    pay_msq_base: fx.Int64,
    has_delta,
    need_sq,
    *,
    rows: int,
    hidden: int,
    num_queries: int,
    with_delta: bool,
    with_sconv: bool,
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    sconv_time_first: bool = False,
    sconv_slot_zero_guard: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
    load_norm: bool = True,
):
    """Fast 1-source Stage 1 for ``bypass_attnres`` or ``nb == 0``: skips ``blocks`` and ``query`` loads."""
    na = hidden // COLS
    row_total = rows * hidden
    q_total = num_queries * hidden
    state_elem = fx.Float32 if sconv_state_f32 else fx.BFloat16
    weight_elem = fx.Float32 if sconv_weight_f32 else fx.BFloat16
    sc_active = row_live & has_delta

    slot_id = None
    track_slot = None
    if with_delta and with_sconv:
        slot_id = mem.load(
            sconv_slot_base, safe_r, fx.Int32, 1, mem.CachePolicy.CACHED, extent=rows
        )
        if sconv_track_base is not None:
            track_slot = mem.load(
                sconv_track_base,
                safe_r,
                fx.Int32,
                1,
                mem.CachePolicy.CACHED,
                extent=rows,
            )

    norm_bf16 = []
    if with_norm and load_norm:
        for qq in range(num_queries):
            n_off = row_live.select(_i(qq * hidden) + col, _i(q_total))
            norm_bf16.append(
                mem.load(
                    norm_base,
                    n_off,
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=q_total,
                )
            )

    w0 = w1 = w2 = w3 = None
    if with_delta and with_sconv:
        w0, w1, w2, w3 = sconv.load_static_sconv_w_vec8(
            sconv_w_base, col, hidden, sc_active, weight_elem=weight_elem
        )

    at_old = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
    old_bf16 = mem.load(
        partial_base, at_old, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
    )

    dl_bf16 = None
    if with_delta and delta_peer is None:
        at_dl = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        dl_bf16 = mem.load(
            delta_base, at_dl, fx.BFloat16, 8, mem.CachePolicy.AGENT, extent=row_total
        )

    s0 = s1 = s2 = st_off_eff = state_total = None
    if with_delta and with_sconv:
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

    old_f32 = old_bf16.to(fx.Float32)
    norm_vecs = [v.to(fx.Float32) for v in norm_bf16]

    if with_delta:
        if delta_peer is not None:
            dl_f32 = exchange.peer_sums(delta_peer, codec, rows, [(safe_r, col)])[0]()
        else:
            dl_f32 = dl_bf16.to(fx.Float32)
        if with_sconv:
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
        partial_f32 = fx.Vector.from_elements(
            [has_delta.select(old_f32[e] + dl_f32[e], old_f32[e]) for e in range(8)],
            dtype=fx.Float32,
        )
        partial_bf16 = partial_f32.to(fx.BFloat16)
        at_p_wr = sc_active.select(safe_r * _i(hidden) + col, _i(row_total))
        mem.store(
            partial_base,
            at_p_wr,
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
        src0 = partial_bf16.to(fx.Float32)
    else:
        src0 = old_f32

    if need_sq:
        cta_mstride1 = _cta_msq_stride(na, rows, 1)
        msq_lim1 = na * cta_mstride1
        sq1 = mem.row_reduce(_dot8(src0, src0), _add)
        at_sq = (row_live & (lane16 == _i(0))).select(
            wid * _i(cta_mstride1) + safe_r, _i(msq_lim1)
        )
        mem.store(
            pay_msq_base,
            at_sq,
            sq1,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
            extent=msq_lim1,
        )

    return [src0, *norm_vecs]


def _store_vec_repeated(
    vec: fx.Vector,
    safe_r: fx.Int32,
    col: fx.Int32,
    row_live,
    rows: int,
    hidden: int,
    num_queries: int,
    out_base: fx.Int64,
    out_bases: tuple[fx.Int64, ...] | None = None,
) -> None:
    out_bf16 = vec.to(fx.BFloat16)
    if out_bases is not None:
        row_total = rows * hidden
        at_out = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
        for qq in range(num_queries):
            mem.store(
                out_bases[qq],
                at_out,
                out_bf16,
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
                extent=row_total,
            )
        return
    out_total = rows * num_queries * hidden
    for qq in range(num_queries):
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


# ---------------------------------------------------------------------------
# Core @flyc.jit fused Block AttnRes (+ optional ShortConv, commit, RMSNorm)
# ---------------------------------------------------------------------------


@flyc.jit
def _fused_attnres_multi_tile(
    ctx,
    rt,
    pages,
    fmb_buf,
    step,
    site,
    wid: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    fmb_base: fx.Int64,
    pay_part_base: fx.Int64,
    pay_msq_base: fx.Int64,
    dev_tag: fx.Int32,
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
    fast_1src,
    *,
    rows: int,
    hidden: int,
    slots: int,
    num_queries: int,
    eps: float,
    sub_id: int,
    stage1_with_delta: bool,
    stage1_with_sconv: bool,
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    use_iod: bool,
    sconv_time_first: bool = False,
    sconv_slot_zero_guard: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    tap_base: fx.Int64 | None = None,
    tap_write=None,
    tap_slot: fx.Int32 | None = None,
    tap_total: int = 0,
    aux_tap_packed: bool = False,
    aux_tap_count: int = 1,
    post_norm_tap: bool = False,
):
    """Two-tile (``17 <= rows <= 32``) Block AttnRes path keeping sources in packed BF16 (0 B scratch)."""
    na = hidden // COLS
    ns = slots + 1
    num_row_tiles = (rows + 15) // 16
    lds = pages.ink_ar_lds
    inv_hidden = _f(1.0 / hidden)

    if fast_1src:
        src0_tiles = []
        fast_norms = []
        for tile_idx in fx.range_constexpr(num_row_tiles):
            r_base = tile_idx * 16
            row_t = _i(r_base) + r16
            row_live_t = row_t < _i(rows)
            safe_r_t = fx.min(row_t, _i(rows - 1))
            fc_t = _stage1_fast_1src(
                wid,
                lane16,
                col,
                safe_r_t,
                row_live_t,
                partial_base,
                delta_base,
                norm_base,
                sconv_state_base,
                sconv_w_base,
                sconv_slot_base,
                pay_msq_base,
                has_delta,
                True,
                rows=rows,
                hidden=hidden,
                num_queries=num_queries,
                with_delta=stage1_with_delta,
                with_sconv=stage1_with_sconv,
                with_norm=with_norm,
                sconv_slots=sconv_slots,
                sconv_state_f32=sconv_state_f32,
                sconv_weight_f32=sconv_weight_f32,
                sconv_time_first=sconv_time_first,
                sconv_slot_zero_guard=sconv_slot_zero_guard,
                sconv_track_base=sconv_track_base,
                delta_peer=delta_peer,
                codec=codec,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
                load_norm=(tile_idx == 0),
            )
            src0_tiles.append(fc_t[0])
            if fx.const_expr(tile_idx == 0 and with_norm):
                fast_norms = fc_t[1:]

        if fx.const_expr(not with_norm):
            if bypass_attnres:
                for tile_idx in fx.range_constexpr(num_row_tiles):
                    r_base = tile_idx * 16
                    row_t = _i(r_base) + r16
                    row_live_t = row_t < _i(rows)
                    safe_r_t = fx.min(row_t, _i(rows - 1))
                    _store_vec_repeated(
                        src0_tiles[tile_idx],
                        safe_r_t,
                        col,
                        row_live_t,
                        rows,
                        hidden,
                        num_queries,
                        out_base,
                        out_bases=out_bases,
                    )
            else:
                if fx.const_expr(use_iod):
                    ar_stride = _iod_ar_stride(na)
                    msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                    _signal_iod_fast(
                        rt.sync,
                        iod.INK_IOD_AR_MSQ_BASE,
                        na * ar_stride,
                        wid * _i(ar_stride),
                        msq_tag,
                        tid,
                        False,
                    )
                    _poll_iod_fast(
                        ctx,
                        rt,
                        pages.control,
                        iod.INK_IOD_AR_MSQ_BASE,
                        na,
                        ar_stride,
                        msq_tag,
                        True,
                    )
                else:
                    _release_flag_device(
                        fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                    )
                    _poll_range_device(
                        ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
                    )

                cta_mstride1 = _cta_msq_stride(na, rows, 1)
                msq_lim1 = na * cta_mstride1
                for rr_base in fx.range_constexpr(0, rows, WAVES):
                    rr = _i(rr_base) + wave
                    if rr < _i(rows):
                        tot_sq1 = _wave_reduce_msq_entry(
                            pay_msq_base, rr, lane, na, 1, cta_mstride1, msq_lim1, 1
                        )[0]
                        if lane == _i(0):
                            lds[_i(RED_OFF) + rr] = _rsq(
                                tot_sq1 * inv_hidden + _f(eps)
                            ).bitcast(fx.Int32)
                fx.barrier()
                for tile_idx in fx.range_constexpr(num_row_tiles):
                    r_base = tile_idx * 16
                    row_t = _i(r_base) + r16
                    row_live_t = row_t < _i(rows)
                    safe_r_t = fx.min(row_t, _i(rows - 1))
                    rrms1 = lds[_i(RED_OFF) + safe_r_t].bitcast(fx.Float32)
                    _store_vec_repeated(
                        src0_tiles[tile_idx] * rrms1,
                        safe_r_t,
                        col,
                        row_live_t,
                        rows,
                        hidden,
                        num_queries,
                        out_base,
                        out_bases=out_bases,
                    )
        else:
            if fx.const_expr(use_iod):
                ar_stride = _iod_ar_stride(na)
                msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na * ar_stride,
                    wid * _i(ar_stride),
                    msq_tag,
                    tid,
                    False,
                )
                _poll_iod_fast(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na,
                    ar_stride,
                    msq_tag,
                    True,
                )
            else:
                _release_flag_device(
                    fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                )
                _poll_range_device(
                    ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
                )

            cta_mstride1 = _cta_msq_stride(na, rows, 1)
            msq_lim1 = na * cta_mstride1
            for rr_base in fx.range_constexpr(0, rows, WAVES):
                rr = _i(rr_base) + wave
                if rr < _i(rows):
                    tot_sq1 = _wave_reduce_msq_entry(
                        pay_msq_base, rr, lane, na, 1, cta_mstride1, msq_lim1, 1
                    )[0]
                    if lane == _i(0):
                        rrms1 = _rsq(tot_sq1 * inv_hidden + _f(eps))
                        rrms2 = _rsq((tot_sq1 * rrms1 * rrms1) * inv_hidden + _f(eps))
                        lds[_i(RED_OFF) + rr] = bypass_attnres.select(
                            rrms1, rrms1 * rrms2
                        ).bitcast(fx.Int32)
            fx.barrier()
            for tile_idx in fx.range_constexpr(num_row_tiles):
                r_base = tile_idx * 16
                row_t = _i(r_base) + r16
                row_live_t = row_t < _i(rows)
                safe_r_t = fx.min(row_t, _i(rows - 1))
                scale_rrms = lds[_i(RED_OFF) + safe_r_t].bitcast(fx.Float32)
                _store_normed_output(
                    [src0_tiles[tile_idx]] * num_queries,
                    fast_norms,
                    [scale_rrms] * num_queries,
                    safe_r_t,
                    col,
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
    else:
        tiles_sources_bf16, norm_bf16 = _stage1_active_bf16_tiles(
            wid,
            r16,
            lane16,
            col,
            blocks_base,
            partial_base,
            delta_base,
            query_base,
            norm_base,
            sconv_state_base,
            sconv_w_base,
            sconv_slot_base,
            pay_part_base,
            nb,
            commit_block,
            commit_slot,
            bypass_attnres,
            has_delta,
            rows=rows,
            hidden=hidden,
            slots=slots,
            num_queries=num_queries,
            with_delta=stage1_with_delta,
            with_sconv=stage1_with_sconv,
            with_norm=with_norm,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            sconv_track_base=sconv_track_base,
            delta_peer=delta_peer,
            codec=codec,
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )

        if fx.const_expr(use_iod):
            ar_stride = _iod_ar_stride(na)
            part_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
            _signal_iod_fast(
                rt.sync,
                iod.INK_IOD_AR_PART_BASE,
                na * ar_stride,
                wid * _i(ar_stride),
                part_tag,
                tid,
                False,
            )
            _poll_iod_fast(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_AR_PART_BASE,
                na,
                ar_stride,
                part_tag,
                True,
            )
        else:
            _release_flag_device(
                fmb_base, _i(FLG_PART) + wid * _i(FSTRIDE), tid, dev_tag
            )
            _poll_range_device(
                ctx, rt, pages.control, fmb_base, FLG_PART, na, FSTRIDE, dev_tag
            )

        part_stride = 2 if num_queries == 1 else 4
        row_words = _part_row_words(slots, part_stride, False)
        cta_pstride = _cta_part_stride(na, rows, row_words)
        nq_tot = rows * ns * part_stride
        lds_red_cap = (OUT_RRMS_OFF if with_norm else AR_LDS_WORDS) - RED_OFF
        max_g_lds = max(1, lds_red_cap // nq_tot)
        g_part = _choose_groups(na, rows * ns, max_groups=min(12, max_g_lds))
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
                dt_acc0 = _f(0.0)
                dt_acc1 = _f(0.0)
                dt_acc2 = _f(0.0)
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
                    dt_acc0 = dt_vals[0]
                    if fx.const_expr(num_queries == 3):
                        dt_acc1 = dt_vals[1]
                        dt_acc2 = dt_vals[2]
                dst_idx = (
                    _i(RED_OFF)
                    + g * _i(nq_tot)
                    + (rr * _i(ns) + src_i) * _i(part_stride)
                )
                lds[dst_idx] = sq_acc.bitcast(fx.Int32)
                lds[dst_idx + _i(1)] = dt_acc0.bitcast(fx.Int32)
                if fx.const_expr(num_queries == 3):
                    lds[dst_idx + _i(2)] = dt_acc1.bitcast(fx.Int32)
                    lds[dst_idx + _i(3)] = dt_acc2.bitcast(fx.Int32)
        fx.barrier()

        if fx.const_expr(not with_norm):
            for tile_idx in fx.range_constexpr(num_row_tiles):
                r_base = tile_idx * 16
                row_t = _i(r_base) + r16
                row_live_t = row_t < _i(rows)
                safe_r_t = fx.min(row_t, _i(rows - 1))
                mixed_t = _mix_normalized_sources_bf16(
                    tiles_sources_bf16[tile_idx],
                    lds,
                    safe_r_t,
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
                )
                _store_mixed_vecs(
                    mixed_t,
                    safe_r_t,
                    col,
                    row_live_t,
                    num_queries,
                    hidden,
                    rows,
                    out_base,
                    out_bases=out_bases,
                )
        else:
            msq_stride = 1 if num_queries == 1 else 4
            cta_mstride = _cta_msq_stride(na, rows, msq_stride)
            msq_lim = na * cta_mstride
            tiles_mixed = []
            for tile_idx in fx.range_constexpr(num_row_tiles):
                r_base = tile_idx * 16
                row_t = _i(r_base) + r16
                row_live_t = row_t < _i(rows)
                safe_r_t = fx.min(row_t, _i(rows - 1))
                mixed_t = _mix_normalized_sources_bf16(
                    tiles_sources_bf16[tile_idx],
                    lds,
                    safe_r_t,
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
                )
                at_msq = (row_live_t & (lane16 == _i(0))).select(
                    wid * _i(cta_mstride) + safe_r_t * _i(msq_stride), _i(msq_lim)
                )
                if fx.const_expr(num_queries == 1):
                    msq0 = mem.row_reduce(_dot8(mixed_t[0], mixed_t[0]), _add)
                    mem.store(
                        pay_msq_base,
                        at_msq,
                        msq0,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                        extent=msq_lim,
                    )
                else:
                    msq_vals = [
                        mem.row_reduce(_dot8(mixed_t[qq], mixed_t[qq]), _add)
                        for qq in range(num_queries)
                    ]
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
                tiles_mixed.append(mixed_t)

            if fx.const_expr(use_iod):
                ar_stride = _iod_ar_stride(na)
                msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na * ar_stride,
                    wid * _i(ar_stride),
                    msq_tag,
                    tid,
                    False,
                )
                _poll_iod_fast(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na,
                    ar_stride,
                    msq_tag,
                    True,
                )
            else:
                _release_flag_device(
                    fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                )
                _poll_range_device(
                    ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
                )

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
                            lds[_i(OUT_RRMS_OFF) + rr * _i(num_queries) + _i(qq)] = (
                                _rsq(tots[qq] * inv_hidden + _f(eps)).bitcast(fx.Int32)
                            )
            fx.barrier()

            norm_vecs = [v.to(fx.Float32) for v in norm_bf16]
            for tile_idx in fx.range_constexpr(num_row_tiles):
                r_base = tile_idx * 16
                row_t = _i(r_base) + r16
                row_live_t = row_t < _i(rows)
                safe_r_t = fx.min(row_t, _i(rows - 1))
                out_rrms_list = [
                    lds[_i(OUT_RRMS_OFF) + safe_r_t * _i(num_queries) + _i(qq)].bitcast(
                        fx.Float32
                    )
                    for qq in range(num_queries)
                ]
                _store_normed_output(
                    tiles_mixed[tile_idx],
                    norm_vecs,
                    out_rrms_list,
                    safe_r_t,
                    col,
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
    with_norm: bool,
    sconv_slots: int,
    sconv_state_f32: bool,
    sconv_weight_f32: bool,
    use_iod_flags: bool,
    signal_x_ready: bool,
    sconv_time_first: bool = False,
    sconv_track_base: fx.Int64 | None = None,
    out_bases: tuple[fx.Int64, ...] | None = None,
    delta_peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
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
    """Run ``[sconv ->] [residual/commit ->] BlockAttnRes [-> RMSNorm]`` on ``wid < hidden // 128`` CTAs.

    Workers with ``wid >= hidden // 128`` execute zero instructions and issue zero memory ops,
    leaving them free for cross-phase weight preloading in Island A / Island B.
    """
    if fx.const_expr(rows <= 0 or rows > MAX_ROWS):
        raise ValueError(f"rows ({rows}) must be in [1, {MAX_ROWS}]")
    if fx.const_expr(q <= 0 or rows % q != 0):
        raise ValueError(f"rows ({rows}) must be a positive multiple of q ({q})")

    use_iod = bool(use_iod_flags and rtm.IOD_SYNC and hasattr(rt, "sync"))
    post_norm_tap = bool(aux_tap_post_norm and with_norm)

    if fx.const_expr(
        use_xcd9_gram(
            rows=rows,
            hidden=hidden,
            q=q,
            num_queries=num_queries,
            with_norm=with_norm,
            use_iod_flags=use_iod,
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
            tap_base=tap_base,
            tap_write=tap_write,
            tap_slot=tap_slot,
            tap_total=tap_total,
            aux_tap_packed=aux_tap_packed,
            aux_tap_count=aux_tap_count,
            post_norm_tap=post_norm_tap,
        )
        return

    if fx.const_expr(
        with_delta and with_sconv and _can_verify_1pass(rows, q, sconv_state_f32)
    ):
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
            with_norm=with_norm,
            sconv_slots=sconv_slots,
            sconv_state_f32=sconv_state_f32,
            sconv_weight_f32=sconv_weight_f32,
            sconv_time_first=sconv_time_first,
            sconv_window_reqs=sconv_window_reqs,
            sconv_window_dedup=sconv_window_dedup,
            sconv_slot_zero_guard=sconv_slot_zero_guard,
            use_iod=use_iod,
            signal_x_ready=signal_x_ready,
            out_bases=out_bases,
            delta_peer=delta_peer,
            codec=codec,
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
    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    if wid < _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)

        ns = slots + 1
        multi_tile = rows > 16
        active_waves = WAVES if multi_tile else (rows + 3) // 4
        sub_id = X_READY_SUB[kind]
        verify_sconv = bool(with_delta and with_sconv and q > 1)
        stage1_with_delta = with_delta and not verify_sconv
        stage1_with_sconv = with_sconv and not verify_sconv

        fmb_base = _ubase(fmb_buf)
        lds = pages.ink_ar_lds
        dev_tag = _i(0)
        if fx.const_expr(not use_iod):
            if tid == _i(0):
                lds[0] = fmb_buf.load(_i(OFF_EPOCH)) + _i(1)
            fx.barrier()
            dev_tag = mem.readfirstlane(fx.Int32(lds[0]))

        col = wid * _i(COLS) + lane16 * _i(8)
        row_live = r16 < _i(rows)
        safe_r = fx.min(r16, _i(rows - 1))
        pay_part_base = _ubase(fmb_buf, PAY_PART)
        pay_msq_base = _ubase(fmb_buf, PAY_MSQ)
        inv_hidden = _f(1.0 / hidden)
        single_wave = (not multi_tile) and (active_waves == 1)
        fast_1src = (bypass_attnres | (nb == _i(0))) & (~commit_block)

        if fx.const_expr(verify_sconv):
            requests = rows // q
            req_waves = (requests + 3) // 4
            if has_delta:
                if wave < _i(req_waves):
                    _stage1_verify_sconv_prepass(
                        r16,
                        col,
                        blocks_base,
                        partial_base,
                        delta_base,
                        sconv_state_base,
                        sconv_w_base,
                        sconv_slot_base,
                        sconv_window_base,
                        commit_block,
                        commit_slot,
                        rows=rows,
                        q=q,
                        hidden=hidden,
                        slots=slots,
                        sconv_slots=sconv_slots,
                        sconv_window_reqs=sconv_window_reqs,
                        sconv_state_f32=sconv_state_f32,
                        sconv_weight_f32=sconv_weight_f32,
                        sconv_time_first=sconv_time_first,
                        sconv_window_dedup=sconv_window_dedup,
                        sconv_slot_zero_guard=sconv_slot_zero_guard,
                        delta_peer=delta_peer,
                        codec=codec,
                        tap_base=tap_base,
                        tap_write=tap_write,
                        tap_slot=tap_slot,
                        tap_total=tap_total,
                        aux_tap_packed=aux_tap_packed,
                        aux_tap_count=aux_tap_count,
                        post_norm_tap=post_norm_tap,
                    )
                rtm.wait_stores()
                fx.barrier()
                fx.memory_fence(
                    syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire
                )

        if fx.const_expr(multi_tile):
            _fused_attnres_multi_tile(
                ctx,
                rt,
                pages,
                fmb_buf,
                step,
                site,
                wid,
                tid,
                lane,
                wave,
                r16,
                lane16,
                col,
                fmb_base,
                pay_part_base,
                pay_msq_base,
                dev_tag,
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
                fast_1src,
                rows=rows,
                hidden=hidden,
                slots=slots,
                num_queries=num_queries,
                eps=eps,
                sub_id=sub_id,
                stage1_with_delta=stage1_with_delta,
                stage1_with_sconv=stage1_with_sconv,
                with_norm=with_norm,
                sconv_slots=sconv_slots,
                sconv_state_f32=sconv_state_f32,
                sconv_weight_f32=sconv_weight_f32,
                use_iod=use_iod,
                sconv_time_first=sconv_time_first,
                sconv_slot_zero_guard=sconv_slot_zero_guard,
                sconv_track_base=sconv_track_base,
                out_bases=out_bases,
                delta_peer=delta_peer,
                codec=codec,
                tap_base=tap_base,
                tap_write=tap_write,
                tap_slot=tap_slot,
                tap_total=tap_total,
                aux_tap_packed=aux_tap_packed,
                aux_tap_count=aux_tap_count,
                post_norm_tap=post_norm_tap,
            )
        else:
            if fast_1src:
                n_fast = 1 + (num_queries if with_norm else 0)

                def _do_fast1():
                    return _stage1_fast_1src(
                        wid,
                        lane16,
                        col,
                        safe_r,
                        row_live,
                        partial_base,
                        delta_base,
                        norm_base,
                        sconv_state_base,
                        sconv_w_base,
                        sconv_slot_base,
                        pay_msq_base,
                        has_delta,
                        True,
                        rows=rows,
                        hidden=hidden,
                        num_queries=num_queries,
                        with_delta=stage1_with_delta,
                        with_sconv=stage1_with_sconv,
                        with_norm=with_norm,
                        sconv_slots=sconv_slots,
                        sconv_state_f32=sconv_state_f32,
                        sconv_weight_f32=sconv_weight_f32,
                        sconv_time_first=sconv_time_first,
                        sconv_slot_zero_guard=sconv_slot_zero_guard,
                        sconv_track_base=sconv_track_base,
                        delta_peer=delta_peer,
                        codec=codec,
                        tap_base=tap_base,
                        tap_write=tap_write,
                        tap_slot=tap_slot,
                        tap_total=tap_total,
                        aux_tap_packed=aux_tap_packed,
                        aux_tap_count=aux_tap_count,
                        post_norm_tap=post_norm_tap,
                    )

                if fx.const_expr(active_waves < WAVES):
                    fast_carried = _scf_if_vecs(
                        wave < _i(active_waves),
                        n_fast,
                        8,
                        fx.Float32,
                        _do_fast1,
                        lambda: [_zeros_f32_8() for _ in range(n_fast)],
                    )
                else:
                    fast_carried = _do_fast1()

                src0 = fast_carried[0]
                fast_norms = fast_carried[1:] if with_norm else []

                if fx.const_expr(not with_norm):
                    if bypass_attnres:
                        if wave < _i(active_waves):
                            _store_vec_repeated(
                                src0,
                                safe_r,
                                col,
                                row_live,
                                rows,
                                hidden,
                                num_queries,
                                out_base,
                                out_bases=out_bases,
                            )
                    else:
                        if fx.const_expr(use_iod):
                            ar_stride = _iod_ar_stride(na)
                            msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                            _signal_iod_fast(
                                rt.sync,
                                iod.INK_IOD_AR_MSQ_BASE,
                                na * ar_stride,
                                wid * _i(ar_stride),
                                msq_tag,
                                tid,
                                single_wave,
                            )
                            _poll_iod_fast(
                                ctx,
                                rt,
                                pages.control,
                                iod.INK_IOD_AR_MSQ_BASE,
                                na,
                                ar_stride,
                                msq_tag,
                                not single_wave,
                            )
                        else:
                            _release_flag_device(
                                fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                            )
                            _poll_range_device(
                                ctx,
                                rt,
                                pages.control,
                                fmb_base,
                                FLG_MSQ,
                                na,
                                FSTRIDE,
                                dev_tag,
                            )

                        cta_mstride1 = _cta_msq_stride(na, rows, 1)
                        msq_lim1 = na * cta_mstride1
                        if fx.const_expr(single_wave):
                            if wave == _i(0):
                                tot_sq1 = _wave0_reduce_msq_small_batch(
                                    pay_msq_base,
                                    safe_r,
                                    lane,
                                    na,
                                    rows,
                                    1,
                                    cta_mstride1,
                                    msq_lim1,
                                    1,
                                )[0]
                                rrms1 = _rsq(tot_sq1 * inv_hidden + _f(eps))
                                _store_vec_repeated(
                                    src0 * rrms1,
                                    safe_r,
                                    col,
                                    row_live,
                                    rows,
                                    hidden,
                                    num_queries,
                                    out_base,
                                    out_bases=out_bases,
                                )
                        else:
                            for rr_base in fx.range_constexpr(0, rows, WAVES):
                                rr = _i(rr_base) + wave
                                if rr < _i(rows):
                                    tot_sq1 = _wave_reduce_msq_entry(
                                        pay_msq_base,
                                        rr,
                                        lane,
                                        na,
                                        1,
                                        cta_mstride1,
                                        msq_lim1,
                                        1,
                                    )[0]
                                    if lane == _i(0):
                                        lds[_i(RED_OFF) + rr] = _rsq(
                                            tot_sq1 * inv_hidden + _f(eps)
                                        ).bitcast(fx.Int32)
                            fx.barrier()
                            if wave < _i(active_waves):
                                rrms1 = lds[_i(RED_OFF) + safe_r].bitcast(fx.Float32)
                                _store_vec_repeated(
                                    src0 * rrms1,
                                    safe_r,
                                    col,
                                    row_live,
                                    rows,
                                    hidden,
                                    num_queries,
                                    out_base,
                                    out_bases=out_bases,
                                )
                else:
                    if fx.const_expr(use_iod):
                        ar_stride = _iod_ar_stride(na)
                        msq_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                        _signal_iod_fast(
                            rt.sync,
                            iod.INK_IOD_AR_MSQ_BASE,
                            na * ar_stride,
                            wid * _i(ar_stride),
                            msq_tag,
                            tid,
                            single_wave,
                        )
                        _poll_iod_fast(
                            ctx,
                            rt,
                            pages.control,
                            iod.INK_IOD_AR_MSQ_BASE,
                            na,
                            ar_stride,
                            msq_tag,
                            not single_wave,
                        )
                    else:
                        _release_flag_device(
                            fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                        )
                        _poll_range_device(
                            ctx,
                            rt,
                            pages.control,
                            fmb_base,
                            FLG_MSQ,
                            na,
                            FSTRIDE,
                            dev_tag,
                        )

                    cta_mstride1 = _cta_msq_stride(na, rows, 1)
                    msq_lim1 = na * cta_mstride1
                    if fx.const_expr(single_wave):
                        if wave == _i(0):
                            tot_sq1 = _wave0_reduce_msq_small_batch(
                                pay_msq_base,
                                safe_r,
                                lane,
                                na,
                                rows,
                                1,
                                cta_mstride1,
                                msq_lim1,
                                1,
                            )[0]
                            rrms1 = _rsq(tot_sq1 * inv_hidden + _f(eps))
                            rrms2 = _rsq(
                                (tot_sq1 * rrms1 * rrms1) * inv_hidden + _f(eps)
                            )
                            scale_rrms = bypass_attnres.select(rrms1, rrms1 * rrms2)
                            _store_normed_output(
                                [src0] * num_queries,
                                fast_norms,
                                [scale_rrms] * num_queries,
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
                        for rr_base in fx.range_constexpr(0, rows, WAVES):
                            rr = _i(rr_base) + wave
                            if rr < _i(rows):
                                tot_sq1 = _wave_reduce_msq_entry(
                                    pay_msq_base,
                                    rr,
                                    lane,
                                    na,
                                    1,
                                    cta_mstride1,
                                    msq_lim1,
                                    1,
                                )[0]
                                if lane == _i(0):
                                    rrms1 = _rsq(tot_sq1 * inv_hidden + _f(eps))
                                    rrms2 = _rsq(
                                        (tot_sq1 * rrms1 * rrms1) * inv_hidden + _f(eps)
                                    )
                                    lds[_i(RED_OFF) + rr] = bypass_attnres.select(
                                        rrms1, rrms1 * rrms2
                                    ).bitcast(fx.Int32)
                        fx.barrier()
                        if wave < _i(active_waves):
                            scale_rrms = lds[_i(RED_OFF) + safe_r].bitcast(fx.Float32)
                            _store_normed_output(
                                [src0] * num_queries,
                                fast_norms,
                                [scale_rrms] * num_queries,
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
                n_carried = ns + (num_queries if with_norm else 0)

                def _do_stage1():
                    return _stage1_active(
                        wid,
                        lane16,
                        col,
                        safe_r,
                        row_live,
                        blocks_base,
                        partial_base,
                        delta_base,
                        query_base,
                        norm_base,
                        sconv_state_base,
                        sconv_w_base,
                        sconv_slot_base,
                        pay_part_base,
                        nb,
                        commit_block,
                        commit_slot,
                        bypass_attnres,
                        has_delta,
                        rows=rows,
                        hidden=hidden,
                        slots=slots,
                        num_queries=num_queries,
                        with_delta=stage1_with_delta,
                        with_sconv=stage1_with_sconv,
                        with_norm=with_norm,
                        sconv_slots=sconv_slots,
                        sconv_state_f32=sconv_state_f32,
                        sconv_weight_f32=sconv_weight_f32,
                        sconv_time_first=sconv_time_first,
                        sconv_slot_zero_guard=sconv_slot_zero_guard,
                        sconv_track_base=sconv_track_base,
                        delta_peer=delta_peer,
                        codec=codec,
                        tap_base=tap_base,
                        tap_write=tap_write,
                        tap_slot=tap_slot,
                        tap_total=tap_total,
                        aux_tap_packed=aux_tap_packed,
                        aux_tap_count=aux_tap_count,
                        post_norm_tap=post_norm_tap,
                    )

                if fx.const_expr(active_waves < WAVES):
                    carried = _scf_if_vecs(
                        wave < _i(active_waves),
                        n_carried,
                        8,
                        fx.Float32,
                        _do_stage1,
                        lambda: [_zeros_f32_8() for _ in range(n_carried)],
                    )
                else:
                    carried = _do_stage1()

                sources = carried[:ns]
                norm_vecs = carried[ns:] if with_norm else []

                # Join #1: all NA CTAs have published partial (sq, dot_0..dot_{Q-1}).
                if fx.const_expr(use_iod):
                    ar_stride = _iod_ar_stride(na)
                    part_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                    _signal_iod_fast(
                        rt.sync,
                        iod.INK_IOD_AR_PART_BASE,
                        na * ar_stride,
                        wid * _i(ar_stride),
                        part_tag,
                        tid,
                        single_wave,
                    )
                    _poll_iod_fast(
                        ctx,
                        rt,
                        pages.control,
                        iod.INK_IOD_AR_PART_BASE,
                        na,
                        ar_stride,
                        part_tag,
                        rows > 1,
                    )
                else:
                    _release_flag_device(
                        fmb_base, _i(FLG_PART) + wid * _i(FSTRIDE), tid, dev_tag
                    )
                    _poll_range_device(
                        ctx, rt, pages.control, fmb_base, FLG_PART, na, FSTRIDE, dev_tag
                    )

                part_stride = 2 if num_queries == 1 else 4
                use_gram = with_norm and (rows <= 4)
                row_words = _part_row_words(slots, part_stride, use_gram)
                cta_pstride = _cta_part_stride(na, rows, row_words)
                part_lim = na * cta_pstride

                if fx.const_expr(rows == 1):
                    # B=1 zero-LDS, zero-barrier Wave-0 register reduction + single-join Gram norm!
                    if fx.const_expr(not with_norm):
                        if wave == _i(0):
                            sq_tot, dt_tots = _wave0_reduce_part_row0(
                                pay_part_base,
                                lane,
                                nb,
                                na,
                                slots,
                                num_queries,
                                part_stride,
                                cta_pstride,
                            )
                            mixed = _mix_from_totals(
                                sources,
                                sq_tot,
                                dt_tots,
                                lane,
                                lane16,
                                nb,
                                1,
                                slots,
                                num_queries,
                                hidden,
                                eps,
                                bypass_attnres,
                            )
                            _store_mixed_vecs(
                                mixed,
                                safe_r,
                                col,
                                row_live,
                                num_queries,
                                hidden,
                                1,
                                out_base,
                                out_bases=out_bases,
                            )
                    else:
                        if wave == _i(0):
                            g_w0 = _choose_groups(na, ns, max_groups=LANES // ns)
                            s_per_g = na // g_w0
                            if fx.const_expr(na <= LANES and s_per_g <= 12):
                                # Issue (sq, dot) loads FIRST, then Gram cross-dot loads immediately behind them:
                                # vmcnt drains (sq, dot) first while cross-dot loads hide behind bpermute + softmax + mix!
                                part_loads, _ = _wave0_issue_part_row0(
                                    pay_part_base,
                                    lane,
                                    nb,
                                    na,
                                    slots,
                                    part_stride,
                                    cta_pstride,
                                )
                                loaded0 = _issue_cross_slice(
                                    pay_part_base,
                                    _i(0),
                                    lane,
                                    nb,
                                    na,
                                    cta_pstride,
                                    part_lim,
                                    slots,
                                    part_stride,
                                )
                                sq_tot, dt_tots = _wave0_finish_part_row0(
                                    part_loads, lane, g_w0, slots, num_queries
                                )
                                eff_ws = _softmax_eff_weights(
                                    sq_tot,
                                    dt_tots,
                                    lane16,
                                    nb,
                                    slots,
                                    num_queries,
                                    hidden,
                                    eps,
                                )
                                sq_all = [mem.readlane(sq_tot, s) for s in range(ns)]
                                w_by_q = [
                                    [mem.readlane(eff_ws[qq], s) for s in range(ns)]
                                    for qq in range(num_queries)
                                ]
                                mixed_vecs = _mix_from_weights(
                                    sources, w_by_q, slots, num_queries, bypass_attnres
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
                                    pay_part_base,
                                    lane,
                                    nb,
                                    na,
                                    slots,
                                    num_queries,
                                    part_stride,
                                    cta_pstride,
                                )
                                eff_ws = _softmax_eff_weights(
                                    sq_tot,
                                    dt_tots,
                                    lane16,
                                    nb,
                                    slots,
                                    num_queries,
                                    hidden,
                                    eps,
                                )
                                sq_all = [mem.readlane(sq_tot, s) for s in range(ns)]
                                w_by_q = [
                                    [mem.readlane(eff_ws[qq], s) for s in range(ns)]
                                    for qq in range(num_queries)
                                ]
                                mixed_vecs = _mix_from_weights(
                                    sources, w_by_q, slots, num_queries, bypass_attnres
                                )
                                cross_accs = [_f(0.0) for _ in range(num_queries)]
                                for c0 in fx.range_constexpr(0, na, LANES):
                                    loaded = _issue_cross_slice(
                                        pay_part_base,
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
                    # Multi-thread parallel reduction of partial (sq, dot) across 128B-aligned CTA slices -> LDS.
                    nq_tot = rows * ns * part_stride
                    lds_red_cap = (
                        OUT_RRMS_OFF if with_norm else AR_LDS_WORDS
                    ) - RED_OFF
                    max_g_lds = max(1, lds_red_cap // nq_tot)
                    g_part = _choose_groups(
                        na, rows * ns, max_groups=min(12, max_g_lds)
                    )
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
                            dt_acc0 = _f(0.0)
                            dt_acc1 = _f(0.0)
                            dt_acc2 = _f(0.0)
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
                                dt_acc0 = dt_vals[0]
                                if fx.const_expr(num_queries == 3):
                                    dt_acc1 = dt_vals[1]
                                    dt_acc2 = dt_vals[2]
                            dst_idx = (
                                _i(RED_OFF)
                                + g * _i(nq_tot)
                                + (rr * _i(ns) + src_i) * _i(part_stride)
                            )
                            lds[dst_idx] = sq_acc.bitcast(fx.Int32)
                            lds[dst_idx + _i(1)] = dt_acc0.bitcast(fx.Int32)
                            if fx.const_expr(num_queries == 3):
                                lds[dst_idx + _i(2)] = dt_acc1.bitcast(fx.Int32)
                                lds[dst_idx + _i(3)] = dt_acc2.bitcast(fx.Int32)
                    fx.barrier()

                    # Stage 2: 1-barrier in-wave DPP softmax + fused eff_w mix; single-join Gram output RMSNorm (zero Join #2!).
                    if fx.const_expr(not with_norm):
                        if wave < _i(active_waves):
                            _store_mixed_direct(
                                sources,
                                lds,
                                safe_r,
                                lane,
                                lane16,
                                nb,
                                col,
                                row_live,
                                slots,
                                num_queries,
                                g_part,
                                nq_tot,
                                hidden,
                                eps,
                                rows,
                                bypass_attnres,
                                out_base,
                                out_bases=out_bases,
                            )
                    else:
                        if fx.const_expr(single_wave and na <= LANES):
                            mixed_vecs = _scf_if_vecs(
                                wave == _i(0),
                                num_queries,
                                8,
                                fx.Float32,
                                lambda: _w0_mix_and_row0_gram(
                                    sources,
                                    pay_part_base,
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
                                    pay_part_base,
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
                            if wave == _i(0):
                                out_rrms_list = [
                                    lds[
                                        _i(OUT_RRMS_OFF)
                                        + safe_r * _i(num_queries)
                                        + _i(qq)
                                    ].bitcast(fx.Float32)
                                    for qq in range(num_queries)
                                ]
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
                            if fx.const_expr(active_waves < WAVES):
                                mixed_vecs = _scf_if_vecs(
                                    wave < _i(active_waves),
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
                                    lambda: [
                                        _zeros_f32_8() for _ in range(num_queries)
                                    ],
                                )
                            else:
                                mixed_vecs = _mix_normalized_sources(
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
                                )

                            if fx.const_expr(use_gram):
                                for rr_base in fx.range_constexpr(0, rows, WAVES):
                                    rr = _i(rr_base) + wave
                                    if rr < _i(rows):
                                        rrms_r = _wave_gram_row_rrms(
                                            pay_part_base,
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

                                if wave < _i(active_waves):
                                    out_rrms_list = [
                                        lds[
                                            _i(OUT_RRMS_OFF)
                                            + safe_r * _i(num_queries)
                                            + _i(qq)
                                        ].bitcast(fx.Float32)
                                        for qq in range(num_queries)
                                    ]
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
                                # B > 4: lightweight Join #2 (1 float/row/query in PAY_MSQ -> 36x less AGENT traffic than Gram).
                                msq_stride = 1 if num_queries == 1 else 4
                                cta_mstride = _cta_msq_stride(na, rows, msq_stride)
                                msq_lim = na * cta_mstride
                                if wave < _i(active_waves):
                                    at_msq = (row_live & (lane16 == _i(0))).select(
                                        wid * _i(cta_mstride) + safe_r * _i(msq_stride),
                                        _i(msq_lim),
                                    )
                                    if fx.const_expr(num_queries == 1):
                                        msq0 = mem.row_reduce(
                                            _dot8(mixed_vecs[0], mixed_vecs[0]), _add
                                        )
                                        mem.store(
                                            pay_msq_base,
                                            at_msq,
                                            msq0,
                                            fx.Float32,
                                            1,
                                            mem.CachePolicy.AGENT,
                                            extent=msq_lim,
                                        )
                                    else:
                                        msq_vals = [
                                            mem.row_reduce(
                                                _dot8(mixed_vecs[qq], mixed_vecs[qq]),
                                                _add,
                                            )
                                            for qq in range(num_queries)
                                        ]
                                        msq_vals.append(_f(0.0))
                                        mem.store(
                                            pay_msq_base,
                                            at_msq,
                                            fx.Vector.from_elements(
                                                msq_vals, fx.Float32
                                            ),
                                            fx.Float32,
                                            4,
                                            mem.CachePolicy.AGENT,
                                            extent=msq_lim,
                                        )
                                if fx.const_expr(use_iod):
                                    ar_stride = _iod_ar_stride(na)
                                    msq_tag = iod.iod_step_pos_tag(
                                        step, site, sub_id=sub_id
                                    )
                                    _signal_iod_fast(
                                        rt.sync,
                                        iod.INK_IOD_AR_MSQ_BASE,
                                        na * ar_stride,
                                        wid * _i(ar_stride),
                                        msq_tag,
                                        tid,
                                        False,
                                    )
                                    _poll_iod_fast(
                                        ctx,
                                        rt,
                                        pages.control,
                                        iod.INK_IOD_AR_MSQ_BASE,
                                        na,
                                        ar_stride,
                                        msq_tag,
                                        True,
                                    )
                                else:
                                    _release_flag_device(
                                        fmb_base,
                                        _i(FLG_MSQ) + wid * _i(FSTRIDE),
                                        tid,
                                        dev_tag,
                                    )
                                    _poll_range_device(
                                        ctx,
                                        rt,
                                        pages.control,
                                        fmb_base,
                                        FLG_MSQ,
                                        na,
                                        FSTRIDE,
                                        dev_tag,
                                    )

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
                                                lds[
                                                    _i(OUT_RRMS_OFF)
                                                    + rr * _i(num_queries)
                                                    + _i(qq)
                                                ] = _rsq(
                                                    tots[qq] * inv_hidden + _f(eps)
                                                ).bitcast(fx.Int32)
                                fx.barrier()

                                if wave < _i(active_waves):
                                    out_rrms_list = [
                                        lds[
                                            _i(OUT_RRMS_OFF)
                                            + safe_r * _i(num_queries)
                                            + _i(qq)
                                        ].bitcast(fx.Float32)
                                        for qq in range(num_queries)
                                    ]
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

        # Optional X_READY handoff signal to Island A/B consumers + fallback epoch bump.
        if fx.const_expr(use_iod):
            if fx.const_expr(signal_x_ready):
                x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_X_READY_BASE,
                    na * 4,
                    wid * _i(4),
                    x_tag,
                    tid,
                    single_wave,
                )
            if fx.const_expr(single_wave):
                fx.barrier()
        else:
            if fx.const_expr(signal_x_ready):
                _release_flag_device(
                    fmb_base, _i(FLG_X_READY) + wid * _i(FSTRIDE), tid, dev_tag
                )
            else:
                rtm.wait_stores()
                fx.barrier()
            if (tid == _i(0)) & (pages.control[rtm.WorkerWord.ABORTED] == _i(0)):
                finished = fmb_buf.atomic_add(_i(OFF_EXIT), _i(1))
                if finished == _i(na - 1):
                    fmb_buf.store(_i(OFF_EXIT), _i(0))
                    fmb_buf.store(_i(OFF_EPOCH), dev_tag & _i(EPOCH_MASK))
                    rtm.wait_stores()


@flyc.jit
def _embed_peer_norm_l0_multi_tile(
    ctx,
    rt,
    pages,
    step,
    site,
    wid: fx.Int32,
    tid: fx.Int32,
    lane: fx.Int32,
    wave: fx.Int32,
    r16: fx.Int32,
    lane16: fx.Int32,
    col: fx.Int32,
    fmb_base: fx.Int64,
    pay_part_base: fx.Int64,
    pay_msq_base: fx.Int64,
    dev_tag: fx.Int32,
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
    use_iod: bool,
    sub_id: int,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
):
    na = hidden // COLS
    num_row_tiles = (rows + 15) // 16
    row_total = rows * hidden
    q_total = num_queries * hidden
    cta_mstride = _cta_msq_stride(na, rows, 1)
    msq_lim = na * cta_mstride
    inv_hidden = _f(1.0 / hidden)
    lds = pages.ink_ar_lds

    en_w = mem.load(
        embed_norm_base, col, fx.BFloat16, 8, mem.CachePolicy.CACHED, extent=hidden
    ).to(fx.Float32)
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
    emb_tiles = []
    for tile_idx in fx.range_constexpr(num_row_tiles):
        row_t = _i(tile_idx * 16) + r16
        row_live_t = row_t < _i(rows)
        safe_r_t = fx.min(row_t, _i(rows - 1))
        emb_t = exchange.peer_sums(embed_peer, codec, rows, [(safe_r_t, col)])[0]()
        sq1 = mem.row_reduce(_dot8(emb_t, emb_t), _add)
        at_sq = (row_live_t & (lane16 == _i(0))).select(
            wid * _i(cta_mstride) + safe_r_t, _i(msq_lim)
        )
        mem.store(
            pay_part_base,
            at_sq,
            sq1,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )
        emb_tiles.append(emb_t)

    if fx.const_expr(use_iod):
        ar_stride = _iod_ar_stride(na)
        tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
        _signal_iod_fast(
            rt.sync,
            iod.INK_IOD_AR_PART_BASE,
            na * ar_stride,
            wid * _i(ar_stride),
            tag,
            tid,
            False,
        )
        _poll_iod_fast(
            ctx, rt, pages.control, iod.INK_IOD_AR_PART_BASE, na, ar_stride, tag, True
        )
    else:
        _release_flag_device(fmb_base, _i(FLG_PART) + wid * _i(FSTRIDE), tid, dev_tag)
        _poll_range_device(
            ctx, rt, pages.control, fmb_base, FLG_PART, na, FSTRIDE, dev_tag
        )

    for rr_base in fx.range_constexpr(0, rows, WAVES):
        rr = _i(rr_base) + wave
        if rr < _i(rows):
            tot_sq1 = _wave_reduce_msq_entry(
                pay_part_base, rr, lane, na, 1, cta_mstride, msq_lim, 1
            )[0]
            if lane == _i(0):
                lds[_i(RED_OFF) + rr] = _rsq(tot_sq1 * inv_hidden + _f(eps)).bitcast(
                    fx.Int32
                )
    fx.barrier()

    p_tiles = []
    for tile_idx in fx.range_constexpr(num_row_tiles):
        row_t = _i(tile_idx * 16) + r16
        row_live_t = row_t < _i(rows)
        safe_r_t = fx.min(row_t, _i(rows - 1))
        rrms1 = lds[_i(RED_OFF) + safe_r_t].bitcast(fx.Float32)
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
            wid * _i(cta_mstride) + safe_r_t, _i(msq_lim)
        )
        mem.store(
            pay_msq_base,
            at_sq,
            sq2,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
            extent=msq_lim,
        )
        p_tiles.append(p_f32)

    if fx.const_expr(use_iod):
        ar_stride = _iod_ar_stride(na)
        tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
        _signal_iod_fast(
            rt.sync,
            iod.INK_IOD_AR_MSQ_BASE,
            na * ar_stride,
            wid * _i(ar_stride),
            tag,
            tid,
            False,
        )
        _poll_iod_fast(
            ctx, rt, pages.control, iod.INK_IOD_AR_MSQ_BASE, na, ar_stride, tag, True
        )
    else:
        _release_flag_device(fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag)
        _poll_range_device(
            ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
        )

    for rr_base in fx.range_constexpr(0, rows, WAVES):
        rr = _i(rr_base) + wave
        if rr < _i(rows):
            tot_sq2 = _wave_reduce_msq_entry(
                pay_msq_base, rr, lane, na, 1, cta_mstride, msq_lim, 1
            )[0]
            if lane == _i(0):
                lds[_i(RED_OFF) + rr] = _rsq(tot_sq2 * inv_hidden + _f(eps)).bitcast(
                    fx.Int32
                )
    fx.barrier()

    for tile_idx in fx.range_constexpr(num_row_tiles):
        row_t = _i(tile_idx * 16) + r16
        row_live_t = row_t < _i(rows)
        safe_r_t = fx.min(row_t, _i(rows - 1))
        rrms2 = lds[_i(RED_OFF) + safe_r_t].bitcast(fx.Float32)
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
    use_iod_flags: bool,
    signal_x_ready: bool,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
):
    """Layer-0 TP>1 entry: ``PeerLines(embed) -> EMBED_NORM -> ar_partial -> INPUT_NORM -> out_bases``."""
    if fx.const_expr(rows <= 0 or rows > MAX_ROWS):
        raise ValueError(f"rows ({rows}) must be in [1, {MAX_ROWS}]")
    na = hidden // COLS
    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    if wid < _i(na):
        tid = ctx.tid
        lane = tid % _i(LANES)
        wave = mem.readfirstlane(fx.Int32(tid // _i(LANES)))
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        multi_tile = rows > 16
        active_waves = WAVES if multi_tile else (rows + 3) // 4
        single_wave = (not multi_tile) and (active_waves == 1)
        use_iod = bool(use_iod_flags and rtm.IOD_SYNC and hasattr(rt, "sync"))
        sub_id = X_READY_SUB["pre"]

        fmb_base = _ubase(fmb_buf)
        lds = pages.ink_ar_lds
        dev_tag = _i(0)
        if fx.const_expr(not use_iod):
            if tid == _i(0):
                lds[0] = fmb_buf.load(_i(OFF_EPOCH)) + _i(1)
            fx.barrier()
            dev_tag = mem.readfirstlane(fx.Int32(lds[0]))

        col = wid * _i(COLS) + lane16 * _i(8)
        row_live = r16 < _i(rows)
        safe_r = fx.min(r16, _i(rows - 1))
        row_total = rows * hidden
        q_total = num_queries * hidden
        pay_part_base = _ubase(fmb_buf, PAY_PART)
        pay_msq_base = _ubase(fmb_buf, PAY_MSQ)
        cta_mstride = _cta_msq_stride(na, rows, 1)
        msq_lim = na * cta_mstride
        inv_hidden = _f(1.0 / hidden)

        if fx.const_expr(multi_tile):
            _embed_peer_norm_l0_multi_tile(
                ctx,
                rt,
                pages,
                step,
                site,
                wid,
                tid,
                lane,
                wave,
                r16,
                lane16,
                col,
                fmb_base,
                pay_part_base,
                pay_msq_base,
                dev_tag,
                embed_peer,
                embed_norm_base,
                input_norm_base,
                partial_base,
                out_bases,
                rows=rows,
                hidden=hidden,
                num_queries=num_queries,
                eps=eps,
                use_iod=use_iod,
                sub_id=sub_id,
                codec=codec,
            )
        else:
            n_carried = 2 + num_queries

            def _stage1():
                en_w_bf16 = mem.load(
                    embed_norm_base,
                    row_live.select(col, _i(hidden)),
                    fx.BFloat16,
                    8,
                    mem.CachePolicy.CACHED,
                    extent=hidden,
                )
                in_ws_bf16 = [
                    mem.load(
                        input_norm_base,
                        row_live.select(_i(qq * hidden) + col, _i(q_total)),
                        fx.BFloat16,
                        8,
                        mem.CachePolicy.CACHED,
                        extent=q_total,
                    )
                    for qq in range(num_queries)
                ]
                emb_f32 = exchange.peer_sums(embed_peer, codec, rows, [(safe_r, col)])[
                    0
                ]()
                en_w = en_w_bf16.to(fx.Float32)
                in_ws = [v.to(fx.Float32) for v in in_ws_bf16]
                sq1 = mem.row_reduce(_dot8(emb_f32, emb_f32), _add)
                at_sq = (row_live & (lane16 == _i(0))).select(
                    wid * _i(cta_mstride) + safe_r, _i(msq_lim)
                )
                mem.store(
                    pay_part_base,
                    at_sq,
                    sq1,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=msq_lim,
                )
                return [emb_f32, en_w, *in_ws]

            if fx.const_expr(active_waves < WAVES):
                carried = _scf_if_vecs(
                    wave < _i(active_waves),
                    n_carried,
                    8,
                    fx.Float32,
                    _stage1,
                    lambda: [_zeros_f32_8() for _ in range(n_carried)],
                )
            else:
                carried = _stage1()

            emb_f32 = carried[0]
            en_w = carried[1]
            in_ws = carried[2:]

            if fx.const_expr(use_iod):
                ar_stride = _iod_ar_stride(na)
                tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_AR_PART_BASE,
                    na * ar_stride,
                    wid * _i(ar_stride),
                    tag,
                    tid,
                    single_wave,
                )
                _poll_iod_fast(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_PART_BASE,
                    na,
                    ar_stride,
                    tag,
                    rows > 1,
                )
            else:
                _release_flag_device(
                    fmb_base, _i(FLG_PART) + wid * _i(FSTRIDE), tid, dev_tag
                )
                _poll_range_device(
                    ctx, rt, pages.control, fmb_base, FLG_PART, na, FSTRIDE, dev_tag
                )

            if fx.const_expr(rows > 1):
                for rr_base in fx.range_constexpr(0, rows, WAVES):
                    rr = _i(rr_base) + wave
                    if rr < _i(rows):
                        tot_sq1 = _wave_reduce_msq_entry(
                            pay_part_base, rr, lane, na, 1, cta_mstride, msq_lim, 1
                        )[0]
                        if lane == _i(0):
                            lds[_i(RED_OFF) + rr] = _rsq(
                                tot_sq1 * inv_hidden + _f(eps)
                            ).bitcast(fx.Int32)
                fx.barrier()

            def _stage2():
                if fx.const_expr(rows == 1):
                    tot_sq1 = _wave_reduce_msq_entry(
                        pay_part_base, _i(0), lane, na, 1, cta_mstride, msq_lim, 1
                    )[0]
                    rrms1 = _rsq(tot_sq1 * inv_hidden + _f(eps))
                else:
                    rrms1 = lds[_i(RED_OFF) + safe_r].bitcast(fx.Float32)
                partial_bf16 = (emb_f32 * (rrms1 * en_w)).to(fx.BFloat16)
                at_p = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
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
                at_sq = (row_live & (lane16 == _i(0))).select(
                    wid * _i(cta_mstride) + safe_r, _i(msq_lim)
                )
                mem.store(
                    pay_msq_base,
                    at_sq,
                    sq2,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=msq_lim,
                )
                return [p_f32]

            if fx.const_expr(active_waves < WAVES):
                p_f32 = _scf_if_vecs(
                    wave < _i(active_waves),
                    1,
                    8,
                    fx.Float32,
                    _stage2,
                    lambda: [_zeros_f32_8()],
                )[0]
            else:
                p_f32 = _stage2()[0]

            if fx.const_expr(use_iod):
                ar_stride = _iod_ar_stride(na)
                tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na * ar_stride,
                    wid * _i(ar_stride),
                    tag,
                    tid,
                    single_wave,
                )
                _poll_iod_fast(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_AR_MSQ_BASE,
                    na,
                    ar_stride,
                    tag,
                    rows > 1,
                )
            else:
                _release_flag_device(
                    fmb_base, _i(FLG_MSQ) + wid * _i(FSTRIDE), tid, dev_tag
                )
                _poll_range_device(
                    ctx, rt, pages.control, fmb_base, FLG_MSQ, na, FSTRIDE, dev_tag
                )

            if fx.const_expr(rows == 1):
                if wave == _i(0):
                    tot_sq2 = _wave_reduce_msq_entry(
                        pay_msq_base, _i(0), lane, na, 1, cta_mstride, msq_lim, 1
                    )[0]
                    rrms2 = _rsq(tot_sq2 * inv_hidden + _f(eps))
                    at_out = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
                    for qq in fx.range_constexpr(num_queries):
                        out_bf16 = (p_f32 * (rrms2 * in_ws[qq])).to(fx.BFloat16)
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
                for rr_base in fx.range_constexpr(0, rows, WAVES):
                    rr = _i(rr_base) + wave
                    if rr < _i(rows):
                        tot_sq2 = _wave_reduce_msq_entry(
                            pay_msq_base, rr, lane, na, 1, cta_mstride, msq_lim, 1
                        )[0]
                        if lane == _i(0):
                            lds[_i(RED_OFF) + rr] = _rsq(
                                tot_sq2 * inv_hidden + _f(eps)
                            ).bitcast(fx.Int32)
                fx.barrier()

                if wave < _i(active_waves):
                    rrms2 = lds[_i(RED_OFF) + safe_r].bitcast(fx.Float32)
                    at_out = row_live.select(safe_r * _i(hidden) + col, _i(row_total))
                    for qq in fx.range_constexpr(num_queries):
                        out_bf16 = (p_f32 * (rrms2 * in_ws[qq])).to(fx.BFloat16)
                        mem.store(
                            out_bases[qq],
                            at_out,
                            out_bf16,
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                            extent=row_total,
                        )

        if fx.const_expr(use_iod):
            if fx.const_expr(signal_x_ready):
                x_tag = iod.iod_step_pos_tag(step, site, sub_id=sub_id)
                _signal_iod_fast(
                    rt.sync,
                    iod.INK_IOD_X_READY_BASE,
                    na * 4,
                    wid * _i(4),
                    x_tag,
                    tid,
                    single_wave,
                )
            if fx.const_expr(single_wave):
                fx.barrier()
        else:
            if fx.const_expr(signal_x_ready):
                _release_flag_device(
                    fmb_base, _i(FLG_X_READY) + wid * _i(FSTRIDE), tid, dev_tag
                )
            else:
                rtm.wait_stores()
                fx.barrier()
            if (tid == _i(0)) & (pages.control[rtm.WorkerWord.ABORTED] == _i(0)):
                finished = fmb_buf.atomic_add(_i(OFF_EXIT), _i(1))
                if finished == _i(na - 1):
                    fmb_buf.store(_i(OFF_EXIT), _i(0))
                    fmb_buf.store(_i(OFF_EPOCH), dev_tag & _i(EPOCH_MASK))
                    rtm.wait_stores()


# ---------------------------------------------------------------------------
# Layer boundary schedule & standalone Slice-testable LayerSpec / Phase
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Boundary:
    num_blocks: int
    commit_block: bool
    commit_slot: int
    bypass_attnres: bool
    has_delta: bool


@dataclass(frozen=True)
class AttnResConfig:
    """Configuration for Inkling-2-Small Block AttnRes standalone or engine phase."""

    rows: int
    hidden: int = 4608
    slots: int = 8
    block_size: int = 6
    num_layers: int = 48
    num_queries: int = 1
    kind: str = "post"
    with_delta: bool = False
    with_sconv: bool = False
    with_norm: bool = False
    sconv_slots: int = 16
    sconv_state_dtype: DType = DType.F32
    sconv_weight_dtype: DType = DType.F32
    sconv_time_first: bool = False
    q: int = 1
    with_sconv_window: bool = False
    sconv_window_dedup: bool = True
    sconv_slot_zero_guard: bool = False
    aux_tap_count: int = 0
    aux_tap_packed: bool = False
    aux_tap_post_norm: bool = False
    eps: float = 1e-6
    use_iod_flags: bool = True
    signal_x_ready: bool = False
    engine: bool = False
    explicit_nb: bool = False

    def __post_init__(self) -> None:
        for name in (
            "rows",
            "hidden",
            "slots",
            "block_size",
            "num_layers",
            "num_queries",
            "sconv_slots",
            "q",
        ):
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if type(self.aux_tap_count) is not int or self.aux_tap_count < 0:
            raise ValueError(
                f"aux_tap_count must be a non-negative int, got {self.aux_tap_count!r}"
            )
        if self.rows > MAX_ROWS:
            raise ValueError(f"rows ({self.rows}) exceeds MAX_ROWS ({MAX_ROWS})")
        if self.rows % self.q != 0:
            raise ValueError(f"rows ({self.rows}) must be a multiple of q ({self.q})")
        if self.hidden % COLS != 0:
            raise ValueError(f"hidden ({self.hidden}) must be a multiple of {COLS}")
        if self.hidden // COLS > MAX_NA:
            raise ValueError(
                f"hidden // {COLS} ({self.hidden // COLS}) exceeds MAX_NA ({MAX_NA})"
            )
        if self.slots > MAX_SLOTS:
            raise ValueError(f"slots ({self.slots}) exceeds MAX_SLOTS ({MAX_SLOTS})")
        if self.num_queries not in (1, 3):
            raise ValueError(f"num_queries must be 1 or 3, got {self.num_queries}")
        if self.kind not in ("pre", "post", "final"):
            raise ValueError(
                f"kind must be 'pre', 'post', or 'final', got {self.kind!r}"
            )
        if self.with_sconv and not self.with_delta:
            raise ValueError("with_sconv=True requires with_delta=True")
        if self.with_sconv_window and (not self.with_sconv or self.q <= 1):
            raise ValueError(
                "with_sconv_window=True requires with_sconv=True and q > 1"
            )
        if self.sconv_state_dtype not in (DType.BF16, DType.F32):
            raise ValueError("sconv_state_dtype must be BF16 or F32")
        if self.sconv_weight_dtype not in (DType.BF16, DType.F32):
            raise ValueError("sconv_weight_dtype must be BF16 or F32")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and positive, got {self.eps!r}")
        for bname in (
            "with_delta",
            "with_sconv",
            "with_norm",
            "sconv_time_first",
            "with_sconv_window",
            "sconv_window_dedup",
            "sconv_slot_zero_guard",
            "aux_tap_packed",
            "aux_tap_post_norm",
            "use_iod_flags",
            "signal_x_ready",
            "engine",
            "explicit_nb",
        ):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be bool")
        if self.engine and self.explicit_nb:
            raise ValueError("engine=True and explicit_nb=True are mutually exclusive")


def boundary(config: AttnResConfig, kind: str, layer: int = 0) -> Boundary:
    """Host reference matching Inkling-2-Small block-boundary commit between attention and MLP."""
    s = config.block_size
    if kind == "final":
        nb = min(math.ceil(config.num_layers / s), config.slots)
        return Boundary(nb, False, 0, False, config.with_delta)
    if kind not in ("pre", "post"):
        raise ValueError(f"unknown kind {kind!r}")
    if type(layer) is not int or not 0 <= layer < config.num_layers:
        raise ValueError(f"layer {layer} out of [0, {config.num_layers})")
    if kind == "pre":
        nb = min((layer + s - 1) // s, config.slots)
        return Boundary(nb, False, 0, layer == 0, config.with_delta and layer > 0)
    commit = (layer % s) == 0
    slot = min(layer // s, config.slots - 1)
    nb = min((layer // s) + 1, config.slots)
    return Boundary(nb, commit, slot, False, config.with_delta)


def constants(config: AttnResConfig) -> dict:
    return {
        "ink_ar_rows": config.rows,
        "ink_ar_hidden": config.hidden,
        "ink_ar_slots": config.slots,
        "ink_ar_block_size": config.block_size,
        "ink_ar_num_layers": config.num_layers,
        "ink_ar_num_queries": config.num_queries,
        "ink_ar_kind": config.kind,
        "ink_ar_with_delta": config.with_delta,
        "ink_ar_with_sconv": config.with_sconv,
        "ink_ar_with_norm": config.with_norm,
        "ink_ar_sconv_slots": config.sconv_slots,
        "ink_ar_sconv_state_f32": config.sconv_state_dtype is DType.F32,
        "ink_ar_sconv_weight_f32": config.sconv_weight_dtype is DType.F32,
        "ink_ar_sconv_time_first": config.sconv_time_first,
        "ink_ar_q": config.q,
        "ink_ar_with_sconv_window": config.with_sconv_window,
        "ink_ar_sconv_window_dedup": config.sconv_window_dedup,
        "ink_ar_sconv_slot_zero_guard": config.sconv_slot_zero_guard,
        "ink_ar_aux_tap_count": config.aux_tap_count,
        "ink_ar_aux_tap_packed": config.aux_tap_packed,
        "ink_ar_aux_tap_post_norm": config.aux_tap_post_norm,
        "ink_ar_eps": config.eps,
        "ink_ar_use_iod_flags": config.use_iod_flags,
        "ink_ar_signal_x_ready": config.signal_x_ready,
        "ink_ar_engine": config.engine,
        "ink_ar_explicit_nb": config.explicit_nb,
    }


def _resolve_params(rt, bufs, site):
    slots = rt.ink_ar_slots
    bs = rt.ink_ar_block_size
    kind = rt.ink_ar_kind
    with_delta = rt.ink_ar_with_delta

    if rt.ink_ar_explicit_nb:
        nb = mem.readfirstlane(bufs.ar_meta.load(_i(0)))
        commit_block = mem.readfirstlane(bufs.ar_meta.load(_i(1))) != _i(0)
        commit_slot = mem.readfirstlane(bufs.ar_meta.load(_i(2)))
        bypass_attnres = mem.readfirstlane(bufs.ar_meta.load(_i(3))) != _i(0)
        has_delta = (~bypass_attnres) if with_delta else (_i(0) != _i(0))
        return nb, commit_block, commit_slot, bypass_attnres, has_delta

    if kind == "final":
        nb = _i(min((rt.ink_ar_num_layers + bs - 1) // bs, slots))
        return (
            nb,
            _i(0) != _i(0),
            _i(0),
            _i(0) != _i(0),
            _i(1 if with_delta else 0) != _i(0),
        )

    layer = (
        mem.readfirstlane(fx.Int32(site.position))
        if rt.ink_ar_engine
        else mem.readfirstlane(bufs.ar_layer.load(site.ordinal))
    )
    if kind == "pre":
        nb = fx.min((layer + _i(bs - 1)) // _i(bs), _i(slots))
        bypass = layer == _i(0)
        has_delta = (layer > _i(0)) if with_delta else (_i(0) != _i(0))
        return nb, _i(0) != _i(0), _i(0), bypass, has_delta

    commit_block = (layer % _i(bs)) == _i(0)
    commit_slot = fx.min(layer // _i(bs), _i(slots - 1))
    nb = fx.min((layer // _i(bs)) + _i(1), _i(slots))
    return (
        nb,
        commit_block,
        commit_slot,
        _i(0) != _i(0),
        _i(1 if with_delta else 0) != _i(0),
    )


@flyc.jit
def attnres_phase(ctx, rt, pages, bufs, *, site, step):
    nb, commit_block, commit_slot, bypass_attnres, has_delta = _resolve_params(
        rt, bufs, site
    )
    kind = rt.ink_ar_kind

    blocks_base = _ubase(bufs.ar_blocks)
    partial_base = _ubase(bufs.ar_partial)
    out_base = _ubase(bufs.ar_out)
    delta_base = _ubase(bufs.ar_delta) if rt.ink_ar_with_delta else fx.Int64(0)

    if fx.const_expr(rt.ink_ar_engine):
        if fx.const_expr(kind == "final"):
            query_base = _u64(ink_engine.weight(rt, WeightKind.FINAL_AR_QUERY, 0))
            norm_base = (
                _u64(ink_engine.weight(rt, WeightKind.FINAL_NORM, 0))
                if rt.ink_ar_with_norm
                else fx.Int64(0)
            )
            sc_idx = _i(rt.ink_ar_num_layers - 1)
            sconv_state_base = (
                _u64(ink_engine.state(rt, StateKind.MLP_SCONV_STATE, sc_idx))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
            sconv_w_base = (
                _u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, sc_idx))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
        elif fx.const_expr(kind == "pre"):
            query_base = _u64(
                ink_engine.weight(rt, WeightKind.AR_PRE_QUERY, site.position)
            )
            norm_base = (
                _u64(ink_engine.weight(rt, WeightKind.INPUT_NORM, site.position))
                if rt.ink_ar_with_norm
                else fx.Int64(0)
            )
            prev_idx = fx.max(fx.Int32(site.position) - _i(1), _i(0))
            sconv_state_base = (
                _u64(ink_engine.state(rt, StateKind.MLP_SCONV_STATE, prev_idx))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
            sconv_w_base = (
                _u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, prev_idx))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
        else:
            query_base = _u64(
                ink_engine.weight(rt, WeightKind.AR_POST_QUERY, site.position)
            )
            norm_base = (
                _u64(ink_engine.weight(rt, WeightKind.POST_ATTN_NORM, site.position))
                if rt.ink_ar_with_norm
                else fx.Int64(0)
            )
            sconv_state_base = (
                _u64(ink_engine.state(rt, StateKind.ATTN_SCONV_STATE, site.position))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
            sconv_w_base = (
                _u64(ink_engine.weight(rt, WeightKind.ATTN_SCONV_W, site.position))
                if rt.ink_ar_with_sconv
                else fx.Int64(0)
            )
    else:
        query_base = _ubase(bufs.ar_query)
        norm_base = _ubase(bufs.ar_norm) if rt.ink_ar_with_norm else fx.Int64(0)
        sconv_state_base = (
            _ubase(bufs.ar_sconv_state) if rt.ink_ar_with_sconv else fx.Int64(0)
        )
        sconv_w_base = _ubase(bufs.ar_sconv_w) if rt.ink_ar_with_sconv else fx.Int64(0)

    sconv_slot_base = _ubase(bufs.sconv_slot) if rt.ink_ar_with_sconv else fx.Int64(0)
    sconv_window_base = (
        _ubase(bufs.ar_sconv_window) if rt.ink_ar_with_sconv_window else None
    )
    sconv_window_reqs = (
        (rt.ink_ar_rows // rt.ink_ar_q) if rt.ink_ar_with_sconv_window else 0
    )
    if fx.const_expr(rt.ink_ar_aux_tap_count > 0):
        tap_base = _ubase(bufs.ar_aux_tap)
        tap_write = mem.readfirstlane(bufs.ar_tap_meta.load(_i(0))) != _i(0)
        tap_slot = mem.readfirstlane(bufs.ar_tap_meta.load(_i(1)))
        tap_total = rt.ink_ar_aux_tap_count * rt.ink_ar_rows * rt.ink_ar_hidden
    else:
        tap_base = None
        tap_write = None
        tap_slot = None
        tap_total = 0

    fused_sconv_attnres_norm(
        ctx,
        rt,
        pages,
        bufs.ink_ar_fmb,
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
        rows=rt.ink_ar_rows,
        hidden=rt.ink_ar_hidden,
        slots=rt.ink_ar_slots,
        num_queries=rt.ink_ar_num_queries,
        eps=rt.ink_ar_eps,
        kind=rt.ink_ar_kind,
        with_delta=rt.ink_ar_with_delta,
        with_sconv=rt.ink_ar_with_sconv,
        with_norm=rt.ink_ar_with_norm,
        sconv_slots=rt.ink_ar_sconv_slots,
        sconv_state_f32=rt.ink_ar_sconv_state_f32,
        sconv_weight_f32=rt.ink_ar_sconv_weight_f32,
        use_iod_flags=rt.ink_ar_use_iod_flags,
        signal_x_ready=rt.ink_ar_signal_x_ready,
        sconv_time_first=rt.ink_ar_sconv_time_first,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        q=rt.ink_ar_q,
        sconv_window_base=sconv_window_base,
        sconv_window_reqs=sconv_window_reqs,
        sconv_window_dedup=rt.ink_ar_sconv_window_dedup,
        sconv_slot_zero_guard=rt.ink_ar_sconv_slot_zero_guard,
        aux_tap_packed=rt.ink_ar_aux_tap_packed,
        aux_tap_count=rt.ink_ar_aux_tap_count if rt.ink_ar_aux_tap_count > 0 else 1,
        aux_tap_post_norm=rt.ink_ar_aux_tap_post_norm,
    )


def make_layer(
    config: AttnResConfig, *, sites: int = 1, sync_before: Sync = Sync.GRID
) -> LayerSpec:
    """Build a standalone Slice-testable ``LayerSpec`` for ``config``."""
    h = config.hidden
    rows = config.rows
    q = config.num_queries

    ar_blocks = Buffer("ar_blocks", DType.BF16, Scope.DEVICE, rows * config.slots * h)
    ar_partial = Buffer("ar_partial", DType.BF16, Scope.DEVICE, rows * h)
    ar_out = Buffer("ar_out", DType.BF16, Scope.DEVICE, rows * q * h)
    fmb = ar_fmb_buffer()

    reads: list[Buffer] = [ar_blocks, ar_partial, fmb]
    writes: list[Buffer] = [ar_out, fmb]

    if config.with_delta:
        ar_delta = Buffer("ar_delta", DType.BF16, Scope.DEVICE, rows * h)
        reads.append(ar_delta)
        writes.extend((ar_partial, ar_blocks))

    if not config.engine:
        reads.append(Buffer("ar_query", DType.F32, Scope.DEVICE, q * h))
        if config.with_norm:
            reads.append(Buffer("ar_norm", DType.BF16, Scope.DEVICE, q * h))
        if config.with_sconv:
            ar_sconv_state = Buffer(
                "ar_sconv_state",
                config.sconv_state_dtype,
                Scope.DEVICE,
                config.sconv_slots * h * 3,
            )
            ar_sconv_w = Buffer(
                "ar_sconv_w", config.sconv_weight_dtype, Scope.DEVICE, h * 4
            )
            reads.extend((ar_sconv_state, ar_sconv_w))
            if config.q == 1:
                writes.append(ar_sconv_state)
        if config.explicit_nb:
            reads.append(Buffer("ar_meta", DType.I32, Scope.DEVICE, 4))
        elif config.kind != "final":
            reads.append(Buffer("ar_layer", DType.I32, Scope.DEVICE, sites))

    if config.with_sconv:
        slot_len = rows // config.q
        reads.append(Buffer("sconv_slot", DType.I32, Scope.DEVICE, slot_len))
        if config.with_sconv_window:
            reqs = rows // config.q
            win_taps = (config.q + 2) if config.sconv_window_dedup else (config.q * 3)
            writes.append(
                Buffer(
                    "ar_sconv_window",
                    config.sconv_state_dtype,
                    Scope.DEVICE,
                    reqs * win_taps * h,
                )
            )

    if config.aux_tap_count > 0:
        reads.append(Buffer("ar_tap_meta", DType.I32, Scope.DEVICE, 2))
        writes.append(
            Buffer(
                "ar_aux_tap", DType.BF16, Scope.DEVICE, config.aux_tap_count * rows * h
            )
        )

    uses_xcd9 = use_xcd9_gram(
        rows=config.rows,
        hidden=config.hidden,
        q=config.q,
        num_queries=config.num_queries,
        with_norm=config.with_norm,
        use_iod_flags=config.use_iod_flags,
    )
    phase = Phase(
        f"ink_ar_{config.kind}",
        attnres_phase,
        pages=(CONTROL,) if uses_xcd9 else (CONTROL, ar_lds_page()),
        reads=tuple(reads),
        writes=tuple(writes),
        sync_before=sync_before,
    )
    return LayerSpec(f"inkling2_attnres_{config.kind}", (phase,))
