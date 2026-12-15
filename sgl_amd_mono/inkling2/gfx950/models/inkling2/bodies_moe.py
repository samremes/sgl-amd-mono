# SPDX-License-Identifier: Apache-2.0
"""EP-filtered MoE phases (0 shared experts) for Inkling-2-Small.

Implements the three Inkling-2-Small MoE stages as modular ``@flyc.jit`` helpers and
``Phase`` / ``LayerSpec`` builders:

* ``moe_router_ep``: BF16 gate ``[E, H]`` + FP32 bias ``[E]``, FP32 ``sigmoid(logits)``,
  global ``top_k`` over ``scores + bias``, gather unbiased ``scores``, renormalize and
  scale by ``routed_scaling_factor`` (``8.0``), filter to the local EP slice
  ``[ep_start, ep_end)``, quantize input ``x`` to MXFP8 (``moe_x8``), write compact
  local routing metadata (``moe_route``), and optionally signal
  ``iod.INK_IOD_ROUTE_READY_BASE``.
* ``moe_up_mxfp4`` / ``moe_up_mxfp8``: MXFP4 (``tiled.Mxfp4ShuffledMx``, A8W4 on L0..39)
  and MXFP8 (``mxfp8.Mxfp8ShuffledMx``, A8W8 on L40..47) gate+up projections via
  ``tiled.Gemm(mx8=True)``, fused with ``blocks/act.py:situ`` (``Situv2(4.0, 25.0)``) and
  MXFP8 intermediate quantization into ``moe_act8``.
* ``moe_down_mxfp4`` / ``moe_down_mxfp8``: MXFP4 or MXFP8 down projection with
  deterministic weighted accumulation across local active experts into ``[B, H]``
  (FP32 or BF16), cleanly zeroing tokens with 0 local active experts.
"""

from __future__ import annotations

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from ... import formats
from ... import runtime_core as rtm
from ...blocks import act, exchange, gemv, mem, mx, select, tiled
from ...blocks.pages import CONTROL
from ...blocks.pipeline import pipelined
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...runtime_iod import IodFlags
from ...spec import Buffer, DType, LayerSpec, Page, Phase, Scope, Sync
from . import engine as ink_engine
from . import iod
from .config import Inkling2Config
from .engine import Inkling2Engine, WeightKind
from .mxfp8 import Mxfp8ShuffledMx, ShuffledMxGemv

GEMV_MAX_BATCH = 1
"""Max batch size using the wave-owned contiguous BF16-activation GEMV MoE path."""

GEMV_UP_PER_UNIT = 8
"""Gate/up rows owned per wave pair in branch-split GEMV ``moe_up`` (100% 128B coalesced, zero atomics)."""

GEMV_UP_DEPTH_FP4 = 8
"""In-flight K-steps per wave in GEMV MXFP4 ``moe_up``."""

GEMV_UP_DEPTH_FP8 = 8
"""In-flight K-steps per wave in GEMV MXFP8 ``moe_up``."""

GEMV_DOWN_PER_UNIT = 8
"""Output rows owned per wave in direct GEMV ``moe_down`` (576 waves @ H=4608, 100% 128B coalesced)."""

GEMV_DOWN_DEPTH_FP4 = 9
"""In-flight K-steps per wave in GEMV MXFP4 ``moe_down`` (9 = all steps @ I=2304)."""

GEMV_DOWN_DEPTH_FP8 = 6
"""In-flight K-steps per wave in GEMV MXFP8 ``moe_down``."""

ROUTER_GEMV_GROUPS = 16
"""XCD-local atomic arrival groups for GEMV ``moe_router_ep`` (2/XCD, <= MAX_IOD_ROUTER_UNITS)."""

ROUTER_CNT_STRIDE = 32
"""i32 stride (128 B = 1 cache line) between ``moe_router_cnt`` counters to avoid false sharing."""

EXPERT_TOKENS = tiled.TILE
"""Tokens per expert worklist chunk (one MFMA token tile)."""

UP_DEPTH = 6
"""In-flight K chunks for ``moe_up`` software pipelining."""

DOWN_DEPTH = 6
"""In-flight K chunks for ``moe_down`` software pipelining."""

NEG_INF = -math.inf

ITEM_WORDS = 3
"""Words per local expert worklist item: ``(e_local, list_start, token_count)``."""

MAX_IOD_ROUTER_UNITS = 31
"""Max IOD slots sharing ``INK_IOD_ROUTE_READY_BASE + 1`` (stride 4 inside 128 words)."""

MAX_ROUTER_UNITS = 256
"""Target CU cap for Split-K MoE router, gate+up, and down projections."""

DOWN_ROWS_128 = 128
"""Output rows per CTA in mtiles=2 A8W4 ``moe_down`` (4 waves x 32 rows = 128, 36x7=252 CTAs @ H=4608)."""

IOD_EXP_SLOTS = 256
"""Stride-2 IOD flag words in ``iod.INK_IOD_EXP_DONE_BASE`` (supports up to 128 local expert items)."""

MT2_UP_DEPTH = 6
"""In-flight K chunks for mtiles=2 A8W4 ``moe_up`` software pipelining."""

MT2_DOWN_DEPTH = 6
"""In-flight K chunks for mtiles=2 A8W4 ``moe_down`` software pipelining."""


def x8_cf_row_vecs(chunks: int) -> int:
    """Least 16-byte-unit LDS row stride >= ``chunks * 9`` that is ``2 mod 4`` (zero ``ds_read_b128`` conflicts)."""
    return tiled.conflict_free_units(chunks * (tiled.MX_ROW // 8))


def use_mt2_fp4(hidden_size: int, local_inter_dim: int, batch: int) -> bool:
    """Whether ``(H, I, B)`` uses the mtiles=2 A8W4 MXFP4 ``moe_up`` / ``moe_down`` kernels."""
    return (
        (not use_gemv(batch))
        and (hidden_size % DOWN_ROWS_128 == 0)
        and (local_inter_dim % tiled.ROWS == 0)
    )


def can_fuse_fp4_moe(
    hidden_size: int, local_inter_dim: int, batch: int, *, use_iod: bool = True
) -> bool:
    """Whether MXFP4 ``moe_up -> moe_down`` can fuse inside ``island_b`` with 0 ``Sync.GRID``."""
    return bool(use_iod) and use_mt2_fp4(hidden_size, local_inter_dim, batch)


def use_iod_exp_ready(local_experts: int, batch: int, top_k: int) -> bool:
    """Whether per-expert handover ready tags fit in ``iod.INK_IOD_EXP_DONE_BASE`` (stride-2)."""
    return bool(rtm.IOD_SYNC) and (
        max_local_items(local_experts, batch, top_k) * 2 <= IOD_EXP_SLOTS
    )


def _fmax(a, b):
    return fx.max(a, b)


def _imin(a, b):
    return fx.min(a, b)


def _rfl_i32(val):
    return mem.readfirstlane(i32(val))


def _rfl_f32(val):
    return mem.readfirstlane(f32(val)).bitcast(fx.Float32)


def x8_row_bf16(cols: int) -> int:
    """BF16 elements of one MXFP8 resident-stage row for ``cols`` columns."""
    return tiled.mx_row_stride(-(-cols // tiled.CHUNK))


def x8_row_bytes(cols: int) -> int:
    """Bytes of one MXFP8 resident-stage row (always a multiple of 16 bytes)."""
    return 2 * x8_row_bf16(cols)


def router_plan(
    num_experts: int, hidden_size: int, max_units: int = MAX_ROUTER_UNITS
) -> tiled.SplitK:
    """Split-K plan for the BF16 router GEMM ``[B, H] @ [E, H].T``.

    Picks the largest divisor ``s`` of ``ceil(H / 128)`` with ``per = chunks // s >= 2``
    (when ``chunks >= 2``) and ``groups * s <= max_units`` (for ``E=384, H=4608``:
    ``groups=6, splits=18 -> 108`` CUs, halving HBM partial traffic/fold vs ``splits=36``
    while leaving 148 idle CUs to overlap ``quantize_x8_row`` in parallel).
    """
    groups = -(-num_experts // tiled.ROWS)
    chunks = -(-hidden_size // tiled.CHUNK)
    max_s = chunks // 2 if chunks >= 2 else 1
    splits = 1
    for s in range(1, max_s + 1):
        if chunks % s == 0 and groups * s <= max_units:
            splits = s
    return tiled.SplitK(num_experts, hidden_size, splits)


def use_gemv(batch: int) -> bool:
    """Whether ``batch`` uses the wave-owned BF16-activation GEMV MoE path."""
    return batch <= GEMV_MAX_BATCH


def router_gemv_groups(num_experts: int) -> int:
    """Number of XCD-local arrival groups for GEMV ``moe_router_ep`` (<= MAX_IOD_ROUTER_UNITS)."""
    return min(ROUTER_GEMV_GROUPS, max(1, num_experts))


def router_gemv_splits(num_experts: int, hidden_size: int) -> int:
    """1-split overlapped BF16 ``gemv.row_blocks`` directly into ``moe_logits`` (zero partials)."""
    return 1


def up_k_splits(hidden_size: int, local_inter_dim: int, batch: int) -> int:
    """Auto-select compile-time K-splits for ``run_moe_up``.

    For ``B <= GEMV_MAX_BATCH``, branch-split wave-owned GEMV saturates all 256 CUs with zero
    Split-K partials and zero global atomics (returns ``1``). For ``B > GEMV_MAX_BATCH``, tiled
    MFMA runs with ``1`` split.
    """
    return 1


def down_k_splits(hidden_size: int, local_inter_dim: int, batch: int) -> int:
    """Auto-select compile-time K-splits for ``run_moe_down``.

    Returns the largest divisor ``s`` of ``I // 256`` (aligning K-slices on 256-col
    ``e8m0_shuffle`` tiles so ``per`` is even and preserves 2-chunk scale-dword caching)
    with ``(H // 64) * s <= 256`` when ``I % 256 == 0`` (``s = 3 -> 216`` CUs at
    ``H=4608, I=2304`` for both ``PeerLines`` at ``B <= 4`` and tiled MFMA at ``B > 4``),
    else ``1``.
    """
    if local_inter_dim % 256 != 0:
        return 1
    out_groups = hidden_size // tiled.ROWS
    chunks = local_inter_dim // 256
    best = 1
    for s in range(1, chunks + 1):
        if chunks % s == 0 and out_groups * s <= MAX_ROUTER_UNITS:
            best = s
    return best


def down_expert_shards(hidden_size: int, local_inter_dim: int, batch: int) -> int:
    """Expert-shard count for ``run_moe_down`` at ``B > GEMV_MAX_BATCH`` when ``num_items >= S``.

    For ``H=4608`` (``groups_h=72``), ``S=7`` produces ``504`` same-XCD units across 256 CUs
    (98.4% CU utilization vs 84.4% at 216 Split-K units) while running full ``I``-wide K loops
    per expert with double-buffered ``moe_xs`` DMA and 3.5x fewer expert switches.
    """
    if use_gemv(batch) or down_k_splits(hidden_size, local_inter_dim, batch) <= 1:
        return 1
    out_groups = hidden_size // tiled.ROWS
    if out_groups >= 64 and out_groups * 7 <= 2 * MAX_ROUTER_UNITS:
        return 7
    return down_k_splits(hidden_size, local_inter_dim, batch)


def route_words(batch: int, top_k: int) -> int:
    """i32 words of compact local routing metadata ``moe_route``:

    * ``[0 .. B)``: ``count[b]`` in ``[0, top_k]`` (number of local experts selected by token ``b``)
    * ``[B .. B + B*top_k)``: ``local_expert[b, s]`` in ``[0, E_loc)`` or ``-1``
    * ``[B + B*top_k .. B + 2*B*top_k)``: FP32 routing weight bitcast to i32 (or ``0``)
    """
    return batch * (1 + 2 * top_k)


def max_local_items(local_experts: int, batch: int, top_k: int) -> int:
    """Upper bound on 16-token chunks across local active experts."""
    picks = batch * top_k
    return max(1, min(local_experts, picks) + picks // EXPERT_TOKENS)


def mask_words(batch: int) -> int:
    """32-bit bitmask words per local expert for ``batch`` tokens."""
    return -(-batch // 32)


def moe_constants(
    config: Inkling2Config,
    engine: Inkling2Engine,
    *,
    gate_up_pad: int = 0,
    fp4_gate_up_pad: int | None = None,
    fp8_gate_up_pad: int | None = None,
    signal_route_iod: bool | None = None,
    runtime_ep_rank: bool = False,
) -> dict:
    """Trace-time constants consumed by Inkling-2 MoE phase bodies."""
    use_iod = engine.use_iod_flags and rtm.IOD_SYNC
    sig_iod = use_iod if signal_route_iod is None else bool(signal_route_iod)
    if fp4_gate_up_pad is None:
        fp4_pad = (
            config.local_inter_dim if engine.fp4_gate_up_interleave else gate_up_pad
        )
    else:
        fp4_pad = int(fp4_gate_up_pad)
    if fp8_gate_up_pad is None:
        fp8_pad = (
            config.local_inter_dim if engine.fp8_gate_up_interleave else gate_up_pad
        )
    else:
        fp8_pad = int(fp8_gate_up_pad)
    return {
        "ink_rows": engine.rows,
        "ink_hidden": config.hidden_size,
        "ink_experts": config.num_experts,
        "ink_local_experts": config.local_experts,
        "ink_moe_tp": config.moe_tp,
        "ink_ep_start": -1 if runtime_ep_rank else engine.local_expert_start,
        "ink_ep_end": -1 if runtime_ep_rank else engine.local_expert_end,
        "ink_top_k": config.top_k,
        "ink_inter": config.local_inter_dim,
        "ink_route_scale": config.routed_scaling_factor,
        "ink_gate_cap": config.mlp_gate_softcap,
        "ink_up_cap": config.mlp_up_softcap,
        "ink_gate_up_pad": gate_up_pad,
        "ink_fp4_gate_up_pad": fp4_pad,
        "ink_fp8_gate_up_pad": fp8_pad,
        "ink_up_k_splits": up_k_splits(
            config.hidden_size, config.local_inter_dim, engine.rows
        ),
        "ink_down_k_splits": down_k_splits(
            config.hidden_size, config.local_inter_dim, engine.rows
        ),
        "ink_use_iod": use_iod,
        "ink_signal_route_iod": sig_iod,
    }


def moe_buffers(
    config: Inkling2Config,
    engine: Inkling2Engine,
    *,
    out_dtype: DType = DType.F32,
) -> dict[str, Buffer]:
    """Global device buffers for the Inkling-2 MoE pipeline."""
    B = engine.rows
    H = config.hidden_size
    I = config.local_inter_dim
    E = config.num_experts
    E_loc = config.local_experts
    K = config.top_k
    plan = router_plan(E, H)
    row_groups = -(-I // tiled.ROWS)
    out_groups = H // tiled.ROWS
    max_items = max_local_items(E_loc, B, K)
    up_s = up_k_splits(H, I, B)
    down_s = down_k_splits(H, I, B)
    down_slots = max(down_s, down_expert_shards(H, I, B))
    tok_cap = min(B, EXPERT_TOKENS)
    up_part_count = (
        max(1, max_items * row_groups * up_s * 2 * tok_cap * tiled.ROWS)
        if up_s > 1
        else 1
    )
    up_cnt_count = max(1, max_items * (I // 16) * ROUTER_CNT_STRIDE) if up_s > 1 else 1
    down_part_count = (
        max(1, out_groups * down_slots * B * tiled.ROWS) if down_slots > 1 else 1
    )
    down_cnt_count = max(1, (H // 16) * ROUTER_CNT_STRIDE) if down_slots > 1 else 1
    x8_count = max(B * x8_row_bf16(H), B * H) if use_gemv(B) else B * x8_row_bf16(H)
    act8_count = (
        max(B * K * x8_row_bf16(I), B * K * I)
        if use_gemv(B)
        else B * K * x8_row_bf16(I)
    )
    router_cnt_count = (
        max(plan.groups, router_gemv_groups(E) * ROUTER_CNT_STRIDE)
        if use_gemv(B)
        else plan.groups
    )
    mt2_fp4 = use_mt2_fp4(H, I, B)
    exp_cnt_count = max(1, max_items * ROUTER_CNT_STRIDE) if mt2_fp4 else 1
    exp_ready_count = (
        max(1, max_items * ROUTER_CNT_STRIDE)
        if (mt2_fp4 and not use_iod_exp_ready(E_loc, B, K))
        else 1
    )
    return {
        "moe_x": Buffer("moe_x", DType.BF16, Scope.DEVICE, B * H),
        "moe_router_part": Buffer(
            "moe_router_part", DType.F32, Scope.DEVICE, plan.partial_count(B)
        ),
        "moe_logits": Buffer("moe_logits", DType.F32, Scope.DEVICE, B * plan.padded),
        "moe_router_cnt": Buffer(
            "moe_router_cnt", DType.I32, Scope.DEVICE, router_cnt_count
        ),
        "moe_x8": Buffer("moe_x8", DType.BF16, Scope.DEVICE, x8_count),
        "moe_route": Buffer("moe_route", DType.I32, Scope.DEVICE, route_words(B, K)),
        "moe_act8": Buffer("moe_act8", DType.BF16, Scope.DEVICE, act8_count),
        "moe_up_part": Buffer("moe_up_part", DType.F32, Scope.DEVICE, up_part_count),
        "moe_up_cnt": Buffer("moe_up_cnt", DType.I32, Scope.DEVICE, up_cnt_count),
        "moe_down_part": Buffer(
            "moe_down_part", DType.F32, Scope.DEVICE, down_part_count
        ),
        "moe_down_cnt": Buffer("moe_down_cnt", DType.I32, Scope.DEVICE, down_cnt_count),
        "moe_exp_cnt": Buffer("moe_exp_cnt", DType.I32, Scope.DEVICE, exp_cnt_count),
        "moe_exp_ready": Buffer(
            "moe_exp_ready", DType.I32, Scope.DEVICE, exp_ready_count
        ),
        "moe_out": Buffer("moe_out", out_dtype, Scope.DEVICE, B * H),
    }


def moe_pages(config: Inkling2Config, engine: Inkling2Engine) -> dict[str, Page]:
    """LDS pages for the Inkling-2 MoE phases."""
    B = engine.rows
    H = config.hidden_size
    I = config.local_inter_dim
    E_loc = config.local_experts
    K = config.top_k
    P = B * K
    mt2_fp4 = use_mt2_fp4(H, I, B)
    if use_gemv(B):
        xs_count = max(B * H, B * I)
    else:
        dbl_down_bf16 = (
            2 * (mem.gather_bytes(x8_row_bytes(I)) // 2)
            if down_expert_shards(H, I, B) > 1
            else 0
        )
        xs_count = max(
            tiled.stage_page("moe_xs", B).count,
            mem.gather_bytes(x8_row_bytes(max(H, I))) // 2,
            dbl_down_bf16,
        )
        if mt2_fp4:
            chunks_h = H // tiled.CHUNK
            chunks_i = -(-I // tiled.CHUNK)
            up_xs_bf16 = mem.gather_bytes(x8_cf_row_vecs(chunks_h) * 16) // 2
            dn_xs_bf16 = 2 * (mem.gather_bytes(x8_cf_row_vecs(chunks_i) * 16) // 2)
            xs_count = max(xs_count, up_xs_bf16, dn_xs_bf16)
    down_acc_cols = DOWN_ROWS_128 if mt2_fp4 else tiled.ROWS
    return {
        "moe_xs": Page("moe_xs", DType.BF16, xs_count),
        "moe_route_lds": Page(
            "moe_route_lds", DType.I32, max(128, 3 * WAVES * K + 2 * K)
        ),
        "moe_act_lds": Page("moe_act_lds", DType.F32, EXPERT_TOKENS * tiled.ROWS),
        "moe_down_acc": Page("moe_down_acc", DType.F32, B * down_acc_cols),
        "moe_ids": Page("moe_ids", DType.I32, P),
        "moe_wts": Page("moe_wts", DType.F32, P),
        "moe_elist": Page("moe_elist", DType.I32, P),
        "moe_emask": Page("moe_emask", DType.I32, E_loc * (mask_words(B) + 1)),
        "moe_items": Page(
            "moe_items", DType.I32, ITEM_WORDS * max_local_items(E_loc, B, K) + 1
        ),
        "moe_scan": Page("moe_scan", DType.I32, 2 * WAVES),
    }


# ---------------------------------------------------------------------------
# MXFP8 input row quantizer
# ---------------------------------------------------------------------------


@flyc.jit
def quantize_x8_row(tid, row, cols: int, src_bf16, dst_x8):
    """Quantize one BF16 row ``src_bf16[row, 0..cols)`` into MXFP8 resident layout ``dst_x8[row]``."""
    row_stride = x8_row_bf16(cols)
    vecs = cols // 8
    for base in range(i32(0), i32(vecs), i32(THREADS)):
        q = base + tid
        q = (q < i32(vecs)).select(q, i32(vecs - 4) + tid % i32(4))
        k = q * i32(8)
        values = src_bf16.vload(row * i32(cols) + k, 8, widen=False)
        dst_base = row * i32(row_stride) + (k // i32(tiled.CHUNK)) * i32(tiled.MX_ROW)
        tiled.mx_put(
            lambda at, val, n: dst_x8.vstore(at, val, n),
            dst_base,
            (k % i32(tiled.CHUNK)) // i32(8),
            values,
        )


# ---------------------------------------------------------------------------
# Router: BF16 gate GEMM + FP32 sigmoid + bias top-k + unbiased renorm + EP filter
# ---------------------------------------------------------------------------


def _sum_router_splits(partials, plan, batch: int, tok, row):
    """Sum ``plan.splits`` FP32 router partials for ``(tok, row)`` in deterministic split order."""
    acc = None
    for s0 in range(0, plan.splits, 8):
        s1 = min(s0 + 8, plan.splits)
        vals = [
            partials.vload((i32(s * batch) + tok) * i32(plan.padded) + row, 1)
            for s in range(s0, s1)
        ]
        for v in vals:
            acc = v if acc is None else (acc + v)
    return acc


@flyc.jit
def _fold_router_group(ctx, bufs, plan, batch: int, group):
    """Reduce all ``plan.splits`` partials for 64-expert ``group`` into ``bufs.moe_logits``."""
    total_elems = batch * tiled.ROWS
    for base in fx.range_constexpr(0, total_elems, THREADS):
        q = i32(base) + ctx.tid
        if q < i32(total_elems):
            tok = q // i32(tiled.ROWS)
            local_r = q % i32(tiled.ROWS)
            row = group * i32(tiled.ROWS) + local_r
            bufs.moe_logits.store(
                tok * i32(plan.padded) + row,
                _sum_router_splits(bufs.moe_router_part, plan, batch, tok, row),
            )


@flyc.jit
def _router_after_fold(
    ctx, rt, pages, bufs, plan, batch: int, tag0, signal_internal: bool, group, split
):
    """Per-group atomic last-arriver fold of Split-K router partials into ``bufs.moe_logits``."""
    seen = tiled.arrive(ctx, pages.moe_route_lds, bufs.moe_router_cnt, group)
    if seen == i32(plan.splits - 1):
        if ctx.tid == i32(0):
            bufs.moe_router_cnt.store(group, i32(0))
        _fold_router_group(ctx, bufs, plan, batch, group)
        if fx.const_expr(signal_internal):
            iod.signal_iod(
                rt.sync,
                iod.INK_IOD_ROUTE_READY_BASE + 1,
                plan.groups * 4,
                group * i32(4),
                tag0,
                ctx.tid,
            )
        else:
            fx.barrier()


def _router_gemm_impl(ctx, rt, pages, bufs, site, step, signal_internal: bool):
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    has_fold = hasattr(bufs, "moe_router_cnt") and hasattr(bufs, "moe_logits")
    plan = (
        router_plan(E, H)
        if (has_fold or not signal_internal)
        else router_plan(E, H, max_units=MAX_IOD_ROUTER_UNITS)
    )
    gemm = tiled.Gemm(pages.moe_xs, B, ctx.tid)
    weights = tiled.Weights(
        ink_engine.weight(rt, WeightKind.MOE_GATE, site.position), E, H
    )

    def source(row, k):
        return bufs.moe_x.vload(row * i32(H) + k, 8, widen=False)

    if has_fold:
        if signal_internal:
            assert plan.groups <= MAX_IOD_ROUTER_UNITS, (
                f"router groups {plan.groups} > {MAX_IOD_ROUTER_UNITS}"
            )
        tag0 = iod.iod_step_pos_tag(step, site, sub_id=0) if signal_internal else i32(0)
        if plan.splits == 1:
            epilogue = tiled.partial_epilogue(gemm, plan, bufs.moe_logits)
            after = (
                (
                    lambda group, split: iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_ROUTE_READY_BASE + 1,
                        plan.groups * 4,
                        group * i32(4),
                        tag0,
                        ctx.tid,
                    )
                )
                if signal_internal
                else None
            )
            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                weights.matrix(i32(0)),
                plan,
                epilogue,
                after,
            )
        else:
            epilogue = tiled.partial_epilogue(gemm, plan, bufs.moe_router_part)
            after = lambda group, split: _router_after_fold(
                ctx, rt, pages, bufs, plan, B, tag0, signal_internal, group, split
            )
            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                weights.matrix(i32(0)),
                plan,
                epilogue,
                after,
            )
    else:
        epilogue = tiled.partial_epilogue(gemm, plan, bufs.moe_router_part)
        if signal_internal:
            tag0 = iod.iod_step_pos_tag(step, site, sub_id=0)
            after = lambda group, split: iod.signal_iod(
                rt.sync,
                iod.INK_IOD_ROUTE_READY_BASE + 1,
                plan.units * 4,
                (group * i32(plan.splits) + split) * i32(4),
                tag0,
                ctx.tid,
            )
            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                weights.matrix(i32(0)),
                plan,
                epilogue,
                after,
            )
        else:
            tiled.gemm_units(
                ctx, gemm, source, weights, weights.matrix(i32(0)), plan, epilogue
            )


def _half_wave_reduce(val, combine):
    """Reduce ``val`` across the low 32 lanes (lanes 0..31) via 16-lane DPP + 2 readlanes (zero ds_bpermute)."""
    g = mem.group_reduce(val, combine, 16)
    return combine(mem.readlane(g, i32(0)), mem.readlane(g, i32(16)))


def _bf16_raw_to_pairs(raw):
    """Unpack an 8-element BF16 vector (16 bytes) into 4 packed ``vec2<bf16>`` pairs for ``v_dot2``."""
    words = fx.Vector(raw).bitcast(fx.Int32)
    return [
        fx.Vector.from_elements([words[i]], fx.Int32).bitcast(fx.BFloat16)
        for i in range(4)
    ]


def _load_reg_x_router(lane, src_buf, H: int):
    """Load one wave's ``H // 512`` contiguous 16B chunks of ``moe_x`` directly into VGPRs (``AGENT`` coherent)."""
    chunks = H // (LANES * 8)
    raw = [
        src_buf.vload(i32(c * LANES * 8) + lane * i32(8), 8, widen=False)
        for c in range(chunks)
    ]
    fx.rocdl.sched_barrier(0)
    return raw


def _finish_router_regx(pending: gemv.Pending, x_pairs):
    """Finish a 1-row BF16 ``gemv.Pending`` against register-resident ``x_pairs`` (``B == 1``, zero LDS)."""
    reader = pending.readers[0]
    acc = f32(0.0)
    for i in range(len(reader.ks)):
        w = reader.pairs(i)
        xs = x_pairs[i]
        part = f32(0.0)
        for e in range(4):
            part = gemv._dot2(w[e], xs[e], part)
        acc = acc + part
    return mem.wave_sum(acc)


def _dpp_wave_fmax(val: fx.Float32) -> fx.Float32:
    """Single-wave 64-lane FP32 max using native ``v_max_f32_dpp`` (half the instructions of ``mem.wave_reduce``)."""
    f32_t = ir.F32Type.get()
    # Leading s_nop 1 satisfies CDNA VALU->DPP 2-wait-state hazard since LLVM treats inline asm as opaque.
    asm = (
        "s_nop 1\n"
        "v_max_f32_dpp $0, $1, $1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf"
    )
    row_max = fx.Float32(
        llvm.InlineAsmOp(
            f32_t,
            [fx.Float32(val).ir_value()],
            asm,
            "=&v,v",
            has_side_effects=False,
        ).res
    )
    r0 = mem.readlane(row_max, i32(0))
    r1 = mem.readlane(row_max, i32(16))
    r2 = mem.readlane(row_max, i32(32))
    r3 = mem.readlane(row_max, i32(48))
    return fx.max(fx.max(r0, r1), fx.max(r2, r3))


def _sort_bp_desc_stable(b: list, p: list) -> None:
    """In-place stable descending odd-even transposition sort of ``(b, p)`` (smaller ``p`` wins ties)."""
    n = len(b)
    if n <= 1:
        return
    for _ in range(-(-n // 2)):
        for i in range(0, n - 1, 2):
            swap = b[i + 1] > b[i]
            bi, bj = swap.select(b[i + 1], b[i]), swap.select(b[i], b[i + 1])
            pi, pj = swap.select(p[i + 1], p[i]), swap.select(p[i], p[i + 1])
            b[i], b[i + 1] = bi, bj
            p[i], p[i + 1] = pi, pj
        for i in range(1, n - 1, 2):
            swap = b[i + 1] > b[i]
            bi, bj = swap.select(b[i + 1], b[i]), swap.select(b[i], b[i + 1])
            pi, pj = swap.select(p[i + 1], p[i]), swap.select(p[i], p[i + 1])
            b[i], b[i + 1] = bi, bj
            p[i], p[i + 1] = pi, pj


def _router_unit_id(wid, active_ctas: int):
    """Map XCD-striped ``wid`` in ``[0, active_ctas)`` to an XCD-contiguous unit ID so all CTAs on
    the same XCD write contiguous ``moe_logits`` cache lines (eliminating 8-way cross-XCD false sharing)."""
    if active_ctas % 8 == 0:
        per_xcd = active_ctas // 8
        return (wid & i32(7)) * i32(per_xcd) + (wid >> i32(3))
    return wid


class _NTBF16Codec(gemv.Codec):
    """BF16 ``gemv.Codec`` streaming router weights with ``CachePolicy.NT``."""

    def __init__(self):
        super().__init__(formats.BF16)

    def _load(self, base, index, policy=mem.CachePolicy.CACHED):
        return mem.load(
            base,
            index,
            self.elem,
            self.vec * self.bits // self.elem.width,
            mem.CachePolicy.NT,
        )


class _NTBF16Stack(gemv.Stack):
    """BF16 ``gemv.Stack`` backed by ``_NTBF16Codec`` for non-temporal weight streaming."""

    def __init__(self, data, rows: int, cols: int):
        super().__init__(data, rows, cols, formats.BF16)
        self.codec = _NTBF16Codec()


def preload_router_first_row(ctx, rt, *, site) -> gemv.Pending:
    """Issue this CTA's first BF16 router weight row loads (1 row/wave = 4 rows/CTA).

    Intended for complementary-CU overlap in ``model.py`` (e.g. issuing on ``ctx.xcd_worker >= 36``
    while ``ar_post`` runs on ``0..35``) and passed into ``moe_router_ep(..., preloaded=..., preloaded_from=36)``.
    """
    E = rt.ink_experts
    H = rt.ink_hidden
    active_ctas = -(-E // WAVES)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    live = wid < i32(active_ctas)
    safe_u = _router_unit_id(live.select(wid, i32(0)), active_ctas)
    safe_lane = live.select(lane, i32(0))
    row_idx = fx.min(safe_u * i32(WAVES) + wave, i32(E - 1))
    gate_base = ink_engine.weight(rt, WeightKind.MOE_GATE, site.position)
    weights = gemv.Stack(gate_base, E, H, formats.BF16)
    return gemv.issue(safe_lane, [weights.row(i32(0), row_idx)], H)


def preload_router_disjoint(
    ctx, rt, *, site, r_wid, use_nt: bool = True
) -> gemv.Pending:
    """Issue BF16 router weight row loads for disjoint CTA ``r_wid in [0, ceil(E / WAVES))``."""
    E = rt.ink_experts
    H = rt.ink_hidden
    active_ctas = -(-E // WAVES)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    u0 = _router_unit_id(r_wid, active_ctas)
    row_idx = fx.min(u0 * i32(WAVES) + wave, i32(E - 1))
    gate_base = ink_engine.weight(rt, WeightKind.MOE_GATE, site.position)
    weights = (
        _NTBF16Stack(gate_base, E, H)
        if use_nt
        else gemv.Stack(gate_base, E, H, formats.BF16)
    )
    return gemv.issue(lane, [weights.row(i32(0), row_idx)], H)


def _ep_bounds(rt):
    """Local expert range ``[ep_start, ep_end)`` (derived from runtime ``rt.rank`` when ``ink_ep_start < 0``)."""
    if rt.ink_ep_start < 0:
        ep_rank = i32(rt.rank) // i32(rt.ink_moe_tp)
        ep_start = ep_rank * i32(rt.ink_local_experts)
        return ep_start, ep_start + i32(rt.ink_local_experts)
    return i32(rt.ink_ep_start), i32(rt.ink_ep_end)


@flyc.jit
def _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane):
    """Single-wave zero-barrier EP-filtered top-K router for one token ``row`` (``E <= 512``).

    Lane ``l`` owns contiguous experts ``l * per .. l * per + per - 1`` (``per = ceil(E / 64)``,
    ``6`` for ``E = 384``). Unbiased sigmoid scores are staged once into wave-private ``pages.moe_xs``
    so the ``K``-step ``_dpp_wave_fmax`` loop only tracks sorted ``(biased, local_p)`` with zero
    SGPR spills, followed by a parallel ``K``-lane ``ds_read`` + ``ballot/ctpop`` EP compaction.
    """
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    K = rt.ink_top_k
    ep_start, ep_end = _ep_bounds(rt)
    route_scale = rt.ink_route_scale
    plan = router_plan(E, H)
    bias_base = ink_engine.weight(rt, WeightKind.MOE_BIAS, site.position)
    per = -(-E // LANES)
    lds = pages.moe_route_lds
    row_off = row * i32(plan.padded)
    e_base = lane * i32(per)

    xs_stride = -(-E // 32) * 32
    xs_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_xs.view.ptr,
    )
    xs_f32 = fx.make_view(xs_f32_ptr, fx.make_layout((WAVES * xs_stride,), (1,)))
    xs_base = wave * i32(xs_stride)

    logits_raw = []
    biases_raw = []
    valids = []
    if fx.const_expr(per % 2 == 0 and E % 2 == 0 and per * LANES == E):
        for q in fx.range_constexpr(per // 2):
            off = e_base + i32(2 * q)
            lv = bufs.moe_logits.vload(row_off + off, 2)
            bv = fx.Vector(mem.load(bias_base, off, fx.Float32, 2))
            for sub in fx.range_constexpr(2):
                valids.append(None)
                logits_raw.append(lv[sub])
                biases_raw.append(bv[sub])
    else:
        for p in fx.range_constexpr(per):
            e = e_base + i32(p)
            valid = e < i32(E)
            safe_e = valid.select(e, i32(0))
            valids.append(valid)
            logits_raw.append(bufs.moe_logits.vload(row_off + safe_e, 1))
            biases_raw.append(fx.Float32(mem.load(bias_base, safe_e, fx.Float32, 1)))

    biased_vals = []
    p_idx = [i32(p) for p in range(per)]
    for p in fx.range_constexpr(per):
        score = act.sigmoid(logits_raw[p])
        if fx.const_expr(valids[p] is None):
            xs_f32[xs_base + e_base + i32(p)] = score
            biased_vals.append(score + biases_raw[p])
        else:
            if valids[p]:
                xs_f32[xs_base + e_base + i32(p)] = score
            biased_vals.append(valids[p].select(score + biases_raw[p], f32(NEG_INF)))

    _sort_bp_desc_stable(biased_vals, p_idx)

    chosen_e = []
    for k_iter in fx.range_constexpr(K):
        wb = _dpp_wave_fmax(biased_vals[0])
        mask = fx.Int64(fx.rocdl.ballot(T.i64, (biased_vals[0] == wb).ir_value()))
        wl = _rfl_i32(fx.Int64(fly_math.cttz(mask)).to(fx.Int32)) & i32(LANES - 1)
        wp = _rfl_i32(mem.readlane(p_idx[0], wl))
        chosen_e.append(wl * i32(per) + wp)
        if fx.const_expr(k_iter + 1 < K):
            mine = lane == wl
            for p in fx.range_constexpr(per - 1):
                biased_vals[p] = mine.select(biased_vals[p + 1], biased_vals[p])
                p_idx[p] = mine.select(p_idx[p + 1], p_idx[p])
            biased_vals[per - 1] = mine.select(f32(NEG_INF), biased_vals[per - 1])

    my_e = chosen_e[0]
    for j in fx.range_constexpr(1, K):
        my_e = (lane == i32(j)).select(chosen_e[j], my_e)
    in_k = lane < i32(K)
    safe_my_e = in_k.select(my_e, i32(0))
    fx.memory_fence(
        syncscope=fx.rocdl.SyncScope.Wavefront, ordering=fx.AtomicOrdering.AcqRel
    )
    my_u = in_k.select(xs_f32[xs_base + safe_my_e], f32(0.0))

    u_sum = my_u
    k_pow2 = 1 << (K - 1).bit_length()
    sh = 1
    while sh < k_pow2:
        u_sum = u_sum + fx.Float32(fx.shuffle_xor(u_sum, i32(sh), i32(k_pow2)))
        sh *= 2
    total_u = _rfl_f32(u_sum)
    scale = f32(route_scale) * fx.Float32(
        fx.rocdl.rcp(T.f32, (total_u + f32(1e-20)).ir_value())
    )

    lds_base = wave * i32(1 + 2 * K)
    is_loc = in_k & (my_e >= i32(ep_start)) & (my_e < i32(ep_end))
    loc_mask = fx.Int64(fx.rocdl.ballot(T.i64, is_loc.ir_value()))
    loc_cnt = _rfl_i32(fx.Int64(fly_math.ctpop(loc_mask)).to(fx.Int32))
    below = loc_mask & ((fx.Int64(1) << lane.to(fx.Int64)) - fx.Int64(1))
    rank = fx.Int64(fly_math.ctpop(below)).to(fx.Int32)
    if is_loc:
        lds[lds_base + i32(1) + rank] = my_e - i32(ep_start)
        lds[lds_base + i32(1 + K) + rank] = (my_u * scale).bitcast(fx.Int32)
    fx.memory_fence(
        syncscope=fx.rocdl.SyncScope.Wavefront, ordering=fx.AtomicOrdering.AcqRel
    )
    if lane < i32(1 + 2 * K):
        is_cnt = lane == i32(0)
        is_id = (lane >= i32(1)) & (lane <= i32(K))
        slot = is_id.select(lane - i32(1), lane - i32(1 + K))
        in_cnt = slot < loc_cnt
        raw_v = lds[lds_base + lane]
        out_v = is_cnt.select(
            loc_cnt,
            is_id.select(in_cnt.select(raw_v, i32(-1)), in_cnt.select(raw_v, i32(0))),
        )
        dst_off = is_cnt.select(
            row,
            is_id.select(
                i32(B) + row * i32(K) + slot,
                i32(B + B * K) + row * i32(K) + slot,
            ),
        )
        bufs.moe_route.store(dst_off, out_v)


@flyc.jit
def _store_router_row_b(
    lane, raw_row, row_clamped, acc_row, bufs, E: int, B: int, padded: int
):
    if (lane == i32(0)) & (raw_row < i32(E)):
        for b in fx.range_constexpr(B):
            bufs.moe_logits.store(i32(b * padded) + row_clamped, acc_row[b])


@flyc.jit
def _router_gemm_gemv(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    route_inline: bool,
    sig_iod: bool = False,
    preloaded=None,
    preloaded_from: int = 0,
):
    """Active-CTA wave-owned BF16 router GEMV for ``B <= GEMV_MAX_BATCH``.

    Only ``active_ctas = ceil(E / WAVES)`` (``96`` for ``E = 384``) XCD-striped CTAs execute;
    inactive CTAs exit immediately with zero work. At ``B == 1`` with ``H % 512 == 0``, ``moe_x``
    is loaded directly into VGPRs (zero LDS staging, zero GEMV barrier). When ``route_inline`` is
    set, active CTAs perform a 2-level XCD-local arrival on ``moe_router_cnt`` and the single last
    arriver immediately runs per-wave ``_route_row_ep_wave`` across all ``B`` rows and signals
    ``INK_IOD_ROUTE_READY_BASE`` directly (zero internal IOD poll).
    """
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    active_ctas = -(-E // WAVES)
    plan = router_plan(E, H)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    if wid < i32(active_ctas):
        wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
        gate_base = ink_engine.weight(rt, WeightKind.MOE_GATE, site.position)
        weights = gemv.Stack(gate_base, E, H, formats.BF16)
        use_regx = (B == 1) and (H % (LANES * 8) == 0) and (H // (LANES * 8) <= 12)
        u0 = _router_unit_id(wid, active_ctas)
        raw_row0 = u0 * i32(WAVES) + wave
        row0 = fx.min(raw_row0, i32(E - 1))
        start = (
            wid + ctx.workers
        )  # ahead of first unit: avoids MLIR irreducible-loop merging

        if fx.const_expr(use_regx):
            x_raw = _load_reg_x_router(lane, bufs.moe_x, H)
            val0 = f32(0.0)
            if fx.const_expr(preloaded is not None):
                if fx.const_expr(preloaded_from <= 0):
                    val0 = _finish_router_regx(
                        preloaded, [_bf16_raw_to_pairs(r) for r in x_raw]
                    )
                else:
                    if wid >= i32(preloaded_from):
                        val0 = _finish_router_regx(
                            preloaded, [_bf16_raw_to_pairs(r) for r in x_raw]
                        )
                    else:
                        p0_lo = gemv.issue(lane, [weights.row(i32(0), row0)], H)
                        val0 = _finish_router_regx(
                            p0_lo, [_bf16_raw_to_pairs(r) for r in x_raw]
                        )
            else:
                p0_np = gemv.issue(lane, [weights.row(i32(0), row0)], H)
                val0 = _finish_router_regx(
                    p0_np, [_bf16_raw_to_pairs(r) for r in x_raw]
                )
            # Pack the CTA's 4 wave logits into one 16-byte vstore when E % 4 == 0 and route_inline.
            can_pack4 = route_inline and (E % WAVES == 0)
            if fx.const_expr(can_pack4):
                if lane == i32(0):
                    pages.moe_route_lds[wave] = val0.bitcast(fx.Int32)
            elif (lane == i32(0)) & (raw_row0 < i32(E)):
                bufs.moe_logits.store(row0, val0)

            x_pairs_loop = [_bf16_raw_to_pairs(r) for r in x_raw]
            for raw_u in range(start, i32(active_ctas), ctx.workers):
                u_l = _router_unit_id(raw_u, active_ctas)
                raw_r = u_l * i32(WAVES) + wave
                r_c = fx.min(raw_r, i32(E - 1))
                pu = gemv.issue(lane, [weights.row(i32(0), r_c)], H)
                vu = _finish_router_regx(pu, x_pairs_loop)
                if (lane == i32(0)) & (raw_r < i32(E)):
                    bufs.moe_logits.store(r_c, vu)
            if fx.const_expr(can_pack4):  # noqa: SIM102
                if start < i32(active_ctas):
                    rtm.wait_stores()
        else:
            x_loads = gemv.stage_load(ctx.tid, bufs.moe_x, i32(0), B * H)
            fx.rocdl.sched_barrier(0)
            x_offs = [i32(b * H) for b in range(B)]
            if fx.const_expr(preloaded is not None):
                if fx.const_expr(preloaded_from <= 0):
                    gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, B * H)
                    fx.barrier()
                    _store_router_row_b(
                        lane,
                        raw_row0,
                        row0,
                        gemv.finish(preloaded, pages.moe_xs, x_offs)[0],
                        bufs,
                        E,
                        B,
                        plan.padded,
                    )
                else:
                    if wid >= i32(preloaded_from):
                        gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, B * H)
                        fx.barrier()
                        _store_router_row_b(
                            lane,
                            raw_row0,
                            row0,
                            gemv.finish(preloaded, pages.moe_xs, x_offs)[0],
                            bufs,
                            E,
                            B,
                            plan.padded,
                        )
                    else:
                        p0_lds = gemv.issue(lane, [weights.row(i32(0), row0)], H)
                        gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, B * H)
                        fx.barrier()
                        _store_router_row_b(
                            lane,
                            raw_row0,
                            row0,
                            gemv.finish(p0_lds, pages.moe_xs, x_offs)[0],
                            bufs,
                            E,
                            B,
                            plan.padded,
                        )
            else:
                p0_lds = gemv.issue(lane, [weights.row(i32(0), row0)], H)
                gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, B * H)
                fx.barrier()
                _store_router_row_b(
                    lane,
                    raw_row0,
                    row0,
                    gemv.finish(p0_lds, pages.moe_xs, x_offs)[0],
                    bufs,
                    E,
                    B,
                    plan.padded,
                )

            for raw_u in range(start, i32(active_ctas), ctx.workers):
                u_l = _router_unit_id(raw_u, active_ctas)
                raw_r = u_l * i32(WAVES) + wave
                r_c = fx.min(raw_r, i32(E - 1))
                pu = gemv.issue(lane, [weights.row(i32(0), r_c)], H)
                _store_router_row_b(
                    lane,
                    raw_r,
                    r_c,
                    gemv.finish(pu, pages.moe_xs, x_offs)[0],
                    bufs,
                    E,
                    B,
                    plan.padded,
                )

        if fx.const_expr(route_inline):
            expected = fx.min(i32(active_ctas), ctx.workers)
            tag1 = iod.iod_step_pos_tag(step, site, sub_id=1) if sig_iod else i32(0)
            use_tree = active_ctas > 8
            if fx.const_expr(B == 1):
                # Single-barrier 2-level XCD-local arrival: wave 0 flushes packed vec4 logits + broadcasts winner.
                if fx.const_expr(use_regx and (E % WAVES == 0)):
                    fx.barrier()
                    if wave == i32(0):
                        if lane == i32(0):
                            v4 = fx.Vector.from_elements(
                                [
                                    pages.moe_route_lds[i32(w)].bitcast(fx.Float32)
                                    for w in range(WAVES)
                                ],
                                fx.Float32,
                            )
                            bufs.moe_logits.vstore(u0 * i32(WAVES), v4, 4)
                        rtm.wait_stores()
                        win_l = i32(0)
                        if lane == i32(0):
                            if fx.const_expr(use_tree):
                                gl = wid & i32(7)
                                gl_cnt = (gl + i32(1)) * i32(ROUTER_CNT_STRIDE)
                                exp_gl = (expected - i32(1) - gl) // i32(8) + i32(1)
                                act_gl = fx.min(expected, i32(8))
                                seen_gl = bufs.moe_router_cnt.atomic_add(gl_cnt, i32(1))
                                if seen_gl == exp_gl - i32(1):
                                    bufs.moe_router_cnt.store(gl_cnt, i32(0))
                                    seen_tl = bufs.moe_router_cnt.atomic_add(
                                        i32(0), i32(1)
                                    )
                                    if seen_tl == act_gl - i32(1):
                                        bufs.moe_router_cnt.store(i32(0), i32(0))
                                        win_l = i32(1)
                            else:
                                seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                                if seen_tl == expected - i32(1):
                                    bufs.moe_router_cnt.store(i32(0), i32(0))
                                    win_l = i32(1)
                        if _rfl_i32(win_l) != i32(0):
                            fx.memory_fence(
                                syncscope=rtm.WORKGROUP,
                                ordering=fx.AtomicOrdering.Acquire,
                            )
                            _route_row_ep_wave(
                                ctx, rt, pages, bufs, site, i32(0), wave, lane
                            )
                            if fx.const_expr(sig_iod):
                                rtm.wait_stores()
                                if lane == i32(0):
                                    IodFlags(
                                        rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4
                                    ).store(i32(0), tag1)
                else:
                    rtm.wait_stores()
                    fx.barrier()
                    if wave == i32(0):
                        win_l = i32(0)
                        if lane == i32(0):
                            if fx.const_expr(use_tree):
                                gl = wid & i32(7)
                                gl_cnt = (gl + i32(1)) * i32(ROUTER_CNT_STRIDE)
                                exp_gl = (expected - i32(1) - gl) // i32(8) + i32(1)
                                act_gl = fx.min(expected, i32(8))
                                seen_gl = bufs.moe_router_cnt.atomic_add(gl_cnt, i32(1))
                                if seen_gl == exp_gl - i32(1):
                                    bufs.moe_router_cnt.store(gl_cnt, i32(0))
                                    seen_tl = bufs.moe_router_cnt.atomic_add(
                                        i32(0), i32(1)
                                    )
                                    if seen_tl == act_gl - i32(1):
                                        bufs.moe_router_cnt.store(i32(0), i32(0))
                                        win_l = i32(1)
                            else:
                                seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                                if seen_tl == expected - i32(1):
                                    bufs.moe_router_cnt.store(i32(0), i32(0))
                                    win_l = i32(1)
                        if _rfl_i32(win_l) != i32(0):
                            fx.memory_fence(
                                syncscope=rtm.WORKGROUP,
                                ordering=fx.AtomicOrdering.Acquire,
                            )
                            _route_row_ep_wave(
                                ctx, rt, pages, bufs, site, i32(0), wave, lane
                            )
                            if fx.const_expr(sig_iod):
                                rtm.wait_stores()
                                if lane == i32(0):
                                    IodFlags(
                                        rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4
                                    ).store(i32(0), tag1)
            else:
                rtm.wait_stores()
                fx.barrier()
                if ctx.tid == i32(0):
                    win_b = i32(0)
                    if fx.const_expr(use_tree):
                        gb = wid & i32(7)
                        gb_cnt = (gb + i32(1)) * i32(ROUTER_CNT_STRIDE)
                        exp_gb = (expected - i32(1) - gb) // i32(8) + i32(1)
                        act_gb = fx.min(expected, i32(8))
                        seen_gb = bufs.moe_router_cnt.atomic_add(gb_cnt, i32(1))
                        if seen_gb == exp_gb - i32(1):
                            bufs.moe_router_cnt.store(gb_cnt, i32(0))
                            seen_tb = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                            if seen_tb == act_gb - i32(1):
                                bufs.moe_router_cnt.store(i32(0), i32(0))
                                win_b = i32(1)
                    else:
                        seen_tb = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                        if seen_tb == expected - i32(1):
                            bufs.moe_router_cnt.store(i32(0), i32(0))
                            win_b = i32(1)
                    pages.moe_route_lds[i32(0)] = win_b
                fx.barrier()
                is_win = pages.moe_route_lds[i32(0)]
                fx.memory_fence(
                    syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire
                )
                if (is_win != i32(0)) & (wave < i32(B)):
                    _route_row_ep_wave(ctx, rt, pages, bufs, site, wave, wave, lane)
                    if fx.const_expr(sig_iod):
                        rtm.wait_stores()
                        if lane == i32(0):
                            IodFlags(
                                rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4
                            ).store(wave * i32(4), tag1)


@flyc.jit
def _route_row_ep(
    ctx, rt, pages, bufs, site, row, use_legacy_plan: bool = False, gemv_splits: int = 1
):
    """Route token ``row``: load folded logits (or sum partials), FP32 sigmoid, top-k on
    ``scores + bias``, gather unbiased ``scores``, renorm ``* route_scale``, and filter to ``[ep_start, ep_end)``."""
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    K = rt.ink_top_k
    ep_start, ep_end = _ep_bounds(rt)
    route_scale = rt.ink_route_scale
    has_logits = hasattr(bufs, "moe_logits")
    plan = (
        router_plan(E, H, max_units=MAX_IOD_ROUTER_UNITS)
        if use_legacy_plan
        else router_plan(E, H)
    )
    bias_base = ink_engine.weight(rt, WeightKind.MOE_BIAS, site.position)
    tid = ctx.tid
    lane, wave = tid % i32(LANES), tid // i32(LANES)
    per = -(-E // THREADS)
    lds = pages.moe_route_lds

    expert_ids = []
    biased_vals = []
    unbiased_vals = []
    for p in fx.range_constexpr(per):
        e = i32(p * THREADS) + tid
        valid = e < i32(E)
        safe_e = valid.select(e, i32(0))
        if fx.const_expr(gemv_splits == 2):
            logit = bufs.moe_router_part.vload(
                row * i32(plan.padded) + safe_e, 1
            ) + bufs.moe_router_part.vload(
                (i32(B) + row) * i32(plan.padded) + safe_e, 1
            )
        elif fx.const_expr(has_logits):
            logit = bufs.moe_logits.vload(row * i32(plan.padded) + safe_e, 1)
        else:
            logit = _sum_router_splits(bufs.moe_router_part, plan, B, row, safe_e)
        score = act.sigmoid(logit)
        bias = fx.Float32(mem.load(bias_base, safe_e, fx.Float32, 1))
        expert_ids.append(valid.select(e, i32(E)))
        biased_vals.append(valid.select(score + bias, f32(NEG_INF)))
        unbiased_vals.append(valid.select(score, f32(0.0)))

    if fx.const_expr(WAVES * K <= LANES):
        # Fast 1-barrier top-K: 1 wave_reduce + ballot/cttz/readlane per pick, half-wave DPP merge in wave 0.
        if fx.const_expr(per == 2):
            # Pre-sort each thread's 2 elements once so v0 >= v1 (only 1 ballot + 1 readlane per k_iter!).
            swap = (biased_vals[1] > biased_vals[0]) | (
                (biased_vals[1] == biased_vals[0]) & (expert_ids[1] < expert_ids[0])
            )
            v0 = swap.select(biased_vals[1], biased_vals[0])
            u0 = swap.select(unbiased_vals[1], unbiased_vals[0])
            e0 = swap.select(expert_ids[1], expert_ids[0])
            v1 = swap.select(biased_vals[0], biased_vals[1])
            u1 = swap.select(unbiased_vals[0], unbiased_vals[1])
            e1 = swap.select(expert_ids[0], expert_ids[1])
            for k_iter in fx.range_constexpr(K):
                wb = mem.wave_reduce(v0, _fmax)
                tied = v0 == wb
                we = mem.wave_reduce(tied.select(e0, i32(E)), _imin)
                mine = tied & (e0 == we)
                win_l = _rfl_i32(
                    fx.Int64(
                        fly_math.cttz(fx.Int64(fx.rocdl.ballot(T.i64, mine.ir_value())))
                    ).to(fx.Int32)
                )
                wu = mem.readlane(u0, win_l)
                if lane == i32(0):
                    at = (wave * i32(K) + i32(k_iter)) * i32(3)
                    lds[at] = wb.bitcast(fx.Int32)
                    lds[at + i32(1)] = wu.bitcast(fx.Int32)
                    lds[at + i32(2)] = we
                v0 = mine.select(v1, v0)
                u0 = mine.select(u1, u0)
                e0 = mine.select(e1, e0)
                v1 = mine.select(f32(NEG_INF), v1)
        else:
            wave_base = wave * i32(LANES)
            for k_iter in fx.range_constexpr(K):
                best_b = biased_vals[0]
                for p in fx.range_constexpr(1, per):
                    best_b = _fmax(best_b, biased_vals[p])
                wb = mem.wave_reduce(best_b, _fmax)
                we = i32(E)
                wu = f32(0.0)
                for p in reversed(range(per)):
                    mask = fx.Int64(
                        fx.rocdl.ballot(T.i64, (biased_vals[p] == wb).ir_value())
                    )
                    first_l = _rfl_i32(fx.Int64(fly_math.cttz(mask)).to(fx.Int32))
                    hit = mask != fx.Int64(0)
                    cand_e = i32(p * THREADS) + wave_base + first_l
                    cand_u = mem.readlane(unbiased_vals[p], first_l)
                    we = hit.select(cand_e, we)
                    wu = hit.select(cand_u, wu)
                if lane == i32(0):
                    at = (wave * i32(K) + i32(k_iter)) * i32(3)
                    lds[at] = wb.bitcast(fx.Int32)
                    lds[at + i32(1)] = wu.bitcast(fx.Int32)
                    lds[at + i32(2)] = we
                biased_vals = [
                    (expert_ids[p] == we).select(f32(NEG_INF), biased_vals[p])
                    for p in range(per)
                ]
        fx.barrier()
        if wave == i32(0):
            live = lane < i32(WAVES * K)
            at = live.select(lane, i32(0)) * i32(3)
            cb = live.select(lds[at].bitcast(fx.Float32), f32(NEG_INF))
            cu = live.select(lds[at + i32(1)].bitcast(fx.Float32), f32(0.0))
            ce = live.select(lds[at + i32(2)], i32(E))
            use_half = WAVES * K <= 32
            chosen_e = []
            chosen_u = []
            for _ in fx.range_constexpr(K):
                gb = (
                    _half_wave_reduce(cb, _fmax)
                    if use_half
                    else mem.wave_reduce(cb, _fmax)
                )
                tied = live & (cb == gb)
                ge = (
                    _half_wave_reduce(tied.select(ce, i32(E)), _imin)
                    if use_half
                    else mem.wave_reduce(tied.select(ce, i32(E)), _imin)
                )
                mine = tied & (ce == ge)
                win_l = _rfl_i32(
                    fx.Int64(
                        fly_math.cttz(fx.Int64(fx.rocdl.ballot(T.i64, mine.ir_value())))
                    ).to(fx.Int32)
                )
                gu = mem.readlane(cu, win_l)
                chosen_e.append(ge)
                chosen_u.append(gu)
                cb = mine.select(f32(NEG_INF), cb)
            if lane == i32(0):
                total_u = chosen_u[0]
                for j in fx.range_constexpr(1, K):
                    total_u = total_u + chosen_u[j]
                scale = f32(route_scale) / (total_u + f32(1e-20))
                loc_cnt = i32(0)
                for j in fx.range_constexpr(K):
                    pick_e = chosen_e[j]
                    pick_u = chosen_u[j]
                    if (pick_e >= i32(ep_start)) & (pick_e < i32(ep_end)):
                        lds[i32(1) + loc_cnt] = pick_e - i32(ep_start)
                        lds[i32(1 + K) + loc_cnt] = (pick_u * scale).bitcast(fx.Int32)
                        loc_cnt = loc_cnt + i32(1)
                for s in range(loc_cnt, i32(K), i32(1)):
                    lds[i32(1) + s] = i32(-1)
                    lds[i32(1 + K) + s] = i32(0)
                lds[i32(0)] = loc_cnt
            fx.memory_fence(
                syncscope=fx.rocdl.SyncScope.Wavefront,
                ordering=fx.AtomicOrdering.AcqRel,
            )
            # Coalesced single-instruction wave-0 store of count + K local IDs + K local weights.
            if lane < i32(1 + 2 * K):
                is_cnt = lane == i32(0)
                is_id = (lane >= i32(1)) & (lane <= i32(K))
                dst_off = is_cnt.select(
                    row,
                    is_id.select(
                        i32(B) + row * i32(K) + (lane - i32(1)),
                        i32(B + B * K) + row * i32(K) + (lane - i32(1 + K)),
                    ),
                )
                bufs.moe_route.store(dst_off, lds[lane])
        fx.barrier()
        return

    for k_iter in fx.range_constexpr(K):
        best_b = biased_vals[0]
        best_u = unbiased_vals[0]
        best_e = expert_ids[0]
        for p in fx.range_constexpr(1, per):
            take = (biased_vals[p] > best_b) | (
                (biased_vals[p] == best_b) & (expert_ids[p] < best_e)
            )
            best_b = take.select(biased_vals[p], best_b)
            best_u = take.select(unbiased_vals[p], best_u)
            best_e = take.select(expert_ids[p], best_e)
        wb = mem.wave_reduce(best_b, _fmax)
        we = mem.wave_reduce((best_b == wb).select(best_e, i32(E)), _imin)
        wu = mem.wave_reduce((best_e == we).select(best_u, f32(NEG_INF)), _fmax)
        if lane == i32(0):
            lds[wave * i32(3)] = wb.bitcast(fx.Int32)
            lds[wave * i32(3) + i32(1)] = wu.bitcast(fx.Int32)
            lds[wave * i32(3) + i32(2)] = we
        fx.barrier()
        gb = lds[i32(0)].bitcast(fx.Float32)
        gu = lds[i32(1)].bitcast(fx.Float32)
        ge = lds[i32(2)]
        for w in fx.range_constexpr(1, WAVES):
            ob = lds[i32(w * 3)].bitcast(fx.Float32)
            ou = lds[i32(w * 3 + 1)].bitcast(fx.Float32)
            oe = lds[i32(w * 3 + 2)]
            take = (ob > gb) | ((ob == gb) & (oe < ge))
            gb = take.select(ob, gb)
            gu = take.select(ou, gu)
            ge = take.select(oe, ge)
        if tid == i32(0):
            lds[i32(3 * WAVES + 2 * k_iter)] = ge
            lds[i32(3 * WAVES + 2 * k_iter + 1)] = gu.bitcast(fx.Int32)
        biased_vals = [
            (expert_ids[p] == ge).select(f32(NEG_INF), biased_vals[p])
            for p in range(per)
        ]
        fx.barrier()

    if tid == i32(0):
        total_u = f32(0.0)
        for j in fx.range_constexpr(K):
            total_u = total_u + lds[i32(3 * WAVES + 2 * j + 1)].bitcast(fx.Float32)
        scale = f32(route_scale) / (total_u + f32(1e-20))
        loc_cnt = i32(0)
        id_base = i32(B) + row * i32(K)
        wt_base = i32(B + B * K) + row * i32(K)
        for j in range(i32(0), i32(K), i32(1)):
            pick_e = lds[i32(3 * WAVES) + j * i32(2)]
            pick_u = lds[i32(3 * WAVES + 1) + j * i32(2)].bitcast(fx.Float32)
            if (pick_e >= i32(ep_start)) & (pick_e < i32(ep_end)):
                bufs.moe_route.store(id_base + loc_cnt, pick_e - i32(ep_start))
                bufs.moe_route.store(
                    wt_base + loc_cnt, (pick_u * scale).bitcast(fx.Int32)
                )
                loc_cnt = loc_cnt + i32(1)
        for s in range(loc_cnt, i32(K), i32(1)):
            bufs.moe_route.store(id_base + s, i32(-1))
            bufs.moe_route.store(wt_base + s, i32(0))
        bufs.moe_route.store(row, loc_cnt)
    fx.barrier()


@flyc.jit
def moe_router_gemm(ctx, rt, pages, bufs, *, site, step):
    """Standalone router GEMM + activation prep (for ``Sync.GRID`` two-phase routing)."""
    B = rt.ink_rows
    H = rt.ink_hidden
    if fx.const_expr(use_gemv(B) and hasattr(bufs, "moe_logits")):
        _router_gemm_gemv(ctx, rt, pages, bufs, site, step, False)
        # Keep non-IOD model.py moe_up (reads=(moe_x8, moe_route)) working with BF16 activations.
        total_vecs = B * H // 8
        for v in range(
            ctx.worker * i32(THREADS) + ctx.tid,
            i32(total_vecs),
            ctx.workers * i32(THREADS),
        ):
            bufs.moe_x8.vstore(
                v * i32(8), bufs.moe_x.vload(v * i32(8), 8, widen=False), 8
            )
        return
    _router_gemm_impl(ctx, rt, pages, bufs, site, step, False)
    for row in range(ctx.worker, i32(B), ctx.workers):
        quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)


@flyc.jit
def moe_router_select_ep(ctx, rt, pages, bufs, *, site, step):
    """Standalone EP-filtered top-k router select (consumes ``moe_logits``)."""
    B = rt.ink_rows
    sig_iod = rt.ink_signal_route_iod and rtm.IOD_SYNC and B <= 32
    tag1 = iod.iod_step_pos_tag(step, site, sub_id=1) if sig_iod else i32(0)
    for row in range(ctx.worker, i32(B), ctx.workers):
        _route_row_ep(ctx, rt, pages, bufs, site, row)
        if fx.const_expr(sig_iod):
            iod.signal_iod(
                rt.sync,
                iod.INK_IOD_ROUTE_READY_BASE,
                B * 4,
                row * i32(4),
                tag1,
                ctx.tid,
            )


@flyc.jit
def finish_router_ep_disjoint(ctx, rt, pages, bufs, *, site, step, r_wid, preloaded):
    """Retire a 100%-preloaded disjoint router CTA ``r_wid in [0, ceil(E / WAVES))`` at ``B <= 4``,
    perform 2-level XCD-local arrival, run inline ``_route_row_ep_wave``, and signal ``ROUTE_READY``."""
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    active_ctas = -(-E // WAVES)
    plan = router_plan(E, H)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    use_regx = (B == 1) and (H % (LANES * 8) == 0) and (H // (LANES * 8) <= 12)
    u0 = _router_unit_id(r_wid, active_ctas)
    raw_row0 = u0 * i32(WAVES) + wave
    row0 = fx.min(raw_row0, i32(E - 1))
    sig_iod = rt.ink_signal_route_iod and rtm.IOD_SYNC and B <= 32
    tag1 = iod.iod_step_pos_tag(step, site, sub_id=1) if sig_iod else i32(0)
    expected = i32(active_ctas)
    use_tree = active_ctas > 8

    if fx.const_expr(use_regx):
        x_raw = _load_reg_x_router(lane, bufs.moe_x, H)
        val0 = _finish_router_regx(preloaded, [_bf16_raw_to_pairs(r) for r in x_raw])
        can_pack4 = E % WAVES == 0
        if fx.const_expr(can_pack4):
            if lane == i32(0):
                pages.moe_route_lds[wave] = val0.bitcast(fx.Int32)
            fx.barrier()
            if wave == i32(0):
                if lane == i32(0):
                    v4 = fx.Vector.from_elements(
                        [
                            pages.moe_route_lds[i32(w)].bitcast(fx.Float32)
                            for w in range(WAVES)
                        ],
                        fx.Float32,
                    )
                    bufs.moe_logits.vstore(u0 * i32(WAVES), v4, 4)
                rtm.wait_stores()
                win_l = i32(0)
                if lane == i32(0):
                    if fx.const_expr(use_tree):
                        gl = r_wid & i32(7)
                        gl_cnt = (gl + i32(1)) * i32(ROUTER_CNT_STRIDE)
                        exp_gl = (expected - i32(1) - gl) // i32(8) + i32(1)
                        act_gl = fx.min(expected, i32(8))
                        seen_gl = bufs.moe_router_cnt.atomic_add(gl_cnt, i32(1))
                        if seen_gl == exp_gl - i32(1):
                            bufs.moe_router_cnt.store(gl_cnt, i32(0))
                            seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                            if seen_tl == act_gl - i32(1):
                                bufs.moe_router_cnt.store(i32(0), i32(0))
                                win_l = i32(1)
                    else:
                        seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                        if seen_tl == expected - i32(1):
                            bufs.moe_router_cnt.store(i32(0), i32(0))
                            win_l = i32(1)
                if _rfl_i32(win_l) != i32(0):
                    fx.memory_fence(
                        syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire
                    )
                    _route_row_ep_wave(ctx, rt, pages, bufs, site, i32(0), wave, lane)
                    if fx.const_expr(sig_iod):
                        rtm.wait_stores()
                        if lane == i32(0):
                            IodFlags(
                                rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4
                            ).store(i32(0), tag1)
            return
        if (lane == i32(0)) & (raw_row0 < i32(E)):
            bufs.moe_logits.store(row0, val0)
        rtm.wait_stores()
        fx.barrier()
        if wave == i32(0):
            win_l = i32(0)
            if lane == i32(0):
                if fx.const_expr(use_tree):
                    gl = r_wid & i32(7)
                    gl_cnt = (gl + i32(1)) * i32(ROUTER_CNT_STRIDE)
                    exp_gl = (expected - i32(1) - gl) // i32(8) + i32(1)
                    act_gl = fx.min(expected, i32(8))
                    seen_gl = bufs.moe_router_cnt.atomic_add(gl_cnt, i32(1))
                    if seen_gl == exp_gl - i32(1):
                        bufs.moe_router_cnt.store(gl_cnt, i32(0))
                        seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                        if seen_tl == act_gl - i32(1):
                            bufs.moe_router_cnt.store(i32(0), i32(0))
                            win_l = i32(1)
                else:
                    seen_tl = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                    if seen_tl == expected - i32(1):
                        bufs.moe_router_cnt.store(i32(0), i32(0))
                        win_l = i32(1)
            if _rfl_i32(win_l) != i32(0):
                fx.memory_fence(
                    syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire
                )
                _route_row_ep_wave(ctx, rt, pages, bufs, site, i32(0), wave, lane)
                if fx.const_expr(sig_iod):
                    rtm.wait_stores()
                    if lane == i32(0):
                        IodFlags(rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4).store(
                            i32(0), tag1
                        )
        return

    x_loads = gemv.stage_load(ctx.tid, bufs.moe_x, i32(0), B * H)
    fx.rocdl.sched_barrier(0)
    x_offs = [i32(b * H) for b in range(B)]
    gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, B * H)
    fx.barrier()
    _store_router_row_b(
        lane,
        raw_row0,
        row0,
        gemv.finish(preloaded, pages.moe_xs, x_offs)[0],
        bufs,
        E,
        B,
        plan.padded,
    )
    rtm.wait_stores()
    fx.barrier()
    if ctx.tid == i32(0):
        win_b = i32(0)
        if fx.const_expr(use_tree):
            gb = r_wid & i32(7)
            gb_cnt = (gb + i32(1)) * i32(ROUTER_CNT_STRIDE)
            exp_gb = (expected - i32(1) - gb) // i32(8) + i32(1)
            act_gb = fx.min(expected, i32(8))
            seen_gb = bufs.moe_router_cnt.atomic_add(gb_cnt, i32(1))
            if seen_gb == exp_gb - i32(1):
                bufs.moe_router_cnt.store(gb_cnt, i32(0))
                seen_tb = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
                if seen_tb == act_gb - i32(1):
                    bufs.moe_router_cnt.store(i32(0), i32(0))
                    win_b = i32(1)
        else:
            seen_tb = bufs.moe_router_cnt.atomic_add(i32(0), i32(1))
            if seen_tb == expected - i32(1):
                bufs.moe_router_cnt.store(i32(0), i32(0))
                win_b = i32(1)
        pages.moe_route_lds[i32(0)] = win_b
    fx.barrier()
    is_win = pages.moe_route_lds[i32(0)]
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
    if (is_win != i32(0)) & (wave < i32(B)):
        _route_row_ep_wave(ctx, rt, pages, bufs, site, wave, wave, lane)
        if fx.const_expr(sig_iod):
            rtm.wait_stores()
            if lane == i32(0):
                IodFlags(rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4).store(
                    wave * i32(4), tag1
                )


@flyc.jit
def moe_router_ep(
    ctx, rt, pages, bufs, *, site, step, preloaded=None, preloaded_from: int = 0
):
    """Single-phase EP-filtered router: active-CTA wave-owned BF16 GEMV at ``B <= 4``
    (zero MXFP8 quant, 1 single arrival across ``ceil(E/4)`` active CTAs, inline per-wave
    top-K + EP filter, 1 IOD signal) or tiled Split-K at ``B > 4`` + internal IOD join +
    FP32 sigmoid/bias global top-k + unbiased renorm + local EP filter + optional
    ``INK_IOD_ROUTE_READY_BASE`` signaling."""
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    has_fold = hasattr(bufs, "moe_router_cnt") and hasattr(bufs, "moe_logits")
    gemv_mode = use_gemv(B) and has_fold
    sig_iod = rt.ink_signal_route_iod and rtm.IOD_SYNC and B <= 32
    if fx.const_expr(gemv_mode):
        _router_gemm_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site,
            step,
            True,
            sig_iod,
            preloaded,
            preloaded_from,
        )
        return
    plan = (
        router_plan(E, H)
        if has_fold
        else router_plan(E, H, max_units=MAX_IOD_ROUTER_UNITS)
    )
    poll_count = plan.groups if has_fold else plan.units
    tag0 = iod.iod_step_pos_tag(step, site, sub_id=0)
    tag1 = iod.iod_step_pos_tag(step, site, sub_id=1) if sig_iod else i32(0)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    fast_wave_route = has_fold and (E <= 512)
    can_overlap_quant = has_fold and (plan.units + B <= MAX_ROUTER_UNITS)
    if fx.const_expr(can_overlap_quant):
        if ctx.workers >= i32(plan.units + B):
            if ctx.worker < i32(plan.units):
                _router_gemm_impl(ctx, rt, pages, bufs, site, step, True)
            elif ctx.worker < i32(plan.units + B):
                row = ctx.worker - i32(plan.units)
                quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
                rtm.wait_stores()
                iod.poll_iod_range(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_ROUTE_READY_BASE + 1,
                    poll_count,
                    4,
                    tag0,
                )
                if fx.const_expr(fast_wave_route):
                    if wave == i32(0):
                        _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane)
                        if fx.const_expr(sig_iod):
                            rtm.wait_stores()
                            if lane == i32(0):
                                IodFlags(
                                    rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4
                                ).store(row * i32(4), tag1)
                else:
                    _route_row_ep(ctx, rt, pages, bufs, site, row, False, 1)
                    if fx.const_expr(sig_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_ROUTE_READY_BASE,
                            B * 4,
                            row * i32(4),
                            tag1,
                            ctx.tid,
                        )
        else:
            _router_gemm_impl(ctx, rt, pages, bufs, site, step, True)
            for row in range(ctx.worker, i32(B), ctx.workers):
                quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
            if ctx.worker < i32(B):
                iod.poll_iod_range(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_ROUTE_READY_BASE + 1,
                    poll_count,
                    4,
                    tag0,
                )
            for row in range(ctx.worker, i32(B), ctx.workers):
                if fx.const_expr(fast_wave_route):
                    if wave == i32(0):
                        _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane)
                    fx.barrier()
                    if fx.const_expr(sig_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_ROUTE_READY_BASE,
                            B * 4,
                            row * i32(4),
                            tag1,
                            ctx.tid,
                        )
                else:
                    _route_row_ep(ctx, rt, pages, bufs, site, row, not has_fold, 1)
                    if fx.const_expr(sig_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_ROUTE_READY_BASE,
                            B * 4,
                            row * i32(4),
                            tag1,
                            ctx.tid,
                        )
    else:
        _router_gemm_impl(ctx, rt, pages, bufs, site, step, True)
        for row in range(ctx.worker, i32(B), ctx.workers):
            quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
        if ctx.worker < i32(B):
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_ROUTE_READY_BASE + 1,
                poll_count,
                4,
                tag0,
            )
        for row in range(ctx.worker, i32(B), ctx.workers):
            if fx.const_expr(fast_wave_route):
                if wave == i32(0):
                    _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane)
                fx.barrier()
                if fx.const_expr(sig_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_ROUTE_READY_BASE,
                        B * 4,
                        row * i32(4),
                        tag1,
                        ctx.tid,
                    )
            else:
                _route_row_ep(ctx, rt, pages, bufs, site, row, not has_fold, 1)
                if fx.const_expr(sig_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_ROUTE_READY_BASE,
                        B * 4,
                        row * i32(4),
                        tag1,
                        ctx.tid,
                    )


# ---------------------------------------------------------------------------
# Local active expert worklist in LDS (shared by moe_up and moe_down)
# ---------------------------------------------------------------------------


@flyc.jit
def _build_local_lists(ctx, pages, bufs, batch: int, local_experts: int, top_k: int):
    """Load compact ``moe_route`` into LDS and group local active assignments by ``e_local``
    into 16-token chunks ``(e_local, list_start, token_count)``. Returns ``total_chunks``."""
    tid = ctx.tid
    P = batch * top_k
    W = mask_words(batch)
    per_e = -(-local_experts // THREADS)
    for p in range(tid, i32(P), i32(THREADS)):
        pages.moe_ids[p] = bufs.moe_route.load(i32(batch) + p)
        pages.moe_wts[p] = bufs.moe_route.load(i32(batch + P) + p).bitcast(fx.Float32)
    for i in range(tid, i32(local_experts * W), i32(THREADS)):
        pages.moe_emask[i] = i32(0)
    fx.barrier()
    for p in range(tid, i32(P), i32(THREADS)):
        e_bit = pages.moe_ids[p]
        if e_bit >= i32(0):
            b_bit = p // i32(top_k)
            fx.atomic_or(
                pages.moe_emask.ptr + e_bit * i32(W) + b_bit // i32(32),
                i32(1) << (b_bit % i32(32)),
                syncscope="workgroup",
            )
    fx.barrier()
    counts = []
    chunks = []
    for h in fx.range_constexpr(per_e):
        e_cnt = i32(h * THREADS) + tid
        valid = e_cnt < i32(local_experts)
        safe = valid.select(e_cnt, i32(0))
        cnt = i32(0)
        for w in fx.range_constexpr(W):
            cnt = cnt + i32(fly_math.ctpop(pages.moe_emask[safe * i32(W) + i32(w)]))
        cnt = valid.select(cnt, i32(0))
        counts.append(cnt)
        chunks.append((cnt + i32(EXPERT_TOKENS - 1)) // i32(EXPERT_TOKENS))
    sum_chunks = chunks[0]
    sum_counts = counts[0]
    for h in fx.range_constexpr(1, per_e):
        sum_chunks = sum_chunks + chunks[h]
        sum_counts = sum_counts + counts[h]
    first_chunk, first_pick, total_chunks = select.scan2(
        tid, pages.moe_scan.ptr, sum_chunks, sum_counts
    )
    cur_chunk = first_chunk
    cur_pick = first_pick
    for h in fx.range_constexpr(per_e):
        e_out = i32(h * THREADS) + tid
        for j in range(i32(0), chunks[h], i32(1)):
            at_item = (cur_chunk + j) * i32(ITEM_WORDS)
            pages.moe_items[at_item] = e_out
            pages.moe_items[at_item + i32(1)] = cur_pick + j * i32(EXPERT_TOKENS)
            pages.moe_items[at_item + i32(2)] = fx.min(
                counts[h] - j * i32(EXPERT_TOKENS), i32(EXPERT_TOKENS)
            )
        if e_out < i32(local_experts):
            pages.moe_emask[i32(local_experts * W) + e_out] = cur_pick
        cur_chunk = cur_chunk + chunks[h]
        cur_pick = cur_pick + counts[h]
    if tid == i32(0):
        pages.moe_items[
            i32(ITEM_WORDS * max_local_items(local_experts, batch, top_k))
        ] = total_chunks
    fx.barrier()
    for p in range(tid, i32(P), i32(THREADS)):
        e_place = pages.moe_ids[p]
        if e_place >= i32(0):
            b_place = p // i32(top_k)
            rank = i32(0)
            for w in fx.range_constexpr(W):
                mask = pages.moe_emask[e_place * i32(W) + i32(w)]
                below = (b_place // i32(32) > i32(w)).select(
                    mask,
                    (b_place // i32(32) == i32(w)).select(
                        mask & ((i32(1) << (b_place % i32(32))) - i32(1)), i32(0)
                    ),
                )
                rank = rank + i32(fly_math.ctpop(below))
            pages.moe_elist[
                pages.moe_emask[i32(local_experts * W) + e_place] + rank
            ] = p
    fx.barrier()
    return total_chunks


def _item(pages, idx):
    at = idx * i32(ITEM_WORDS)
    return (
        pages.moe_items[at],
        pages.moe_items[at + i32(1)],
        pages.moe_items[at + i32(2)],
    )


# ---------------------------------------------------------------------------
# Sliced MXFP8 activation gather & MX weight issue helpers (shared by split-K up/down)
# ---------------------------------------------------------------------------


@flyc.jit
def _gather_x8_slice_lds_live(
    base,
    rows,
    src_row_bytes: int,
    chunk_start,
    slice_chunks: int,
    page,
    tid,
    live_rows,
):
    src_slice_vecs = slice_chunks * (tiled.MX_ROW // 8)
    dst_row_vecs = tiled.mx_row_stride(slice_chunks) // 8
    global_ptr, shared_ptr = (
        ir.Type.parse("!llvm.ptr<1>"),
        ir.Type.parse("!llvm.ptr<3>"),
    )
    wave = tid // i32(LANES)
    lds = i32(fx.ptrtoint(page.ptr))
    chunk_vec_off = chunk_start * i32(tiled.MX_ROW // 8)
    n_clamped = fx.min(fx.max(_rfl_i32(live_rows), i32(1)), i32(tiled.TILE))
    total_live = n_clamped * i32(dst_row_vecs)
    iters = (total_live + i32(THREADS - 1)) // i32(THREADS)
    ownership = fx.make_layout((tiled.TILE, dst_row_vecs), (dst_row_vecs, 1))
    for r in range(i32(0), iters, i32(1)):
        transaction = tid + r * i32(THREADS)
        tx = fx.min(transaction, total_live - i32(1))
        token, vector = fx.idx2crd(tx, ownership).unpack()
        src_vec = (
            fx.min(vector, i32(src_slice_vecs - 1))
            if dst_row_vecs > src_slice_vecs
            else vector
        )
        address = (
            base
            + fx.Int64(rows(token)) * fx.Int64(src_row_bytes)
            + fx.Int64(chunk_vec_off + src_vec) * fx.Int64(16)
        )
        dst = mem.readfirstlane(lds + wave * i32(1024) + r * i32(THREADS * 16))
        fx.rocdl.global_load_async_lds(
            llvm.IntToPtrOp(global_ptr, address.ir_value()).result,
            llvm.IntToPtrOp(shared_ptr, dst.ir_value()).result,
            16,
            0,
            aux=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(mem.CachePolicy.AGENT)
            ),
        )


def _gather_x8_slice_lds(
    base,
    rows,
    src_row_bytes: int,
    chunk_start,
    slice_chunks: int,
    page,
    tid,
    live_rows=None,
):
    """DMA ``live_rows`` (default 16) gathered rows of ``slice_chunks`` contiguous MXFP8 chunks
    starting at ``chunk_start`` into ``page`` with row stride ``2 * tiled.mx_row_stride(slice_chunks)`` bytes."""
    if live_rows is not None:
        _gather_x8_slice_lds_live(
            base, rows, src_row_bytes, chunk_start, slice_chunks, page, tid, live_rows
        )
        return

    src_slice_vecs = slice_chunks * (tiled.MX_ROW // 8)
    dst_row_vecs = tiled.mx_row_stride(slice_chunks) // 8
    global_ptr, shared_ptr = (
        ir.Type.parse("!llvm.ptr<1>"),
        ir.Type.parse("!llvm.ptr<3>"),
    )
    wave = tid // i32(LANES)
    lds = i32(fx.ptrtoint(page.ptr))
    chunk_vec_off = chunk_start * i32(tiled.MX_ROW // 8)

    total = tiled.TILE * dst_row_vecs
    ownership = fx.make_layout((tiled.TILE, dst_row_vecs), (dst_row_vecs, 1))
    for r in range(-(-total // THREADS)):
        transaction = tid + i32(r * THREADS)
        if (r + 1) * THREADS > total:
            transaction = fx.min(transaction, i32(total - 1))
        token, vector = fx.idx2crd(transaction, ownership).unpack()
        src_vec = (
            fx.min(vector, i32(src_slice_vecs - 1))
            if dst_row_vecs > src_slice_vecs
            else vector
        )
        address = (
            base
            + fx.Int64(rows(token)) * fx.Int64(src_row_bytes)
            + fx.Int64(chunk_vec_off + src_vec) * fx.Int64(16)
        )
        dst = mem.readfirstlane(lds + wave * i32(1024) + i32(r * THREADS * 16))
        fx.rocdl.global_load_async_lds(
            llvm.IntToPtrOp(global_ptr, address.ir_value()).result,
            llvm.IntToPtrOp(shared_ptr, dst.ir_value()).result,
            16,
            0,
            aux=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(mem.CachePolicy.AGENT)
            ),
        )


def _issue_mx4_runtime(
    weights: tiled.Mxfp4ShuffledMx, matrix, row, chunk_i, group, mask=None
):
    """Runtime-chunk variant of ``tiled.Mxfp4ShuffledMx.issue`` when ``per`` is odd or masked."""
    row = (row < i32(weights.rows)).select(row, i32(weights.rows - 1))
    if weights.half:
        up = row >= i32(weights.half)
        j = up.select(row - i32(weights.half), row)
        row = (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
    q = chunk_i * i32(tiled.SLICES) + group
    at = (
        (row >> i32(4)) * i32(tiled.TILE * weights.cols // 2)
        + q * i32(256)
        + (row & i32(15)) * i32(16)
    ) >> i32(2)
    if mask is None:
        data = fx.Vector(mem.load(matrix.data, at, fx.Int32, 4, weights.policy))
    else:
        words = weights.stored * weights.cols // 8
        data = fx.Vector(
            mem.load(
                matrix.data,
                mask.select(at, i32(words)),
                fx.Int32,
                4,
                weights.policy,
                extent=words,
            )
        )
    pair = chunk_i >> i32(1)
    s_at = (
        ((row >> i32(5)) * i32(weights.groups8 // 8) + pair) * i32(64)
        + group * i32(tiled.TILE)
        + (row & i32(15))
    )
    if mask is None:
        dword = mem.load(matrix.scale, s_at, fx.Int32, 1, weights.policy)
    else:
        dwords = weights.stored * weights.groups8 // 4
        dword = mem.load(
            matrix.scale,
            mask.select(s_at, i32(dwords)),
            fx.Int32,
            1,
            weights.policy,
            extent=dwords,
        )
    shift = ((row >> i32(4)) & i32(1)) * i32(8) + (chunk_i & i32(1)) * i32(16)
    return [data, dword, shift]


def _make_slice_issuer(
    weights, matrix, rows, masks, k_split, per: int, group, use_mxfp8: bool
):
    """Build ``issue(c)`` for K-slice ``[k_split * per, (k_split + 1) * per)`` preserving
    two-chunk ``e8m0_shuffle`` scale-dword reuse whenever ``per`` is even and unmasked."""
    if per % 2 == 0 and all(m is None for m in masks):
        data_shift = fx.Int64(k_split) * fx.Int64(per * (2048 if use_mxfp8 else 1024))
        scale_shift = fx.Int64(k_split) * fx.Int64((per // 2) * 256)
        shifted = type(matrix)(matrix.data + data_shift, matrix.scale + scale_shift)

        def issue_shifted(c: int):
            return [weights.issue(shifted, r, c, group, None) for r in rows]

        return issue_shifted

    k0 = k_split * i32(per)

    def issue_runtime(c: int):
        chunk_i = k0 + i32(c)
        if use_mxfp8:
            return [
                weights.issue(matrix, r, chunk_i, group, m) for r, m in zip(rows, masks)
            ]
        return [
            _issue_mx4_runtime(weights, matrix, r, chunk_i, group, m)
            for r, m in zip(rows, masks)
        ]

    return issue_runtime


def _sum_up_partials(
    part_buf, slot_base, split_stride: int, branch_stride: int, j, col4, splits: int
):
    """Sum ``splits`` FP32 gate and up partials for ``(j, col4..col4+3)`` in split order."""
    gate_loads = [
        part_buf.vload(
            slot_base + i32(sp * split_stride) + j * i32(tiled.ROWS) + col4, 4
        )
        for sp in range(splits)
    ]
    up_loads = [
        part_buf.vload(
            slot_base
            + i32(sp * split_stride + branch_stride)
            + j * i32(tiled.ROWS)
            + col4,
            4,
        )
        for sp in range(splits)
    ]
    g_sum = [gate_loads[0][e] for e in range(4)]
    u_sum = [up_loads[0][e] for e in range(4)]
    for sp in range(1, splits):
        g_sum = [g_sum[e] + gate_loads[sp][e] for e in range(4)]
        u_sum = [u_sum[e] + up_loads[sp][e] for e in range(4)]
    return g_sum, u_sum


def _sum_down_partials(
    part_buf, group, splits: int, batch: int, tok, col, slot_stride: int | None = None
):
    """Sum ``splits`` FP32 down partials for ``(group, tok, col..col+3)`` in split order."""
    stride = splits if slot_stride is None else slot_stride
    loads = [
        part_buf.vload(
            (group * i32(stride) + i32(sp)) * i32(batch * tiled.ROWS)
            + tok * i32(tiled.ROWS)
            + col,
            4,
        )
        for sp in range(splits)
    ]
    total = [loads[0][e] for e in range(4)]
    for sp in range(1, splits):
        total = [total[e] + loads[sp][e] for e in range(4)]
    return total


# ---------------------------------------------------------------------------
# moe_up: MXFP4 (A8W4) / MXFP8 (A8W8) gate+up + Situv2 + MXFP8 quantization
# ---------------------------------------------------------------------------


def _situ(gate, up, gate_cap: float, up_cap: float):
    if gate_cap == 4.0 and up_cap == 25.0:
        return act.situ(gate, up)
    g = f32(gate_cap) * act.tanh(gate * f32(1.0 / gate_cap)) * act.sigmoid(gate)
    u = f32(up_cap) * act.tanh(up * f32(1.0 / up_cap))
    return g * u


def _make_up_weights(rt, site, use_mxfp8: bool):
    I = rt.ink_inter
    H = rt.ink_hidden
    pad = (
        getattr(rt, "ink_fp8_gate_up_pad", rt.ink_gate_up_pad)
        if use_mxfp8
        else getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    )
    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    if use_mxfp8:
        return Mxfp8ShuffledMx(
            w13, w13s, 2 * I, H, policy=mem.CachePolicy.NT, gate_up=pad
        )
    return tiled.Mxfp4ShuffledMx(
        w13, w13s, 2 * I, H, policy=mem.CachePolicy.NT, gate_up=pad
    )


@flyc.jit
def _quantize_act_lds_to_act8(tid, pages, bufs, start, n, group, inter: int):
    """Quantize staged ``[n, 64]`` FP32 post-Situv2 values in ``pages.moe_act_lds`` into ``bufs.moe_act8``."""
    act8_stride = x8_row_bf16(inter)
    k_chunk = group // i32(2)
    half_in_chunk = group % i32(2)
    # Waves 0 and 1 (tid 0..127) quantize 16 tokens x 8 vectors of 8 FP32 (wave-uniform branch).
    if tid < i32(128):
        tok_j = tid // i32(8)
        col8 = tid % i32(8)
        safe_j = (tok_j < n).select(tok_j, i32(0))
        vals = [
            pages.moe_act_lds[safe_j * i32(tiled.ROWS) + col8 * i32(8) + i32(e)]
            for e in range(8)
        ]
        words, code = mx.mxfp8_lanes(vals)
        if tok_j < n:
            a = pages.moe_elist[start + tok_j]
            base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
            col_in_chunk = half_in_chunk * i32(8) + col8
            bufs.moe_act8.vstore(
                base + col_in_chunk * i32(4),
                fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16),
                4,
            )
            if (col8 % i32(4)) == i32(0):
                bufs.moe_act8.vstore(
                    base + i32(tiled.CHUNK // 2) + (col_in_chunk // i32(4)) * i32(2),
                    fx.Vector.from_elements([code], fx.Int32).bitcast(fx.BFloat16),
                    2,
                )
    if fx.const_expr(inter % tiled.CHUNK != 0):
        # Zero the unused upper half of a ragged last 128-col K chunk (e.g. I = 576).
        row_groups = -(-inter // tiled.ROWS)
        if (group == i32(row_groups - 1)) & (tid >= i32(128)):
            tok_j = (tid - i32(128)) // i32(8)
            col8 = (tid - i32(128)) % i32(8)
            if tok_j < n:
                a = pages.moe_elist[start + tok_j]
                base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
                col_in_chunk = i32(8) + col8
                zero4 = fx.Vector.from_elements([i32(0), i32(0)], fx.Int32).bitcast(
                    fx.BFloat16
                )
                bufs.moe_act8.vstore(base + col_in_chunk * i32(4), zero4, 4)
                if (col8 % i32(4)) == i32(0):
                    zero2 = fx.Vector.from_elements([i32(0)], fx.Int32).bitcast(
                        fx.BFloat16
                    )
                    bufs.moe_act8.vstore(
                        base
                        + i32(tiled.CHUNK // 2)
                        + (col_in_chunk // i32(4)) * i32(2),
                        zero2,
                        2,
                    )
    fx.barrier()


@flyc.jit
def _up_unit_mx(ctx, rt, pages, bufs, gemm, weights, matrix, start, n, group):
    """Compute 64 gate + 64 up rows of one local active expert chunk, apply Situv2,
    and write MXFP8 intermediate rows directly into ``bufs.moe_act8``."""
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
    gate_row = first + j
    rows = [gate_row, gate_row + i32(I)]
    ragged = I % tiled.ROWS != 0
    masks = [first < i32(I) if ragged else None] * 2

    def issue(k):
        return [
            weights.issue(matrix, r, k, gemm.group, mask)
            for r, mask in zip(rows, masks)
        ]

    source_row = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))] // i32(K)
    mem.gather_rows_lds(
        bufs.moe_x8.address(i32(0)), source_row, x8_row_bytes(H), pages.moe_xs, tid
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    pending = [issue(k) for k in range(min(UP_DEPTH - 1, chunks))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()] for _ in rows]]

    def compute(k, loaded):
        acc[0] = gemm.multiply_resident(k, chunks, loaded, acc[0], weights)

    pipelined(
        chunks,
        UP_DEPTH,
        lambda k: pending[k] if k < len(pending) else issue(k),
        compute,
    )
    fx.barrier()

    # Stage 64 post-Situv2 FP32 values per token in LDS so 4 adjacent lanes own each 32-elem MXFP8 group.
    gate_v = acc[0][0][0]
    up_v = acc[0][1][0]
    r0 = first + quad * i32(4)
    if j < n:
        for e in fx.range_constexpr(4):
            col64 = wave * i32(tiled.TILE) + quad * i32(4) + i32(e)
            val = _situ(gate_v[e], up_v[e], gate_cap, up_cap)
            if fx.const_expr(ragged):
                val = (r0 + i32(e) < i32(I)).select(val, f32(0.0))
            pages.moe_act_lds[j * i32(tiled.ROWS) + col64] = val
    fx.barrier()
    _quantize_act_lds_to_act8(tid, pages, bufs, start, n, group, I)


@flyc.jit
def _up_unit_mx_split(
    ctx,
    rt,
    pages,
    bufs,
    gemm,
    weights,
    matrix,
    item_idx,
    start,
    n,
    group,
    k_split,
    up_splits: int,
    use_mxfp8: bool,
):
    """Split-K ``moe_up`` unit: compute K-slice ``[k_split * per, (k_split + 1) * per)`` of
    64 gate + 64 up rows, store FP32 partials into ``moe_up_part``, and have the atomic last
    arriver fold all ``up_splits`` partials, apply Situv2, and quantize into ``moe_act8``."""
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    per = chunks // up_splits
    row_groups = -(-I // tiled.ROWS)
    tok_cap = min(B, EXPERT_TOKENS)
    branch_stride = tok_cap * tiled.ROWS
    split_stride = 2 * branch_stride
    slot_stride = up_splits * split_stride
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
    gate_row = first + j
    rows = [gate_row, gate_row + i32(I)]
    ragged = I % tiled.ROWS != 0
    masks = [first < i32(I) if ragged else None] * 2

    issue = _make_slice_issuer(
        weights, matrix, rows, masks, k_split, per, gemm.group, use_mxfp8
    )
    source_row = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))] // i32(K)
    _gather_x8_slice_lds(
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        k_split * i32(per),
        per,
        pages.moe_xs,
        tid,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    pending = [issue(c) for c in range(min(UP_DEPTH - 1, per))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()] for _ in rows]]

    def compute(c, loaded):
        acc[0] = gemm.multiply_resident(c, per, loaded, acc[0], weights)

    pipelined(
        per, UP_DEPTH, lambda c: pending[c] if c < len(pending) else issue(c), compute
    )
    fx.barrier()

    slot = item_idx * i32(row_groups) + group
    part_base = slot * i32(slot_stride) + k_split * i32(split_stride)
    col4 = wave * i32(tiled.TILE) + quad * i32(4)
    if j < n:
        bufs.moe_up_part.vstore(part_base + j * i32(tiled.ROWS) + col4, acc[0][0][0], 4)
        bufs.moe_up_part.vstore(
            part_base + i32(branch_stride) + j * i32(tiled.ROWS) + col4, acc[0][1][0], 4
        )

    seen = tiled.arrive(ctx, pages.moe_scan, bufs.moe_up_cnt, slot)
    if seen == i32(up_splits - 1):
        if tid == i32(0):
            bufs.moe_up_cnt.store(slot, i32(0))
        if j < n:
            slot_base = slot * i32(slot_stride)
            g_sum, u_sum = _sum_up_partials(
                bufs.moe_up_part,
                slot_base,
                split_stride,
                branch_stride,
                j,
                col4,
                up_splits,
            )
            r0 = first + quad * i32(4)
            for e in fx.range_constexpr(4):
                val = _situ(g_sum[e], u_sum[e], gate_cap, up_cap)
                if fx.const_expr(ragged):
                    val = (r0 + i32(e) < i32(I)).select(val, f32(0.0))
                pages.moe_act_lds[j * i32(tiled.ROWS) + col4 + i32(e)] = val
        fx.barrier()
        _quantize_act_lds_to_act8(tid, pages, bufs, start, n, group, I)


@flyc.jit
def _run_moe_up_gemv(
    ctx, rt, pages, bufs, *, site, step, use_mxfp8: bool, wait_route_iod: bool = False
):
    """Zero-atomic branch-split wave-owned GEMV ``moe_up`` for ``B <= GEMV_MAX_BATCH``.

    Each wave pair ``(2p, 2p + 1)`` inside a CTA owns 8 consecutive intermediate rows
    (100% 128B coalesced ``NT`` 1 KiB wave-loads, ``depth = 8``): even wave computes GATE,
    odd wave computes UP, exchanges 8 FP32 values via 32 B of LDS, applies ``_situ`` in
    registers, and writes BF16 directly into ``bufs.moe_act8``. Zero Split-K partials,
    zero global atomics, zero ``moe_x8``/``moe_act8`` MXFP8 quantization.
    """
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    pad = (
        getattr(rt, "ink_fp8_gate_up_pad", rt.ink_gate_up_pad)
        if use_mxfp8
        else getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    )

    src_x = bufs.moe_x if hasattr(bufs, "moe_x") else bufs.moe_x8
    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC and B <= 32):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
        )

    per_unit = GEMV_UP_PER_UNIT
    depth = (6 if B == 1 else GEMV_UP_DEPTH_FP8) if use_mxfp8 else GEMV_UP_DEPTH_FP4
    pre_depth = 4 if use_mxfp8 else 6
    w_policy = mem.CachePolicy.NT
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    pair_id = wave >> i32(1)
    branch = wave & i32(1)
    g_pair = pair_id * ctx.workers + ctx.xcd_worker
    total_pairs = ctx.workers * i32(2)
    row_units = I // per_unit

    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    reader = ShuffledMxGemv(
        w13, w13s, 2 * I, H, use_mxfp8=use_mxfp8, policy=w_policy, gate_up=pad
    )

    if fx.const_expr(B == 1):
        # Issue moe_x staging (9 KiB) AND moe_route[0..3] in parallel on cycle 0, then prefetch first unit!
        x_loads = gemv.stage_load(tid, src_x, i32(0), H)
        if fx.const_expr(K >= 3):
            r_head = bufs.moe_route.vload(i32(0), 4)
            num_items = _rfl_i32(r_head[0])
            e_first = _rfl_i32(r_head[1])
        else:
            num_items = _rfl_i32(bufs.moe_route.load(i32(0)))
            e_first = _rfl_i32(bufs.moe_route.load(i32(1)))
        fx.rocdl.sched_barrier(0)
        total_units = num_items * i32(row_units)
        if num_items <= i32(1):
            has_any = num_items > i32(0)
            first_active = g_pair < total_units
            u0 = first_active.select(g_pair, i32(0))
            r0 = _rfl_i32((u0 % i32(row_units)) * i32(per_unit))
            e0 = has_any.select(e_first, i32(0))
            fr0 = _rfl_i32(branch * i32(I) + r0)
            eff_lane0 = first_active.select(lane, i32(0))
            cur0 = reader.cursor(reader.matrix(e0), fr0, eff_lane0, per_unit)
            pre0 = reader.issue_initial((cur0,), per_unit, depth=min(pre_depth, depth))
            gemv.stage_write(tid, pages.moe_xs, i32(0), x_loads, H)
            fx.barrier()

            for rnd in range(i32(0), total_units, total_pairs):
                unit = rnd + g_pair
                active = unit < total_units
                if rnd > i32(0):
                    fx.barrier()
                val = f32(0.0)
                out_row = i32(0)
                if active:
                    out_row = _rfl_i32((unit % i32(row_units)) * i32(per_unit))
                    if rnd == i32(0):
                        (d0,) = reader.dot_cursors(
                            (cur0,),
                            per_unit,
                            pages.moe_xs,
                            [i32(0)],
                            depth=depth,
                            prefetched=pre0,
                        )
                        val = d0[0]
                    else:
                        fr = _rfl_i32(branch * i32(I) + out_row)
                        cur = reader.cursor(reader.matrix(e_first), fr, lane, per_unit)
                        (d1,) = reader.dot_cursors(
                            (cur,), per_unit, pages.moe_xs, [i32(0)], depth=depth
                        )
                        val = d1[0]
                    if (branch == i32(1)) & (lane < i32(per_unit)):
                        pages.moe_act_lds[pair_id * i32(per_unit) + lane] = val
                fx.barrier()
                if active & (branch == i32(0)) & (lane < i32(per_unit)):
                    up_v = pages.moe_act_lds[pair_id * i32(per_unit) + lane]
                    bufs.moe_act8.store(
                        out_row + lane, _situ(val, up_v, gate_cap, up_cap)
                    )
        else:
            # 1-wave fused gate+up across all 1024 waves: cuts rounds in half for k >= 2, halves
            # LDS activation reads, and eliminates per-round gate/up exchange barriers.
            fused_depth = 4
            wave_id = wave * ctx.workers + ctx.xcd_worker
            total_waves = ctx.workers * i32(WAVES)
            first_act = wave_id < total_units
            u0_f = first_act.select(wave_id, i32(0))
            it0_f = _rfl_i32(u0_f // i32(row_units))
            r0_f = _rfl_i32((u0_f % i32(row_units)) * i32(per_unit))
            e0_f = (it0_f == i32(0)).select(
                e_first, _rfl_i32(bufs.moe_route.load(i32(1) + it0_f))
            )
            mat0_f = reader.matrix(e0_f)
            eff_lf = first_act.select(lane, i32(0))
            cur_g0 = reader.cursor(mat0_f, r0_f, eff_lf, per_unit)
            cur_u0 = reader.cursor(mat0_f, r0_f + i32(I), eff_lf, per_unit)
            pre0_f = reader.issue_initial(
                (cur_g0, cur_u0), per_unit, depth=min(3, fused_depth)
            )
            gemv.stage_write(tid, pages.moe_xs, i32(0), x_loads, H)
            fx.barrier()

            if first_act:
                dg0, du0 = reader.dot_cursors(
                    (cur_g0, cur_u0),
                    per_unit,
                    pages.moe_xs,
                    [i32(0)],
                    depth=fused_depth,
                    prefetched=pre0_f,
                )
                if lane < i32(per_unit):
                    bufs.moe_act8.store(
                        it0_f * i32(I) + r0_f + lane,
                        _situ(dg0[0], du0[0], gate_cap, up_cap),
                    )
            for unit in range(wave_id + total_waves, total_units, total_waves):
                a_item = _rfl_i32(unit // i32(row_units))
                out_row = _rfl_i32((unit % i32(row_units)) * i32(per_unit))
                e_loc = _rfl_i32(bufs.moe_route.load(i32(1) + a_item))
                mat_f = reader.matrix(e_loc)
                cur_g = reader.cursor(mat_f, out_row, lane, per_unit)
                cur_u = reader.cursor(mat_f, out_row + i32(I), lane, per_unit)
                dg, du = reader.dot_cursors(
                    (cur_g, cur_u), per_unit, pages.moe_xs, [i32(0)], depth=fused_depth
                )
                if lane < i32(per_unit):
                    bufs.moe_act8.store(
                        a_item * i32(I) + out_row + lane,
                        _situ(dg[0], du[0], gate_cap, up_cap),
                    )
        return

    # B in 2..4: stage B * H BF16 once into pages.moe_xs.
    x_loads_b = gemv.stage_load(tid, src_x, i32(0), B * H)
    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))
    gemv.stage_write(tid, pages.moe_xs, i32(0), x_loads_b, B * H)
    fx.barrier()
    total_units = num_items * i32(row_units)

    if num_items <= i32(1):
        for rnd in range(i32(0), total_units, total_pairs):
            unit = rnd + g_pair
            active = unit < total_units
            if rnd > i32(0):
                fx.barrier()
            v0 = f32(0.0)
            v1 = f32(0.0)
            v2 = f32(0.0)
            v3 = f32(0.0)
            start_u = i32(0)
            n_u = i32(0)
            out_row = i32(0)
            if active:
                it_u = _rfl_i32(unit // i32(row_units))
                out_row = _rfl_i32((unit % i32(row_units)) * i32(per_unit))
                e_loc, start_u, n_u = _item(pages, it_u)
                e_loc = _rfl_i32(e_loc)
                start_u = _rfl_i32(start_u)
                n_u = _rfl_i32(n_u)
                fr = _rfl_i32(branch * i32(I) + out_row)
                cur = reader.cursor(reader.matrix(e_loc), fr, lane, per_unit)
                if n_u == i32(1):
                    tok0 = _rfl_i32(pages.moe_elist[start_u]) // i32(K)
                    (ds,) = reader.dot_cursors(
                        (cur,), per_unit, pages.moe_xs, [tok0 * i32(H)], depth=depth
                    )
                    v0 = ds[0]
                else:
                    x_offs_m = [
                        (
                            _rfl_i32(
                                pages.moe_elist[start_u + fx.min(i32(t), n_u - i32(1))]
                            )
                            // i32(K)
                        )
                        * i32(H)
                        for t in range(B)
                    ]
                    (dm,) = reader.dot_cursors(
                        (cur,), per_unit, pages.moe_xs, x_offs_m, depth=depth
                    )
                    v0 = dm[0]
                    if fx.const_expr(B > 1):
                        v1 = dm[1]
                    if fx.const_expr(B > 2):
                        v2 = dm[2]
                    if fx.const_expr(B > 3):
                        v3 = dm[3]
                if (branch == i32(1)) & (lane < i32(per_unit)):
                    lds_base = pair_id * i32(B * per_unit) + lane
                    pages.moe_act_lds[lds_base] = v0
                    if fx.const_expr(B > 1):
                        pages.moe_act_lds[lds_base + i32(per_unit)] = v1
                    if fx.const_expr(B > 2):
                        pages.moe_act_lds[lds_base + i32(2 * per_unit)] = v2
                    if fx.const_expr(B > 3):
                        pages.moe_act_lds[lds_base + i32(3 * per_unit)] = v3
            fx.barrier()
            if active & (branch == i32(0)) & (lane < i32(per_unit)):
                lds_base = pair_id * i32(B * per_unit) + lane
                vs = (v0, v1, v2, v3)
                for t in fx.range_constexpr(B):
                    if i32(t) < n_u:
                        a_t = _rfl_i32(pages.moe_elist[start_u + i32(t)])
                        up_v = pages.moe_act_lds[lds_base + i32(t * per_unit)]
                        bufs.moe_act8.store(
                            a_t * i32(I) + out_row + lane,
                            _situ(vs[t], up_v, gate_cap, up_cap),
                        )
    else:
        fused_depth = 4
        wave_id = wave * ctx.workers + ctx.xcd_worker
        total_waves = ctx.workers * i32(WAVES)
        for unit in range(wave_id, total_units, total_waves):
            it_u = _rfl_i32(unit // i32(row_units))
            out_row = _rfl_i32((unit % i32(row_units)) * i32(per_unit))
            e_loc, start_u, n_u = _item(pages, it_u)
            e_loc = _rfl_i32(e_loc)
            start_u = _rfl_i32(start_u)
            n_u = _rfl_i32(n_u)
            mat_f = reader.matrix(e_loc)
            cur_g = reader.cursor(mat_f, out_row, lane, per_unit)
            cur_u = reader.cursor(mat_f, out_row + i32(I), lane, per_unit)
            if n_u == i32(1):
                a_s = _rfl_i32(pages.moe_elist[start_u])
                tok0 = a_s // i32(K)
                dg, du = reader.dot_cursors(
                    (cur_g, cur_u),
                    per_unit,
                    pages.moe_xs,
                    [tok0 * i32(H)],
                    depth=fused_depth,
                )
                if lane < i32(per_unit):
                    bufs.moe_act8.store(
                        a_s * i32(I) + out_row + lane,
                        _situ(dg[0], du[0], gate_cap, up_cap),
                    )
            else:
                x_offs_m = [
                    (
                        _rfl_i32(
                            pages.moe_elist[start_u + fx.min(i32(t), n_u - i32(1))]
                        )
                        // i32(K)
                    )
                    * i32(H)
                    for t in range(B)
                ]
                dg, du = reader.dot_cursors(
                    (cur_g, cur_u), per_unit, pages.moe_xs, x_offs_m, depth=fused_depth
                )
                if lane < i32(per_unit):
                    for t in fx.range_constexpr(B):
                        if i32(t) < n_u:
                            a_t = _rfl_i32(pages.moe_elist[start_u + i32(t)])
                            bufs.moe_act8.store(
                                a_t * i32(I) + out_row + lane,
                                _situ(dg[t], du[t], gate_cap, up_cap),
                            )


@flyc.jit
def _up_unit_mx_32(ctx, rt, pages, bufs, gemm, weights, matrix, start, n, group32):
    """32-row branch-split ``moe_up`` unit (``mtiles=1``: waves 0..1 GATE, waves 2..3 UP).

    Halves work-unit granularity (72 groups/expert @ I=2304 -> cuts tail-wave skew in half),
    halves weight VGPRs per wave (enabling ``UP_DEPTH=6``), uses live-``n`` async DMA for
    ``moe_x8`` (10x less DMA when ``n=1``), and quantizes the exact 1x32 MXFP8 block in 1 wave
    with zero Split-K partials and zero global atomics.
    """
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    is_up = wave >= i32(2)
    w_in_branch = wave & i32(1)
    first = group32 * i32(32) + w_in_branch * i32(tiled.TILE)
    row = first + j + is_up.select(i32(I), i32(0))
    ragged = I % 32 != 0
    mask = (first < i32(I)) if ragged else None

    def issue(k):
        return [weights.issue(matrix, row, k, gemm.group, mask)]

    source_row = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))] // i32(K)
    _gather_x8_slice_lds(
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        i32(0),
        chunks,
        pages.moe_xs,
        tid,
        live_rows=n,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    pending = [issue(k) for k in range(min(UP_DEPTH - 1, chunks))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()]]]

    def compute(k, loaded):
        acc[0] = gemm.multiply_resident(k, chunks, loaded, acc[0], weights)

    pipelined(
        chunks,
        UP_DEPTH,
        lambda k: pending[k] if k < len(pending) else issue(k),
        compute,
    )

    col32 = w_in_branch * i32(tiled.TILE) + quad * i32(4)
    if is_up & (j < n):
        up_v = acc[0][0][0]
        for e in fx.range_constexpr(4):
            pages.moe_act_lds[j * i32(32) + col32 + i32(e)] = up_v[e]
    fx.barrier()
    if (~is_up) & (j < n):
        gate_v = acc[0][0][0]
        r0 = first + quad * i32(4)
        for e in fx.range_constexpr(4):
            up_e = pages.moe_act_lds[j * i32(32) + col32 + i32(e)]
            val = _situ(gate_v[e], up_e, gate_cap, up_cap)
            if fx.const_expr(ragged):
                val = (r0 + i32(e) < i32(I)).select(val, f32(0.0))
            pages.moe_act_lds[j * i32(32) + col32 + i32(e)] = val
    fx.barrier()

    # Wave 0 (64 threads = 16 tokens x 4 lanes of 8 elems) quantizes the exact 1x32 MXFP8 block.
    act8_stride = x8_row_bf16(I)
    k_chunk = group32 // i32(4)
    sub32 = group32 % i32(4)
    if tid < i32(64):
        tok_j = tid // i32(4)
        col8 = tid % i32(4)
        safe_j = (tok_j < n).select(tok_j, i32(0))
        vals = [
            pages.moe_act_lds[safe_j * i32(32) + col8 * i32(8) + i32(e)]
            for e in range(8)
        ]
        words, code = mx.mxfp8_lanes(vals)
        if tok_j < n:
            a = pages.moe_elist[start + tok_j]
            base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
            col_in_chunk = sub32 * i32(4) + col8
            bufs.moe_act8.vstore(
                base + col_in_chunk * i32(4),
                fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16),
                4,
            )
            if col8 == i32(0):
                bufs.moe_act8.vstore(
                    base + i32(tiled.CHUNK // 2) + sub32 * i32(2),
                    fx.Vector.from_elements([code], fx.Int32).bitcast(fx.BFloat16),
                    2,
                )
    if fx.const_expr(I % tiled.CHUNK != 0):
        row_groups32 = -(-I // 32)
        rem_subs = 4 - (row_groups32 % 4)
        if (group32 == i32(row_groups32 - 1)) & (tid >= i32(64)) & (tid < i32(64 + 64)):
            t1 = tid - i32(64)
            tok_j = t1 // i32(4)
            col8 = t1 % i32(4)
            if tok_j < n:
                a = pages.moe_elist[start + tok_j]
                base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
                zero4 = fx.Vector.from_elements([i32(0), i32(0)], fx.Int32).bitcast(
                    fx.BFloat16
                )
                zero2 = fx.Vector.from_elements([i32(0)], fx.Int32).bitcast(fx.BFloat16)
                for rs in fx.range_constexpr(rem_subs):
                    zsub = sub32 + i32(1 + rs)
                    bufs.moe_act8.vstore(
                        base + (zsub * i32(4) + col8) * i32(4), zero4, 4
                    )
                    if col8 == i32(0):
                        bufs.moe_act8.vstore(
                            base + i32(tiled.CHUNK // 2) + zsub * i32(2), zero2, 2
                        )
    fx.barrier()


@flyc.jit
def run_moe_up(
    ctx, rt, pages, bufs, *, site, step, use_mxfp8: bool, wait_route_iod: bool = False
):
    B = rt.ink_rows
    if fx.const_expr(use_gemv(B)):
        _run_moe_up_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            use_mxfp8=use_mxfp8,
            wait_route_iod=wait_route_iod,
        )
        return
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    I = rt.ink_inter
    H = rt.ink_hidden
    up_splits = getattr(rt, "ink_up_k_splits", 1)
    use_split_k = (
        up_splits > 1 and hasattr(bufs, "moe_up_part") and hasattr(bufs, "moe_up_cnt")
    )
    if fx.const_expr((not use_mxfp8) and (not use_split_k) and use_mt2_fp4(H, I, B)):
        mt2_up(
            ctx, rt, pages, bufs, site=site, step=step, wait_route_iod=wait_route_iod
        )
        return
    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC and B <= 32):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
        )
    num_items = _build_local_lists(ctx, pages, bufs, B, E_loc, K)
    weights = _make_up_weights(rt, site, use_mxfp8)
    if fx.const_expr(use_split_k):
        row_groups = -(-I // tiled.ROWS)
        gemm = tiled.Gemm(
            pages.moe_xs, EXPERT_TOKENS, ctx.tid, mtiles=2, resident=True, mx8=True
        )
        units_per_item = row_groups * up_splits
        total_units = num_items * i32(units_per_item)
        for unit in range(ctx.worker, total_units, ctx.workers):
            item_idx = unit // i32(units_per_item)
            rem = unit % i32(units_per_item)
            group = rem // i32(up_splits)
            k_split = rem % i32(up_splits)
            e_loc, start, n = _item(pages, item_idx)
            _up_unit_mx_split(
                ctx,
                rt,
                pages,
                bufs,
                gemm,
                weights,
                weights.matrix(e_loc),
                item_idx,
                start,
                n,
                group,
                k_split,
                up_splits,
                use_mxfp8,
            )
    else:
        row_groups32 = -(-I // 32)
        gemm = tiled.Gemm(
            pages.moe_xs, EXPERT_TOKENS, ctx.tid, mtiles=1, resident=True, mx8=True
        )
        wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
        total_units = num_items * i32(row_groups32)
        for unit in range(wid, total_units, ctx.workers):
            e_loc, start, n = _item(pages, unit // i32(row_groups32))
            group32 = unit % i32(row_groups32)
            _up_unit_mx_32(
                ctx,
                rt,
                pages,
                bufs,
                gemm,
                weights,
                weights.matrix(e_loc),
                start,
                n,
                group32,
            )


@flyc.jit
def moe_up_mxfp4(ctx, rt, pages, bufs, *, site, step):
    """``moe_up`` for MXFP4 layers (L0..39, A8W4 via ``tiled.Mxfp4ShuffledMx``)."""
    run_moe_up(ctx, rt, pages, bufs, site=site, step=step, use_mxfp8=False)


@flyc.jit
def moe_up_mxfp8(ctx, rt, pages, bufs, *, site, step):
    """``moe_up`` for MXFP8 layers (L40..47, A8W8 via ``Mxfp8ShuffledMx``)."""
    run_moe_up(ctx, rt, pages, bufs, site=site, step=step, use_mxfp8=True)


# ---------------------------------------------------------------------------
# moe_down: MXFP4 (A8W4) / MXFP8 (A8W8) down + weighted accumulation into [B, H]
# ---------------------------------------------------------------------------


def _make_down_weights(rt, site, use_mxfp8: bool):
    H = rt.ink_hidden
    I = rt.ink_inter
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    if use_mxfp8:
        return Mxfp8ShuffledMx(w2, w2s, H, I, policy=mem.CachePolicy.NT)
    cols = -(-I // tiled.CHUNK) * tiled.CHUNK
    return tiled.Mxfp4ShuffledMx(w2, w2s, H, cols, policy=mem.CachePolicy.NT)


@flyc.jit
def _down_item_mx(
    ctx, pages, bufs, gemm, weights, matrix, row, start, n, inter: int, top_k: int
):
    """Run one local active expert chunk for a 64-row down group and accumulate weighted output into ``moe_down_acc``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)
    source_act = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))]
    _gather_x8_slice_lds(
        bufs.moe_act8.address(i32(0)),
        source_act,
        x8_row_bytes(inter),
        i32(0),
        chunks_i,
        pages.moe_xs,
        tid,
        live_rows=n,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)

    def issue(k):
        return [weights.issue(matrix, row, k, gemm.group)]

    pending = [issue(k) for k in range(min(DOWN_DEPTH - 1, chunks_i))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()]]]

    def compute(k, loaded):
        acc[0] = gemm.multiply_resident(k, chunks_i, loaded, acc[0], weights)

    pipelined(
        chunks_i,
        DOWN_DEPTH,
        lambda k: pending[k] if k < len(pending) else issue(k),
        compute,
    )
    if j < n:
        a = pages.moe_elist[start + j]
        token = a // i32(top_k)
        wt = pages.moe_wts[a]
        col_base = token * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        for e in fx.range_constexpr(4):
            pages.moe_down_acc[col_base + i32(e)] = (
                pages.moe_down_acc[col_base + i32(e)] + wt * acc[0][0][0][e]
            )
    fx.barrier()


@flyc.jit
def _down_item_mx_slice(
    ctx,
    pages,
    bufs,
    gemm,
    weights,
    matrix,
    row,
    start,
    n,
    inter: int,
    top_k: int,
    k_split,
    per: int,
    use_mxfp8: bool,
):
    """Run K-slice ``[k_split * per, (k_split + 1) * per)`` of one local active expert chunk
    for a 64-row down group and accumulate weighted partial output into ``moe_down_acc``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    source_act = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))]
    _gather_x8_slice_lds(
        bufs.moe_act8.address(i32(0)),
        source_act,
        x8_row_bytes(inter),
        k_split * i32(per),
        per,
        pages.moe_xs,
        tid,
        live_rows=n,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)

    issue = _make_slice_issuer(
        weights, matrix, [row], [None], k_split, per, gemm.group, use_mxfp8
    )
    pending = [issue(c) for c in range(min(DOWN_DEPTH - 1, per))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()]]]

    def compute(c, loaded):
        acc[0] = gemm.multiply_resident(c, per, loaded, acc[0], weights)

    pipelined(
        per, DOWN_DEPTH, lambda c: pending[c] if c < len(pending) else issue(c), compute
    )
    if j < n:
        a = pages.moe_elist[start + j]
        token = a // i32(top_k)
        wt = pages.moe_wts[a]
        col_base = token * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        for e in fx.range_constexpr(4):
            pages.moe_down_acc[col_base + i32(e)] = (
                pages.moe_down_acc[col_base + i32(e)] + wt * acc[0][0][0][e]
            )
    fx.barrier()


@flyc.jit
def _run_moe_down_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    use_mxfp8: bool,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
):
    """Wave-owned 128B-coalesced GEMV ``moe_down`` for ``B <= GEMV_MAX_BATCH``.

    * ``peer is None`` (direct ``bufs.moe_out``): zero-atomic, zero-Split-K wave-owned ``per_unit=8``
      GEMV (``576`` waves @ ``H=4608``, 100% 128B coalesced ``NT`` loads, single staging barrier
      overlapped with weight prefetch at ``B == 1``).
    * ``peer is not None`` (``PeerLines``): ``T16`` (16-row linear 1 KiB wave-loads + i32 scale dwords)
      64-row-group GEMV with same-XCD 3-way 256-col K-split (``216`` CTAs = ``864`` waves), ``NT``
      streaming loads, overlapped staging/prefetch, and 128B-padded single-barrier fold.
    """
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)

    if fx.const_expr(peer is None):
        per_unit = GEMV_DOWN_PER_UNIT
        depth = (
            (9 if B > 1 else GEMV_DOWN_DEPTH_FP8)
            if use_mxfp8
            else (6 if B > 1 else GEMV_DOWN_DEPTH_FP4)
        )
        w_policy = mem.CachePolicy.NT
        reader = ShuffledMxGemv(w2, w2s, H, I, use_mxfp8=use_mxfp8, policy=w_policy)
        wave_id = wave * ctx.workers + ctx.xcd_worker
        total_waves = ctx.workers * i32(WAVES)
        total_units = H // per_unit

        if fx.const_expr(B == 1):
            act0_loads = gemv.stage_load(tid, bufs.moe_act8, i32(0), I)
            if fx.const_expr(K >= 4):
                r_head = bufs.moe_route.vload(i32(0), 4)
                w_head = bufs.moe_route.vload(i32(1 + K), 4)
                num_items = _rfl_i32(r_head[0])
                e_first = _rfl_i32(r_head[1])
                wt_first = _rfl_f32(w_head[0].bitcast(fx.Float32))
            else:
                num_items = _rfl_i32(bufs.moe_route.load(i32(0)))
                e_first = _rfl_i32(bufs.moe_route.load(i32(1)))
                wt_first = _rfl_f32(bufs.moe_route.load(i32(1 + K)).bitcast(fx.Float32))
            fx.rocdl.sched_barrier(0)
            has_any = num_items > i32(0)
            first_active = wave_id < i32(total_units)
            first_r0 = _rfl_i32(first_active.select(wave_id * i32(per_unit), i32(0)))
            eff_lane0 = (has_any & first_active).select(lane, i32(0))
            cur0 = reader.cursor(
                reader.matrix(has_any.select(e_first, i32(0))),
                first_r0,
                eff_lane0,
                per_unit,
            )
            pre0 = reader.issue_initial((cur0,), per_unit, depth=min(4, depth))
            gemv.stage_write(tid, pages.moe_xs, i32(0), act0_loads, I)
            fx.barrier()

            for rnd in range(i32(0), i32(total_units), total_waves):
                unit = rnd + wave_id
                active = unit < i32(total_units)
                first_row = _rfl_i32(active.select(unit * i32(per_unit), i32(0)))
                o0 = f32(0.0)
                if has_any:
                    if active:
                        if rnd == i32(0):
                            (dots0,) = reader.dot_cursors(
                                (cur0,),
                                per_unit,
                                pages.moe_xs,
                                [i32(0)],
                                depth=depth,
                                prefetched=pre0,
                            )
                            o0 = fly_math.fma(wt_first, dots0[0], o0)
                        else:
                            cur_r = reader.cursor(
                                reader.matrix(e_first), first_row, lane, per_unit
                            )
                            (dots_r,) = reader.dot_cursors(
                                (cur_r,), per_unit, pages.moe_xs, [i32(0)], depth=depth
                            )
                            o0 = fly_math.fma(wt_first, dots_r[0], o0)
                    for item_idx in range(i32(1), num_items, i32(1)):
                        fx.barrier()
                        e_loc = _rfl_i32(bufs.moe_route.load(i32(1) + item_idx))
                        wt_i = _rfl_f32(
                            bufs.moe_route.load(i32(1 + K) + item_idx).bitcast(
                                fx.Float32
                            )
                        )
                        act_loads = gemv.stage_load(
                            tid, bufs.moe_act8, item_idx * i32(I), I
                        )
                        fx.rocdl.sched_barrier(0)
                        eff_l = active.select(lane, i32(0))
                        cur_i = reader.cursor(
                            reader.matrix(e_loc), first_row, eff_l, per_unit
                        )
                        pre_i = reader.issue_initial(
                            (cur_i,), per_unit, depth=min(4, depth)
                        )
                        gemv.stage_write(tid, pages.moe_xs, i32(0), act_loads, I)
                        fx.barrier()
                        if active:
                            (dots_i,) = reader.dot_cursors(
                                (cur_i,),
                                per_unit,
                                pages.moe_xs,
                                [i32(0)],
                                depth=depth,
                                prefetched=pre_i,
                            )
                            o0 = fly_math.fma(wt_i, dots_i[0], o0)
                if active & (lane < i32(per_unit)):
                    bufs.moe_out.store(first_row + lane, o0)
                if rnd + total_waves < i32(total_units):
                    fx.barrier()
                    gemv.stage(tid, pages.moe_xs, i32(0), bufs.moe_act8, i32(0), I)
                    fx.barrier()
            return

        num_items = _build_local_lists(ctx, pages, bufs, B, E_loc, K)
        for rnd in range(i32(0), i32(total_units), total_waves):
            unit = rnd + wave_id
            active = unit < i32(total_units)
            first_row = _rfl_i32(active.select(unit * i32(per_unit), i32(0)))
            o0 = f32(0.0)
            o1 = f32(0.0)
            o2 = f32(0.0)
            o3 = f32(0.0)
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n = _item(pages, item_idx)
                e_loc = _rfl_i32(e_loc)
                start = _rfl_i32(start)
                n = _rfl_i32(n)
                for t in fx.range_constexpr(B):
                    if i32(t) < n:
                        at = _rfl_i32(pages.moe_elist[start + i32(t)])
                        gemv.stage(
                            tid, pages.moe_xs, i32(t * I), bufs.moe_act8, at * i32(I), I
                        )
                fx.barrier()
                if active:
                    cur = reader.cursor(reader.matrix(e_loc), first_row, lane, per_unit)
                    if n == i32(1):
                        a_s = _rfl_i32(pages.moe_elist[start])
                        tok_s = a_s // i32(K)
                        wt_s = _rfl_f32(pages.moe_wts[a_s])
                        (dots_s,) = reader.dot_cursors(
                            (cur,), per_unit, pages.moe_xs, [i32(0)], depth=depth
                        )
                        contrib_s = wt_s * dots_s[0]
                        o0 = (tok_s == i32(0)).select(o0 + contrib_s, o0)
                        if fx.const_expr(B > 1):
                            o1 = (tok_s == i32(1)).select(o1 + contrib_s, o1)
                        if fx.const_expr(B > 2):
                            o2 = (tok_s == i32(2)).select(o2 + contrib_s, o2)
                        if fx.const_expr(B > 3):
                            o3 = (tok_s == i32(3)).select(o3 + contrib_s, o3)
                    else:
                        x_offs_m = [i32(t * I) for t in range(B)]
                        (dots_m,) = reader.dot_cursors(
                            (cur,), per_unit, pages.moe_xs, x_offs_m, depth=depth
                        )
                        for t in fx.range_constexpr(B):
                            at_m = _rfl_i32(
                                pages.moe_elist[start + fx.min(i32(t), n - i32(1))]
                            )
                            tok_m = at_m // i32(K)
                            wt_m = _rfl_f32(pages.moe_wts[at_m])
                            contrib_m = (i32(t) < n).select(wt_m * dots_m[t], f32(0.0))
                            o0 = (tok_m == i32(0)).select(o0 + contrib_m, o0)
                            if fx.const_expr(B > 1):
                                o1 = (tok_m == i32(1)).select(o1 + contrib_m, o1)
                            if fx.const_expr(B > 2):
                                o2 = (tok_m == i32(2)).select(o2 + contrib_m, o2)
                            if fx.const_expr(B > 3):
                                o3 = (tok_m == i32(3)).select(o3 + contrib_m, o3)
                fx.barrier()
            if active & (lane < i32(per_unit)):
                bufs.moe_out.store(first_row + lane, o0)
                if fx.const_expr(B > 1):
                    bufs.moe_out.store(i32(H) + first_row + lane, o1)
                if fx.const_expr(B > 2):
                    bufs.moe_out.store(i32(2 * H) + first_row + lane, o2)
                if fx.const_expr(B > 3):
                    bufs.moe_out.store(i32(3 * H) + first_row + lane, o3)
        return

    # PeerLines path (TP > 1): T16 64-row-group GEMV with same-XCD 3-way 256-col K-split (216 CTAs),
    # NT streaming weight loads (beats CACHED & 144-CTA row-split across k=1..4 on both FP4 & FP8),
    # overlapped staging + weight prefetch, and single-barrier wave-0 fold + push_line.
    groups_h = H // tiled.ROWS
    codec = exchange.LineCodec(codec)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))

    down_s = getattr(rt, "ink_down_k_splits", 1)
    use_split_k = (
        down_s > 1
        and I % (down_s * 256) == 0
        and hasattr(bufs, "moe_down_part")
        and hasattr(bufs, "moe_down_cnt")
    )
    eff_splits = down_s if use_split_k else 1
    per_cols = I // eff_splits
    per_unit = 16
    depth = 6
    w_policy = mem.CachePolicy.NT
    reader = ShuffledMxGemv(w2, w2s, H, I, use_mxfp8=use_mxfp8, policy=w_policy)
    per_group = exchange.exchange_lines_per_group(B)
    total_units = groups_h * eff_splits

    if fx.const_expr(B == 1):
        if fx.const_expr(K >= 4):
            r_head = bufs.moe_route.vload(i32(0), 4)
            w_head = bufs.moe_route.vload(i32(1 + K), 4)
            num_items = _rfl_i32(r_head[0])
            e_first = _rfl_i32(r_head[1])
            wt_first = _rfl_f32(w_head[0].bitcast(fx.Float32))
        else:
            num_items = _rfl_i32(bufs.moe_route.load(i32(0)))
            e_first = _rfl_i32(bufs.moe_route.load(i32(1)))
            wt_first = _rfl_f32(bufs.moe_route.load(i32(1 + K)).bitcast(fx.Float32))
    else:
        num_items = _build_local_lists(ctx, pages, bufs, B, E_loc, K)
        e_first = i32(0)
        wt_first = f32(0.0)

    for unit in range(wid, i32(total_units), ctx.workers):
        # group = unit % groups_h puts all K-splits of group g on the SAME XCD when groups_h % 8 == 0.
        group = _rfl_i32(unit % i32(groups_h))
        k_split = _rfl_i32(unit // i32(groups_h))
        k_col_start = _rfl_i32(k_split * i32(per_cols)) if use_split_k else None
        k_src_off = _rfl_i32(k_split * i32(per_cols)) if use_split_k else i32(0)
        first_row = _rfl_i32(group * i32(tiled.ROWS) + wave * i32(per_unit))

        o0 = f32(0.0)
        o1 = f32(0.0)
        o2 = f32(0.0)
        o3 = f32(0.0)

        if fx.const_expr(B == 1):
            for item_idx in range(i32(0), num_items, i32(1)):
                if item_idx > i32(0):
                    fx.barrier()
                e_loc = (item_idx == i32(0)).select(
                    e_first, _rfl_i32(bufs.moe_route.load(i32(1) + item_idx))
                )
                wt_i = (item_idx == i32(0)).select(
                    wt_first,
                    _rfl_f32(
                        bufs.moe_route.load(i32(1 + K) + item_idx).bitcast(fx.Float32)
                    ),
                )
                act_loads = gemv.stage_load(
                    tid, bufs.moe_act8, item_idx * i32(I) + k_src_off, per_cols
                )
                fx.rocdl.sched_barrier(0)
                cur_i = reader.cursor(
                    reader.matrix(e_loc),
                    first_row,
                    lane,
                    per_unit,
                    k_col_start=k_col_start,
                )
                pre_i = reader.issue_initial(
                    (cur_i,), per_unit, depth=min(4, depth), slice_cols=per_cols
                )
                gemv.stage_write(tid, pages.moe_xs, i32(0), act_loads, per_cols)
                fx.barrier()
                (dots_i,) = reader.dot_cursors(
                    (cur_i,),
                    per_unit,
                    pages.moe_xs,
                    [i32(0)],
                    depth=depth,
                    slice_cols=per_cols,
                    prefetched=pre_i,
                )
                o0 = fly_math.fma(wt_i, dots_i[0], o0)
        else:
            for item_idx in range(i32(0), num_items, i32(1)):
                if item_idx > i32(0):
                    fx.barrier()
                e_loc, start, n = _item(pages, item_idx)
                e_loc = _rfl_i32(e_loc)
                start = _rfl_i32(start)
                n = _rfl_i32(n)
                cur = reader.cursor(
                    reader.matrix(e_loc),
                    first_row,
                    lane,
                    per_unit,
                    k_col_start=k_col_start,
                )
                if n == i32(1):
                    a_s = _rfl_i32(pages.moe_elist[start])
                    tok_s = a_s // i32(K)
                    wt_s = _rfl_f32(pages.moe_wts[a_s])
                    act_loads = gemv.stage_load(
                        tid, bufs.moe_act8, a_s * i32(I) + k_src_off, per_cols
                    )
                    fx.rocdl.sched_barrier(0)
                    pre_s = reader.issue_initial(
                        (cur,), per_unit, depth=min(4, depth), slice_cols=per_cols
                    )
                    gemv.stage_write(tid, pages.moe_xs, i32(0), act_loads, per_cols)
                    fx.barrier()
                    (dots_s,) = reader.dot_cursors(
                        (cur,),
                        per_unit,
                        pages.moe_xs,
                        [i32(0)],
                        depth=depth,
                        slice_cols=per_cols,
                        prefetched=pre_s,
                    )
                    contrib_s = wt_s * dots_s[0]
                    o0 = (tok_s == i32(0)).select(o0 + contrib_s, o0)
                    if fx.const_expr(B > 1):
                        o1 = (tok_s == i32(1)).select(o1 + contrib_s, o1)
                    if fx.const_expr(B > 2):
                        o2 = (tok_s == i32(2)).select(o2 + contrib_s, o2)
                    if fx.const_expr(B > 3):
                        o3 = (tok_s == i32(3)).select(o3 + contrib_s, o3)
                else:
                    for t in fx.range_constexpr(B):
                        if i32(t) < n:
                            at = _rfl_i32(pages.moe_elist[start + i32(t)])
                            gemv.stage(
                                tid,
                                pages.moe_xs,
                                i32(t * per_cols),
                                bufs.moe_act8,
                                at * i32(I) + k_src_off,
                                per_cols,
                            )
                    pre_m = reader.issue_initial(
                        (cur,), per_unit, depth=min(4, depth), slice_cols=per_cols
                    )
                    fx.barrier()
                    x_offs_m = [i32(t * per_cols) for t in range(B)]
                    (dots_m,) = reader.dot_cursors(
                        (cur,),
                        per_unit,
                        pages.moe_xs,
                        x_offs_m,
                        depth=depth,
                        slice_cols=per_cols,
                        prefetched=pre_m,
                    )
                    for t in fx.range_constexpr(B):
                        at_m = _rfl_i32(
                            pages.moe_elist[start + fx.min(i32(t), n - i32(1))]
                        )
                        tok_m = at_m // i32(K)
                        wt_m = _rfl_f32(pages.moe_wts[at_m])
                        contrib_m = (i32(t) < n).select(wt_m * dots_m[t], f32(0.0))
                        o0 = (tok_m == i32(0)).select(o0 + contrib_m, o0)
                        if fx.const_expr(B > 1):
                            o1 = (tok_m == i32(1)).select(o1 + contrib_m, o1)
                        if fx.const_expr(B > 2):
                            o2 = (tok_m == i32(2)).select(o2 + contrib_m, o2)
                        if fx.const_expr(B > 3):
                            o3 = (tok_m == i32(3)).select(o3 + contrib_m, o3)

        if fx.const_expr(use_split_k):
            part_base = (group * i32(eff_splits) + k_split) * i32(B * tiled.ROWS)
            if lane < i32(per_unit):
                col = wave * i32(per_unit) + lane
                bufs.moe_down_part.store(part_base + col, o0)
                if fx.const_expr(B > 1):
                    bufs.moe_down_part.store(part_base + i32(tiled.ROWS) + col, o1)
                if fx.const_expr(B > 2):
                    bufs.moe_down_part.store(part_base + i32(2 * tiled.ROWS) + col, o2)
                if fx.const_expr(B > 3):
                    bufs.moe_down_part.store(part_base + i32(3 * tiled.ROWS) + col, o3)

            # Single-barrier same-XCD arrival: wave 0 folds directly into LDS and calls push_line (per_group == 1).
            rtm.wait_stores()
            fx.barrier()
            if wave == i32(0):
                cnt_idx = group * i32(ROUTER_CNT_STRIDE)
                seen_l = i32(0)
                if lane == i32(0):
                    seen_l = bufs.moe_down_cnt.atomic_add(cnt_idx, i32(1))
                    if seen_l == i32(eff_splits - 1):
                        bufs.moe_down_cnt.store(cnt_idx, i32(0))
                if _rfl_i32(seen_l) == i32(eff_splits - 1):
                    fx.memory_fence(
                        syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire
                    )
                    for b in fx.range_constexpr(B):
                        base_b = (
                            group * i32(eff_splits * B * tiled.ROWS)
                            + i32(b * tiled.ROWS)
                            + lane
                        )
                        tot = bufs.moe_down_part.vload(base_b, 1)
                        for s in fx.range_constexpr(1, eff_splits):
                            tot = tot + bufs.moe_down_part.vload(
                                base_b + i32(s * B * tiled.ROWS), 1
                            )
                        pages.moe_down_acc[i32(b * tiled.ROWS) + lane] = tot
                    fx.memory_fence(
                        syncscope=fx.rocdl.SyncScope.Wavefront,
                        ordering=fx.AtomicOrdering.AcqRel,
                    )
                    token = lane // i32(8)
                    in_capture = token < i32(B)
                    safe_tok = in_capture.select(token, i32(0))
                    col8 = (lane % i32(8)) * i32(8)
                    values = [
                        in_capture.select(
                            pages.moe_down_acc[
                                safe_tok * i32(tiled.ROWS) + col8 + i32(e)
                            ],
                            f32(0.0),
                        )
                        for e in range(8)
                    ]
                    exchange.push_line(
                        peer, codec, group * i32(per_group), lane, values, in_capture
                    )
            if unit + ctx.workers < i32(total_units):
                fx.barrier()
        else:
            if lane < i32(per_unit):
                col = wave * i32(per_unit) + lane
                pages.moe_down_acc[col] = o0
                if fx.const_expr(B > 1):
                    pages.moe_down_acc[i32(tiled.ROWS) + col] = o1
                if fx.const_expr(B > 2):
                    pages.moe_down_acc[i32(2 * tiled.ROWS) + col] = o2
                if fx.const_expr(B > 3):
                    pages.moe_down_acc[i32(3 * tiled.ROWS) + col] = o3
            fx.barrier()
            if wave == i32(0):
                token = lane // i32(8)
                in_capture = token < i32(B)
                safe_tok = in_capture.select(token, i32(0))
                col8 = (lane % i32(8)) * i32(8)
                values = [
                    in_capture.select(
                        pages.moe_down_acc[safe_tok * i32(tiled.ROWS) + col8 + i32(e)],
                        f32(0.0),
                    )
                    for e in range(8)
                ]
                exchange.push_line(
                    peer, codec, group * i32(per_group), lane, values, in_capture
                )
            if unit + ctx.workers < i32(total_units):
                fx.barrier()


def _shift_wide_page(base: rtm.WidePage, offset_bf16: int) -> rtm.WidePage:
    """Return a ``WidePage`` starting ``offset_bf16`` bf16 elements into ``base``."""
    view = base.view
    ptr = base.ptr + i32(offset_bf16)
    return rtm.WidePage(
        fx.Array[view.dtype, view.size - offset_bf16, ptr.alignment](ptr)
    )


@flyc.jit
def _down_compute_resident(
    ctx, pages, gemm, weights, matrix, row, start, n, inter: int, top_k: int
):
    """Compute full-``I`` resident MFMA down projection for one expert already staged in ``gemm``'s page
    and accumulate weighted outputs into ``pages.moe_down_acc`` (caller owns synchronization)."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)

    def issue(k):
        return [weights.issue(matrix, row, k, gemm.group)]

    acc = [[[tiled.zeros4()]]]

    def compute(k, loaded):
        acc[0] = gemm.multiply_resident(k, chunks_i, loaded, acc[0], weights)

    pipelined(chunks_i, DOWN_DEPTH, issue, compute)
    if j < n:
        a = pages.moe_elist[start + j]
        token = a // i32(top_k)
        wt = pages.moe_wts[a]
        col_base = token * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        for e in fx.range_constexpr(4):
            pages.moe_down_acc[col_base + i32(e)] = (
                pages.moe_down_acc[col_base + i32(e)] + wt * acc[0][0][0][e]
            )


@flyc.jit
def _down_shard_dblbuf(
    ctx,
    pages,
    bufs,
    gemm0,
    gemm1,
    page0,
    page1,
    weights,
    row,
    shard,
    num_shards: int,
    num_items,
    batch: int,
    inter: int,
    top_k: int,
):
    """Walk expert shard ``shard, shard + num_shards, ...`` with double-buffered ``moe_xs`` DMA
    overlapped against full-``I`` MFMAs (1 barrier per expert instead of 2)."""
    tid = ctx.tid
    chunks_i = -(-inter // tiled.CHUNK)
    act8_base = bufs.moe_act8.address(i32(0))
    act8_row_b = x8_row_bytes(inter)

    # Overlap first expert's async LDS gather with zeroing pages.moe_down_acc.
    _e0, s0, n0 = _item(pages, shard)
    src0 = lambda tok, _s=s0, _n=n0: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
    _gather_x8_slice_lds(
        act8_base, src0, act8_row_b, i32(0), chunks_i, page0, tid, live_rows=n0
    )
    fx.rocdl.asyncmark()
    for idx in range(tid, i32(batch * tiled.ROWS), i32(THREADS)):
        pages.moe_down_acc[idx] = f32(0.0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    step2 = i32(2 * num_shards)
    for base_idx in range(shard, num_items, step2):
        ea, sa, na = _item(pages, base_idx)
        idx_b = base_idx + i32(num_shards)
        if idx_b < num_items:
            _eb, sb, nb = _item(pages, idx_b)
            src_b = lambda tok, _s=sb, _n=nb: pages.moe_elist[
                _s + fx.min(tok, _n - i32(1))
            ]
            _gather_x8_slice_lds(
                act8_base, src_b, act8_row_b, i32(0), chunks_i, page1, tid, live_rows=nb
            )
            fx.rocdl.asyncmark()
        _down_compute_resident(
            ctx, pages, gemm0, weights, weights.matrix(ea), row, sa, na, inter, top_k
        )
        if idx_b < num_items:
            eb2, sb2, nb2 = _item(pages, idx_b)
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
            idx_c = idx_b + i32(num_shards)
            if idx_c < num_items:
                _ec, sc, nc = _item(pages, idx_c)
                src_c = lambda tok, _s=sc, _n=nc: pages.moe_elist[
                    _s + fx.min(tok, _n - i32(1))
                ]
                _gather_x8_slice_lds(
                    act8_base,
                    src_c,
                    act8_row_b,
                    i32(0),
                    chunks_i,
                    page0,
                    tid,
                    live_rows=nc,
                )
                fx.rocdl.asyncmark()
            _down_compute_resident(
                ctx,
                pages,
                gemm1,
                weights,
                weights.matrix(eb2),
                row,
                sb2,
                nb2,
                inter,
                top_k,
            )
            if idx_c < num_items:
                fx.rocdl.wait_asyncmark(0)
                fx.barrier()
    fx.barrier()


@flyc.jit
def _down_store_and_fold(
    ctx,
    pages,
    bufs,
    group,
    slot,
    count: int,
    slot_stride: int,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
):
    """Store ``pages.moe_down_acc`` to ``bufs.moe_down_part``, arrive on ``moe_down_cnt``, and
    have the last arriver fold ``0..count-1`` into ``peer`` or ``bufs.moe_out``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    total_vecs = batch * (tiled.ROWS // 4)
    part_base = (group * i32(slot_stride) + slot) * i32(batch * tiled.ROWS)
    for v in range(tid, i32(total_vecs), i32(THREADS)):
        tok = v // i32(tiled.ROWS // 4)
        col = (v % i32(tiled.ROWS // 4)) * i32(4)
        vec4 = fx.Vector.from_elements(
            [
                pages.moe_down_acc[tok * i32(tiled.ROWS) + col + i32(e)]
                for e in range(4)
            ],
            dtype=fx.Float32,
        )
        bufs.moe_down_part.vstore(part_base + tok * i32(tiled.ROWS) + col, vec4, 4)

    cnt_idx = group * i32(ROUTER_CNT_STRIDE)
    seen = tiled.arrive(ctx, pages.moe_scan, bufs.moe_down_cnt, cnt_idx)
    if seen == i32(count - 1):
        if tid == i32(0):
            bufs.moe_down_cnt.store(cnt_idx, i32(0))
        if peer is not None:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(tiled.ROWS // 4)
                col = (v % i32(tiled.ROWS // 4)) * i32(4)
                total = _sum_down_partials(
                    bufs.moe_down_part,
                    group,
                    count,
                    batch,
                    tok,
                    col,
                    slot_stride=slot_stride,
                )
                for e in fx.range_constexpr(4):
                    pages.moe_down_acc[tok * i32(tiled.ROWS) + col + i32(e)] = total[e]
            fx.barrier()
            per_group = exchange.exchange_lines_per_group(batch)
            for block in range(wave, i32(per_group), i32(WAVES)):
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = token < i32(batch)
                safe_tok = in_capture.select(token, i32(0))
                col8 = (lane % i32(8)) * i32(8)
                values = [
                    in_capture.select(
                        pages.moe_down_acc[safe_tok * i32(tiled.ROWS) + col8 + i32(e)],
                        f32(0.0),
                    )
                    for e in range(8)
                ]
                exchange.push_line(
                    peer,
                    codec,
                    group * i32(per_group) + block,
                    lane,
                    values,
                    in_capture,
                )
            fx.barrier()
        else:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(tiled.ROWS // 4)
                col = (v % i32(tiled.ROWS // 4)) * i32(4)
                total = _sum_down_partials(
                    bufs.moe_down_part,
                    group,
                    count,
                    batch,
                    tok,
                    col,
                    slot_stride=slot_stride,
                )
                out_vec = fx.Vector.from_elements(total, dtype=fx.Float32)
                bufs.moe_out.vstore(
                    tok * i32(hidden) + group * i32(tiled.ROWS) + col, out_vec, 4
                )
            fx.barrier()


@flyc.jit
def run_moe_down(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    use_mxfp8: bool,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
):
    """Output-group-owned down projection with deterministic FP32 weighted accumulation
    across all local active experts into ``bufs.moe_out [B, H]`` or ``PeerLines`` ``peer``."""
    B = rt.ink_rows
    if fx.const_expr(use_gemv(B)):
        _run_moe_down_gemv(
            ctx, rt, pages, bufs, site=site, use_mxfp8=use_mxfp8, peer=peer, codec=codec
        )
        return
    H = rt.ink_hidden
    I = rt.ink_inter
    if fx.const_expr((not use_mxfp8) and use_mt2_fp4(H, I, B)):
        mt2_down(ctx, rt, pages, bufs, site=site, step=step, peer=peer, codec=codec)
        return
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    down_splits = getattr(rt, "ink_down_k_splits", 1)
    down_shards = down_expert_shards(H, I, B)
    down_slots = max(down_splits, down_shards)
    use_split_k = (
        down_splits > 1
        and hasattr(bufs, "moe_down_part")
        and hasattr(bufs, "moe_down_cnt")
    )
    use_expert_shards = use_split_k and down_shards > 1
    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))
    groups_h = H // tiled.ROWS
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)
    gemm = tiled.Gemm(
        pages.moe_xs, EXPERT_TOKENS, tid, mtiles=1, resident=True, mx8=True
    )
    weights = _make_down_weights(rt, site, use_mxfp8)
    total_vecs = B * (tiled.ROWS // 4)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))

    if fx.const_expr(use_expert_shards):
        if num_items >= i32(down_shards):
            buf_bf16 = mem.gather_bytes(x8_row_bytes(I)) // 2
            page0 = pages.moe_xs
            page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
            gemm1 = tiled.Gemm(
                page1, EXPERT_TOKENS, tid, mtiles=1, resident=True, mx8=True
            )
            total_units_e = groups_h * down_shards
            for unit in range(wid, i32(total_units_e), ctx.workers):
                group = _rfl_i32(unit % i32(groups_h))
                shard = _rfl_i32(unit // i32(groups_h))
                first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
                row = first + j
                _down_shard_dblbuf(
                    ctx,
                    pages,
                    bufs,
                    gemm,
                    gemm1,
                    page0,
                    page1,
                    weights,
                    row,
                    shard,
                    down_shards,
                    num_items,
                    B,
                    I,
                    K,
                )
                _down_store_and_fold(
                    ctx,
                    pages,
                    bufs,
                    group,
                    shard,
                    down_shards,
                    down_slots,
                    B,
                    H,
                    peer,
                    codec,
                )
        else:
            chunks_i = I // tiled.CHUNK
            per = chunks_i // down_splits
            total_units = groups_h * down_splits
            for unit in range(wid, i32(total_units), ctx.workers):
                group = _rfl_i32(unit % i32(groups_h))
                k_split = _rfl_i32(unit // i32(groups_h))
                for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                    pages.moe_down_acc[idx] = f32(0.0)
                fx.barrier()
                first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
                row = first + j
                for item_idx in range(i32(0), num_items, i32(1)):
                    e_loc, start, n = _item(pages, item_idx)
                    _down_item_mx_slice(
                        ctx,
                        pages,
                        bufs,
                        gemm,
                        weights,
                        weights.matrix(e_loc),
                        row,
                        start,
                        n,
                        I,
                        K,
                        k_split,
                        per,
                        use_mxfp8,
                    )
                _down_store_and_fold(
                    ctx,
                    pages,
                    bufs,
                    group,
                    k_split,
                    down_splits,
                    down_slots,
                    B,
                    H,
                    peer,
                    codec,
                )
    elif fx.const_expr(use_split_k):
        chunks_i = I // tiled.CHUNK
        per = chunks_i // down_splits
        total_units = groups_h * down_splits
        for unit in range(wid, i32(total_units), ctx.workers):
            group = _rfl_i32(unit % i32(groups_h))
            k_split = _rfl_i32(unit // i32(groups_h))
            for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                pages.moe_down_acc[idx] = f32(0.0)
            fx.barrier()
            first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
            row = first + j
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n = _item(pages, item_idx)
                _down_item_mx_slice(
                    ctx,
                    pages,
                    bufs,
                    gemm,
                    weights,
                    weights.matrix(e_loc),
                    row,
                    start,
                    n,
                    I,
                    K,
                    k_split,
                    per,
                    use_mxfp8,
                )
            _down_store_and_fold(
                ctx,
                pages,
                bufs,
                group,
                k_split,
                down_splits,
                down_splits,
                B,
                H,
                peer,
                codec,
            )
    else:
        for group in range(wid, i32(groups_h), ctx.workers):
            for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                pages.moe_down_acc[idx] = f32(0.0)
            fx.barrier()
            first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
            row = first + j

            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n = _item(pages, item_idx)
                _down_item_mx(
                    ctx,
                    pages,
                    bufs,
                    gemm,
                    weights,
                    weights.matrix(e_loc),
                    row,
                    start,
                    n,
                    I,
                    K,
                )

            if peer is not None:
                per_group = exchange.exchange_lines_per_group(B)
                for block in range(wave, i32(per_group), i32(WAVES)):
                    token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                    in_capture = token < i32(B)
                    safe_tok = in_capture.select(token, i32(0))
                    col8 = (lane % i32(8)) * i32(8)
                    values = [
                        in_capture.select(
                            pages.moe_down_acc[
                                safe_tok * i32(tiled.ROWS) + col8 + i32(e)
                            ],
                            f32(0.0),
                        )
                        for e in range(8)
                    ]
                    exchange.push_line(
                        peer,
                        codec,
                        group * i32(per_group) + block,
                        lane,
                        values,
                        in_capture,
                    )
                fx.barrier()
            else:
                # Store [B, 64] accumulated outputs for this 64-row group into bufs.moe_out (FP32 or BF16).
                for v in range(tid, i32(total_vecs), i32(THREADS)):
                    tok = v // i32(tiled.ROWS // 4)
                    col = (v % i32(tiled.ROWS // 4)) * i32(4)
                    out_vec = fx.Vector.from_elements(
                        [
                            pages.moe_down_acc[tok * i32(tiled.ROWS) + col + i32(e)]
                            for e in range(4)
                        ],
                        dtype=fx.Float32,
                    )
                    bufs.moe_out.vstore(
                        tok * i32(H) + group * i32(tiled.ROWS) + col, out_vec, 4
                    )


@flyc.jit
def moe_down_mxfp4(ctx, rt, pages, bufs, *, site, step):
    """``moe_down`` for MXFP4 layers (L0..39, A8W4 via ``tiled.Mxfp4ShuffledMx``)."""
    run_moe_down(ctx, rt, pages, bufs, site=site, step=step, use_mxfp8=False)


@flyc.jit
def moe_down_mxfp8(ctx, rt, pages, bufs, *, site, step):
    """``moe_down`` for MXFP8 layers (L40..47, A8W8 via ``Mxfp8ShuffledMx``)."""
    run_moe_down(ctx, rt, pages, bufs, site=site, step=step, use_mxfp8=True)


# ---------------------------------------------------------------------------
# mtiles=2 A8W4 MXFP4 (64-row 1-wave up, 128-row 252-CTA down, 0 Sync.GRID fused)
# ---------------------------------------------------------------------------


def mfma_a8w4(a_fp4, b_fp8, acc, sa, sb, opsel_a: int = 0):
    """Scaled A8W4 MFMA: ``a_fp4`` (4 i32 MXFP4 weights), ``b_fp8`` (8 i32 MXFP8 activations),
    hardware byte selection ``opsel_a`` (0..3) on 32-bit weight scale dword ``sa``."""
    return fx.Vector(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                a_fp4.ir_value(),
                b_fp8.ir_value(),
                acc.ir_value(),
                mx.FMT_FP4,
                mx.FMT_FP8,
                opsel_a,
                sa.ir_value(),
                0,
                sb.ir_value(),
            ],
        )
    )


class Mxfp4BurstReader(rtm.TraceInvariant):
    """AITER ``(16, 16)`` + ``e8m0_shuffle`` MXFP4 weight reader with precomputed row cursors,
    ``NT`` cache policy, and shared-scale dual-tile issuance (zero bit-shifts, half scale loads)."""

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        *,
        data_policy=mem.CachePolicy.NT,
        scale_policy=mem.CachePolicy.NT,
        gate_up: int = 0,
    ):
        stored = 2 * gate_up if gate_up else rows
        self.base = mem.base_i64(tensor)
        self.scale_base = mem.base_i64(scale)
        self.rows = rows
        self.cols = cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.groups8 = formats.scale_groups(cols)
        self.scale_bytes = stored * self.groups8
        self.data_policy = data_policy
        self.scale_policy = scale_policy

    def matrix(self, index):
        return (
            self.base + fx.Int64(index) * fx.Int64(self.stored * self.cols // 2),
            self.scale_base + fx.Int64(index) * fx.Int64(self.scale_bytes),
        )

    def cursor(self, matrix, row, group):
        r = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        if self.half:
            up = r >= i32(self.half)
            j = up.select(r - i32(self.half), r)
            r = (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
        data_base_i32 = (
            (r >> i32(4)) * i32(tiled.TILE * self.cols // 2)
            + group * i32(256)
            + (r & i32(15)) * i32(16)
        ) >> i32(2)
        scale_base_i32 = (
            (r >> i32(5)) * i32(self.groups8 // 8) * i32(64)
            + group * i32(tiled.TILE)
            + (r & i32(15))
        )
        tile_shift = _rfl_i32(((r >> i32(4)) & i32(1)) * i32(8))
        return matrix[0], matrix[1], data_base_i32, scale_base_i32, tile_shift

    def load_data(self, cur, k: int):
        data_ptr, _, data_base, _, _ = cur
        return fx.Vector(
            mem.load(data_ptr, data_base + i32(k * 256), fx.Int32, 4, self.data_policy)
        )

    def load_scale_pair(self, cur, pair: int):
        _, scale_ptr, _, scale_base, _ = cur
        return fx.Int32(
            mem.load(
                scale_ptr, scale_base + i32(pair * 64), fx.Int32, 1, self.scale_policy
            )
        )

    def make_dual_state(self, cur0, cur1, chunks: int, *, shared_scale: bool):
        """Plain-Python dual-tile issuer + scale getter for ``pipelined`` (``mtiles=2``).

        When ``shared_scale=True`` (always true for consecutive 32-row tiles in ``moe_down``,
        and true for interleaved ``gate+up`` in ``moe_up``), ``cur0`` owns tile-parity 0
        (``opsel_a = 0, 2``) and ``cur1`` owns tile-parity 1 (``opsel_a = 1, 3``) sharing one
        32-bit scale load per 2 K-chunks with zero bit-shifts.
        """
        if shared_scale:
            scale_cache: dict[int, fx.Int32] = {}

            def issue(k: int):
                w0 = self.load_data(cur0, k)
                w1 = self.load_data(cur1, k)
                if k % 2 == 0:
                    scale_cache[k // 2] = self.load_scale_pair(cur0, k // 2)
                return (w0, w1)

            def get_scales(k: int):
                s = scale_cache[k // 2]
                op0 = 2 * (k % 2)
                return s, op0, s, op0 + 1

            return issue, get_scales

        s0_cache: dict[int, fx.Int32] = {}
        s1_cache: dict[int, fx.Int32] = {}
        s0_shift: dict[int, fx.Int32] = {}
        s1_shift: dict[int, fx.Int32] = {}
        sh0, sh1 = cur0[4], cur1[4]

        def issue_sep(k: int):
            w0 = self.load_data(cur0, k)
            w1 = self.load_data(cur1, k)
            if k % 2 == 0:
                p = k // 2
                s0_cache[p] = self.load_scale_pair(cur0, p)
                s1_cache[p] = self.load_scale_pair(cur1, p)
            return (w0, w1)

        def get_scales_sep(k: int):
            p = k // 2
            if p not in s0_shift:
                s0_shift[p] = s0_cache[p].shrui(sh0)
                s1_shift[p] = s1_cache[p].shrui(sh1)
            op = 2 * (k % 2)
            return s0_shift[p], op, s1_shift[p], op

        return issue_sep, get_scales_sep


def _run_a8w4_pipe_mt2(
    chunks: int,
    depth: int,
    issue_fn,
    get_scales_fn,
    pending,
    tok_clamped,
    dst_row_vecs: int,
    page_x,
    px_i32,
    quad,
):
    """Unrolled dual-tile (``mtiles=2``) A8W4 MFMA pipeline: 2x16B weight loads/lane,
    1 B-operand LDS read reused across 2 MFMAs."""
    acc = [tiled.zeros4(), tiled.zeros4()]
    row_bf16 = dst_row_vecs * 8
    row_i32 = dst_row_vecs * 4
    tok_bf16_base = tok_clamped * i32(row_bf16)
    tok_i32_base = tok_clamped * i32(row_i32)

    def _compute(k: int, loaded):
        w0, w1 = loaded
        bf16_base = tok_bf16_base + i32(k * tiled.MX_ROW)
        h0 = page_x.vread(bf16_base + quad * i32(8), 8).bitcast(fx.Int32)
        h1 = page_x.vread(bf16_base + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
        x_words = fx.Vector.from_elements(
            [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
        )
        x_scale = px_i32[tok_i32_base + i32(k * (tiled.MX_ROW // 2) + 32) + quad]
        sa0, op0, sa1, op1 = get_scales_fn(k)
        acc[0] = mfma_a8w4(w0, x_words, acc[0], sa0, x_scale, opsel_a=op0)
        acc[1] = mfma_a8w4(w1, x_words, acc[1], sa1, x_scale, opsel_a=op1)

    pipelined(
        chunks,
        depth,
        lambda k: (
            pending[k] if (pending is not None and k < len(pending)) else issue_fn(k)
        ),
        _compute,
    )
    return acc[0], acc[1]


def _run_a8w4_down_pipe_slice(
    k_start_pair,
    per: int,
    depth: int,
    weights: Mxfp4BurstReader,
    cur,
    tok_clamped,
    dst_row_vecs: int,
    page_x,
    px_i32,
    quad,
    pending=None,
    pre_scales=None,
):
    """Unrolled single-tile A8W4 K-slice pipeline for ``num_items < down_shards`` fallback."""
    data_ptr, scale_ptr, data_base, scale_base, tile_shift = cur
    k_start = k_start_pair * i32(2)
    scale_cache: dict[int, fx.Int32] = {} if pre_scales is None else pre_scales
    shifted_cache: dict[int, fx.Int32] = {}
    acc = [tiled.zeros4()]
    tok_bf16_base = tok_clamped * i32(dst_row_vecs * 8)
    tok_i32_base = tok_clamped * i32(dst_row_vecs * 4)

    def _issue(c: int):
        if pending is not None and c < len(pending):
            return pending[c]
        w_data = fx.Vector(
            mem.load(
                data_ptr,
                data_base + (k_start + i32(c)) * i32(256),
                fx.Int32,
                4,
                weights.data_policy,
            )
        )
        if c % 2 == 0:
            p = c // 2
            scale_cache[p] = fx.Int32(
                mem.load(
                    scale_ptr,
                    scale_base + (k_start_pair + i32(p)) * i32(64),
                    fx.Int32,
                    1,
                    weights.scale_policy,
                )
            )
        return w_data

    def _compute(c: int, w_data):
        bf16_base = tok_bf16_base + i32(c * tiled.MX_ROW)
        h0 = page_x.vread(bf16_base + quad * i32(8), 8).bitcast(fx.Int32)
        h1 = page_x.vread(bf16_base + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
        x_words = fx.Vector.from_elements(
            [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
        )
        x_scale = px_i32[tok_i32_base + i32(c * (tiled.MX_ROW // 2) + 32) + quad]
        p = c // 2
        if p not in shifted_cache:
            shifted_cache[p] = scale_cache[p].shrui(tile_shift)
        acc[0] = mfma_a8w4(
            w_data, x_words, acc[0], shifted_cache[p], x_scale, opsel_a=2 * (c % 2)
        )

    pipelined(per, depth, _issue, _compute)
    return acc[0]


@flyc.jit
def _gather_x8_lds_live_cf(
    base, rows, src_row_bytes: int, chunk_start, slice_chunks: int, page, tid, live_rows
):
    """Async LDS gather of ``live_rows`` MXFP8 rows with ``2 mod 4`` conflict-free row stride."""
    src_slice_vecs = slice_chunks * (tiled.MX_ROW // 8)
    dst_row_vecs = x8_cf_row_vecs(slice_chunks)
    global_ptr, shared_ptr = (
        ir.Type.parse("!llvm.ptr<1>"),
        ir.Type.parse("!llvm.ptr<3>"),
    )
    wave = tid // i32(LANES)
    lds = i32(fx.ptrtoint(page.ptr))
    chunk_vec_off = chunk_start * i32(tiled.MX_ROW // 8)
    n_clamped = fx.min(fx.max(_rfl_i32(live_rows), i32(1)), i32(tiled.TILE))
    total_live = n_clamped * i32(dst_row_vecs)
    iters = (total_live + i32(THREADS - 1)) // i32(THREADS)
    for r in range(i32(0), iters, i32(1)):
        transaction = tid + r * i32(THREADS)
        tx = fx.min(transaction, total_live - i32(1))
        token = tx // i32(dst_row_vecs)
        vector = tx % i32(dst_row_vecs)
        src_vec = (
            fx.min(vector, i32(src_slice_vecs - 1))
            if dst_row_vecs > src_slice_vecs
            else vector
        )
        address = (
            base
            + fx.Int64(rows(token)) * fx.Int64(src_row_bytes)
            + fx.Int64(chunk_vec_off + src_vec) * fx.Int64(16)
        )
        dst = mem.readfirstlane(lds + wave * i32(1024) + r * i32(THREADS * 16))
        fx.rocdl.global_load_async_lds(
            llvm.IntToPtrOp(global_ptr, address.ir_value()).result,
            llvm.IntToPtrOp(shared_ptr, dst.ir_value()).result,
            16,
            0,
            aux=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(mem.CachePolicy.AGENT)
            ),
        )


@flyc.jit
def _signal_exp_done(
    ctx, rt, bufs, item_idx, expected_arrivals: int, tag, use_iod_ready: bool
):
    rtm.wait_stores()
    fx.barrier()
    if ctx.tid == i32(0):
        cnt_idx = item_idx * i32(ROUTER_CNT_STRIDE)
        seen = bufs.moe_exp_cnt.atomic_add(cnt_idx, i32(1))
        if seen == i32(expected_arrivals - 1):
            bufs.moe_exp_cnt.store(cnt_idx, i32(0))
            if fx.const_expr(use_iod_ready):
                IodFlags(rt.sync, iod.INK_IOD_EXP_DONE_BASE, IOD_EXP_SLOTS).store(
                    item_idx * i32(2), tag
                )
            else:
                bufs.moe_exp_ready.store(item_idx * i32(ROUTER_CNT_STRIDE), tag)


@flyc.jit
def _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready: bool):
    wave0 = _rfl_i32(ctx.tid) < i32(LANES)
    if wave0 & (pages.control[rtm.WorkerWord.ABORTED] == i32(0)):  # noqa: SIM102
        if ctx.tid == i32(0):
            if fx.const_expr(use_iod_ready):
                flags = IodFlags(rt.sync, iod.INK_IOD_EXP_DONE_BASE, IOD_EXP_SLOTS)
                slot = item_idx * i32(2)
                seen = flags.load(slot)
                if seen != tag:
                    start = rtm.realtime()
                    timed_out = i32(0)
                    while (seen != tag) & (timed_out == i32(0)):
                        seen = flags.load(slot)
                        if (rtm.realtime() - start > rt.timeout_ticks) & (seen != tag):
                            timed_out = i32(1)
                    if timed_out != i32(0):
                        pages.control[rtm.WorkerWord.ABORTED] = i32(1)
                        rtm.record_error(
                            rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT
                        )
            else:
                slot = item_idx * i32(ROUTER_CNT_STRIDE)
                seen = bufs.moe_exp_ready.load(slot)
                if seen != tag:
                    start = rtm.realtime()
                    timed_out = i32(0)
                    while (seen != tag) & (timed_out == i32(0)):
                        seen = bufs.moe_exp_ready.load(slot)
                        if (rtm.realtime() - start > rt.timeout_ticks) & (seen != tag):
                            timed_out = i32(1)
                    if timed_out != i32(0):
                        pages.control[rtm.WorkerWord.ABORTED] = i32(1)
                        rtm.record_error(
                            rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT
                        )
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def _try_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready: bool):
    if ctx.tid == i32(0):
        if fx.const_expr(use_iod_ready):
            seen = IodFlags(rt.sync, iod.INK_IOD_EXP_DONE_BASE, IOD_EXP_SLOTS).load(
                item_idx * i32(2)
            )
        else:
            seen = bufs.moe_exp_ready.load(item_idx * i32(ROUTER_CNT_STRIDE))
        pages.moe_scan[i32(0)] = (seen == tag).select(i32(1), i32(0))
    fx.barrier()
    ready = _rfl_i32(pages.moe_scan[i32(0)])
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
    return ready


@flyc.jit
def _up_unit_mt2(
    ctx,
    rt,
    pages,
    bufs,
    weights: Mxfp4BurstReader,
    matrix,
    start,
    n,
    group64,
    up_depth: int,
    item_idx=None,
    row_groups64: int = 0,
    tag=None,
    use_iod_ready: bool = True,
):
    """64-row (``mtiles=2``) fused ``gate+up`` A8W4 unit with register-resident ``Situv2``
    and optional per-expert arrival signaling."""
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    dst_row_vecs = x8_cf_row_vecs(chunks)
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)

    first = group64 * i32(tiled.ROWS) + wave * i32(tiled.TILE)
    gate_row = first + j
    up_row = gate_row + i32(I)
    cur_g = weights.cursor(matrix, gate_row, quad)
    cur_u = weights.cursor(matrix, up_row, quad)

    xs_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_xs.view.ptr,
    )
    px_i32 = fx.make_view(
        xs_i32_ptr, fx.make_layout((tiled.TILE * dst_row_vecs * 4,), (1,))
    )
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(tiled.TILE))

    issue_fn, get_scales_fn = weights.make_dual_state(
        cur_g, cur_u, chunks, shared_scale=(weights.half != 0)
    )
    pre_depth = min(up_depth - 1, chunks)

    source_row = lambda tok: (
        pages.moe_elist[start + fx.min(tok, n_live - i32(1))] // i32(K)
    )
    _gather_x8_lds_live_cf(
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        i32(0),
        chunks,
        pages.moe_xs,
        tid,
        n_live,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    pending = [issue_fn(k) for k in range(pre_depth)]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    tok_clamped = fx.min(j, n_live - i32(1))
    gate_v, up_v = _run_a8w4_pipe_mt2(
        chunks,
        up_depth,
        issue_fn,
        get_scales_fn,
        pending,
        tok_clamped,
        dst_row_vecs,
        pages.moe_xs,
        px_i32,
        quad,
    )

    col64 = wave * i32(tiled.TILE) + quad * i32(4)
    if j < n_live:
        for e in fx.range_constexpr(4):
            pages.moe_act_lds[j * i32(tiled.ROWS) + col64 + i32(e)] = _situ(
                gate_v[e], up_v[e], gate_cap, up_cap
            )
    fx.barrier()

    act8_stride = x8_row_bf16(I)
    k_chunk = group64 // i32(2)
    half_in_chunk = group64 % i32(2)
    if tid < i32(128):
        tok_j = tid // i32(8)
        col8 = tid % i32(8)
        safe_j = (tok_j < n_live).select(tok_j, i32(0))
        vals = [
            pages.moe_act_lds[safe_j * i32(tiled.ROWS) + col8 * i32(8) + i32(e)]
            for e in range(8)
        ]
        words, code = mx.mxfp8_lanes(vals)
        if tok_j < n_live:
            a = pages.moe_elist[start + tok_j]
            base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
            col_in_chunk = half_in_chunk * i32(8) + col8
            bufs.moe_act8.vstore(
                base + col_in_chunk * i32(4),
                fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16),
                4,
            )
            if (col8 & i32(3)) == i32(0):
                bufs.moe_act8.vstore(
                    base + i32(tiled.CHUNK // 2) + (col_in_chunk >> i32(2)) * i32(2),
                    fx.Vector.from_elements([code], fx.Int32).bitcast(fx.BFloat16),
                    2,
                )
    if fx.const_expr(I % tiled.CHUNK != 0):
        n_groups64 = I // tiled.ROWS
        if (group64 == i32(n_groups64 - 1)) & (tid >= i32(128)):
            t1 = tid - i32(128)
            tok_j = t1 // i32(8)
            col8 = t1 % i32(8)
            if tok_j < n_live:
                a = pages.moe_elist[start + tok_j]
                base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
                col_in_chunk = i32(8) + col8
                zero4 = fx.Vector.from_elements([i32(0), i32(0)], fx.Int32).bitcast(
                    fx.BFloat16
                )
                bufs.moe_act8.vstore(base + col_in_chunk * i32(4), zero4, 4)
                if (col8 & i32(3)) == i32(0):
                    zero2 = fx.Vector.from_elements([i32(0)], fx.Int32).bitcast(
                        fx.BFloat16
                    )
                    bufs.moe_act8.vstore(
                        base
                        + i32(tiled.CHUNK // 2)
                        + (col_in_chunk >> i32(2)) * i32(2),
                        zero2,
                        2,
                    )
    if fx.const_expr(item_idx is not None):
        _signal_exp_done(ctx, rt, bufs, item_idx, row_groups64, tag, use_iod_ready)
    else:
        fx.barrier()


@flyc.jit
def mt2_up(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    wait_route_iod: bool = False,
    up_depth: int = MT2_UP_DEPTH,
):
    """64-row (``mtiles=2``, 36 groups/expert @ ``I=2304``) 1-wave fused ``gate+up`` A8W4 ``moe_up``."""
    B = rt.ink_rows
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    I = rt.ink_inter
    H = rt.ink_hidden
    pad = getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC and B <= 32):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
        )
    num_items = _build_local_lists(ctx, pages, bufs, B, E_loc, K)
    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    weights = Mxfp4BurstReader(
        w13,
        w13s,
        2 * I,
        H,
        data_policy=mem.CachePolicy.NT,
        scale_policy=mem.CachePolicy.NT,
        gate_up=pad,
    )
    row_groups64 = I // tiled.ROWS
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    total_units = num_items * i32(row_groups64)
    for unit in range(wid, total_units, ctx.workers):
        e_loc, start, n = _item(pages, unit // i32(row_groups64))
        group64 = unit % i32(row_groups64)
        _up_unit_mt2(
            ctx,
            rt,
            pages,
            bufs,
            weights,
            weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
        )


def _resolve_dual_state(
    weights: Mxfp4BurstReader, matrix, row0, row1, quad, chunks_i: int, pre_state
):
    if pre_state is not None:
        return pre_state
    cur0 = weights.cursor(matrix, row0, quad)
    cur1 = weights.cursor(matrix, row1, quad)
    issue_fn, get_scales_fn = weights.make_dual_state(
        cur0, cur1, chunks_i, shared_scale=True
    )
    return issue_fn, get_scales_fn, None


def _preissue_slice_w2(
    weights: Mxfp4BurstReader, cur, k_start_pair, pre_depth: int, enabled: bool
):
    if not enabled:
        return None, None
    data_ptr, scale_ptr, data_base, scale_base, _ = cur
    k_start = k_start_pair * i32(2)
    pre_scales: dict[int, fx.Int32] = {}
    pending = []
    for c in range(pre_depth):
        pending.append(
            fx.Vector(
                mem.load(
                    data_ptr,
                    data_base + (k_start + i32(c)) * i32(256),
                    fx.Int32,
                    4,
                    weights.data_policy,
                )
            )
        )
        if c % 2 == 0:
            p = c // 2
            pre_scales[p] = fx.Int32(
                mem.load(
                    scale_ptr,
                    scale_base + (k_start_pair + i32(p)) * i32(64),
                    fx.Int32,
                    1,
                    weights.scale_policy,
                )
            )
    return pending, pre_scales


@flyc.jit
def _down_compute_mt2_resident(
    ctx,
    pages,
    page_x,
    weights: Mxfp4BurstReader,
    matrix,
    row0,
    row1,
    start,
    n,
    inter: int,
    top_k: int,
    down_depth: int,
    pre_state=None,
):
    """Compute 128-row (32 rows/wave = 2x16 tiles) full-``I`` A8W4 down projection for one resident expert."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)
    dst_row_vecs = x8_cf_row_vecs(chunks_i)
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(tiled.TILE))
    tok_clamped = fx.min(j, n_live - i32(1))
    px_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), page_x.ptr
    )
    px_i32 = fx.make_view(
        px_i32_ptr, fx.make_layout((tiled.TILE * dst_row_vecs * 4,), (1,))
    )

    issue_fn, get_scales_fn, pending = _resolve_dual_state(
        weights, matrix, row0, row1, quad, chunks_i, pre_state
    )

    acc0, acc1 = _run_a8w4_pipe_mt2(
        chunks_i,
        down_depth,
        issue_fn,
        get_scales_fn,
        pending,
        tok_clamped,
        dst_row_vecs,
        page_x,
        px_i32,
        quad,
    )
    if j < n_live:
        a = pages.moe_elist[start + j]
        token = a // i32(top_k)
        wt = pages.moe_wts[a]
        col_base0 = token * i32(DOWN_ROWS_128) + wave * i32(32) + quad * i32(4)
        for e in fx.range_constexpr(4):
            pages.moe_down_acc[col_base0 + i32(e)] = (
                pages.moe_down_acc[col_base0 + i32(e)] + wt * acc0[e]
            )
            pages.moe_down_acc[col_base0 + i32(16 + e)] = (
                pages.moe_down_acc[col_base0 + i32(16 + e)] + wt * acc1[e]
            )


@flyc.jit
def _down_shard_dblbuf_mt2(
    ctx,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    row0,
    row1,
    shard,
    num_shards: int,
    num_items,
    batch: int,
    inter: int,
    top_k: int,
    down_depth: int,
):
    tid = ctx.tid
    chunks_i = -(-inter // tiled.CHUNK)
    act8_base = bufs.moe_act8.address(i32(0))
    act8_row_b = x8_row_bytes(inter)

    _e0, s0, n0 = _item(pages, shard)
    src0 = lambda tok, _s=s0, _n=n0: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
    _gather_x8_lds_live_cf(
        act8_base, src0, act8_row_b, i32(0), chunks_i, page0, tid, n0
    )
    fx.rocdl.asyncmark()
    for idx in range(tid, i32(batch * DOWN_ROWS_128), i32(THREADS)):
        pages.moe_down_acc[idx] = f32(0.0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    step2 = i32(2 * num_shards)
    for base_idx in range(shard, num_items, step2):
        ea, sa, na = _item(pages, base_idx)
        idx_b = base_idx + i32(num_shards)
        if idx_b < num_items:
            _eb, sb, nb = _item(pages, idx_b)
            src_b = lambda tok, _s=sb, _n=nb: pages.moe_elist[
                _s + fx.min(tok, _n - i32(1))
            ]
            _gather_x8_lds_live_cf(
                act8_base, src_b, act8_row_b, i32(0), chunks_i, page1, tid, nb
            )
            fx.rocdl.asyncmark()
        _down_compute_mt2_resident(
            ctx,
            pages,
            page0,
            weights,
            weights.matrix(ea),
            row0,
            row1,
            sa,
            na,
            inter,
            top_k,
            down_depth,
        )
        if idx_b < num_items:
            eb2, sb2, nb2 = _item(pages, idx_b)
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
            idx_c = idx_b + i32(num_shards)
            if idx_c < num_items:
                _ec, sc, nc = _item(pages, idx_c)
                src_c = lambda tok, _s=sc, _n=nc: pages.moe_elist[
                    _s + fx.min(tok, _n - i32(1))
                ]
                _gather_x8_lds_live_cf(
                    act8_base, src_c, act8_row_b, i32(0), chunks_i, page0, tid, nc
                )
                fx.rocdl.asyncmark()
            _down_compute_mt2_resident(
                ctx,
                pages,
                page1,
                weights,
                weights.matrix(eb2),
                row0,
                row1,
                sb2,
                nb2,
                inter,
                top_k,
                down_depth,
            )
            if idx_c < num_items:
                fx.rocdl.wait_asyncmark(0)
                fx.barrier()
    fx.barrier()


def _sum_down_partials_128(
    part_buf, group128, count: int, batch: int, tok, col, slot_stride: int
):
    acc = None
    for s0 in range(0, count, 8):
        s1 = min(s0 + 8, count)
        vals = [
            part_buf.vload(
                (group128 * i32(slot_stride) + i32(s)) * i32(batch * DOWN_ROWS_128)
                + tok * i32(DOWN_ROWS_128)
                + col,
                4,
            )
            for s in range(s0, s1)
        ]
        for v in vals:
            acc = v if acc is None else (acc + v)
    return acc


@flyc.jit
def _down_store_and_fold_128(
    ctx,
    pages,
    bufs,
    group128,
    slot,
    count: int,
    slot_stride: int,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
):
    """Store 128-col ``pages.moe_down_acc`` to ``bufs.moe_down_part``, arrive on ``moe_down_cnt``,
    and have last arriver fold all shards and push 2 consecutive 64-col ``PeerLines`` groups (or ``moe_out``).
    When ``count == 1``, writes directly without touching ``moe_down_part`` or ``moe_down_cnt``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    vecs_per_row = DOWN_ROWS_128 // 4
    total_vecs = batch * vecs_per_row
    per_group = exchange.exchange_lines_per_group(batch)

    if fx.const_expr(count == 1):
        if fx.const_expr(peer is not None):
            for tb in range(wave, i32(2 * per_group), i32(WAVES)):
                sub = tb // i32(per_group)
                block = tb % i32(per_group)
                g64 = group128 * i32(2) + sub
                col_off = sub * i32(tiled.ROWS)
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = token < i32(batch)
                safe_tok = in_capture.select(token, i32(0))
                col8 = (lane % i32(8)) * i32(8)
                values = [
                    in_capture.select(
                        pages.moe_down_acc[
                            safe_tok * i32(DOWN_ROWS_128) + col_off + col8 + i32(e)
                        ],
                        f32(0.0),
                    )
                    for e in range(8)
                ]
                exchange.push_line(
                    peer, codec, g64 * i32(per_group) + block, lane, values, in_capture
                )
            fx.barrier()
        else:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                out_vec = fx.Vector.from_elements(
                    [
                        pages.moe_down_acc[tok * i32(DOWN_ROWS_128) + col + i32(e)]
                        for e in range(4)
                    ],
                    dtype=fx.Float32,
                )
                bufs.moe_out.vstore(
                    tok * i32(hidden) + group128 * i32(DOWN_ROWS_128) + col, out_vec, 4
                )
            fx.barrier()
        return

    part_base = (group128 * i32(slot_stride) + slot) * i32(batch * DOWN_ROWS_128)
    for v in range(tid, i32(total_vecs), i32(THREADS)):
        tok = v // i32(vecs_per_row)
        col = (v % i32(vecs_per_row)) * i32(4)
        vec4 = fx.Vector.from_elements(
            [
                pages.moe_down_acc[tok * i32(DOWN_ROWS_128) + col + i32(e)]
                for e in range(4)
            ],
            dtype=fx.Float32,
        )
        bufs.moe_down_part.vstore(part_base + tok * i32(DOWN_ROWS_128) + col, vec4, 4)

    cnt_idx = group128 * i32(ROUTER_CNT_STRIDE)
    seen = tiled.arrive(ctx, pages.moe_scan, bufs.moe_down_cnt, cnt_idx)
    if seen == i32(count - 1):
        if tid == i32(0):
            bufs.moe_down_cnt.store(cnt_idx, i32(0))
        if fx.const_expr(peer is not None):
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                total = _sum_down_partials_128(
                    bufs.moe_down_part, group128, count, batch, tok, col, slot_stride
                )
                for e in fx.range_constexpr(4):
                    pages.moe_down_acc[tok * i32(DOWN_ROWS_128) + col + i32(e)] = total[
                        e
                    ]
            fx.barrier()
            for tb in range(wave, i32(2 * per_group), i32(WAVES)):
                sub = tb // i32(per_group)
                block = tb % i32(per_group)
                g64 = group128 * i32(2) + sub
                col_off = sub * i32(tiled.ROWS)
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = token < i32(batch)
                safe_tok = in_capture.select(token, i32(0))
                col8 = (lane % i32(8)) * i32(8)
                values = [
                    in_capture.select(
                        pages.moe_down_acc[
                            safe_tok * i32(DOWN_ROWS_128) + col_off + col8 + i32(e)
                        ],
                        f32(0.0),
                    )
                    for e in range(8)
                ]
                exchange.push_line(
                    peer, codec, g64 * i32(per_group) + block, lane, values, in_capture
                )
            fx.barrier()
        else:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                total = _sum_down_partials_128(
                    bufs.moe_down_part, group128, count, batch, tok, col, slot_stride
                )
                out_vec = fx.Vector.from_elements(total, dtype=fx.Float32)
                bufs.moe_out.vstore(
                    tok * i32(hidden) + group128 * i32(DOWN_ROWS_128) + col, out_vec, 4
                )
            fx.barrier()


@flyc.jit
def _down_store_direct_64(
    ctx, pages, bufs, group, batch: int, hidden: int, peer, codec: exchange.LineCodec
):
    """Direct 64-col store/push from ``pages.moe_down_acc`` when ``down_splits == 1``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    total_vecs = batch * (tiled.ROWS // 4)
    if fx.const_expr(peer is not None):
        per_group = exchange.exchange_lines_per_group(batch)
        for block in range(wave, i32(per_group), i32(WAVES)):
            token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
            in_capture = token < i32(batch)
            safe_tok = in_capture.select(token, i32(0))
            col8 = (lane % i32(8)) * i32(8)
            values = [
                in_capture.select(
                    pages.moe_down_acc[safe_tok * i32(tiled.ROWS) + col8 + i32(e)],
                    f32(0.0),
                )
                for e in range(8)
            ]
            exchange.push_line(
                peer, codec, group * i32(per_group) + block, lane, values, in_capture
            )
        fx.barrier()
    else:
        for v in range(tid, i32(total_vecs), i32(THREADS)):
            tok = v // i32(tiled.ROWS // 4)
            col = (v % i32(tiled.ROWS // 4)) * i32(4)
            out_vec = fx.Vector.from_elements(
                [
                    pages.moe_down_acc[tok * i32(tiled.ROWS) + col + i32(e)]
                    for e in range(4)
                ],
                dtype=fx.Float32,
            )
            bufs.moe_out.vstore(
                tok * i32(hidden) + group * i32(tiled.ROWS) + col, out_vec, 4
            )
        fx.barrier()


@flyc.jit
def _down_item_a8w4_slice(
    ctx,
    rt,
    pages,
    bufs,
    page_x,
    weights: Mxfp4BurstReader,
    matrix,
    row,
    start,
    n,
    inter: int,
    top_k: int,
    k_split,
    per: int,
    down_depth: int,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = True,
    prefetch_w2: bool = False,
):
    """64-row Split-K fallback slice when ``num_items < down_shards`` (supports sync & fused async)."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    dst_row_vecs = x8_cf_row_vecs(per)
    cur = weights.cursor(matrix, row, quad)
    k_start_pair = k_split * i32(per // 2)
    src_act = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))]

    pending, pre_scales = _preissue_slice_w2(
        weights,
        cur,
        k_start_pair,
        min(down_depth - 1, per),
        bool(item_idx is not None and prefetch_w2),
    )
    if fx.const_expr(item_idx is not None and prefetch_w2):
        fx.rocdl.sched_barrier(0)
    if fx.const_expr(item_idx is not None):
        _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)
    _gather_x8_lds_live_cf(
        bufs.moe_act8.address(i32(0)),
        src_act,
        x8_row_bytes(inter),
        k_split * i32(per),
        per,
        page_x,
        tid,
        n,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(tiled.TILE))
    tok_clamped = fx.min(j, n_live - i32(1))
    px_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), page_x.ptr
    )
    px_i32 = fx.make_view(
        px_i32_ptr, fx.make_layout((tiled.TILE * dst_row_vecs * 4,), (1,))
    )
    acc0 = _run_a8w4_down_pipe_slice(
        k_start_pair,
        per,
        min(down_depth, per),
        weights,
        cur,
        tok_clamped,
        dst_row_vecs,
        page_x,
        px_i32,
        quad,
        pending=pending,
        pre_scales=pre_scales,
    )
    if j < n_live:
        a = pages.moe_elist[start + j]
        token = a // i32(top_k)
        wt = pages.moe_wts[a]
        col_base = token * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        for e in fx.range_constexpr(4):
            pages.moe_down_acc[col_base + i32(e)] = (
                pages.moe_down_acc[col_base + i32(e)] + wt * acc0[e]
            )
    fx.barrier()


@flyc.jit
def mt2_down(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    down_depth: int = MT2_DOWN_DEPTH,
):
    """128-row (``mtiles=2``, ``36x7=252`` CTAs = 1 wave @ ``H=4608``) A8W4 ``moe_down``
    falling back to 64-row Split-K when ``num_items < down_shards`` (and 64-row ``run_moe_down``
    when ``H % 128 != 0``)."""
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    if fx.const_expr(use_gemv(B)):
        _run_moe_down_gemv(
            ctx, rt, pages, bufs, site=site, use_mxfp8=False, peer=peer, codec=codec
        )
        return
    if fx.const_expr(H % DOWN_ROWS_128 != 0 or I % tiled.ROWS != 0):
        run_moe_down(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            use_mxfp8=False,
            peer=peer,
            codec=codec,
        )
        return
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
    down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
    down_shards = down_expert_shards(H, I, B) if has_down_part else 1
    down_slots = max(down_splits, down_shards)
    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))
    groups_128 = H // DOWN_ROWS_128
    groups_64 = H // tiled.ROWS
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    cols = -(-I // tiled.CHUNK) * tiled.CHUNK
    weights = Mxfp4BurstReader(
        w2,
        w2s,
        H,
        cols,
        data_policy=mem.CachePolicy.NT,
        scale_policy=mem.CachePolicy.NT,
    )
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))

    chunks_i = -(-I // tiled.CHUNK)
    buf_bf16 = mem.gather_bytes(x8_cf_row_vecs(chunks_i) * 16) // 2
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

    if num_items >= i32(down_shards):
        total_units_e = groups_128 * down_shards
        for unit in range(wid, i32(total_units_e), ctx.workers):
            group128 = _rfl_i32(unit % i32(groups_128))
            shard = _rfl_i32(unit // i32(groups_128))
            first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
            row0 = first0 + j
            row1 = first0 + i32(16) + j
            _down_shard_dblbuf_mt2(
                ctx,
                pages,
                bufs,
                page0,
                page1,
                weights,
                row0,
                row1,
                shard,
                down_shards,
                num_items,
                B,
                I,
                K,
                down_depth,
            )
            _down_store_and_fold_128(
                ctx,
                pages,
                bufs,
                group128,
                shard,
                down_shards,
                down_slots,
                B,
                H,
                peer,
                codec,
            )
    else:
        per = chunks_i // down_splits
        total_units = groups_64 * down_splits
        for unit in range(wid, i32(total_units), ctx.workers):
            group = _rfl_i32(unit % i32(groups_64))
            k_split = _rfl_i32(unit // i32(groups_64))
            for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                pages.moe_down_acc[idx] = f32(0.0)
            fx.barrier()
            first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
            row = first + j
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n = _item(pages, item_idx)
                _down_item_a8w4_slice(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    weights,
                    weights.matrix(e_loc),
                    row,
                    start,
                    n,
                    I,
                    K,
                    k_split,
                    per,
                    down_depth,
                )
            if fx.const_expr(down_splits == 1):
                _down_store_direct_64(ctx, pages, bufs, group, B, H, peer, codec)
            else:
                _down_store_and_fold(
                    ctx,
                    pages,
                    bufs,
                    group,
                    k_split,
                    down_splits,
                    down_slots,
                    B,
                    H,
                    peer,
                    codec,
                )


@flyc.jit
def _down_shard_dblbuf_mt2_async(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    row0,
    row1,
    shard,
    num_shards: int,
    num_items,
    batch: int,
    inter: int,
    top_k: int,
    down_depth: int,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
):
    """Double-buffered 128-row Split-Expert ``moe_down`` with per-expert ready polling
    and early ``w2`` prefetch overlapped with zeroing ``moe_down_acc``, ``_wait_exp_ready``,
    and ``moe_act8`` async DMA."""
    tid = ctx.tid
    lane = tid % i32(LANES)
    quad = lane // i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)
    act8_base = bufs.moe_act8.address(i32(0))
    act8_row_b = x8_row_bytes(inter)

    e0, s0, n0 = _item(pages, shard)
    if fx.const_expr(prefetch_w2):
        mat0 = weights.matrix(e0)
        cur0 = weights.cursor(mat0, row0, quad)
        cur1 = weights.cursor(mat0, row1, quad)
        issue0, get_scales0 = weights.make_dual_state(
            cur0, cur1, chunks_i, shared_scale=True
        )
        pre0 = [issue0(k) for k in range(min(down_depth - 1, chunks_i))]
        fx.rocdl.sched_barrier(0)
        for idx in range(tid, i32(batch * DOWN_ROWS_128), i32(THREADS)):
            pages.moe_down_acc[idx] = f32(0.0)
        _wait_exp_ready(ctx, rt, pages, bufs, shard, tag, use_iod_ready)
        src0 = lambda tok, _s=s0, _n=n0: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
        _gather_x8_lds_live_cf(
            act8_base, src0, act8_row_b, i32(0), chunks_i, page0, tid, n0
        )
        fx.rocdl.asyncmark()
        fx.rocdl.wait_asyncmark(0)
        fx.barrier()

        idx1 = shard + i32(num_shards)
        pref1 = i32(0)
        if idx1 < num_items:
            pref1 = _try_exp_ready(ctx, rt, pages, bufs, idx1, tag, use_iod_ready)
            if pref1 != i32(0):
                _e1, s1, n1 = _item(pages, idx1)
                src1 = lambda tok, _s=s1, _n=n1: pages.moe_elist[
                    _s + fx.min(tok, _n - i32(1))
                ]
                _gather_x8_lds_live_cf(
                    act8_base, src1, act8_row_b, i32(0), chunks_i, page1, tid, n1
                )
                fx.rocdl.asyncmark()
        _down_compute_mt2_resident(
            ctx,
            pages,
            page0,
            weights,
            mat0,
            row0,
            row1,
            s0,
            n0,
            inter,
            top_k,
            down_depth,
            pre_state=(issue0, get_scales0, pre0),
        )
        if idx1 < num_items:
            if pref1 == i32(0):
                _wait_exp_ready(ctx, rt, pages, bufs, idx1, tag, use_iod_ready)
                _e1b, s1b, n1b = _item(pages, idx1)
                src1b = lambda tok, _s=s1b, _n=n1b: pages.moe_elist[
                    _s + fx.min(tok, _n - i32(1))
                ]
                _gather_x8_lds_live_cf(
                    act8_base, src1b, act8_row_b, i32(0), chunks_i, page1, tid, n1b
                )
                fx.rocdl.asyncmark()
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()

        step2 = i32(2 * num_shards)
        for base_idx in range(idx1, num_items, step2):
            ea, sa, na = _item(pages, base_idx)
            idx_b = base_idx + i32(num_shards)
            pref_b = i32(0)
            if idx_b < num_items:
                pref_b = _try_exp_ready(ctx, rt, pages, bufs, idx_b, tag, use_iod_ready)
                if pref_b != i32(0):
                    _eb, sb, nb = _item(pages, idx_b)
                    src_b = lambda tok, _s=sb, _n=nb: pages.moe_elist[
                        _s + fx.min(tok, _n - i32(1))
                    ]
                    _gather_x8_lds_live_cf(
                        act8_base, src_b, act8_row_b, i32(0), chunks_i, page0, tid, nb
                    )
                    fx.rocdl.asyncmark()
            _down_compute_mt2_resident(
                ctx,
                pages,
                page1,
                weights,
                weights.matrix(ea),
                row0,
                row1,
                sa,
                na,
                inter,
                top_k,
                down_depth,
            )
            if idx_b < num_items:
                eb2, sb2, nb2 = _item(pages, idx_b)
                if pref_b == i32(0):
                    _wait_exp_ready(ctx, rt, pages, bufs, idx_b, tag, use_iod_ready)
                    src_b2 = lambda tok, _s=sb2, _n=nb2: pages.moe_elist[
                        _s + fx.min(tok, _n - i32(1))
                    ]
                    _gather_x8_lds_live_cf(
                        act8_base, src_b2, act8_row_b, i32(0), chunks_i, page0, tid, nb2
                    )
                    fx.rocdl.asyncmark()
                fx.rocdl.wait_asyncmark(0)
                fx.barrier()
                idx_c = idx_b + i32(num_shards)
                pref_c = i32(0)
                if idx_c < num_items:
                    pref_c = _try_exp_ready(
                        ctx, rt, pages, bufs, idx_c, tag, use_iod_ready
                    )
                    if pref_c != i32(0):
                        _ec, sc, nc = _item(pages, idx_c)
                        src_c = lambda tok, _s=sc, _n=nc: pages.moe_elist[
                            _s + fx.min(tok, _n - i32(1))
                        ]
                        _gather_x8_lds_live_cf(
                            act8_base,
                            src_c,
                            act8_row_b,
                            i32(0),
                            chunks_i,
                            page1,
                            tid,
                            nc,
                        )
                        fx.rocdl.asyncmark()
                _down_compute_mt2_resident(
                    ctx,
                    pages,
                    page0,
                    weights,
                    weights.matrix(eb2),
                    row0,
                    row1,
                    sb2,
                    nb2,
                    inter,
                    top_k,
                    down_depth,
                )
                if idx_c < num_items:
                    if pref_c == i32(0):
                        _wait_exp_ready(ctx, rt, pages, bufs, idx_c, tag, use_iod_ready)
                        _ec2, sc2, nc2 = _item(pages, idx_c)
                        src_c2 = lambda tok, _s=sc2, _n=nc2: pages.moe_elist[
                            _s + fx.min(tok, _n - i32(1))
                        ]
                        _gather_x8_lds_live_cf(
                            act8_base,
                            src_c2,
                            act8_row_b,
                            i32(0),
                            chunks_i,
                            page1,
                            tid,
                            nc2,
                        )
                        fx.rocdl.asyncmark()
                    fx.rocdl.wait_asyncmark(0)
                    fx.barrier()
    else:
        for idx in range(tid, i32(batch * DOWN_ROWS_128), i32(THREADS)):
            pages.moe_down_acc[idx] = f32(0.0)
        _wait_exp_ready(ctx, rt, pages, bufs, shard, tag, use_iod_ready)
        src0 = lambda tok, _s=s0, _n=n0: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
        _gather_x8_lds_live_cf(
            act8_base, src0, act8_row_b, i32(0), chunks_i, page0, tid, n0
        )
        fx.rocdl.asyncmark()
        fx.rocdl.wait_asyncmark(0)
        fx.barrier()

        step2 = i32(2 * num_shards)
        for base_idx in range(shard, num_items, step2):
            ea, sa, na = _item(pages, base_idx)
            idx_b = base_idx + i32(num_shards)
            pref_b = i32(0)
            if idx_b < num_items:
                pref_b = _try_exp_ready(ctx, rt, pages, bufs, idx_b, tag, use_iod_ready)
                if pref_b != i32(0):
                    _eb, sb, nb = _item(pages, idx_b)
                    src_b = lambda tok, _s=sb, _n=nb: pages.moe_elist[
                        _s + fx.min(tok, _n - i32(1))
                    ]
                    _gather_x8_lds_live_cf(
                        act8_base, src_b, act8_row_b, i32(0), chunks_i, page1, tid, nb
                    )
                    fx.rocdl.asyncmark()
            _down_compute_mt2_resident(
                ctx,
                pages,
                page0,
                weights,
                weights.matrix(ea),
                row0,
                row1,
                sa,
                na,
                inter,
                top_k,
                down_depth,
            )
            if idx_b < num_items:
                eb2, sb2, nb2 = _item(pages, idx_b)
                if pref_b == i32(0):
                    _wait_exp_ready(ctx, rt, pages, bufs, idx_b, tag, use_iod_ready)
                    src_b2 = lambda tok, _s=sb2, _n=nb2: pages.moe_elist[
                        _s + fx.min(tok, _n - i32(1))
                    ]
                    _gather_x8_lds_live_cf(
                        act8_base, src_b2, act8_row_b, i32(0), chunks_i, page1, tid, nb2
                    )
                    fx.rocdl.asyncmark()
                fx.rocdl.wait_asyncmark(0)
                fx.barrier()
                idx_c = idx_b + i32(num_shards)
                pref_c = i32(0)
                if idx_c < num_items:
                    pref_c = _try_exp_ready(
                        ctx, rt, pages, bufs, idx_c, tag, use_iod_ready
                    )
                    if pref_c != i32(0):
                        _ec, sc, nc = _item(pages, idx_c)
                        src_c = lambda tok, _s=sc, _n=nc: pages.moe_elist[
                            _s + fx.min(tok, _n - i32(1))
                        ]
                        _gather_x8_lds_live_cf(
                            act8_base,
                            src_c,
                            act8_row_b,
                            i32(0),
                            chunks_i,
                            page0,
                            tid,
                            nc,
                        )
                        fx.rocdl.asyncmark()
                _down_compute_mt2_resident(
                    ctx,
                    pages,
                    page1,
                    weights,
                    weights.matrix(eb2),
                    row0,
                    row1,
                    sb2,
                    nb2,
                    inter,
                    top_k,
                    down_depth,
                )
                if idx_c < num_items:
                    if pref_c == i32(0):
                        _wait_exp_ready(ctx, rt, pages, bufs, idx_c, tag, use_iod_ready)
                        _ec2, sc2, nc2 = _item(pages, idx_c)
                        src_c2 = lambda tok, _s=sc2, _n=nc2: pages.moe_elist[
                            _s + fx.min(tok, _n - i32(1))
                        ]
                        _gather_x8_lds_live_cf(
                            act8_base,
                            src_c2,
                            act8_row_b,
                            i32(0),
                            chunks_i,
                            page0,
                            tid,
                            nc2,
                        )
                        fx.rocdl.asyncmark()
                    fx.rocdl.wait_asyncmark(0)
                    fx.barrier()
    fx.barrier()


@flyc.jit
def run_moe_up_down_fused_fp4(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    wait_route_iod: bool = False,
    up_depth: int = MT2_UP_DEPTH,
    down_depth: int = MT2_DOWN_DEPTH,
    prefetch_w2: bool = True,
    balance_cta: bool = True,
):
    """Single-phase fused ``mt2_up -> mt2_down`` for MXFP4 (``B > GEMV_MAX_BATCH``,
    ``H % 128 == 0``, ``I % 64 == 0``): 0 ``Sync.GRID``, 1 ``_build_local_lists``,
    per-expert ``IodFlags`` handover (``row_groups64`` arrivals/expert), ``w2`` tail-prefetch,
    and reverse CTA balancing (``dn_wid = (workers - 1) - wid``)."""
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    pad = getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    use_iod_ready = use_iod_exp_ready(E_loc, B, K)
    tag = iod.iod_step_pos_tag(step, site, sub_id=2)

    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC and B <= 32):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
        )

    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))

    # --- Part 1: mt2_up (64-row, row_groups64 arrivals/expert) ---
    row_groups64 = I // tiled.ROWS
    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    up_weights = Mxfp4BurstReader(
        w13,
        w13s,
        2 * I,
        H,
        data_policy=mem.CachePolicy.NT,
        scale_policy=mem.CachePolicy.NT,
        gate_up=pad,
    )
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    total_up_units = num_items * i32(row_groups64)

    for unit in range(wid, total_up_units, ctx.workers):
        item_idx = _rfl_i32(unit // i32(row_groups64))
        group64 = _rfl_i32(unit % i32(row_groups64))
        e_loc, start, n = _item(pages, item_idx)
        _up_unit_mt2(
            ctx,
            rt,
            pages,
            bufs,
            up_weights,
            up_weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
            item_idx=item_idx,
            row_groups64=row_groups64,
            tag=tag,
            use_iod_ready=use_iod_ready,
        )

    # --- Part 2: mt2_down (128-row, S=down_shards -> 252 CTAs = 1 wave @ H=4608, 0 Sync.GRID) ---
    has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
    down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
    down_shards = down_expert_shards(H, I, B) if has_down_part else 1
    down_slots = max(down_splits, down_shards)
    groups_128 = H // DOWN_ROWS_128
    groups_64 = H // tiled.ROWS
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    cols = -(-I // tiled.CHUNK) * tiled.CHUNK
    dn_weights = Mxfp4BurstReader(
        w2,
        w2s,
        H,
        cols,
        data_policy=mem.CachePolicy.NT,
        scale_policy=mem.CachePolicy.NT,
    )

    chunks_i = -(-I // tiled.CHUNK)
    buf_bf16 = mem.gather_bytes(x8_cf_row_vecs(chunks_i) * 16) // 2
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

    dn_wid = (
        _rfl_i32((ctx.workers - i32(1)) - wid) if fx.const_expr(balance_cta) else wid
    )

    if num_items >= i32(down_shards):
        total_units_e = groups_128 * down_shards
        for unit in range(dn_wid, i32(total_units_e), ctx.workers):
            group128 = _rfl_i32(unit % i32(groups_128))
            shard = _rfl_i32(unit // i32(groups_128))
            first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
            row0 = first0 + j
            row1 = first0 + i32(16) + j
            _down_shard_dblbuf_mt2_async(
                ctx,
                rt,
                pages,
                bufs,
                page0,
                page1,
                dn_weights,
                row0,
                row1,
                shard,
                down_shards,
                num_items,
                B,
                I,
                K,
                down_depth,
                tag,
                use_iod_ready,
                prefetch_w2,
            )
            _down_store_and_fold_128(
                ctx,
                pages,
                bufs,
                group128,
                shard,
                down_shards,
                down_slots,
                B,
                H,
                peer,
                codec,
            )
    else:
        per = chunks_i // down_splits
        total_units = groups_64 * down_splits
        for unit in range(dn_wid, i32(total_units), ctx.workers):
            group = _rfl_i32(unit % i32(groups_64))
            k_split = _rfl_i32(unit // i32(groups_64))
            for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                pages.moe_down_acc[idx] = f32(0.0)
            fx.barrier()
            first = group * i32(tiled.ROWS) + wave * i32(tiled.TILE)
            row = first + j
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n = _item(pages, item_idx)
                _down_item_a8w4_slice(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    dn_weights,
                    dn_weights.matrix(e_loc),
                    row,
                    start,
                    n,
                    I,
                    K,
                    k_split,
                    per,
                    down_depth,
                    item_idx=item_idx,
                    tag=tag,
                    use_iod_ready=use_iod_ready,
                    prefetch_w2=prefetch_w2,
                )
            if fx.const_expr(down_splits == 1):
                _down_store_direct_64(ctx, pages, bufs, group, B, H, peer, codec)
            else:
                _down_store_and_fold(
                    ctx,
                    pages,
                    bufs,
                    group,
                    k_split,
                    down_splits,
                    down_slots,
                    B,
                    H,
                    peer,
                    codec,
                )


# ---------------------------------------------------------------------------
# Phase & LayerSpec builders
# ---------------------------------------------------------------------------


def make_router_phases(
    config: Inkling2Config,
    engine: Inkling2Engine,
    bufs: dict[str, Buffer],
    pages: dict[str, Page],
    *,
    sync_before: Sync = Sync.GRID,
    fused_iod: bool | None = None,
) -> tuple[Phase, ...]:
    """Build the EP-filtered router phase(s): fused single-phase ``moe_router_ep`` when IOD
    sync is available and enabled, else two-phase ``moe_router_gemm`` -> ``moe_router_select_ep``."""
    use_fused = (
        (engine.use_iod_flags and rtm.IOD_SYNC)
        if fused_iod is None
        else bool(fused_iod)
    )
    if use_fused:
        return (
            Phase(
                "moe_router_ep",
                moe_router_ep,
                pages=(pages["moe_xs"], pages["moe_route_lds"], CONTROL),
                reads=(bufs["moe_x"], bufs["moe_router_part"], bufs["moe_logits"]),
                writes=(
                    bufs["moe_router_part"],
                    bufs["moe_logits"],
                    bufs["moe_router_cnt"],
                    bufs["moe_x8"],
                    bufs["moe_route"],
                ),
                sync_before=sync_before,
            ),
        )
    return (
        Phase(
            "moe_router_gemm",
            moe_router_gemm,
            pages=(pages["moe_xs"], pages["moe_route_lds"]),
            reads=(bufs["moe_x"],),
            writes=(
                bufs["moe_router_part"],
                bufs["moe_logits"],
                bufs["moe_router_cnt"],
                bufs["moe_x8"],
            ),
            sync_before=sync_before,
        ),
        Phase(
            "moe_router_select_ep",
            moe_router_select_ep,
            pages=(pages["moe_route_lds"],),
            reads=(bufs["moe_logits"],),
            writes=(bufs["moe_route"],),
            sync_before=Sync.GRID,
        ),
    )


def make_moe_phases(
    config: Inkling2Config,
    engine: Inkling2Engine,
    bufs: dict[str, Buffer],
    pages: dict[str, Page],
    *,
    is_mxfp8: bool,
    sync_before: Sync = Sync.GRID,
    fused_router: bool | None = None,
) -> tuple[Phase, ...]:
    """Build ``moe_router_ep -> moe_up -> moe_down`` phases for an MXFP4 or MXFP8 MoE layer."""
    router = make_router_phases(
        config, engine, bufs, pages, sync_before=sync_before, fused_iod=fused_router
    )
    list_pages = (
        pages["moe_ids"],
        pages["moe_wts"],
        pages["moe_elist"],
        pages["moe_emask"],
        pages["moe_items"],
        pages["moe_scan"],
    )
    up_body = moe_up_mxfp8 if is_mxfp8 else moe_up_mxfp4
    down_body = moe_down_mxfp8 if is_mxfp8 else moe_down_mxfp4
    up_extra = (
        (bufs["moe_up_part"], bufs["moe_up_cnt"])
        if up_k_splits(config.hidden_size, config.local_inter_dim, engine.rows) > 1
        else ()
    )
    down_extra = (
        (bufs["moe_down_part"], bufs["moe_down_cnt"])
        if down_k_splits(config.hidden_size, config.local_inter_dim, engine.rows) > 1
        else ()
    )
    up_reads = (
        (bufs["moe_x"], bufs["moe_route"])
        if use_gemv(engine.rows)
        else (bufs["moe_x8"], bufs["moe_route"])
    )
    up_phase = Phase(
        "moe_up_mxfp8" if is_mxfp8 else "moe_up_mxfp4",
        up_body,
        pages=(pages["moe_xs"], pages["moe_act_lds"], *list_pages),
        reads=up_reads,
        writes=(bufs["moe_act8"], *up_extra),
        sync_before=Sync.GRID,
    )
    down_phase = Phase(
        "moe_down_mxfp8" if is_mxfp8 else "moe_down_mxfp4",
        down_body,
        pages=(pages["moe_xs"], pages["moe_down_acc"], *list_pages),
        reads=(bufs["moe_act8"], bufs["moe_route"]),
        writes=(bufs["moe_out"], *down_extra),
        sync_before=Sync.GRID,
    )
    return (*router, up_phase, down_phase)


def make_moe_layer(
    config: Inkling2Config,
    engine: Inkling2Engine,
    bufs: dict[str, Buffer],
    pages: dict[str, Page],
    *,
    is_mxfp8: bool,
    name: str | None = None,
    sync_before: Sync = Sync.GRID,
    fused_router: bool | None = None,
) -> LayerSpec:
    """Build a standalone ``LayerSpec`` for an MXFP4 or MXFP8 Inkling-2 MoE layer."""
    layer_name = name or ("moe_mxfp8" if is_mxfp8 else "moe_mxfp4")
    phases = make_moe_phases(
        config,
        engine,
        bufs,
        pages,
        is_mxfp8=is_mxfp8,
        sync_before=sync_before,
        fused_router=fused_router,
    )
    return LayerSpec(
        layer_name,
        phases,
        aliases=((pages["moe_act_lds"], pages["moe_down_acc"]),),
    )


__all__ = [
    "DOWN_DEPTH",
    "DOWN_ROWS_128",
    "EXPERT_TOKENS",
    "GEMV_DOWN_DEPTH_FP4",
    "GEMV_DOWN_DEPTH_FP8",
    "GEMV_DOWN_PER_UNIT",
    "GEMV_MAX_BATCH",
    "GEMV_UP_DEPTH_FP4",
    "GEMV_UP_DEPTH_FP8",
    "GEMV_UP_PER_UNIT",
    "IOD_EXP_SLOTS",
    "ITEM_WORDS",
    "MAX_IOD_ROUTER_UNITS",
    "MAX_ROUTER_UNITS",
    "MT2_DOWN_DEPTH",
    "MT2_UP_DEPTH",
    "ROUTER_CNT_STRIDE",
    "ROUTER_GEMV_GROUPS",
    "UP_DEPTH",
    "Mxfp4BurstReader",
    "can_fuse_fp4_moe",
    "down_expert_shards",
    "down_k_splits",
    "make_moe_layer",
    "make_moe_phases",
    "make_router_phases",
    "mask_words",
    "max_local_items",
    "mfma_a8w4",
    "moe_buffers",
    "moe_constants",
    "moe_down_mxfp4",
    "moe_down_mxfp8",
    "moe_pages",
    "moe_router_ep",
    "moe_router_gemm",
    "moe_router_select_ep",
    "moe_up_mxfp4",
    "moe_up_mxfp8",
    "mt2_down",
    "mt2_up",
    "preload_router_first_row",
    "quantize_x8_row",
    "route_words",
    "router_gemv_groups",
    "router_gemv_splits",
    "router_plan",
    "run_moe_down",
    "run_moe_up",
    "run_moe_up_down_fused_fp4",
    "up_k_splits",
    "use_gemv",
    "use_iod_exp_ready",
    "use_mt2_fp4",
    "x8_cf_row_vecs",
    "x8_row_bf16",
    "x8_row_bytes",
]
