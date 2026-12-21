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
from ...blocks.dpp import wave_fmax_dpp
from ...blocks.mxfp8 import Mxfp8BurstReader, Mxfp8ShuffledMx, ShuffledMxGemv
from ...blocks.pipeline import pipelined
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...runtime_iod import IodFlags
from ...spec import Buffer, DType, Page, Scope
from . import engine as ink_engine
from . import iod
from .config import Inkling2Config
from .engine import Inkling2Engine, WeightKind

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
"""Tokens per expert worklist chunk for ``rows <= 32`` (one MFMA token tile)."""

WIDE_EXPERT_TOKENS = 32
"""Tokens per expert worklist chunk for ``rows > 32`` (2 x 16 M-tiles in registers)."""

WIDE_BATCH_TILE = 32
"""Output-row tile size for wide (``rows > 32``) router GEMM and fallback accumulation."""

WIDE_SLICE_CHUNKS = 3
"""K-chunks per double-buffered LDS stage slice for wide (``rows > 32``) ``moe_up`` / ``moe_down``."""

WIDE_M16_TOKENS = 16
"""Fast-path token tile width for wide worklist items with ``n <= 16``."""

WIDE_M16_UP_SLICE_CHUNKS = 9
"""K-chunks per ping-pong LDS slice in wide ``M=16`` A8W4 ``moe_up`` (4 slices @ H=4608, 48 KiB)."""

WIDE_M16_DOWN_SLICE_CHUNKS = 18
"""K-chunks in single-buffered LDS stage for wide ``M=16`` A8W4 ``moe_down`` (1 slice @ I=2304, 44 KiB)."""

WIDE_M32_SLICE_CHUNKS = 5
"""K-chunks per ping-pong LDS slice in wide ``M=32`` (``17 <= n <= 32``) A8W4 (48 KiB)."""

MAX_DOWN_K_SPLITS = 24
"""Max Split-K slices supported by bitmask/split counters in ``moe_down``."""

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

MT2_FP8_UP_DEPTH = 6
"""In-flight K chunks for mtiles=2 A8W8 ``moe_up`` software pipelining."""

MT2_FP8_DOWN_DEPTH = 6
"""In-flight K chunks for mtiles=2 A8W8 ``moe_down`` software pipelining."""

FP8_WIDE_SWIZZLE_XOR = False
"""Whether wide MXFP8 LDS activation staging uses power-of-2 XOR swizzle (32 vecs, stride 10/chunk) vs ``x8_cf_row_vecs`` (30 vecs)."""


def x8_cf_row_vecs(chunks: int) -> int:
    """Least 16-byte-unit LDS row stride >= ``chunks * 9`` that is ``2 mod 4`` (zero ``ds_read_b128`` conflicts)."""
    return tiled.conflict_free_units(chunks * (tiled.MX_ROW // 8))


def _x8_stage_vecs(
    slice_chunks: int, *, conflict_free: bool = False, swizzle_xor: bool = False
) -> int:
    """16-byte-unit LDS row stride for ``_gather_x8_slice_lds`` and MXFP8 readers."""
    if swizzle_xor:
        if slice_chunks == 3:
            return 32
        if slice_chunks == 1:
            return 16
    return (
        x8_cf_row_vecs(slice_chunks)
        if conflict_free
        else (tiled.mx_row_stride(slice_chunks) // 8)
    )


def use_mt2_fp4(hidden_size: int, local_inter_dim: int, batch: int) -> bool:
    """Whether ``(H, I, B)`` uses the mtiles=2 A8W4 MXFP4 ``moe_up`` / ``moe_down`` kernels."""
    return (
        (not use_gemv(batch))
        and (hidden_size % DOWN_ROWS_128 == 0)
        and (local_inter_dim % tiled.ROWS == 0)
    )


def use_mt2_fp8_wide(hidden_size: int, local_inter_dim: int, batch: int) -> bool:
    """Whether ``(H, I, B)`` uses the mtiles=2 A8W8 MXFP8 wide ``moe_up`` / ``moe_down`` kernels."""
    return (
        (batch > WIDE_BATCH_TILE)
        and (hidden_size % DOWN_ROWS_128 == 0)
        and (local_inter_dim % tiled.ROWS == 0)
    )


def can_fuse_fp4_moe(hidden_size: int, local_inter_dim: int, batch: int) -> bool:
    """Whether MXFP4 ``moe_up -> moe_down`` can fuse inside ``island_b`` with 0 ``Sync.GRID``."""
    return bool(rtm.IOD_SYNC) and use_mt2_fp4(hidden_size, local_inter_dim, batch)


def can_fuse_fp8_moe(hidden_size: int, local_inter_dim: int, batch: int) -> bool:
    """Whether wide MXFP8 ``moe_up -> moe_down`` can fuse inside ``island_c`` with 0 ``Sync.GRID``."""
    return bool(rtm.IOD_SYNC) and use_mt2_fp8_wide(hidden_size, local_inter_dim, batch)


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


def wide_router_plan(num_experts: int, hidden_size: int, batch: int) -> tiled.SplitK:
    """M-aware Split-K plan for wide (``batch > 32``) BF16 router GEMM ``[B, H] @ [E, H].T``.

    Keeps total GEMM work units ``m_blocks * groups * splits`` within a single wave of the
    ``X_READY``-covered worker pool while leaving idle CUs for overlapped ``quantize_x8_row``
    (e.g. ``splits = 12, 6, 4, 4`` at ``B = 64, 128, 192, 256`` for ``E=384, H=4608``).
    """
    base_plan = router_plan(num_experts, hidden_size)
    m_blocks = -(-batch // WIDE_BATCH_TILE)
    eff_pool = min(MAX_ROUTER_UNITS, max(m_blocks * base_plan.units, batch))
    target_units = max(eff_pool - batch, (eff_pool * 3) // 4)
    chunks = -(-hidden_size // tiled.CHUNK)
    max_s = min(
        base_plan.splits, max(1, target_units // max(1, m_blocks * base_plan.groups))
    )
    splits = 1
    for s in range(1, max_s + 1):
        if chunks % s == 0:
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


def down_k_splits(hidden_size: int, local_inter_dim: int, batch: int) -> int:
    """Auto-select compile-time K-splits for ``run_moe_down``.

    Returns the largest divisor ``s <= MAX_DOWN_K_SPLITS`` of ``I // 256`` (aligning K-slices on
    256-col ``e8m0_shuffle`` tiles so ``per`` is even and preserves 2-chunk scale-dword caching)
    with ``(H // 64) * s <= 256`` when ``I % 256 == 0`` (``s = 3 -> 216`` CUs at
    ``H=4608, I=2304`` for both ``PeerLines`` at ``B <= 4`` and tiled MFMA at ``B > 4``),
    else ``1``.
    """
    if local_inter_dim % 256 != 0:
        return 1
    out_groups = hidden_size // tiled.ROWS
    chunks = local_inter_dim // 256
    best = 1
    for s in range(1, min(chunks, MAX_DOWN_K_SPLITS) + 1):
        if chunks % s == 0 and out_groups * s <= MAX_ROUTER_UNITS:
            best = s
    return best


def down_expert_shards(hidden_size: int, local_inter_dim: int, batch: int) -> int:
    """Expert-shard count for ``run_moe_down`` at ``1 < B <= WIDE_BATCH_TILE`` when ``num_items >= S``.

    For ``H=4608`` (``groups_h=72``), ``S=7`` produces ``504`` same-XCD units across 256 CUs
    (98.4% CU utilization vs 84.4% at 216 Split-K units) while running full ``I``-wide K loops
    per expert with double-buffered ``moe_xs`` DMA and 3.5x fewer expert switches. For ``B > 32``,
    expert-major scatter-accumulate replaces 7-way sharding so this returns ``1``.
    """
    if (
        use_gemv(batch)
        or batch > WIDE_BATCH_TILE
        or down_k_splits(hidden_size, local_inter_dim, batch) <= 1
    ):
        return 1
    out_groups = hidden_size // tiled.ROWS
    if out_groups >= 64 and out_groups * 7 <= 2 * MAX_ROUTER_UNITS:
        return 7
    return down_k_splits(hidden_size, local_inter_dim, batch)


def expert_tokens_for(batch: int) -> int:
    """Chunk size in tokens per worklist item (``32`` for ``rows > 32``, ``16`` otherwise)."""
    return WIDE_EXPERT_TOKENS if batch > WIDE_BATCH_TILE else EXPERT_TOKENS


def router_active_ctas(num_experts: int, hidden_size: int, batch: int) -> int:
    """Upper bound of CTAs participating in ``moe_router_ep`` (for ``INK_IOD_X_READY_BASE`` polling)."""
    if use_gemv(batch):
        return min(MAX_ROUTER_UNITS, -(-num_experts // WAVES))
    plan = router_plan(num_experts, hidden_size)
    if batch <= WIDE_BATCH_TILE:
        return (
            (plan.units + batch)
            if (plan.units + batch <= MAX_ROUTER_UNITS)
            else max(plan.units, batch)
        )
    m_blocks = -(-batch // WIDE_BATCH_TILE)
    return min(MAX_ROUTER_UNITS, max(m_blocks * plan.units, batch))


def _route_offsets(
    batch: int, top_k: int, local_experts: int
) -> tuple[int, int, int, int]:
    """HBM offsets inside ``moe_route`` for ``batch > 32`` worklist metadata:
    ``(work_base, items_base, tok_base, wt_base)``."""
    picks = batch * top_k
    work_base = batch * (1 + 2 * top_k)
    items_base = work_base + 1
    tok_base = items_base + ITEM_WORDS * max_local_items(local_experts, batch, top_k)
    wt_base = tok_base + picks
    return work_base, items_base, tok_base, wt_base


def route_words(batch: int, top_k: int, local_experts: int = 0) -> int:
    """i32 words of compact local routing metadata ``moe_route``:

    * ``[0 .. B)``: ``count[b]`` in ``[0, top_k]`` (number of local experts selected by token ``b``)
    * ``[B .. B + B*top_k)``: ``local_expert[b, s]`` in ``[0, E_loc)`` or ``-1``
    * ``[B + B*top_k .. B + 2*B*top_k)``: FP32 routing weight bitcast to i32 (or ``0``)
    * For ``B > 32``, appends the skew-split worklist ``(num_items, items[3*M_max], tok[P], wt[P])``.
    """
    base = batch * (1 + 2 * top_k)
    if batch <= WIDE_BATCH_TILE:
        return base
    picks = batch * top_k
    m_max = (
        max_local_items(local_experts, batch, top_k)
        if local_experts > 0
        else max(1, picks)
    )
    return base + 1 + ITEM_WORDS * m_max + 2 * picks


def max_local_items(local_experts: int, batch: int, top_k: int) -> int:
    """Upper bound on token chunks across local active experts."""
    picks = batch * top_k
    chunk_toks = expert_tokens_for(batch)
    return max(1, min(local_experts, picks) + picks // chunk_toks)


def gather_bytes_rows(
    row_bytes: int, max_rows: int = tiled.TILE, threads: int = THREADS
) -> int:
    """LDS bytes written by ``_gather_x8_slice_lds`` for ``max_rows`` rows of ``row_bytes``."""
    return -(-max_rows * row_bytes // (threads * 16)) * threads * 16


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
    sig_iod = bool(rtm.IOD_SYNC) if signal_route_iod is None else bool(signal_route_iod)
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
        "ink_down_k_splits": down_k_splits(
            config.hidden_size, config.local_inter_dim, engine.rows
        ),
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
    r_plan = wide_router_plan(E, H, B) if B > WIDE_BATCH_TILE else plan
    out_groups = H // tiled.ROWS
    max_items = max_local_items(E_loc, B, K)
    down_s = down_k_splits(H, I, B)
    down_slots = max(down_s, down_expert_shards(H, I, B))
    m_blocks = -(-B // WIDE_BATCH_TILE) if B > WIDE_BATCH_TILE else 1
    if B > WIDE_BATCH_TILE:
        # Expert-major scatter-accumulate into MALL-resident [B, H] FP32 (7x smaller than m-chunk partials)
        down_part_count = max(1, B * H)
        down_cnt_count = max(1, out_groups * ROUTER_CNT_STRIDE)
    else:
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
    if use_gemv(B):
        router_cnt_count = max(plan.groups, router_gemv_groups(E) * ROUTER_CNT_STRIDE)
    elif B <= WIDE_BATCH_TILE:
        router_cnt_count = plan.groups
    else:
        router_cnt_count = (plan.groups * (m_blocks + 1) + 9) * ROUTER_CNT_STRIDE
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
            "moe_router_part", DType.F32, Scope.DEVICE, max(1, r_plan.partial_count(B))
        ),
        "moe_logits": Buffer("moe_logits", DType.F32, Scope.DEVICE, B * plan.padded),
        "moe_router_cnt": Buffer(
            "moe_router_cnt", DType.I32, Scope.DEVICE, router_cnt_count
        ),
        "moe_x8": Buffer("moe_x8", DType.BF16, Scope.DEVICE, x8_count),
        "moe_route": Buffer(
            "moe_route", DType.I32, Scope.DEVICE, route_words(B, K, E_loc)
        ),
        "moe_act8": Buffer("moe_act8", DType.BF16, Scope.DEVICE, act8_count),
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
    if B > WIDE_BATCH_TILE:
        chunks_h = -(-H // tiled.CHUNK)
        chunks_i = -(-I // tiled.CHUNK)
        slice_c = min(
            WIDE_M32_SLICE_CHUNKS if mt2_fp4 else WIDE_SLICE_CHUNKS,
            max(chunks_h, chunks_i),
        )
        slice_vecs = max(x8_cf_row_vecs(slice_c), tiled.mx_row_stride(slice_c) // 8)
        dbl_slice_bf16 = 2 * (
            gather_bytes_rows(slice_vecs * 16, WIDE_EXPERT_TOKENS) // 2
        )
        if mt2_fp4:
            m16_up_c = min(WIDE_M16_UP_SLICE_CHUNKS, chunks_h)
            m16_dn_c = min(WIDE_M16_DOWN_SLICE_CHUNKS, chunks_i)
            m16_up_bf16 = 2 * (
                gather_bytes_rows(x8_cf_row_vecs(m16_up_c) * 16, WIDE_M16_TOKENS) // 2
            )
            m16_dn_bf16 = (
                gather_bytes_rows(x8_cf_row_vecs(m16_dn_c) * 16, WIDE_M16_TOKENS) // 2
            )
            dbl_slice_bf16 = max(dbl_slice_bf16, m16_up_bf16, m16_dn_bf16)
        router_stage_bf16 = tiled.stage_page("moe_xs", WIDE_BATCH_TILE).count
        route_score_bf16 = WAVES * (-(-config.num_experts // 32) * 32) * 2
        emask_bf16 = (E_loc * (mask_words(B) + 1)) * 2
        xs_count = max(router_stage_bf16, dbl_slice_bf16, route_score_bf16, emask_bf16)
        down_acc_cols = DOWN_ROWS_128 if mt2_fp4 else tiled.ROWS
        down_acc_count = (
            1 if down_k_splits(H, I, B) > 1 else WIDE_BATCH_TILE * down_acc_cols
        )
        return {
            "moe_xs": Page("moe_xs", DType.BF16, xs_count),
            "moe_route_lds": Page(
                "moe_route_lds", DType.I32, max(128, 3 * WAVES * K + 2 * K)
            ),
            "moe_act_lds": Page(
                "moe_act_lds", DType.F32, WIDE_EXPERT_TOKENS * tiled.ROWS
            ),
            "moe_down_acc": Page("moe_down_acc", DType.F32, down_acc_count),
            "moe_ids": Page("moe_ids", DType.I32, 1),
            "moe_wts": Page("moe_wts", DType.F32, 1),
            "moe_elist": Page("moe_elist", DType.I32, 1),
            "moe_emask": Page("moe_emask", DType.I32, 1),
            "moe_items": Page("moe_items", DType.I32, 1),
            "moe_scan": Page("moe_scan", DType.I32, 4),
        }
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
def _router_after_fold(ctx, rt, pages, bufs, plan, batch: int, tag0, group, split):
    """Per-group atomic last-arriver fold of Split-K router partials into ``bufs.moe_logits``."""
    seen = tiled.arrive(ctx, pages.moe_route_lds, bufs.moe_router_cnt, group)
    if seen == i32(plan.splits - 1):
        if ctx.tid == i32(0):
            bufs.moe_router_cnt.store(group, i32(0))
        _fold_router_group(ctx, bufs, plan, batch, group)
        iod.signal_iod(
            rt.sync,
            iod.INK_IOD_ROUTE_READY_BASE + 1,
            plan.groups * 4,
            group * i32(4),
            tag0,
            ctx.tid,
        )


@flyc.jit
def _fold_router_group_m(ctx, bufs, plan, batch: int, group, m0):
    """Reduce all ``plan.splits`` partials for 64-expert ``group`` and 32-row chunk ``m0`` into ``bufs.moe_logits``."""
    total_elems = WIDE_BATCH_TILE * tiled.ROWS
    for base in fx.range_constexpr(0, total_elems, THREADS):
        q = i32(base) + ctx.tid
        tok = m0 + q // i32(tiled.ROWS)
        if (batch % WIDE_BATCH_TILE == 0) or (tok < i32(batch)):
            local_r = q % i32(tiled.ROWS)
            row = group * i32(tiled.ROWS) + local_r
            bufs.moe_logits.store(
                tok * i32(plan.padded) + row,
                _sum_router_splits(bufs.moe_router_part, plan, batch, tok, row),
            )


@flyc.jit
def _router_after_fold_m(
    ctx, rt, pages, bufs, plan, batch: int, m_blocks: int, tag0, group, m_block, m0
):
    """Per-(group, m_block) last-arriver fold, followed by per-group ``m_blocks`` join for ``tag0``."""
    ready = i32(1)
    if fx.const_expr(plan.splits > 1):
        cnt_idx = (group * i32(m_blocks) + m_block) * i32(ROUTER_CNT_STRIDE)
        seen = tiled.arrive(ctx, pages.moe_route_lds, bufs.moe_router_cnt, cnt_idx)
        ready = _rfl_i32((seen == i32(plan.splits - 1)).select(i32(1), i32(0)))
        if ready != i32(0):
            if ctx.tid == i32(0):
                bufs.moe_router_cnt.store(cnt_idx, i32(0))
            _fold_router_group_m(ctx, bufs, plan, batch, group, m0)
    if ready != i32(0):
        grp_cnt = (i32(plan.groups * m_blocks) + group) * i32(ROUTER_CNT_STRIDE)
        gseen = tiled.arrive(ctx, pages.moe_route_lds, bufs.moe_router_cnt, grp_cnt)
        if gseen == i32(m_blocks - 1):
            if ctx.tid == i32(0):
                bufs.moe_router_cnt.store(grp_cnt, i32(0))
            iod.signal_iod(
                rt.sync,
                iod.INK_IOD_ROUTE_READY_BASE + 1,
                plan.groups * 4,
                group * i32(4),
                tag0,
                ctx.tid,
            )


def _router_wide_epilogue(gemm, plan, dst_buf, batch: int, m0):
    @flyc.jit
    def epilogue(u, split, first_row, lane, acc):
        row = first_row - i32(plan.base) + lane // i32(tiled.TILE) * i32(4)
        if fx.const_expr(batch % WIDE_BATCH_TILE == 0):
            for t in fx.range_constexpr(gemm.tiles):
                tok = m0 + i32(t * tiled.TILE) + lane % i32(tiled.TILE)
                dst_buf.vstore(
                    (split * i32(batch) + tok) * i32(plan.padded) + row, acc[t], 4
                )
        else:
            for t in fx.range_constexpr(gemm.tiles):
                tok = m0 + i32(t * tiled.TILE) + lane % i32(tiled.TILE)
                if tok < i32(batch):
                    dst_buf.vstore(
                        (split * i32(batch) + tok) * i32(plan.padded) + row, acc[t], 4
                    )

    return epilogue


@flyc.jit
def _router_gemm_wide_unit(
    ctx,
    rt,
    pages,
    bufs,
    plan,
    weights,
    B: int,
    H: int,
    m_blocks: int,
    tag0,
    unit,
    m_block,
):
    """Execute one 32-row tile ``m_block`` of router Split-K ``unit`` using <= 18 KiB LDS and 0 B scratch."""
    gemm32 = tiled.Gemm(pages.moe_xs, WIDE_BATCH_TILE, ctx.tid)
    m0 = m_block * i32(WIDE_BATCH_TILE)
    group = _rfl_i32(unit % i32(plan.groups))
    dst_buf = bufs.moe_logits if plan.splits == 1 else bufs.moe_router_part

    def source(row, k):
        return bufs.moe_x.vload(
            fx.min(m0 + row, i32(B - 1)) * i32(H) + k, 8, widen=False
        )

    epilogue = _router_wide_epilogue(gemm32, plan, dst_buf, B, m0)
    tiled.gemm_unit(
        gemm32, source, weights, weights.matrix(i32(0)), plan, epilogue, unit
    )
    _router_after_fold_m(
        ctx, rt, pages, bufs, plan, B, m_blocks, tag0, group, m_block, m0
    )


@flyc.jit
def _wide_unit_bounds(wid, workers, total_units):
    """Contiguous ``[lo, hi)`` unit range for XCD-contiguous worker ``wid``."""
    lo = _rfl_i32((wid * total_units) // workers)
    hi = _rfl_i32(((wid + i32(1)) * total_units) // workers)
    return lo, hi


@flyc.jit
def _router_gemm_wide_all(
    ctx,
    rt,
    pages,
    bufs,
    plan,
    weights,
    B: int,
    H: int,
    m_blocks: int,
    tag0,
    workers_cap=None,
):
    total_units = m_blocks * plan.units
    pool = ctx.workers if workers_cap is None else workers_cap
    w_cap = fx.min(i32(total_units), pool)
    wid = _rfl_i32(ctx.worker)
    if wid < w_cap:
        lo, hi = _wide_unit_bounds(wid, w_cap, i32(total_units))
        for unit_m in range(lo, hi, i32(1)):
            unit = _rfl_i32(unit_m // i32(m_blocks))
            m_block = _rfl_i32(unit_m % i32(m_blocks))
            _router_gemm_wide_unit(
                ctx, rt, pages, bufs, plan, weights, B, H, m_blocks, tag0, unit, m_block
            )


def _router_gemm_impl(ctx, rt, pages, bufs, site, step):
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    plan = wide_router_plan(E, H, B) if B > WIDE_BATCH_TILE else router_plan(E, H)
    assert plan.groups <= MAX_IOD_ROUTER_UNITS, (
        f"router groups {plan.groups} > {MAX_IOD_ROUTER_UNITS}"
    )
    weights = tiled.Weights(
        ink_engine.weight(rt, WeightKind.MOE_GATE, site.position), E, H
    )
    tag0 = iod.iod_step_pos_tag(step, site, sub_id=0)
    if fx.const_expr(B > WIDE_BATCH_TILE):
        m_blocks = -(-B // WIDE_BATCH_TILE)
        _router_gemm_wide_all(ctx, rt, pages, bufs, plan, weights, B, H, m_blocks, tag0)
        return
    gemm = tiled.Gemm(pages.moe_xs, B, ctx.tid)

    def source(row, k):
        return bufs.moe_x.vload(row * i32(H) + k, 8, widen=False)

    if plan.splits == 1:
        epilogue = tiled.partial_epilogue(gemm, plan, bufs.moe_logits)
        after = lambda group, split: iod.signal_iod(
            rt.sync,
            iod.INK_IOD_ROUTE_READY_BASE + 1,
            plan.groups * 4,
            group * i32(4),
            tag0,
            ctx.tid,
        )
        tiled.gemm_units(
            ctx, gemm, source, weights, weights.matrix(i32(0)), plan, epilogue, after
        )
    else:
        epilogue = tiled.partial_epilogue(gemm, plan, bufs.moe_router_part)
        after = lambda group, split: _router_after_fold(
            ctx, rt, pages, bufs, plan, B, tag0, group, split
        )
        tiled.gemm_units(
            ctx, gemm, source, weights, weights.matrix(i32(0)), plan, epilogue, after
        )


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


def _preload_router_row(
    ctx, rt, *, site, r_wid=None, use_nt: bool = False
) -> gemv.Pending:
    E = rt.ink_experts
    H = rt.ink_hidden
    active_ctas = -(-E // WAVES)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    if r_wid is None:
        wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
        live = wid < i32(active_ctas)
        safe_u = _router_unit_id(live.select(wid, i32(0)), active_ctas)
        safe_lane = live.select(lane, i32(0))
    else:
        safe_u = _router_unit_id(r_wid, active_ctas)
        safe_lane = lane
    row_idx = fx.min(safe_u * i32(WAVES) + wave, i32(E - 1))
    gate_base = ink_engine.weight(rt, WeightKind.MOE_GATE, site.position)
    weights = (
        _NTBF16Stack(gate_base, E, H)
        if use_nt
        else gemv.Stack(gate_base, E, H, formats.BF16)
    )
    return gemv.issue(safe_lane, [weights.row(i32(0), row_idx)], H)


def preload_router_first_row(ctx, rt, *, site) -> gemv.Pending:
    """Issue this CTA's first BF16 router weight row loads (1 row/wave = 4 rows/CTA).

    Intended for complementary-CU overlap in ``model.py`` (e.g. issuing on ``ctx.xcd_worker >= 36``
    while ``ar_post`` runs on ``0..35``) and passed into ``moe_router_ep(..., preloaded=..., preloaded_from=36)``.
    """
    return _preload_router_row(ctx, rt, site=site, r_wid=None, use_nt=False)


def preload_router_disjoint(
    ctx, rt, *, site, r_wid, use_nt: bool = True
) -> gemv.Pending:
    """Issue BF16 router weight row loads for disjoint CTA ``r_wid in [0, ceil(E / WAVES))``."""
    return _preload_router_row(ctx, rt, site=site, r_wid=r_wid, use_nt=use_nt)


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
    so the ``K``-step ``wave_fmax_dpp`` loop only tracks sorted ``(biased, local_p)`` with zero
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
        wb = wave_fmax_dpp(biased_vals[0])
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
def _arrive_and_route_b1(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    wid,
    expected,
    active_ctas: int,
    sig_iod: bool,
    wave,
    lane,
):
    """2-level XCD-local arrival across ``expected`` CTAs; single winner runs ``_route_row_ep_wave`` (B == 1)."""
    if wave == i32(0):
        win_l = i32(0)
        if lane == i32(0):
            if fx.const_expr(active_ctas > 8):
                gl = wid & i32(7)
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
            fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
            _route_row_ep_wave(ctx, rt, pages, bufs, site, i32(0), wave, lane)
            if fx.const_expr(sig_iod):
                rtm.wait_stores()
                if lane == i32(0):
                    IodFlags(rt.sync, iod.INK_IOD_ROUTE_READY_BASE, 4).store(
                        i32(0), iod.iod_step_pos_tag(step, site, sub_id=1)
                    )


@flyc.jit
def _router_gemm_gemv_b1(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    wid,
    expected,
    sig_iod: bool,
    preloaded=None,
    preloaded_from: int = 0,
    single_unit: bool = False,
    use_nt: bool = False,
):
    """Shared ``B == 1`` wave-owned BF16 router GEMV + 2-level arrival + inline ``_route_row_ep_wave``."""
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    if fx.const_expr(B != 1):
        raise ValueError(f"GEMV router requires B == 1, got {B}")
    active_ctas = -(-E // WAVES)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    gate_base = ink_engine.weight(rt, WeightKind.MOE_GATE, site.position)
    weights = (
        _NTBF16Stack(gate_base, E, H)
        if use_nt
        else gemv.Stack(gate_base, E, H, formats.BF16)
    )
    use_regx = (H % (LANES * 8) == 0) and (H // (LANES * 8) <= 12)
    u0 = _router_unit_id(wid, active_ctas)
    raw_row0 = u0 * i32(WAVES) + wave
    row0 = fx.min(raw_row0, i32(E - 1))
    start = wid + ctx.workers

    if fx.const_expr(use_regx):
        x_raw = _load_reg_x_router(lane, bufs.moe_x, H)
        x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
        val0 = f32(0.0)
        if fx.const_expr(preloaded is not None):
            if fx.const_expr(preloaded_from <= 0):
                val0 = _finish_router_regx(preloaded, x_pairs)
            else:
                if wid >= i32(preloaded_from):
                    val0 = _finish_router_regx(preloaded, x_pairs)
                else:
                    val0 = _finish_router_regx(
                        gemv.issue(lane, [weights.row(i32(0), row0)], H), x_pairs
                    )
        else:
            val0 = _finish_router_regx(
                gemv.issue(lane, [weights.row(i32(0), row0)], H), x_pairs
            )

        can_pack4 = E % WAVES == 0
        if fx.const_expr(can_pack4):
            if lane == i32(0):
                pages.moe_route_lds[wave] = val0.bitcast(fx.Int32)
        elif (lane == i32(0)) & (raw_row0 < i32(E)):
            bufs.moe_logits.store(row0, val0)

        if fx.const_expr(not single_unit):
            for raw_u in range(start, i32(active_ctas), ctx.workers):
                u_l = _router_unit_id(raw_u, active_ctas)
                raw_r = u_l * i32(WAVES) + wave
                r_c = fx.min(raw_r, i32(E - 1))
                vu = _finish_router_regx(
                    gemv.issue(lane, [weights.row(i32(0), r_c)], H), x_pairs
                )
                if (lane == i32(0)) & (raw_r < i32(E)):
                    bufs.moe_logits.store(r_c, vu)

        if fx.const_expr(can_pack4):
            if fx.const_expr(not single_unit):  # noqa: SIM102
                if start < i32(active_ctas):
                    rtm.wait_stores()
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
        else:
            rtm.wait_stores()
            fx.barrier()
    else:
        x_loads = gemv.stage_load(ctx.tid, bufs.moe_x, i32(0), H)
        fx.rocdl.sched_barrier(0)
        x_offs = [i32(0)]
        if fx.const_expr(preloaded is not None):
            if fx.const_expr(preloaded_from <= 0):
                gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, H)
                fx.barrier()
                acc0 = gemv.finish(preloaded, pages.moe_xs, x_offs)[0][0]
            else:
                if wid >= i32(preloaded_from):
                    gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, H)
                    fx.barrier()
                    acc0 = gemv.finish(preloaded, pages.moe_xs, x_offs)[0][0]
                else:
                    p0_lds = gemv.issue(lane, [weights.row(i32(0), row0)], H)
                    gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, H)
                    fx.barrier()
                    acc0 = gemv.finish(p0_lds, pages.moe_xs, x_offs)[0][0]
        else:
            p0_lds = gemv.issue(lane, [weights.row(i32(0), row0)], H)
            gemv.stage_write(ctx.tid, pages.moe_xs, i32(0), x_loads, H)
            fx.barrier()
            acc0 = gemv.finish(p0_lds, pages.moe_xs, x_offs)[0][0]
        if (lane == i32(0)) & (raw_row0 < i32(E)):
            bufs.moe_logits.store(row0, acc0)

        if fx.const_expr(not single_unit):
            for raw_u in range(start, i32(active_ctas), ctx.workers):
                u_l = _router_unit_id(raw_u, active_ctas)
                raw_r = u_l * i32(WAVES) + wave
                r_c = fx.min(raw_r, i32(E - 1))
                acc_r = gemv.finish(
                    gemv.issue(lane, [weights.row(i32(0), r_c)], H),
                    pages.moe_xs,
                    x_offs,
                )[0][0]
                if (lane == i32(0)) & (raw_r < i32(E)):
                    bufs.moe_logits.store(r_c, acc_r)
        rtm.wait_stores()
        fx.barrier()

    _arrive_and_route_b1(
        ctx,
        rt,
        pages,
        bufs,
        site,
        step,
        wid,
        expected,
        active_ctas,
        sig_iod,
        wave,
        lane,
    )


@flyc.jit
def _router_gemm_gemv(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    sig_iod: bool = False,
    preloaded=None,
    preloaded_from: int = 0,
):
    """Active-CTA wave-owned BF16 router GEMV for ``B == 1``."""
    active_ctas = -(-rt.ink_experts // WAVES)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    if wid < i32(active_ctas):
        _router_gemm_gemv_b1(
            ctx,
            rt,
            pages,
            bufs,
            site,
            step,
            wid,
            fx.min(i32(active_ctas), ctx.workers),
            sig_iod,
            preloaded=preloaded,
            preloaded_from=preloaded_from,
            single_unit=False,
            use_nt=False,
        )


@flyc.jit
def finish_router_ep_disjoint(ctx, rt, pages, bufs, *, site, step, r_wid, preloaded):
    """Retire a 100%-preloaded disjoint router CTA ``r_wid in [0, ceil(E / WAVES))`` at ``B == 1``,
    perform 2-level XCD-local arrival, run inline ``_route_row_ep_wave``, and signal ``ROUTE_READY``."""
    B = rt.ink_rows
    active_ctas = -(-rt.ink_experts // WAVES)
    sig_iod = rt.ink_signal_route_iod and rtm.IOD_SYNC and B <= 32
    _router_gemm_gemv_b1(
        ctx,
        rt,
        pages,
        bufs,
        site,
        step,
        r_wid,
        i32(active_ctas),
        sig_iod,
        preloaded=preloaded,
        preloaded_from=0,
        single_unit=True,
        use_nt=True,
    )


@flyc.jit
def _bitmask_count_and_scan(
    tid, emask_2d, e_offs, scan_ptr, batch: int, local_experts: int, chunk_tokens: int
):
    """Count per-expert bitmask bits, run ``scan2``, store ``e_offs``, and return ``(counts, chunks, first_chunk, first_pick, total_chunks)``."""
    W = mask_words(batch)
    per_e = -(-local_experts // THREADS)
    counts = []
    chunks = []
    for h in fx.range_constexpr(per_e):
        e_cnt = i32(h * THREADS) + tid
        valid = e_cnt < i32(local_experts)
        safe = valid.select(e_cnt, i32(0))
        cnt = i32(0)
        for w in fx.range_constexpr(W):
            cnt = cnt + i32(fly_math.ctpop(emask_2d[safe, i32(w)]))
        cnt = valid.select(cnt, i32(0))
        counts.append(cnt)
        chunks.append((cnt + i32(chunk_tokens - 1)) // i32(chunk_tokens))
    sum_chunks = chunks[0]
    sum_counts = counts[0]
    for h in fx.range_constexpr(1, per_e):
        sum_chunks = sum_chunks + chunks[h]
        sum_counts = sum_counts + counts[h]
    first_chunk, first_pick, total_chunks = select.scan2(
        tid, scan_ptr, sum_chunks, sum_counts
    )
    cur_pick = first_pick
    for h in fx.range_constexpr(per_e):
        e_out = i32(h * THREADS) + tid
        if e_out < i32(local_experts):
            e_offs[e_out] = cur_pick
        cur_pick = cur_pick + counts[h]
    return counts, chunks, first_chunk, first_pick, total_chunks


@flyc.jit
def _bitmask_rank(emask_2d, e_place, b_place, W: int):
    """Popcount-rank of token ``b_place`` inside ``emask_2d[e_place, 0..W)``."""
    rank = i32(0)
    for w in fx.range_constexpr(W):
        mask = emask_2d[e_place, i32(w)]
        below = (b_place // i32(32) > i32(w)).select(
            mask,
            (b_place // i32(32) == i32(w)).select(
                mask & ((i32(1) << (b_place % i32(32))) - i32(1)), i32(0)
            ),
        )
        rank = rank + i32(fly_math.ctpop(below))
    return rank


@flyc.jit
def _worklist_emit_or(xs_i32_ptr, emask_layout, q, ev, vec_w: int, top_k: int):
    for s in fx.range_constexpr(vec_w):
        e_bit = ev[s] if fx.const_expr(vec_w > 1) else ev
        if e_bit >= i32(0):
            b_bit = (q * i32(vec_w) + i32(s)) // i32(top_k)
            off = fx.get_scalar(fx.crd2idx((e_bit, b_bit // i32(32)), emask_layout))
            fx.atomic_or(
                xs_i32_ptr + off, i32(1) << (b_bit % i32(32)), syncscope="workgroup"
            )


@flyc.jit
def _worklist_emit_place(
    bufs,
    emask_2d,
    e_offs,
    q,
    ev,
    wv,
    vec_w: int,
    top_k: int,
    W: int,
    tok_base: int,
    wt_base: int,
):
    for s in fx.range_constexpr(vec_w):
        e_place = ev[s] if fx.const_expr(vec_w > 1) else ev
        if e_place >= i32(0):
            wt_i32 = wv[s] if fx.const_expr(vec_w > 1) else wv
            b_place = (q * i32(vec_w) + i32(s)) // i32(top_k)
            pos = e_offs[e_place] + _bitmask_rank(emask_2d, e_place, b_place, W)
            bufs.moe_route.store(i32(tok_base) + pos, b_place)
            bufs.moe_route.store(i32(wt_base) + pos, wt_i32)


@flyc.jit
def _build_hbm_worklist(ctx, pages, bufs, batch: int, local_experts: int, top_k: int):
    """Build skew-split ``(e_local, list_start, chunk_len)`` worklist and sorted ``(tok, wt)`` arrays
    directly into ``bufs.moe_route`` HBM Region 1 using ``pages.moe_xs`` as temporary bitmask scratch."""
    tid = ctx.tid
    P = batch * top_k
    W = mask_words(batch)
    per_e = -(-local_experts // THREADS)
    work_base, items_base, tok_base, wt_base = _route_offsets(
        batch, top_k, local_experts
    )
    xs_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_xs.view.ptr,
    )
    emask_flat = fx.make_view(xs_i32_ptr, fx.make_layout((local_experts * W,), (1,)))
    emask_layout = fx.make_layout((local_experts, W), (W, 1))
    emask_2d = fx.make_view(xs_i32_ptr, emask_layout)
    e_offs = fx.make_view(
        xs_i32_ptr + i32(local_experts * W), fx.make_layout((local_experts,), (1,))
    )
    for i in range(tid, i32(local_experts * W), i32(THREADS)):
        emask_flat[i] = i32(0)

    # Issue vectorized 128-bit HBM loads for both e_local and wt up front (cuts 24 serialized sc1 stalls to 2).
    vec_w = (
        4
        if (P % 4 == 0 and batch % 4 == 0)
        else (2 if (P % 2 == 0 and batch % 2 == 0) else 1)
    )
    total_q = P // vec_w
    e_vecs = []
    w_vecs = []
    for r in fx.range_constexpr(0, total_q, THREADS):
        q = i32(r) + tid
        has_tail = r + THREADS > total_q
        live_q = (q < i32(total_q)) if has_tail else None
        safe_q = live_q.select(q, i32(0)) if has_tail else q
        if fx.const_expr(vec_w > 1):
            e_vecs.append(
                (
                    has_tail,
                    live_q,
                    bufs.moe_route.vload(i32(batch) + safe_q * i32(vec_w), vec_w),
                )
            )
            w_vecs.append(
                bufs.moe_route.vload(i32(batch + P) + safe_q * i32(vec_w), vec_w)
            )
        else:
            e_vecs.append((has_tail, live_q, bufs.moe_route.load(i32(batch) + safe_q)))
            w_vecs.append(bufs.moe_route.load(i32(batch + P) + safe_q))
    fx.barrier()

    for r_idx, (has_tail, live_q, ev) in enumerate(e_vecs):
        q = i32(r_idx * THREADS) + tid
        if fx.const_expr(has_tail):
            if live_q:
                _worklist_emit_or(xs_i32_ptr, emask_layout, q, ev, vec_w, top_k)
        else:
            _worklist_emit_or(xs_i32_ptr, emask_layout, q, ev, vec_w, top_k)
    fx.barrier()

    counts, chunks, cur_chunk, cur_pick, total_chunks = _bitmask_count_and_scan(
        tid,
        emask_2d,
        e_offs,
        pages.moe_route_lds.ptr,
        batch,
        local_experts,
        WIDE_EXPERT_TOKENS,
    )
    for h in fx.range_constexpr(per_e):
        e_out = i32(h * THREADS) + tid
        for j in range(i32(0), chunks[h], i32(1)):
            at_item = i32(items_base) + (cur_chunk + j) * i32(ITEM_WORDS)
            bufs.moe_route.store(at_item, e_out)
            bufs.moe_route.store(
                at_item + i32(1), cur_pick + j * i32(WIDE_EXPERT_TOKENS)
            )
            bufs.moe_route.store(
                at_item + i32(2),
                fx.min(
                    counts[h] - j * i32(WIDE_EXPERT_TOKENS), i32(WIDE_EXPERT_TOKENS)
                ),
            )
        cur_chunk = cur_chunk + chunks[h]
        cur_pick = cur_pick + counts[h]
    if tid == i32(0):
        bufs.moe_route.store(i32(work_base), total_chunks)
    fx.barrier()

    for r_idx, ((has_tail, live_q, ev), wv) in enumerate(zip(e_vecs, w_vecs)):
        q = i32(r_idx * THREADS) + tid
        if fx.const_expr(has_tail):
            if live_q:
                _worklist_emit_place(
                    bufs,
                    emask_2d,
                    e_offs,
                    q,
                    ev,
                    wv,
                    vec_w,
                    top_k,
                    W,
                    tok_base,
                    wt_base,
                )
        else:
            _worklist_emit_place(
                bufs, emask_2d, e_offs, q, ev, wv, vec_w, top_k, W, tok_base, wt_base
            )


@flyc.jit
def _finalize_wide_worklist(
    ctx,
    rt,
    pages,
    bufs,
    B: int,
    E_loc: int,
    K: int,
    work_cnt_idx: int,
    expected_ctas,
    tag1,
    sig_iod: bool,
):
    """2-level bucketed arrival across wide routing CTAs; last arriver emits skew-split worklist and signals ``tag1``."""
    rtm.wait_stores()
    fx.barrier()
    if ctx.tid == i32(0):
        win_l = i32(0)
        if expected_ctas > i32(8):
            wid = _rfl_i32(ctx.worker)
            bucket = wid & i32(7)
            sub_cnt = i32(work_cnt_idx) + (bucket + i32(1)) * i32(ROUTER_CNT_STRIDE)
            exp_b = (expected_ctas - i32(1) - bucket) // i32(8) + i32(1)
            act_b = fx.min(expected_ctas, i32(8))
            seen_b = bufs.moe_router_cnt.atomic_add(sub_cnt, i32(1))
            if seen_b == exp_b - i32(1):
                bufs.moe_router_cnt.store(sub_cnt, i32(0))
                seen_root = bufs.moe_router_cnt.atomic_add(i32(work_cnt_idx), i32(1))
                if seen_root == act_b - i32(1):
                    bufs.moe_router_cnt.store(i32(work_cnt_idx), i32(0))
                    win_l = i32(1)
        else:
            seen_root = bufs.moe_router_cnt.atomic_add(i32(work_cnt_idx), i32(1))
            if seen_root == expected_ctas - i32(1):
                bufs.moe_router_cnt.store(i32(work_cnt_idx), i32(0))
                win_l = i32(1)
        pages.moe_route_lds[i32(0)] = win_l
    fx.barrier()
    is_last = _rfl_i32(pages.moe_route_lds[i32(0)])
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
    if is_last != i32(0):
        _build_hbm_worklist(ctx, pages, bufs, B, E_loc, K)
        if fx.const_expr(sig_iod):
            iod.signal_iod(
                rt.sync, iod.INK_IOD_ROUTE_READY_BASE, 4, i32(0), tag1, ctx.tid
            )
        else:
            rtm.wait_stores()


@flyc.jit
def _finish_route_row(
    ctx, rt, pages, bufs, site, row, B: int, tag1, sig_iod: bool, wave, lane
):
    if wave == i32(0):
        _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane)
        if fx.const_expr(sig_iod and B <= WIDE_BATCH_TILE):
            rtm.wait_stores()
            if lane == i32(0):
                IodFlags(rt.sync, iod.INK_IOD_ROUTE_READY_BASE, B * 4).store(
                    row * i32(4), tag1
                )


@flyc.jit
def _router_wide_exec(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    B: int,
    H: int,
    poll_count: int,
    tag0,
    tag1,
    sig_iod: bool,
    wave,
    lane,
):
    """Wide (``B > 32``) router GEMM with M-aware splits, zero-atomic ``quantize_x8_row`` overlap,
    4-wave ``_route_row_ep_wave``, and 2-level ``_finalize_wide_worklist``."""
    E = rt.ink_experts
    base_plan = router_plan(E, H)
    wplan = wide_router_plan(E, H, B)
    m_blocks = -(-B // WIDE_BATCH_TILE)
    safe_cap = max(m_blocks * base_plan.units, B)
    pool = fx.min(ctx.workers, i32(safe_cap))
    wid = _rfl_i32(ctx.worker)
    work_cnt_idx = base_plan.groups * (m_blocks + 1) * ROUTER_CNT_STRIDE
    total_gemm_units = m_blocks * wplan.units
    weights = tiled.Weights(
        ink_engine.weight(rt, WeightKind.MOE_GATE, site.position), E, H
    )

    if wid < pool:
        w_gemm = fx.min(i32(total_gemm_units), pool)
        w_quant = pool - w_gemm
        n_pre = fx.min(i32(B), w_quant)
        n_route = fx.min(i32(-(-B // WAVES)), pool)
        route_on_top = (n_route <= w_quant) & (w_quant > i32(0))
        if w_quant > i32(0):
            if wid < w_gemm:
                _router_gemm_wide_all(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wplan,
                    weights,
                    B,
                    H,
                    m_blocks,
                    tag0,
                    workers_cap=w_gemm,
                )
                for row in range(n_pre + wid, i32(B), w_gemm):
                    quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
            else:
                q_row = wid - w_gemm
                if q_row < i32(B):
                    quantize_x8_row(ctx.tid, q_row, H, bufs.moe_x, bufs.moe_x8)
            rtm.wait_stores()
        else:
            _router_gemm_wide_all(
                ctx,
                rt,
                pages,
                bufs,
                wplan,
                weights,
                B,
                H,
                m_blocks,
                tag0,
                workers_cap=pool,
            )
            for row in range(wid, i32(B), pool):
                quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
            rtm.wait_stores()

        r_active = (
            ((wid >= w_gemm) & (wid < w_gemm + n_route))
            if route_on_top
            else (wid < n_route)
        )
        r_idx = (wid - w_gemm) if route_on_top else wid
        if r_active:
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_ROUTE_READY_BASE + 1,
                poll_count,
                4,
                tag0,
            )
            for r_base in range(r_idx * i32(WAVES), i32(B), n_route * i32(WAVES)):
                row = r_base + wave
                if row < i32(B):
                    _route_row_ep_wave(ctx, rt, pages, bufs, site, row, wave, lane)
            rtm.wait_stores()
        expected_ctas = fx.min(w_gemm + i32(B), pool) if (w_quant > i32(0)) else pool
        if wid < expected_ctas:
            _finalize_wide_worklist(
                ctx,
                rt,
                pages,
                bufs,
                B,
                rt.ink_local_experts,
                rt.ink_top_k,
                work_cnt_idx,
                expected_ctas,
                tag1,
                sig_iod,
            )


@flyc.jit
def _router_non_overlapped(
    ctx,
    rt,
    pages,
    bufs,
    site,
    step,
    B: int,
    H: int,
    poll_count: int,
    tag0,
    tag1,
    sig_iod: bool,
    wave,
    lane,
):
    if fx.const_expr(B > WIDE_BATCH_TILE):
        _router_wide_exec(
            ctx,
            rt,
            pages,
            bufs,
            site,
            step,
            B,
            H,
            poll_count,
            tag0,
            tag1,
            sig_iod,
            wave,
            lane,
        )
        return
    _router_gemm_impl(ctx, rt, pages, bufs, site, step)
    for row in range(ctx.worker, i32(B), ctx.workers):
        quantize_x8_row(ctx.tid, row, H, bufs.moe_x, bufs.moe_x8)
    rtm.wait_stores()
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
        _finish_route_row(ctx, rt, pages, bufs, site, row, B, tag1, sig_iod, wave, lane)
        fx.barrier()


@flyc.jit
def moe_router_ep(
    ctx, rt, pages, bufs, *, site, step, preloaded=None, preloaded_from: int = 0
):
    """Single-phase EP-filtered router: active-CTA wave-owned BF16 GEMV at ``B == 1``
    (zero MXFP8 quant, 1 single arrival across ``ceil(E/4)`` active CTAs, inline per-wave
    top-K + EP filter, 1 IOD signal) or tiled Split-K at ``B > 1`` + internal IOD join +
    FP32 sigmoid/bias global top-k + unbiased renorm + local EP filter + optional
    ``INK_IOD_ROUTE_READY_BASE`` signaling."""
    B = rt.ink_rows
    H = rt.ink_hidden
    E = rt.ink_experts
    if fx.const_expr(E > 512):
        raise ValueError(f"moe_router_ep requires num_experts <= 512, got {E}")
    if fx.const_expr(
        not (hasattr(bufs, "moe_router_cnt") and hasattr(bufs, "moe_logits"))
    ):
        raise ValueError("moe_router_ep requires moe_router_cnt and moe_logits buffers")
    sig_iod = rt.ink_signal_route_iod and rtm.IOD_SYNC
    if fx.const_expr(use_gemv(B)):
        _router_gemm_gemv(
            ctx, rt, pages, bufs, site, step, sig_iod, preloaded, preloaded_from
        )
        return
    plan = router_plan(E, H)
    poll_count = plan.groups
    tag0 = iod.iod_step_pos_tag(step, site, sub_id=0)
    tag1 = iod.iod_step_pos_tag(step, site, sub_id=1) if sig_iod else i32(0)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    if fx.const_expr(B > WIDE_BATCH_TILE):
        _router_non_overlapped(
            ctx,
            rt,
            pages,
            bufs,
            site,
            step,
            B,
            H,
            poll_count,
            tag0,
            tag1,
            sig_iod,
            wave,
            lane,
        )
        return
    if fx.const_expr(plan.units + B <= MAX_ROUTER_UNITS):
        if ctx.workers >= i32(plan.units + B):
            if ctx.worker < i32(plan.units):
                _router_gemm_impl(ctx, rt, pages, bufs, site, step)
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
                _finish_route_row(
                    ctx, rt, pages, bufs, site, row, B, tag1, sig_iod, wave, lane
                )
        else:
            _router_non_overlapped(
                ctx,
                rt,
                pages,
                bufs,
                site,
                step,
                B,
                H,
                poll_count,
                tag0,
                tag1,
                sig_iod,
                wave,
                lane,
            )
    else:
        _router_non_overlapped(
            ctx,
            rt,
            pages,
            bufs,
            site,
            step,
            B,
            H,
            poll_count,
            tag0,
            tag1,
            sig_iod,
            wave,
            lane,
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
    for p in range(tid, i32(P), i32(THREADS)):
        pages.moe_ids[p] = bufs.moe_route.load(i32(batch) + p)
        pages.moe_wts[p] = bufs.moe_route.load(i32(batch + P) + p).bitcast(fx.Float32)
    for i in range(tid, i32(local_experts * W), i32(THREADS)):
        pages.moe_emask[i] = i32(0)
    fx.barrier()
    emask_layout = fx.make_layout((local_experts, W), (W, 1))
    emask_2d = fx.make_view(pages.moe_emask.ptr, emask_layout)
    e_offs = fx.make_view(
        pages.moe_emask.ptr + i32(local_experts * W),
        fx.make_layout((local_experts,), (1,)),
    )
    for p in range(tid, i32(P), i32(THREADS)):
        e_bit = pages.moe_ids[p]
        if e_bit >= i32(0):
            b_bit = p // i32(top_k)
            off = fx.get_scalar(fx.crd2idx((e_bit, b_bit // i32(32)), emask_layout))
            fx.atomic_or(
                pages.moe_emask.ptr + off,
                i32(1) << (b_bit % i32(32)),
                syncscope="workgroup",
            )
    fx.barrier()

    per_e = -(-local_experts // THREADS)
    counts, chunks, cur_chunk, cur_pick, total_chunks = _bitmask_count_and_scan(
        tid, emask_2d, e_offs, pages.moe_scan.ptr, batch, local_experts, EXPERT_TOKENS
    )
    for h in fx.range_constexpr(per_e):
        e_out = i32(h * THREADS) + tid
        for j in range(i32(0), chunks[h], i32(1)):
            at_item = (cur_chunk + j) * i32(ITEM_WORDS)
            pages.moe_items[at_item] = e_out
            pages.moe_items[at_item + i32(1)] = cur_pick + j * i32(EXPERT_TOKENS)
            pages.moe_items[at_item + i32(2)] = fx.min(
                counts[h] - j * i32(EXPERT_TOKENS), i32(EXPERT_TOKENS)
            )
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
            pages.moe_elist[
                e_offs[e_place] + _bitmask_rank(emask_2d, e_place, b_place, W)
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
def _gather_x8_slice_lds(
    base,
    rows,
    src_row_bytes: int,
    chunk_start,
    slice_chunks: int,
    page,
    tid,
    live_rows=None,
    *,
    conflict_free: bool = False,
    swizzle_xor: bool = False,
    max_rows: int = tiled.TILE,
):
    """DMA ``live_rows`` (up to ``max_rows``) gathered rows of ``slice_chunks`` contiguous MXFP8 chunks
    starting at ``chunk_start`` into ``page`` (conflict-free ``2 mod 4`` stride or power-of-2 XOR swizzle)."""
    src_slice_vecs = slice_chunks * (tiled.MX_ROW // 8)
    use_xor = swizzle_xor and (slice_chunks in (1, 3))
    dst_row_vecs = _x8_stage_vecs(
        slice_chunks, conflict_free=conflict_free, swizzle_xor=swizzle_xor
    )
    global_ptr, shared_ptr = (
        ir.Type.parse("!llvm.ptr<1>"),
        ir.Type.parse("!llvm.ptr<3>"),
    )
    wave = tid // i32(LANES)
    lds = i32(fx.ptrtoint(page.ptr))
    chunk_vec_off = chunk_start * i32(tiled.MX_ROW // 8)
    ownership = fx.make_layout((max_rows, dst_row_vecs), (dst_row_vecs, 1))

    def _issue_tx(tx, r_off):
        token, vector = fx.idx2crd(tx, ownership).unpack()
        if fx.const_expr(use_xor):
            raw_lds = vector ^ (token & i32(15))
            if fx.const_expr(slice_chunks == 3):
                adj = (raw_lds >= i32(10)).select(i32(1), i32(0)) + (
                    raw_lds >= i32(20)
                ).select(i32(1), i32(0))
                src_vec = fx.min(raw_lds - adj, i32(src_slice_vecs - 1))
            else:
                src_vec = fx.min(raw_lds, i32(src_slice_vecs - 1))
        else:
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
        dst = mem.readfirstlane(lds + wave * i32(1024) + r_off)
        fx.rocdl.global_load_async_lds(
            llvm.IntToPtrOp(global_ptr, address.ir_value()).result,
            llvm.IntToPtrOp(shared_ptr, dst.ir_value()).result,
            16,
            0,
            aux=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(mem.CachePolicy.AGENT)
            ),
        )

    if live_rows is not None:
        n_clamped = fx.min(fx.max(_rfl_i32(live_rows), i32(1)), i32(max_rows))
        total_live = n_clamped * i32(dst_row_vecs)
        iters = (total_live + i32(THREADS - 1)) // i32(THREADS)
        for r in range(i32(0), iters, i32(1)):
            _issue_tx(
                fx.min(tid + r * i32(THREADS), total_live - i32(1)),
                r * i32(THREADS * 16),
            )
        return

    total = max_rows * dst_row_vecs
    for r in range(-(-total // THREADS)):
        tx = tid + i32(r * THREADS)
        if (r + 1) * THREADS > total:
            tx = fx.min(tx, i32(total - 1))
        _issue_tx(tx, i32(r * THREADS * 16))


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


def _sum_down_partials(
    part_buf,
    group,
    splits: int,
    batch: int,
    tok,
    col,
    slot_stride: int,
    cols: int = tiled.ROWS,
):
    """Sum ``splits`` FP32 down partials for ``(group, tok, col..col+3)`` in deterministic split order."""
    acc = None
    for s0 in range(0, splits, 8):
        s1 = min(s0 + 8, splits)
        vals = [
            part_buf.vload(
                (group * i32(slot_stride) + i32(sp)) * i32(batch * cols)
                + tok * i32(cols)
                + col,
                4,
            )
            for sp in range(s0, s1)
        ]
        for v in vals:
            acc = v if acc is None else (acc + v)
    return acc


# ---------------------------------------------------------------------------
# moe_up: MXFP4 (A8W4) / MXFP8 (A8W8) gate+up + Situv2 + MXFP8 quantization
# ---------------------------------------------------------------------------


def _situ(gate, up, gate_cap: float, up_cap: float):
    if gate_cap == 4.0 and up_cap == 25.0:
        return act.situ(gate, up)
    g = f32(gate_cap) * act.tanh(gate * f32(1.0 / gate_cap)) * act.sigmoid(gate)
    u = f32(up_cap) * act.tanh(up * f32(1.0 / up_cap))
    return g * u


def _situ_batch(gates, ups, gate_cap: float, up_cap: float):
    if gate_cap == 4.0 and up_cap == 25.0:
        return act.situ_batch(gates, ups)
    return [_situ(g, u, gate_cap, up_cap) for g, u in zip(gates, ups)]


class _WideMxfp4ShuffledMx(tiled.Mxfp4ShuffledMx):
    """``tiled.Mxfp4ShuffledMx`` with independent ``data_policy`` and ``scale_policy``."""

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        data_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        super().__init__(tensor, scale, rows, cols, policy=data_policy, gate_up=gate_up)
        self.scale_policy = scale_policy

    def _scale(self, matrix, key, row, pair: int, group, mask):
        for m, r, p, dword in self._pairs:
            if m is matrix and r is key and p == pair:
                return dword
        at = (
            ((row >> i32(5)) * i32(self.groups8 // 8) + i32(pair)) * i32(64)
            + group * i32(tiled.TILE)
            + (row & i32(15))
        )
        if mask is None:
            dword = mem.load(matrix.scale, at, fx.Int32, 1, self.scale_policy)
        else:
            dwords = self.stored * self.groups8 // 4
            dword = mem.load(
                matrix.scale,
                mask.select(at, i32(dwords)),
                fx.Int32,
                1,
                self.scale_policy,
                extent=dwords,
            )
        self._pairs.append((matrix, key, pair, dword))
        return dword


class _WideMxfp8ShuffledMx(Mxfp8ShuffledMx):
    """``Mxfp8ShuffledMx`` with independent ``data_policy`` and ``scale_policy``."""

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        data_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        super().__init__(tensor, scale, rows, cols, policy=data_policy, gate_up=gate_up)
        self.scale_policy = scale_policy

    def _scale_load(self, matrix, row, pair, group, mask):
        at = self.scale_dword_offset(row, pair, group)
        if mask is None:
            return mem.load(matrix.scale, at, fx.Int32, 1, self.scale_policy)
        dwords = self.stored * self.groups8 // 4
        return mem.load(
            matrix.scale,
            mask.select(at, i32(dwords)),
            fx.Int32,
            1,
            self.scale_policy,
            extent=dwords,
        )


def _make_up_weights(
    rt,
    site,
    use_mxfp8: bool,
    policy: mem.CachePolicy = mem.CachePolicy.NT,
    scale_policy: mem.CachePolicy | None = None,
):
    I = rt.ink_inter
    H = rt.ink_hidden
    s_pol = policy if scale_policy is None else scale_policy
    pad = (
        getattr(rt, "ink_fp8_gate_up_pad", rt.ink_gate_up_pad)
        if use_mxfp8
        else getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    )
    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    if use_mxfp8:
        if s_pol != policy:
            return _WideMxfp8ShuffledMx(
                w13, w13s, 2 * I, H, data_policy=policy, scale_policy=s_pol, gate_up=pad
            )
        return Mxfp8ShuffledMx(w13, w13s, 2 * I, H, policy=policy, gate_up=pad)
    if s_pol != policy:
        return _WideMxfp4ShuffledMx(
            w13, w13s, 2 * I, H, data_policy=policy, scale_policy=s_pol, gate_up=pad
        )
    return tiled.Mxfp4ShuffledMx(w13, w13s, 2 * I, H, policy=policy, gate_up=pad)


@flyc.jit
def _run_moe_up_gemv(
    ctx, rt, pages, bufs, *, site, step, use_mxfp8: bool, wait_route_iod: bool = False
):
    """Zero-atomic branch-split wave-owned GEMV ``moe_up`` for ``B == 1``.

    Each wave pair ``(2p, 2p + 1)`` inside a CTA owns 8 consecutive intermediate rows
    (100% 128B coalesced ``NT`` 1 KiB wave-loads, ``depth = 8``): even wave computes GATE,
    odd wave computes UP, exchanges 8 FP32 values via 32 B of LDS, applies ``_situ`` in
    registers, and writes BF16 directly into ``bufs.moe_act8``. Zero Split-K partials,
    zero global atomics, zero ``moe_x8``/``moe_act8`` MXFP8 quantization.
    """
    B = rt.ink_rows
    if fx.const_expr(B != 1):
        raise ValueError(f"GEMV moe_up requires B == 1, got {B}")
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    pad = (
        getattr(rt, "ink_fp8_gate_up_pad", rt.ink_gate_up_pad)
        if use_mxfp8
        else getattr(rt, "ink_fp4_gate_up_pad", rt.ink_gate_up_pad)
    )

    src_x = bufs.moe_x if hasattr(bufs, "moe_x") else bufs.moe_x8
    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, 1, 4, tag1
        )

    per_unit = GEMV_UP_PER_UNIT
    depth = 6 if use_mxfp8 else GEMV_UP_DEPTH_FP4
    pre_depth = 4 if use_mxfp8 else 6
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
        w13, w13s, 2 * I, H, use_mxfp8=use_mxfp8, policy=mem.CachePolicy.NT, gate_up=pad
    )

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
                bufs.moe_act8.store(out_row + lane, _situ(val, up_v, gate_cap, up_cap))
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


@flyc.jit
def _quantize_act_lds_group(
    tid,
    pages,
    bufs,
    start,
    n_live,
    group_idx,
    inter: int,
    width: int,
    direct_act8: bool = False,
    max_tokens: int = EXPERT_TOKENS,
    swizzle_act_lds: bool = False,
):
    """Quantize staged ``[n_live, width]`` FP32 values in ``pages.moe_act_lds`` into ``bufs.moe_act8``."""
    cols_per_tok = width // 8
    n_threads = max_tokens * cols_per_tok
    subs_per_chunk = tiled.CHUNK // width
    act8_stride = x8_row_bf16(inter)
    k_chunk = group_idx // i32(subs_per_chunk)
    sub = group_idx % i32(subs_per_chunk)
    act_2d = fx.make_view(
        pages.moe_act_lds.ptr, fx.make_layout((max_tokens, width), (width, 1))
    )
    q_layout = fx.make_layout((max_tokens, cols_per_tok), (cols_per_tok, 1))
    ragged = inter % tiled.CHUNK != 0
    row_groups = -(-inter // width) if ragged else 0
    rem_subs = (subs_per_chunk - (row_groups % subs_per_chunk)) if ragged else 0
    for t_off in fx.range_constexpr(0, n_threads, THREADS):
        t_q = i32(t_off) + tid
        in_range = (t_q < i32(n_threads)) if (t_off + THREADS > n_threads) else None
        safe_q = in_range.select(t_q, i32(0)) if in_range is not None else t_q
        tok_j, col8 = fx.idx2crd(safe_q, q_layout).unpack()
        safe_j = (tok_j < n_live).select(tok_j, i32(0))
        if fx.const_expr(swizzle_act_lds and width == 64):
            lds_col8 = col8 ^ (
                ((safe_j & i32(3)) << i32(1)) | ((safe_j & i32(4)) >> i32(2))
            )
        elif fx.const_expr(swizzle_act_lds and width == 32):
            lds_col8 = col8 ^ (safe_j & i32(3))
        else:
            lds_col8 = col8
        vals = [act_2d[safe_j, lds_col8 * i32(8) + i32(e)] for e in range(8)]
        words, code = mx.mxfp8_lanes(vals)
        do_store = (
            (tok_j < n_live) if in_range is None else (in_range & (tok_j < n_live))
        )
        if do_store:
            a = (
                (start + tok_j)
                if fx.const_expr(direct_act8)
                else pages.moe_elist[start + tok_j]
            )
            base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
            col_in_chunk = sub * i32(cols_per_tok) + col8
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
            if fx.const_expr(ragged) and (group_idx == i32(row_groups - 1)):
                zero4 = fx.Vector.from_elements([i32(0), i32(0)], fx.Int32).bitcast(
                    fx.BFloat16
                )
                zero2 = fx.Vector.from_elements([i32(0)], fx.Int32).bitcast(fx.BFloat16)
                for rs in fx.range_constexpr(rem_subs):
                    rc_col = (sub + i32(1 + rs)) * i32(cols_per_tok) + col8
                    bufs.moe_act8.vstore(base + rc_col * i32(4), zero4, 4)
                    if (col8 & i32(3)) == i32(0):
                        bufs.moe_act8.vstore(
                            base + i32(tiled.CHUNK // 2) + (rc_col >> i32(2)) * i32(2),
                            zero2,
                            2,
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
    _quantize_act_lds_group(tid, pages, bufs, start, n, group32, I, 32)
    fx.barrier()


def _run_gemm_mx_dblbuf_pipe(
    page0,
    page1,
    gemm0,
    gemm1,
    issue,
    weights,
    chunks_total: int,
    slice_c: int,
    depth: int,
    src_base,
    src_row_fn,
    src_rb: int,
    k_base,
    tid,
    live_rows,
    *,
    max_rows: int = EXPERT_TOKENS,
):
    """Plain-Python double-buffered K-superchunk pipeline for ``Gemm(resident=True, mx8=True)``."""
    n_slices = -(-chunks_total // slice_c)
    cur_c0 = min(slice_c, chunks_total)
    _gather_x8_slice_lds(
        src_base,
        src_row_fn,
        src_rb,
        k_base,
        cur_c0,
        page0,
        tid,
        live_rows=live_rows,
        max_rows=max_rows,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    w_ring = [issue(k) for k in range(min(depth - 1, chunks_total))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    acc = [[[tiled.zeros4() for _ in range(gemm0.tiles)]]]
    for s in range(n_slices):
        k0 = s * slice_c
        cur_c = min(slice_c, chunks_total - k0)
        cur_gemm = gemm0 if s % 2 == 0 else gemm1
        nxt_page = page1 if s % 2 == 0 else page0
        if s + 1 < n_slices:
            nxt_k0 = (s + 1) * slice_c
            nxt_c = min(slice_c, chunks_total - nxt_k0)
            _gather_x8_slice_lds(
                src_base,
                src_row_fn,
                src_rb,
                k_base + i32(nxt_k0),
                nxt_c,
                nxt_page,
                tid,
                live_rows=live_rows,
                max_rows=max_rows,
            )
            fx.rocdl.asyncmark()
        for c in range(cur_c):
            k_glob = k0 + c
            if k_glob + (depth - 1) < chunks_total:
                w_ring.append(issue(k_glob + (depth - 1)))
                fx.rocdl.sched_barrier(0)
            acc[0] = cur_gemm.multiply_resident(
                c, cur_c, w_ring.pop(0), acc[0], weights
            )
        if s + 1 < n_slices:
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
    return acc[0][0]


@flyc.jit
def _up_unit_mx_32_wide(
    ctx, rt, pages, bufs, weights, matrix, start, n, group32, tok_base: int
):
    """32-row branch-split ``moe_up`` for ``rows > 32`` using 3-chunk double-buffered 32-row staging
    in ``moe_xs`` and direct HBM worklist token reads (0 list pages, <= 32 KiB ``moe_xs``)."""
    H = rt.ink_hidden
    I = rt.ink_inter
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    slice_c = min(WIDE_SLICE_CHUNKS, chunks)
    buf_bf16 = (
        gather_bytes_rows(tiled.mx_row_stride(slice_c) * 2, WIDE_EXPERT_TOKENS) // 2
    )
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    gemm0 = tiled.Gemm(
        page0, WIDE_EXPERT_TOKENS, tid, mtiles=1, resident=True, mx8=True
    )
    gemm1 = tiled.Gemm(
        page1, WIDE_EXPERT_TOKENS, tid, mtiles=1, resident=True, mx8=True
    )

    is_up = wave >= i32(2)
    w_in_branch = wave & i32(1)
    first = group32 * i32(32) + w_in_branch * i32(tiled.TILE)
    row = first + j + is_up.select(i32(I), i32(0))
    ragged = I % 32 != 0
    mask = (first < i32(I)) if ragged else None
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(WIDE_EXPERT_TOKENS))

    act_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_act_lds.ptr,
    )
    act_i32 = fx.make_view(
        act_i32_ptr, fx.make_layout((WIDE_EXPERT_TOKENS * tiled.ROWS,), (1,))
    )
    if tid < n_live:
        act_i32[tid] = bufs.moe_route.load(i32(tok_base) + start + tid)
    fx.barrier()

    def issue(k: int):
        return [weights.issue(matrix, row, k, gemm0.group, mask)]

    source_row = lambda tok: act_i32[fx.min(tok, n_live - i32(1))]
    out_vs = _run_gemm_mx_dblbuf_pipe(
        page0,
        page1,
        gemm0,
        gemm1,
        issue,
        weights,
        chunks,
        slice_c,
        UP_DEPTH,
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        i32(0),
        tid,
        n_live,
        max_rows=WIDE_EXPERT_TOKENS,
    )

    act_2d = fx.make_view(
        pages.moe_act_lds.ptr, fx.make_layout((WIDE_EXPERT_TOKENS, 32), (32, 1))
    )
    col32 = w_in_branch * i32(tiled.TILE) + quad * i32(4)
    for t in fx.range_constexpr(2):
        j_tok = i32(t * tiled.TILE) + j
        if is_up & (j_tok < n_live):
            for e in fx.range_constexpr(4):
                act_2d[j_tok, col32 + i32(e)] = out_vs[t][e]
    fx.barrier()
    for t in fx.range_constexpr(2):
        j_tok = i32(t * tiled.TILE) + j
        if (~is_up) & (j_tok < n_live):
            r0 = first + quad * i32(4)
            up_es = [act_2d[j_tok, col32 + i32(e)] for e in range(4)]
            g_es = [out_vs[t][e] for e in range(4)]
            vals = _situ_batch(g_es, up_es, gate_cap, up_cap)
            for e in fx.range_constexpr(4):
                val = vals[e]
                if fx.const_expr(ragged):
                    val = (r0 + i32(e) < i32(I)).select(val, f32(0.0))
                act_2d[j_tok, col32 + i32(e)] = val
    fx.barrier()
    _quantize_act_lds_group(
        tid,
        pages,
        bufs,
        start,
        n_live,
        group32,
        I,
        32,
        direct_act8=True,
        max_tokens=WIDE_EXPERT_TOKENS,
    )
    fx.barrier()


def _make_up_fp8_reader(
    rt,
    site,
    policy: mem.CachePolicy = mem.CachePolicy.CACHED,
    scale_policy: mem.CachePolicy | None = None,
) -> Mxfp8BurstReader:
    I = rt.ink_inter
    H = rt.ink_hidden
    s_pol = policy if scale_policy is None else scale_policy
    pad = getattr(rt, "ink_fp8_gate_up_pad", rt.ink_gate_up_pad)
    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    return Mxfp8BurstReader(
        w13, w13s, 2 * I, H, data_policy=policy, scale_policy=s_pol, gate_up=pad
    )


def _make_down_fp8_reader(
    rt,
    site,
    policy: mem.CachePolicy = mem.CachePolicy.CACHED,
    scale_policy: mem.CachePolicy | None = None,
) -> Mxfp8BurstReader:
    H = rt.ink_hidden
    I = rt.ink_inter
    s_pol = policy if scale_policy is None else scale_policy
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    return Mxfp8BurstReader(w2, w2s, H, I, data_policy=policy, scale_policy=s_pol)


def _read_mx_b_cf(
    tok_c, c_idx: int, cur_c: int, page_x, px_i32, quad, *, swizzle_xor: bool
):
    use_xor = swizzle_xor and (cur_c in (1, 3))
    dst_rv = _x8_stage_vecs(cur_c, conflict_free=True, swizzle_xor=swizzle_xor)
    if use_xor:
        tok15 = tok_c & i32(15)
        row_bf16 = tok_c * i32(dst_rv * 8)
        row_i32 = tok_c * i32(dst_rv * 4)
        c_stride = 10 if cur_c == 3 else 9
        vec0 = (i32(c_idx * c_stride) + quad) ^ tok15
        vec1 = (i32(c_idx * c_stride + 4) + quad) ^ tok15
        vecs = i32(c_idx * c_stride + 8) ^ tok15
        h0 = page_x.vread(row_bf16 + (vec0 << i32(3)), 8).bitcast(fx.Int32)
        h1 = page_x.vread(row_bf16 + (vec1 << i32(3)), 8).bitcast(fx.Int32)
        x_words = fx.Vector.from_elements(
            [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
        )
        x_scale = px_i32[row_i32 + (vecs << i32(2)) + quad]
        return x_words, x_scale
    bf16_base = tok_c * i32(dst_rv * 8) + i32(c_idx * tiled.MX_ROW)
    h0 = page_x.vread(bf16_base + quad * i32(8), 8).bitcast(fx.Int32)
    h1 = page_x.vread(bf16_base + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
    x_words = fx.Vector.from_elements(
        [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
    )
    x_scale = px_i32[
        tok_c * i32(dst_rv * 4) + i32(c_idx * (tiled.MX_ROW // 2) + 32) + quad
    ]
    return x_words, x_scale


def _run_a8w8_mt1_dblbuf_pipe(
    page0,
    page1,
    weights: Mxfp8BurstReader,
    cur,
    k_start_pair,
    per: int,
    slice_c: int,
    depth: int,
    src_base,
    src_row_fn,
    src_rb: int,
    tid,
    live_rows,
    tok_clamped_list,
    quad,
    *,
    max_rows: int = WIDE_EXPERT_TOKENS,
    swizzle_xor: bool = False,
    pending=None,
    pre_scales=None,
):
    """Double-buffered K-superchunk pipeline for single-tile A8W8 with conflict-free LDS staging."""
    k_start = k_start_pair * i32(2)
    n_slices = -(-per // slice_c)
    scale_cache: dict[int, fx.Int32] = {} if pre_scales is None else dict(pre_scales)
    shifted_cache: dict[int, fx.Int32] = {}
    tile_shift = cur[4]
    t_tiles = len(tok_clamped_list)

    def _issue(c: int):
        w_data = weights.load_data(cur, k_start + i32(c))
        if c % 2 == 0:
            p = c // 2
            scale_cache[p] = weights.load_scale_pair(cur, k_start_pair + i32(p))
        return w_data

    cur_c0 = min(slice_c, per)
    _gather_x8_slice_lds(
        src_base,
        src_row_fn,
        src_rb,
        k_start,
        cur_c0,
        page0,
        tid,
        live_rows,
        conflict_free=True,
        swizzle_xor=swizzle_xor,
        max_rows=max_rows,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    if pending is not None:
        w_ring = list(pending)
    else:
        w_ring = [_issue(k) for k in range(min(depth - 1, per))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    acc0 = [tiled.zeros4() for _ in range(t_tiles)]
    for s in range(n_slices):
        k0 = s * slice_c
        cur_c = min(slice_c, per - k0)
        dst_rv = _x8_stage_vecs(cur_c, conflict_free=True, swizzle_xor=swizzle_xor)
        cur_page = page0 if s % 2 == 0 else page1
        nxt_page = page1 if s % 2 == 0 else page0
        px_i32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
            cur_page.ptr,
        )
        px_i32 = fx.make_view(
            px_i32_ptr, fx.make_layout((max_rows * dst_rv * 4,), (1,))
        )
        if s + 1 < n_slices:
            nxt_k0 = (s + 1) * slice_c
            nxt_c = min(slice_c, per - nxt_k0)
            _gather_x8_slice_lds(
                src_base,
                src_row_fn,
                src_rb,
                k_start + i32(nxt_k0),
                nxt_c,
                nxt_page,
                tid,
                live_rows,
                conflict_free=True,
                swizzle_xor=swizzle_xor,
                max_rows=max_rows,
            )
            fx.rocdl.asyncmark()
        for c in range(cur_c):
            k_glob = k0 + c
            if k_glob + (depth - 1) < per:
                w_ring.append(_issue(k_glob + (depth - 1)))
                fx.rocdl.sched_barrier(0)
            w_data = w_ring.pop(0)
            p = k_glob // 2
            if p not in shifted_cache:
                shifted_cache[p] = scale_cache[p].shrui(tile_shift)
            sa = shifted_cache[p]
            op_a = 2 * (k_glob % 2)
            x_w, x_s = _read_mx_b_cf(
                tok_clamped_list[0],
                c,
                cur_c,
                cur_page,
                px_i32,
                quad,
                swizzle_xor=swizzle_xor,
            )
            for t in range(t_tiles):
                ahead = (
                    _read_mx_b_cf(
                        tok_clamped_list[t + 1],
                        c,
                        cur_c,
                        cur_page,
                        px_i32,
                        quad,
                        swizzle_xor=swizzle_xor,
                    )
                    if t + 1 < t_tiles
                    else None
                )
                acc0[t] = mfma_a8w8(w_data, x_w, acc0[t], sa, x_s, opsel_a=op_a)
                if ahead is not None:
                    x_w, x_s = ahead
        if s + 1 < n_slices:
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
    return acc0


@flyc.jit
def _up_unit_mx_32_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    weights: Mxfp8BurstReader,
    matrix,
    start,
    n,
    group32,
    tok_base: int,
):
    """Conflict-free 32-row branch-split MXFP8 ``moe_up`` for ``rows > 32``."""
    H = rt.ink_hidden
    I = rt.ink_inter
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    slice_c = min(WIDE_SLICE_CHUNKS, chunks)
    swz = FP8_WIDE_SWIZZLE_XOR
    buf_bf16 = (
        gather_bytes_rows(
            _x8_stage_vecs(slice_c, conflict_free=True, swizzle_xor=swz) * 16,
            WIDE_EXPERT_TOKENS,
        )
        // 2
    )
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    is_up = wave >= i32(2)
    w_in_branch = wave & i32(1)
    first = group32 * i32(32) + w_in_branch * i32(tiled.TILE)
    row = first + j + is_up.select(i32(I), i32(0))
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(WIDE_EXPERT_TOKENS))

    act_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_act_lds.ptr,
    )
    act_i32 = fx.make_view(
        act_i32_ptr, fx.make_layout((WIDE_EXPERT_TOKENS * tiled.ROWS,), (1,))
    )
    if tid < n_live:
        act_i32[tid] = bufs.moe_route.load(i32(tok_base) + start + tid)
    fx.barrier()

    cur = weights.cursor(matrix, row, quad)
    source_row = lambda tok: act_i32[fx.min(tok, n_live - i32(1))]
    tok_clamped_list = [
        fx.min(j, n_live - i32(1)),
        fx.min(i32(tiled.TILE) + j, n_live - i32(1)),
    ]
    out_vs = _run_a8w8_mt1_dblbuf_pipe(
        page0,
        page1,
        weights,
        cur,
        i32(0),
        chunks,
        slice_c,
        UP_DEPTH,
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        tid,
        n_live,
        tok_clamped_list,
        quad,
        max_rows=WIDE_EXPERT_TOKENS,
        swizzle_xor=swz,
    )

    act_2d = fx.make_view(
        pages.moe_act_lds.ptr, fx.make_layout((WIDE_EXPERT_TOKENS, 32), (32, 1))
    )
    col32 = w_in_branch * i32(tiled.TILE) + quad * i32(4)
    for t in fx.range_constexpr(2):
        j_tok = i32(t * tiled.TILE) + j
        if is_up & (j_tok < n_live):
            col_swz = col32 ^ ((j_tok & i32(3)) << i32(3))
            for e in fx.range_constexpr(4):
                act_2d[j_tok, col_swz + i32(e)] = out_vs[t][e]
    fx.barrier()
    for t in fx.range_constexpr(2):
        j_tok = i32(t * tiled.TILE) + j
        if (~is_up) & (j_tok < n_live):
            col_swz = col32 ^ ((j_tok & i32(3)) << i32(3))
            for e in fx.range_constexpr(4):
                up_e = act_2d[j_tok, col_swz + i32(e)]
                act_2d[j_tok, col_swz + i32(e)] = _situ(
                    out_vs[t][e], up_e, gate_cap, up_cap
                )
    fx.barrier()
    _quantize_act_lds_group(
        tid,
        pages,
        bufs,
        start,
        n_live,
        group32,
        I,
        32,
        direct_act8=True,
        max_tokens=WIDE_EXPERT_TOKENS,
        swizzle_act_lds=True,
    )
    fx.barrier()


def _preissue_slice_w2_fp8(
    weights: Mxfp8BurstReader, cur_w, k_start_pair, pre_depth: int, enabled: bool
):
    if not enabled:
        return None, None
    k_start = k_start_pair * i32(2)
    pre_scales: dict[int, fx.Int32] = {}
    pending = []
    for c_pre in range(pre_depth):
        pending.append(weights.load_data(cur_w, k_start + i32(c_pre)))
        if c_pre % 2 == 0:
            pre_scales[c_pre // 2] = weights.load_scale_pair(
                cur_w, k_start_pair + i32(c_pre // 2)
            )
    return pending, pre_scales


@flyc.jit
def _down_item_a8w8_mt1_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp8BurstReader,
    matrix,
    row,
    start,
    n,
    hidden: int,
    inter: int,
    group,
    tok_base: int,
    wt_base: int,
    k_split=None,
    per: int = 0,
    m0=None,
    down_depth: int = DOWN_DEPTH,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
):
    """Conflict-free 64-row A8W8 down item (or K-slice) for ``rows > 32`` with ``n <= 16`` M=16 fast path."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_total = -(-inter // tiled.CHUNK) if k_split is None else per
    k_start_pair = i32(0) if k_split is None else k_split * i32(per // 2)
    slice_c = min(WIDE_SLICE_CHUNKS, chunks_total)
    max_r = WIDE_EXPERT_TOKENS if m0 is None else EXPERT_TOKENS
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(max_r))
    src_act = lambda tok: start + fx.min(tok, n_live - i32(1))

    cur_w = weights.cursor(matrix, row, quad)
    pending, pre_scales = _preissue_slice_w2_fp8(
        weights,
        cur_w,
        k_start_pair,
        min(down_depth - 1, chunks_total),
        (item_idx is not None) and prefetch_w2,
    )
    if fx.const_expr((item_idx is not None) and prefetch_w2):
        fx.rocdl.sched_barrier(0)
    if fx.const_expr(item_idx is not None):
        _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)

    if fx.const_expr(m0 is not None):
        tok_fb = bufs.moe_route.load(i32(tok_base) + start + fx.min(j, n_live - i32(1)))
        wt_fb = bufs.moe_route.load(
            i32(wt_base) + start + fx.min(j, n_live - i32(1))
        ).bitcast(fx.Float32)
        out_fb = _run_a8w8_mt1_dblbuf_pipe(
            page0,
            page1,
            weights,
            cur_w,
            k_start_pair,
            chunks_total,
            slice_c,
            down_depth,
            bufs.moe_act8.address(i32(0)),
            src_act,
            x8_row_bytes(inter),
            tid,
            n_live,
            [fx.min(j, n_live - i32(1))],
            quad,
            max_rows=EXPERT_TOKENS,
            swizzle_xor=FP8_WIDE_SWIZZLE_XOR,
            pending=pending,
            pre_scales=pre_scales,
        )
        if j < n_live:
            col_base = (
                (tok_fb - m0) * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
            )
            for e in fx.range_constexpr(4):
                pages.moe_down_acc[col_base + i32(e)] = (
                    pages.moe_down_acc[col_base + i32(e)] + wt_fb * out_fb[0][e]
                )
        fx.barrier()
    else:
        col0 = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        is_m16 = _rfl_i32((n_live <= i32(tiled.TILE)).select(i32(1), i32(0)))
        if is_m16 != i32(0):
            tok0_16 = bufs.moe_route.load(
                i32(tok_base) + start + fx.min(j, n_live - i32(1))
            )
            wt0_16 = bufs.moe_route.load(
                i32(wt_base) + start + fx.min(j, n_live - i32(1))
            ).bitcast(fx.Float32)
            out_16 = _run_a8w8_mt1_dblbuf_pipe(
                page0,
                page1,
                weights,
                cur_w,
                k_start_pair,
                chunks_total,
                slice_c,
                down_depth,
                bufs.moe_act8.address(i32(0)),
                src_act,
                x8_row_bytes(inter),
                tid,
                n_live,
                [fx.min(j, n_live - i32(1))],
                quad,
                max_rows=tiled.TILE,
                swizzle_xor=FP8_WIDE_SWIZZLE_XOR,
                pending=pending,
                pre_scales=pre_scales,
            )
            base_off_16 = tok0_16 * i32(hidden) + col0
            out_e_16 = [wt0_16 * out_16[0][e] for e in range(4)]
            if j < n_live:
                for e in fx.range_constexpr(4):
                    bufs.moe_down_part.atomic_add(base_off_16 + i32(e), out_e_16[e])
        else:
            toks_32 = []
            wts_32 = []
            for t in fx.range_constexpr(2):
                j_tok = i32(t * tiled.TILE) + j
                safe_j = (j_tok < n_live).select(j_tok, i32(0))
                toks_32.append(bufs.moe_route.load(i32(tok_base) + start + safe_j))
                wts_32.append(
                    bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(
                        fx.Float32
                    )
                )
            out_32 = _run_a8w8_mt1_dblbuf_pipe(
                page0,
                page1,
                weights,
                cur_w,
                k_start_pair,
                chunks_total,
                slice_c,
                down_depth,
                bufs.moe_act8.address(i32(0)),
                src_act,
                x8_row_bytes(inter),
                tid,
                n_live,
                [
                    fx.min(j, n_live - i32(1)),
                    fx.min(i32(tiled.TILE) + j, n_live - i32(1)),
                ],
                quad,
                max_rows=WIDE_EXPERT_TOKENS,
                swizzle_xor=FP8_WIDE_SWIZZLE_XOR,
                pending=pending,
                pre_scales=pre_scales,
            )
            for t in fx.range_constexpr(2):
                j_tok = i32(t * tiled.TILE) + j
                base_off_32 = toks_32[t] * i32(hidden) + col0
                out_e_32 = [wts_32[t] * out_32[t][e] for e in range(4)]
                if j_tok < n_live:
                    for e in fx.range_constexpr(4):
                        bufs.moe_down_part.atomic_add(base_off_32 + i32(e), out_e_32[e])


def _step_a8w8_mt2_chunk(
    c: int,
    k_glob: int,
    loaded,
    acc_pair,
    get_scales_fn,
    tok_clamped_list,
    cur_c: int,
    page_x,
    px_i32,
    quad,
    *,
    swizzle_xor: bool = False,
):
    w0, w1 = loaded
    sa0, op0, sa1, op1 = get_scales_fn(k_glob)
    t_tiles = len(tok_clamped_list)
    x_w, x_s = _read_mx_b_cf(
        tok_clamped_list[0], c, cur_c, page_x, px_i32, quad, swizzle_xor=swizzle_xor
    )
    out0 = list(acc_pair[0])
    out1 = list(acc_pair[1])
    for t in range(t_tiles):
        ahead = (
            _read_mx_b_cf(
                tok_clamped_list[t + 1],
                c,
                cur_c,
                page_x,
                px_i32,
                quad,
                swizzle_xor=swizzle_xor,
            )
            if t + 1 < t_tiles
            else None
        )
        out0[t] = mfma_a8w8(w0, x_w, out0[t], sa0, x_s, opsel_a=op0)
        out1[t] = mfma_a8w8(w1, x_w, out1[t], sa1, x_s, opsel_a=op1)
        if ahead is not None:
            x_w, x_s = ahead
    return [out0, out1]


def _run_a8w8_mt2_dblbuf_pipe(
    page0,
    page1,
    issue_fn,
    get_scales_fn,
    chunks_total: int,
    slice_c: int,
    depth: int,
    src_base,
    src_row_fn,
    src_rb: int,
    tid,
    live_rows,
    tok_clamped_list,
    quad,
    *,
    max_rows: int = WIDE_EXPERT_TOKENS,
    swizzle_xor: bool = False,
    pending=None,
):
    """Double-buffered K-superchunk pipeline for dual-tile (``mtiles=2``) A8W8 with conflict-free LDS."""
    n_slices = -(-chunks_total // slice_c)
    cur_c0 = min(slice_c, chunks_total)
    _gather_x8_slice_lds(
        src_base,
        src_row_fn,
        src_rb,
        i32(0),
        cur_c0,
        page0,
        tid,
        live_rows,
        conflict_free=True,
        swizzle_xor=swizzle_xor,
        max_rows=max_rows,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    if pending is not None:
        w_ring = list(pending)
    else:
        w_ring = [issue_fn(k) for k in range(min(depth - 1, chunks_total))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    t_tiles = len(tok_clamped_list)
    acc = [
        [tiled.zeros4() for _ in range(t_tiles)],
        [tiled.zeros4() for _ in range(t_tiles)],
    ]
    for s in range(n_slices):
        k0 = s * slice_c
        cur_c = min(slice_c, chunks_total - k0)
        dst_rv = _x8_stage_vecs(cur_c, conflict_free=True, swizzle_xor=swizzle_xor)
        cur_page = page0 if s % 2 == 0 else page1
        nxt_page = page1 if s % 2 == 0 else page0
        px_i32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
            cur_page.ptr,
        )
        px_i32 = fx.make_view(
            px_i32_ptr, fx.make_layout((max_rows * dst_rv * 4,), (1,))
        )
        if s + 1 < n_slices:
            nxt_k0 = (s + 1) * slice_c
            nxt_c = min(slice_c, chunks_total - nxt_k0)
            _gather_x8_slice_lds(
                src_base,
                src_row_fn,
                src_rb,
                i32(nxt_k0),
                nxt_c,
                nxt_page,
                tid,
                live_rows,
                conflict_free=True,
                swizzle_xor=swizzle_xor,
                max_rows=max_rows,
            )
            fx.rocdl.asyncmark()
        for c in range(cur_c):
            k_glob = k0 + c
            if k_glob + (depth - 1) < chunks_total:
                w_ring.append(issue_fn(k_glob + (depth - 1)))
                fx.rocdl.sched_barrier(0)
            acc = _step_a8w8_mt2_chunk(
                c,
                k_glob,
                w_ring.pop(0),
                acc,
                get_scales_fn,
                tok_clamped_list,
                cur_c,
                cur_page,
                px_i32,
                quad,
                swizzle_xor=swizzle_xor,
            )
        if s + 1 < n_slices:
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
    return acc[0], acc[1]


@flyc.jit
def _up_unit_mt2_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    weights: Mxfp8BurstReader,
    matrix,
    start,
    n,
    group64,
    up_depth: int,
    tok_base: int,
    item_idx=None,
    row_groups64: int = 0,
    tag=None,
    use_iod_ready: bool = False,
):
    """64-row (``mtiles=2``) fused ``gate+up`` A8W8 unit for ``rows > 32`` with ``n <= 16`` M=16 fast path."""
    H = rt.ink_hidden
    I = rt.ink_inter
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK
    slice_c = min(WIDE_SLICE_CHUNKS, chunks)
    swz = FP8_WIDE_SWIZZLE_XOR
    buf_bf16 = (
        gather_bytes_rows(
            _x8_stage_vecs(slice_c, conflict_free=True, swizzle_xor=swz) * 16,
            WIDE_EXPERT_TOKENS,
        )
        // 2
    )
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    first = group64 * i32(tiled.ROWS) + wave * i32(tiled.TILE)
    gate_row = first + j
    up_row = gate_row + i32(I)

    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(WIDE_EXPERT_TOKENS))
    act_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_act_lds.ptr,
    )
    act_i32 = fx.make_view(
        act_i32_ptr, fx.make_layout((WIDE_EXPERT_TOKENS * tiled.ROWS,), (1,))
    )
    if tid < n_live:
        act_i32[tid] = bufs.moe_route.load(i32(tok_base) + start + tid)
    fx.barrier()

    source_row = lambda tok: act_i32[fx.min(tok, n_live - i32(1))]
    col64 = wave * i32(tiled.TILE) + quad * i32(4)
    is_m16 = _rfl_i32((n_live <= i32(tiled.TILE)).select(i32(1), i32(0)))
    if is_m16 != i32(0):
        cur_g_16 = weights.cursor(matrix, gate_row, quad)
        cur_u_16 = weights.cursor(matrix, up_row, quad)
        issue_16, scales_16 = weights.make_dual_state(
            cur_g_16, cur_u_16, chunks, shared_scale=(weights.half != 0)
        )
        gate_vs_16, up_vs_16 = _run_a8w8_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_16,
            scales_16,
            chunks,
            slice_c,
            up_depth,
            bufs.moe_x8.address(i32(0)),
            source_row,
            x8_row_bytes(H),
            tid,
            n_live,
            [fx.min(j, n_live - i32(1))],
            quad,
            max_rows=tiled.TILE,
            swizzle_xor=swz,
        )
        act_2d_16 = fx.make_view(
            pages.moe_act_lds.ptr,
            fx.make_layout((tiled.TILE, tiled.ROWS), (tiled.ROWS, 1)),
        )
        if j < n_live:
            col_swz_16 = col64 ^ (((j & i32(3)) << i32(4)) | ((j & i32(4)) << i32(1)))
            vals_16 = _situ_batch(
                [gate_vs_16[0][e] for e in range(4)],
                [up_vs_16[0][e] for e in range(4)],
                gate_cap,
                up_cap,
            )
            for e in fx.range_constexpr(4):
                act_2d_16[j, col_swz_16 + i32(e)] = vals_16[e]
        fx.barrier()
        _quantize_act_lds_group(
            tid,
            pages,
            bufs,
            start,
            n_live,
            group64,
            I,
            tiled.ROWS,
            direct_act8=True,
            max_tokens=tiled.TILE,
            swizzle_act_lds=True,
        )
    else:
        cur_g_32 = weights.cursor(matrix, gate_row, quad)
        cur_u_32 = weights.cursor(matrix, up_row, quad)
        issue_32, scales_32 = weights.make_dual_state(
            cur_g_32, cur_u_32, chunks, shared_scale=(weights.half != 0)
        )
        gate_vs_32, up_vs_32 = _run_a8w8_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_32,
            scales_32,
            chunks,
            slice_c,
            up_depth,
            bufs.moe_x8.address(i32(0)),
            source_row,
            x8_row_bytes(H),
            tid,
            n_live,
            [fx.min(j, n_live - i32(1)), fx.min(i32(tiled.TILE) + j, n_live - i32(1))],
            quad,
            max_rows=WIDE_EXPERT_TOKENS,
            swizzle_xor=swz,
        )
        act_2d_32 = fx.make_view(
            pages.moe_act_lds.ptr,
            fx.make_layout((WIDE_EXPERT_TOKENS, tiled.ROWS), (tiled.ROWS, 1)),
        )
        for t in fx.range_constexpr(2):
            j_tok = i32(t * tiled.TILE) + j
            if j_tok < n_live:
                col_swz_32 = col64 ^ (
                    ((j_tok & i32(3)) << i32(4)) | ((j_tok & i32(4)) << i32(1))
                )
                vals_32 = _situ_batch(
                    [gate_vs_32[t][e] for e in range(4)],
                    [up_vs_32[t][e] for e in range(4)],
                    gate_cap,
                    up_cap,
                )
                for e in fx.range_constexpr(4):
                    act_2d_32[j_tok, col_swz_32 + i32(e)] = vals_32[e]
        fx.barrier()
        _quantize_act_lds_group(
            tid,
            pages,
            bufs,
            start,
            n_live,
            group64,
            I,
            tiled.ROWS,
            direct_act8=True,
            max_tokens=WIDE_EXPERT_TOKENS,
            swizzle_act_lds=True,
        )

    if fx.const_expr(item_idx is not None):
        _signal_exp_done(ctx, rt, bufs, item_idx, row_groups64, tag, use_iod_ready)
    else:
        fx.barrier()


@flyc.jit
def _down_item_mt2_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp8BurstReader,
    matrix,
    row0,
    row1,
    start,
    n,
    group128,
    hidden: int,
    inter: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
    m0=None,
):
    """128-row (``mtiles=2``) A8W8 down projection for ``rows > 32`` with ``n <= 16`` M=16 fast path."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)
    slice_c = min(WIDE_SLICE_CHUNKS, chunks_i)
    max_r = WIDE_EXPERT_TOKENS if m0 is None else EXPERT_TOKENS
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(max_r))
    swz = FP8_WIDE_SWIZZLE_XOR
    src_act = lambda tok: start + fx.min(tok, n_live - i32(1))

    cur0 = weights.cursor(matrix, row0, quad)
    cur1 = weights.cursor(matrix, row1, quad)
    if fx.const_expr((item_idx is not None) and prefetch_w2):
        issue_fn, get_scales_fn = weights.make_dual_state(
            cur0, cur1, chunks_i, shared_scale=True
        )
        pending = [issue_fn(k) for k in range(min(down_depth - 1, chunks_i))]
        fx.rocdl.sched_barrier(0)
    else:
        issue_fn, get_scales_fn, pending = None, None, None
    if fx.const_expr(item_idx is not None):
        _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)

    if fx.const_expr(m0 is not None):
        tok_fb = bufs.moe_route.load(i32(tok_base) + start + fx.min(j, n_live - i32(1)))
        wt_fb = bufs.moe_route.load(
            i32(wt_base) + start + fx.min(j, n_live - i32(1))
        ).bitcast(fx.Float32)
        if fx.const_expr(issue_fn is None):
            issue_fb, scales_fb = weights.make_dual_state(
                cur0, cur1, chunks_i, shared_scale=True
            )
        else:
            issue_fb, scales_fb = issue_fn, get_scales_fn
        acc0_fb, acc1_fb = _run_a8w8_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_fb,
            scales_fb,
            chunks_i,
            slice_c,
            down_depth,
            bufs.moe_act8.address(i32(0)),
            src_act,
            x8_row_bytes(inter),
            tid,
            n_live,
            [fx.min(j, n_live - i32(1))],
            quad,
            max_rows=EXPERT_TOKENS,
            swizzle_xor=swz,
            pending=pending,
        )
        if j < n_live:
            col_base0 = (
                (tok_fb - m0) * i32(DOWN_ROWS_128) + wave * i32(32) + quad * i32(4)
            )
            for e in fx.range_constexpr(4):
                pages.moe_down_acc[col_base0 + i32(e)] = (
                    pages.moe_down_acc[col_base0 + i32(e)] + wt_fb * acc0_fb[0][e]
                )
                pages.moe_down_acc[col_base0 + i32(16 + e)] = (
                    pages.moe_down_acc[col_base0 + i32(16 + e)] + wt_fb * acc1_fb[0][e]
                )
        fx.barrier()
    else:
        use_single_vstore = rt.ink_local_experts <= 64
        col0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32) + quad * i32(4)
        is_m16 = _rfl_i32((n_live <= i32(tiled.TILE)).select(i32(1), i32(0)))
        if is_m16 != i32(0):
            tok0_16 = bufs.moe_route.load(
                i32(tok_base) + start + fx.min(j, n_live - i32(1))
            )
            wt0_16 = bufs.moe_route.load(
                i32(wt_base) + start + fx.min(j, n_live - i32(1))
            ).bitcast(fx.Float32)
            cnt0_16 = (
                bufs.moe_route.load(tok0_16)
                if fx.const_expr(use_single_vstore)
                else None
            )
            if fx.const_expr(issue_fn is None):
                issue_16, scales_16 = weights.make_dual_state(
                    cur0, cur1, chunks_i, shared_scale=True
                )
            else:
                issue_16, scales_16 = issue_fn, get_scales_fn
            acc0_16, acc1_16 = _run_a8w8_mt2_dblbuf_pipe(
                page0,
                page1,
                issue_16,
                scales_16,
                chunks_i,
                slice_c,
                down_depth,
                bufs.moe_act8.address(i32(0)),
                src_act,
                x8_row_bytes(inter),
                tid,
                n_live,
                [fx.min(j, n_live - i32(1))],
                quad,
                max_rows=tiled.TILE,
                swizzle_xor=swz,
                pending=pending,
            )
            _scatter_down_tile(
                bufs,
                tok0_16,
                wt0_16,
                acc0_16[0],
                acc1_16[0],
                col0,
                hidden,
                j < n_live,
                cnt=cnt0_16,
                single_vstore=use_single_vstore,
            )
        else:
            toks_32 = []
            wts_32 = []
            cnts_32 = []
            for t in fx.range_constexpr(2):
                j_tok = i32(t * tiled.TILE) + j
                safe_j = (j_tok < n_live).select(j_tok, i32(0))
                tok_v = bufs.moe_route.load(i32(tok_base) + start + safe_j)
                toks_32.append(tok_v)
                wts_32.append(
                    bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(
                        fx.Float32
                    )
                )
                if fx.const_expr(use_single_vstore):
                    cnts_32.append(bufs.moe_route.load(tok_v))
            if fx.const_expr(issue_fn is None):
                issue_32, scales_32 = weights.make_dual_state(
                    cur0, cur1, chunks_i, shared_scale=True
                )
            else:
                issue_32, scales_32 = issue_fn, get_scales_fn
            acc0_32, acc1_32 = _run_a8w8_mt2_dblbuf_pipe(
                page0,
                page1,
                issue_32,
                scales_32,
                chunks_i,
                slice_c,
                down_depth,
                bufs.moe_act8.address(i32(0)),
                src_act,
                x8_row_bytes(inter),
                tid,
                n_live,
                [
                    fx.min(j, n_live - i32(1)),
                    fx.min(i32(tiled.TILE) + j, n_live - i32(1)),
                ],
                quad,
                max_rows=WIDE_EXPERT_TOKENS,
                swizzle_xor=swz,
                pending=pending,
            )
            for t in fx.range_constexpr(2):
                j_tok = i32(t * tiled.TILE) + j
                _scatter_down_tile(
                    bufs,
                    toks_32[t],
                    wts_32[t],
                    acc0_32[t],
                    acc1_32[t],
                    col0,
                    hidden,
                    j_tok < n_live,
                    cnt=cnts_32[t] if fx.const_expr(use_single_vstore) else None,
                    single_vstore=use_single_vstore,
                )


@flyc.jit
def _call_up_unit_mt2_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    cold_weights: Mxfp8BurstReader,
    hot_weights: Mxfp8BurstReader,
    e_loc,
    start,
    n,
    group64,
    up_depth: int,
    tok_base: int,
    is_hot,
    item_idx=None,
    row_groups64: int = 0,
    tag=None,
    use_iod_ready: bool = False,
):
    if is_hot != i32(0):
        _up_unit_mt2_fp8_wide(
            ctx,
            rt,
            pages,
            bufs,
            hot_weights,
            hot_weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
            tok_base,
            item_idx=item_idx,
            row_groups64=row_groups64,
            tag=tag,
            use_iod_ready=use_iod_ready,
        )
    else:
        _up_unit_mt2_fp8_wide(
            ctx,
            rt,
            pages,
            bufs,
            cold_weights,
            cold_weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
            tok_base,
            item_idx=item_idx,
            row_groups64=row_groups64,
            tag=tag,
            use_iod_ready=use_iod_ready,
        )


@flyc.jit
def _call_down_item_mt2_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    cold_weights: Mxfp8BurstReader,
    hot_weights: Mxfp8BurstReader,
    e_loc,
    row0,
    row1,
    start,
    n,
    group128,
    hidden: int,
    inter: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    is_hot,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
    m0=None,
):
    if is_hot != i32(0):
        _down_item_mt2_fp8_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            hot_weights,
            hot_weights.matrix(e_loc),
            row0,
            row1,
            start,
            n,
            group128,
            hidden,
            inter,
            down_depth,
            tok_base,
            wt_base,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )
    else:
        _down_item_mt2_fp8_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            cold_weights,
            cold_weights.matrix(e_loc),
            row0,
            row1,
            start,
            n,
            group128,
            hidden,
            inter,
            down_depth,
            tok_base,
            wt_base,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )


@flyc.jit
def _call_down_item_a8w8_mt1_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    cold_weights: Mxfp8BurstReader,
    hot_weights: Mxfp8BurstReader,
    e_loc,
    row,
    start,
    n,
    hidden: int,
    inter: int,
    group,
    tok_base: int,
    wt_base: int,
    is_hot,
    k_split=None,
    per: int = 0,
    down_depth: int = MT2_FP8_DOWN_DEPTH,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
    m0=None,
):
    if is_hot != i32(0):
        _down_item_a8w8_mt1_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            hot_weights,
            hot_weights.matrix(e_loc),
            row,
            start,
            n,
            hidden,
            inter,
            group,
            tok_base,
            wt_base,
            k_split=k_split,
            per=per,
            down_depth=down_depth,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )
    else:
        _down_item_a8w8_mt1_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            cold_weights,
            cold_weights.matrix(e_loc),
            row,
            start,
            n,
            hidden,
            inter,
            group,
            tok_base,
            wt_base,
            k_split=k_split,
            per=per,
            down_depth=down_depth,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )


@flyc.jit
def _run_moe_down_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    cold_weights: Mxfp8BurstReader,
    hot_weights: Mxfp8BurstReader,
    wid,
    tid,
    wave,
    lane,
    j,
    B: int,
    H: int,
    I: int,
    E_loc: int,
    K: int,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
):
    """Expert-major MXFP8 ``moe_down`` for ``rows > 32`` with ``mtiles=2`` (128-row), ``n <= 16`` M=16 fast path,
    and per-expert selective ``NT`` data / ``CACHED`` scale policy."""
    work_base, items_base, tok_base, wt_base = _route_offsets(B, K, E_loc)
    num_items = _rfl_i32(bufs.moe_route.load(i32(work_base)))
    has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
    down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
    groups_128 = H // DOWN_ROWS_128
    groups_64 = H // tiled.ROWS
    chunks_i = -(-I // tiled.CHUNK)
    swz = FP8_WIDE_SWIZZLE_XOR

    if num_items == i32(0):
        _zero_down_output(ctx, bufs, wid, B, H, peer, codec, two_shot_gpr=two_shot_gpr)
    elif fx.const_expr(has_down_part):
        use_split_k = down_splits > 1 and (I % (down_splits * 256) == 0)
        if use_split_k & (num_items * i32(groups_128) < i32(180)):
            per = chunks_i // down_splits
            slice_c_sk = min(WIDE_SLICE_CHUNKS, per)
            buf_sk_bf16 = (
                gather_bytes_rows(
                    _x8_stage_vecs(slice_c_sk, conflict_free=True, swizzle_xor=swz)
                    * 16,
                    WIDE_EXPERT_TOKENS,
                )
                // 2
            )
            page0 = pages.moe_xs
            page1_sk = _shift_wide_page(pages.moe_xs, buf_sk_bf16)
            total_units = num_items * i32(groups_64 * down_splits)
            lo, hi = _wide_unit_bounds(wid, ctx.workers, total_units)
            g_stride = num_items * i32(down_splits)
            expected_arrivals = g_stride
            local_cnt = i32(0)
            for unit in range(lo, hi, i32(1)):
                group = _rfl_i32(unit // g_stride)
                rem = _rfl_i32(unit % g_stride)
                k_split = _rfl_i32(rem // num_items)
                item_idx = _rfl_i32(rem % num_items)
                row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                _call_down_item_a8w8_mt1_wide(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    page1_sk,
                    cold_weights,
                    hot_weights,
                    e_loc,
                    row,
                    start,
                    n,
                    H,
                    I,
                    group,
                    tok_base,
                    wt_base,
                    is_hot,
                    k_split=k_split,
                    per=per,
                    down_depth=MT2_FP8_DOWN_DEPTH,
                )
                local_cnt = local_cnt + i32(1)
                end_of_group = _rfl_i32(
                    (
                        (unit + i32(1) == hi) | ((unit + i32(1)) // g_stride != group)
                    ).select(i32(1), i32(0))
                )
                if end_of_group != i32(0):
                    _arrive_and_finalize_down_group(
                        ctx,
                        pages,
                        bufs,
                        group,
                        local_cnt,
                        expected_arrivals,
                        B,
                        H,
                        peer,
                        codec,
                        tiled.ROWS,
                        two_shot_gpr=two_shot_gpr,
                    )
                    local_cnt = i32(0)
                else:
                    fx.barrier()
        elif fx.const_expr(use_mt2_fp8_wide(H, I, B)):
            slice_c_dn = min(WIDE_SLICE_CHUNKS, chunks_i)
            buf_bf16 = (
                gather_bytes_rows(
                    _x8_stage_vecs(slice_c_dn, conflict_free=True, swizzle_xor=swz)
                    * 16,
                    WIDE_EXPERT_TOKENS,
                )
                // 2
            )
            page0 = pages.moe_xs
            page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
            total_units = num_items * i32(groups_128)
            lo, hi = _wide_unit_bounds(wid, ctx.workers, total_units)
            expected_arrivals = num_items
            local_cnt = i32(0)
            for unit in range(lo, hi, i32(1)):
                group128 = _rfl_i32(unit // num_items)
                item_idx = _rfl_i32(unit % num_items)
                first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
                row0 = first0 + j
                row1 = first0 + i32(16) + j
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                _call_down_item_mt2_fp8_wide(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    page1,
                    cold_weights,
                    hot_weights,
                    e_loc,
                    row0,
                    row1,
                    start,
                    n,
                    group128,
                    H,
                    I,
                    MT2_FP8_DOWN_DEPTH,
                    tok_base,
                    wt_base,
                    is_hot,
                )
                local_cnt = local_cnt + i32(1)
                end_of_group = _rfl_i32(
                    (
                        (unit + i32(1) == hi)
                        | ((unit + i32(1)) // num_items != group128)
                    ).select(i32(1), i32(0))
                )
                if end_of_group != i32(0):
                    _arrive_and_finalize_down_group(
                        ctx,
                        pages,
                        bufs,
                        group128,
                        local_cnt,
                        expected_arrivals,
                        B,
                        H,
                        peer,
                        codec,
                        DOWN_ROWS_128,
                        two_shot_gpr=two_shot_gpr,
                    )
                    local_cnt = i32(0)
                else:
                    fx.barrier()
        else:
            slice_c_full = min(WIDE_SLICE_CHUNKS, chunks_i)
            buf_bf16 = (
                gather_bytes_rows(
                    _x8_stage_vecs(slice_c_full, conflict_free=True, swizzle_xor=swz)
                    * 16,
                    WIDE_EXPERT_TOKENS,
                )
                // 2
            )
            page0 = pages.moe_xs
            page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
            total_units = num_items * i32(groups_64)
            lo, hi = _wide_unit_bounds(wid, ctx.workers, total_units)
            expected_arrivals = num_items
            local_cnt = i32(0)
            for unit in range(lo, hi, i32(1)):
                group = _rfl_i32(unit // num_items)
                item_idx = _rfl_i32(unit % num_items)
                row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                _call_down_item_a8w8_mt1_wide(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    page1,
                    cold_weights,
                    hot_weights,
                    e_loc,
                    row,
                    start,
                    n,
                    H,
                    I,
                    group,
                    tok_base,
                    wt_base,
                    is_hot,
                )
                local_cnt = local_cnt + i32(1)
                end_of_group = _rfl_i32(
                    (
                        (unit + i32(1) == hi) | ((unit + i32(1)) // num_items != group)
                    ).select(i32(1), i32(0))
                )
                if end_of_group != i32(0):
                    _arrive_and_finalize_down_group(
                        ctx,
                        pages,
                        bufs,
                        group,
                        local_cnt,
                        expected_arrivals,
                        B,
                        H,
                        peer,
                        codec,
                        tiled.ROWS,
                        two_shot_gpr=two_shot_gpr,
                    )
                    local_cnt = i32(0)
                else:
                    fx.barrier()
    else:
        m_chunks = -(-B // WIDE_BATCH_TILE)
        slice_c_full = min(WIDE_SLICE_CHUNKS, chunks_i)
        buf_bf16 = (
            mem.gather_bytes(
                _x8_stage_vecs(slice_c_full, conflict_free=True, swizzle_xor=swz) * 16
            )
            // 2
        )
        page0 = pages.moe_xs
        page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
        if fx.const_expr(use_mt2_fp8_wide(H, I, B)):
            total_units = m_chunks * groups_128
            for unit in range(wid, i32(total_units), ctx.workers):
                m_chunk = _rfl_i32(unit // i32(groups_128))
                group128 = _rfl_i32(unit % i32(groups_128))
                m0 = _rfl_i32(m_chunk * i32(WIDE_BATCH_TILE))
                first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
                row0 = first0 + j
                row1 = first0 + i32(16) + j
                had_item = i32(0)
                for item_idx in range(i32(0), num_items, i32(1)):
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    first_j, sub_n = _item_subslice_for_m0(
                        bufs, tok_base, start, n, m0, lane
                    )
                    if sub_n > i32(0):
                        if had_item == i32(0):
                            for idx in range(
                                tid, i32(WIDE_BATCH_TILE * DOWN_ROWS_128), i32(THREADS)
                            ):
                                pages.moe_down_acc[idx] = f32(0.0)
                            fx.barrier()
                            had_item = i32(1)
                        _call_down_item_mt2_fp8_wide(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            page0,
                            page1,
                            cold_weights,
                            hot_weights,
                            e_loc,
                            row0,
                            row1,
                            start + first_j,
                            sub_n,
                            group128,
                            H,
                            I,
                            MT2_FP8_DOWN_DEPTH,
                            tok_base,
                            wt_base,
                            is_hot,
                            m0=m0,
                        )
                _down_store_single_wide(
                    ctx,
                    pages,
                    bufs,
                    m_chunk,
                    m0,
                    group128,
                    B,
                    H,
                    peer,
                    codec,
                    had_item,
                    cols=DOWN_ROWS_128,
                    two_shot_gpr=two_shot_gpr,
                )
        else:
            total_units = m_chunks * groups_64
            for unit in range(wid, i32(total_units), ctx.workers):
                m_chunk = _rfl_i32(unit // i32(groups_64))
                group = _rfl_i32(unit % i32(groups_64))
                m0 = _rfl_i32(m_chunk * i32(WIDE_BATCH_TILE))
                row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                had_item = i32(0)
                for item_idx in range(i32(0), num_items, i32(1)):
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    first_j, sub_n = _item_subslice_for_m0(
                        bufs, tok_base, start, n, m0, lane
                    )
                    if sub_n > i32(0):
                        if had_item == i32(0):
                            for idx in range(
                                tid, i32(WIDE_BATCH_TILE * tiled.ROWS), i32(THREADS)
                            ):
                                pages.moe_down_acc[idx] = f32(0.0)
                            fx.barrier()
                            had_item = i32(1)
                        _call_down_item_a8w8_mt1_wide(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            page0,
                            page1,
                            cold_weights,
                            hot_weights,
                            e_loc,
                            row,
                            start + first_j,
                            sub_n,
                            H,
                            I,
                            group,
                            tok_base,
                            wt_base,
                            is_hot,
                            m0=m0,
                        )
                _down_store_single_wide(
                    ctx,
                    pages,
                    bufs,
                    m_chunk,
                    m0,
                    group,
                    B,
                    H,
                    peer,
                    codec,
                    had_item,
                    two_shot_gpr=two_shot_gpr,
                )


@flyc.jit
def _call_up_unit_mx_32_wide(
    ctx,
    rt,
    pages,
    bufs,
    cold_weights,
    hot_weights,
    e_loc,
    start,
    n,
    group32,
    tok_base: int,
    is_hot,
):
    if is_hot != i32(0):
        _up_unit_mx_32_wide(
            ctx,
            rt,
            pages,
            bufs,
            hot_weights,
            hot_weights.matrix(e_loc),
            start,
            n,
            group32,
            tok_base,
        )
    else:
        _up_unit_mx_32_wide(
            ctx,
            rt,
            pages,
            bufs,
            cold_weights,
            cold_weights.matrix(e_loc),
            start,
            n,
            group32,
            tok_base,
        )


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
    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        if fx.const_expr(B <= WIDE_BATCH_TILE):
            iod.poll_iod_range(
                ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
            )
        else:
            iod.poll_iod_one(
                ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, 4, i32(0), tag1
            )
    row_groups32 = -(-I // 32)
    if fx.const_expr(B > WIDE_BATCH_TILE):
        work_base, items_base, tok_base, _ = _route_offsets(B, K, E_loc)
        num_items = _rfl_i32(bufs.moe_route.load(i32(work_base)))
        if num_items > i32(0):
            if fx.const_expr(use_mxfp8):
                cold_fp8 = _make_up_fp8_reader(
                    rt,
                    site,
                    policy=mem.CachePolicy.NT,
                    scale_policy=mem.CachePolicy.CACHED,
                )
                hot_fp8 = _make_up_fp8_reader(
                    rt,
                    site,
                    policy=mem.CachePolicy.CACHED,
                    scale_policy=mem.CachePolicy.CACHED,
                )
                if fx.const_expr(use_mt2_fp8_wide(rt.ink_hidden, I, B)):
                    row_groups64 = I // tiled.ROWS
                    total_units = num_items * i32(row_groups64)
                    u_lo, u_hi, xcd_count = _wide_xcd_bounds(
                        ctx, pages, total_units, reverse_xcd=False
                    )
                    cnt_x = u_hi - u_lo
                    if (cnt_x > i32(0)) & (xcd_count > i32(0)):
                        n_rounds = _rfl_i32((cnt_x + xcd_count - i32(1)) // xcd_count)
                        for rnd in range(i32(0), n_rounds, i32(1)):
                            u = _wide_xcd_round_unit(
                                u_lo, ctx.xcd_rank, xcd_count, rnd, 11
                            )
                            if u < u_hi:
                                group64 = _rfl_i32(u // num_items)
                                item_idx = _rfl_i32(u % num_items)
                                e_loc, start, n, is_hot = _item_hbm_with_hot(
                                    bufs, items_base, num_items, item_idx
                                )
                                _call_up_unit_mt2_fp8_wide(
                                    ctx,
                                    rt,
                                    pages,
                                    bufs,
                                    cold_fp8,
                                    hot_fp8,
                                    e_loc,
                                    start,
                                    n,
                                    group64,
                                    MT2_FP8_UP_DEPTH,
                                    tok_base,
                                    is_hot,
                                )
                else:
                    total_units = num_items * i32(row_groups32)
                    u_lo, u_hi, xcd_count = _wide_xcd_bounds(
                        ctx, pages, total_units, reverse_xcd=False
                    )
                    cnt_x = u_hi - u_lo
                    if (cnt_x > i32(0)) & (xcd_count > i32(0)):
                        n_rounds = _rfl_i32((cnt_x + xcd_count - i32(1)) // xcd_count)
                        for rnd in range(i32(0), n_rounds, i32(1)):
                            u = _wide_xcd_round_unit(
                                u_lo, ctx.xcd_rank, xcd_count, rnd, 11
                            )
                            if u < u_hi:
                                group32 = _rfl_i32(u // num_items)
                                item_idx = _rfl_i32(u % num_items)
                                e_loc, start, n, is_hot = _item_hbm_with_hot(
                                    bufs, items_base, num_items, item_idx
                                )
                                if is_hot != i32(0):
                                    _up_unit_mx_32_fp8_wide(
                                        ctx,
                                        rt,
                                        pages,
                                        bufs,
                                        hot_fp8,
                                        hot_fp8.matrix(e_loc),
                                        start,
                                        n,
                                        group32,
                                        tok_base,
                                    )
                                else:
                                    _up_unit_mx_32_fp8_wide(
                                        ctx,
                                        rt,
                                        pages,
                                        bufs,
                                        cold_fp8,
                                        cold_fp8.matrix(e_loc),
                                        start,
                                        n,
                                        group32,
                                        tok_base,
                                    )
            else:
                cold_weights = _make_up_weights(
                    rt,
                    site,
                    False,
                    policy=mem.CachePolicy.NT,
                    scale_policy=mem.CachePolicy.CACHED,
                )
                hot_weights = _make_up_weights(
                    rt,
                    site,
                    False,
                    policy=mem.CachePolicy.CACHED,
                    scale_policy=mem.CachePolicy.CACHED,
                )
                total_units = num_items * i32(row_groups32)
                wid = _rfl_i32(ctx.worker)
                lo, hi = _wide_unit_bounds(wid, ctx.workers, total_units)
                for unit in range(lo, hi, i32(1)):
                    group32 = _rfl_i32(unit // num_items)
                    item_idx = _rfl_i32(unit % num_items)
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    _call_up_unit_mx_32_wide(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        cold_weights,
                        hot_weights,
                        e_loc,
                        start,
                        n,
                        group32,
                        tok_base,
                        is_hot,
                    )
        return
    weights = _make_up_weights(rt, site, use_mxfp8)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    num_items = _build_local_lists(ctx, pages, bufs, B, E_loc, K)
    gemm = tiled.Gemm(
        pages.moe_xs, EXPERT_TOKENS, ctx.tid, mtiles=1, resident=True, mx8=True
    )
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


# ---------------------------------------------------------------------------
# moe_down: MXFP4 (A8W4) / MXFP8 (A8W8) down + weighted accumulation into [B, H]
# ---------------------------------------------------------------------------


def _make_down_weights(
    rt,
    site,
    use_mxfp8: bool,
    policy: mem.CachePolicy = mem.CachePolicy.NT,
    scale_policy: mem.CachePolicy | None = None,
):
    H = rt.ink_hidden
    I = rt.ink_inter
    s_pol = policy if scale_policy is None else scale_policy
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    if use_mxfp8:
        if s_pol != policy:
            return _WideMxfp8ShuffledMx(
                w2, w2s, H, I, data_policy=policy, scale_policy=s_pol
            )
        return Mxfp8ShuffledMx(w2, w2s, H, I, policy=policy)
    cols = -(-I // tiled.CHUNK) * tiled.CHUNK
    if s_pol != policy:
        return _WideMxfp4ShuffledMx(
            w2, w2s, H, cols, data_policy=policy, scale_policy=s_pol
        )
    return tiled.Mxfp4ShuffledMx(w2, w2s, H, cols, policy=policy)


@flyc.jit
def _down_item_mx(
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
    k_split=None,
    per: int = 0,
    use_mxfp8: bool = False,
):
    """Run one local active expert chunk (or K-slice when ``k_split`` is given) for a 64-row down group
    and accumulate weighted output into ``moe_down_acc``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks = -(-inter // tiled.CHUNK) if k_split is None else per
    chunk_start = i32(0) if k_split is None else k_split * i32(per)
    source_act = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))]
    _gather_x8_slice_lds(
        bufs.moe_act8.address(i32(0)),
        source_act,
        x8_row_bytes(inter),
        chunk_start,
        chunks,
        pages.moe_xs,
        tid,
        live_rows=n,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)

    issue = (
        (lambda k: [weights.issue(matrix, row, k, gemm.group)])
        if k_split is None
        else _make_slice_issuer(
            weights, matrix, [row], [None], k_split, per, gemm.group, use_mxfp8
        )
    )
    pending = [issue(k) for k in range(min(DOWN_DEPTH - 1, chunks))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()
    acc = [[[tiled.zeros4()]]]

    def compute(k, loaded):
        acc[0] = gemm.multiply_resident(k, chunks, loaded, acc[0], weights)

    pipelined(
        chunks,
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
def _moe_push_line(
    peer,
    codec,
    line,
    batch: int,
    lane,
    values,
    live,
    line_live=None,
    *,
    two_shot_gpr: int = 0,
    publish: bool = True,
    drained: bool = False,
):
    if fx.const_expr(two_shot_gpr > 0):
        exchange.push_line_rs(
            peer,
            codec,
            line,
            batch,
            lane,
            values,
            live,
            line_live,
            groups_per_rank=two_shot_gpr,
            publish=publish,
            drained=drained,
        )
    else:
        exchange.push_line(
            peer,
            codec,
            line,
            lane,
            values,
            live,
            line_live,
            publish=publish,
            drained=drained,
        )


@flyc.jit
def _moe_publish_line(
    peer,
    batch: int,
    line,
    lane,
    line_live=None,
    *,
    two_shot_gpr: int = 0,
    drained: bool = False,
):
    if fx.const_expr(two_shot_gpr > 0):
        exchange.publish_line_rs(
            peer,
            batch,
            line,
            lane,
            line_live,
            groups_per_rank=two_shot_gpr,
            drained=drained,
        )
    else:
        exchange.publish_line(peer, line, lane, line_live, drained=drained)


@flyc.jit
def _push_peer_lines(
    wave,
    lane,
    pages,
    group,
    batch: int,
    peer,
    codec: exchange.LineCodec,
    cols: int = tiled.ROWS,
    two_shot_gpr: int = 0,
):
    per_group = exchange.exchange_lines_per_group(batch)
    n_sub = cols // tiled.ROWS
    if fx.const_expr(two_shot_gpr > 0):
        for base_tb in range(wave, i32(n_sub * per_group), i32(WAVES * 4)):
            for k in fx.range_constexpr(4):
                tb = base_tb + i32(k * WAVES)
                in_range = tb < i32(n_sub * per_group)
                safe_tb = in_range.select(tb, i32(0))
                sub = safe_tb // i32(per_group)
                block = safe_tb % i32(per_group)
                g64 = group * i32(n_sub) + sub
                col_off = sub * i32(tiled.ROWS)
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = in_range & (token < i32(batch))
                safe_tok = in_capture.select(token, i32(0))
                col8 = (lane % i32(8)) * i32(8)
                values = [
                    in_capture.select(
                        pages.moe_down_acc[
                            safe_tok * i32(cols) + col_off + col8 + i32(e)
                        ],
                        f32(0.0),
                    )
                    for e in range(8)
                ]
                exchange.push_line_rs(
                    peer,
                    codec,
                    g64 * i32(per_group) + block,
                    batch,
                    lane,
                    values,
                    in_capture,
                    line_live=in_range,
                    groups_per_rank=two_shot_gpr,
                    publish=False,
                )
            rtm.wait_stores()
            for k in fx.range_constexpr(4):
                tb = base_tb + i32(k * WAVES)
                in_range = tb < i32(n_sub * per_group)
                safe_tb = in_range.select(tb, i32(0))
                sub = safe_tb // i32(per_group)
                block = safe_tb % i32(per_group)
                g64 = group * i32(n_sub) + sub
                exchange.publish_line_rs(
                    peer,
                    batch,
                    g64 * i32(per_group) + block,
                    lane,
                    line_live=in_range,
                    groups_per_rank=two_shot_gpr,
                    drained=True,
                )
        fx.barrier()
        return

    for tb in range(wave, i32(n_sub * per_group), i32(WAVES)):
        sub = tb // i32(per_group)
        block = tb % i32(per_group)
        g64 = group * i32(n_sub) + sub
        col_off = sub * i32(tiled.ROWS)
        token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
        in_capture = token < i32(batch)
        safe_tok = in_capture.select(token, i32(0))
        col8 = (lane % i32(8)) * i32(8)
        values = [
            in_capture.select(
                pages.moe_down_acc[safe_tok * i32(cols) + col_off + col8 + i32(e)],
                f32(0.0),
            )
            for e in range(8)
        ]
        exchange.push_line(
            peer, codec, g64 * i32(per_group) + block, lane, values, in_capture
        )
    fx.barrier()


@flyc.jit
def _push_b1_line(
    lane,
    pages,
    peer,
    codec: exchange.LineCodec,
    group,
    per_group: int,
    two_shot_gpr: int = 0,
):
    in_capture = lane < i32(8)
    col8 = (lane % i32(8)) * i32(8)
    values = [
        in_capture.select(pages.moe_down_acc[col8 + i32(e)], f32(0.0)) for e in range(8)
    ]
    _moe_push_line(
        peer,
        codec,
        group * i32(per_group),
        1,
        lane,
        values,
        in_capture,
        two_shot_gpr=two_shot_gpr,
    )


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
    two_shot_gpr: int = 0,
):
    """Wave-owned 128B-coalesced GEMV ``moe_down`` for ``B == 1``.

    * ``peer is None`` (direct ``bufs.moe_out``): zero-atomic, zero-Split-K wave-owned ``per_unit=8``
      GEMV (``576`` waves @ ``H=4608``, 100% 128B coalesced ``NT`` loads, single staging barrier
      overlapped with weight prefetch).
    * ``peer is not None`` (``PeerLines``): ``T16`` (16-row linear 1 KiB wave-loads + i32 scale dwords)
      64-row-group GEMV with same-XCD 3-way 256-col K-split (``216`` CTAs = ``864`` waves), ``NT``
      streaming loads, overlapped staging/prefetch, and 128B-padded single-barrier fold.
    """
    B = rt.ink_rows
    if fx.const_expr(B != 1):
        raise ValueError(f"GEMV moe_down requires B == 1, got {B}")
    H = rt.ink_hidden
    I = rt.ink_inter
    K = rt.ink_top_k
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)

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

    if fx.const_expr(peer is None):
        per_unit = GEMV_DOWN_PER_UNIT
        depth = GEMV_DOWN_DEPTH_FP8 if use_mxfp8 else GEMV_DOWN_DEPTH_FP4
        reader = ShuffledMxGemv(
            w2, w2s, H, I, use_mxfp8=use_mxfp8, policy=mem.CachePolicy.NT
        )
        wave_id = wave * ctx.workers + ctx.xcd_worker
        total_waves = ctx.workers * i32(WAVES)
        total_units = H // per_unit

        act0_loads = gemv.stage_load(tid, bufs.moe_act8, i32(0), I)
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
                        bufs.moe_route.load(i32(1 + K) + item_idx).bitcast(fx.Float32)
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

    # PeerLines path (TP > 1): T16 64-row-group GEMV with same-XCD 3-way 256-col K-split (216 CTAs).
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
    reader = ShuffledMxGemv(
        w2, w2s, H, I, use_mxfp8=use_mxfp8, policy=mem.CachePolicy.NT
    )
    per_group = exchange.exchange_lines_per_group(1)
    total_units = groups_h * eff_splits

    for unit in range(wid, i32(total_units), ctx.workers):
        group = _rfl_i32(unit % i32(groups_h))
        k_split = _rfl_i32(unit // i32(groups_h))
        k_col_start = _rfl_i32(k_split * i32(per_cols)) if use_split_k else None
        k_src_off = _rfl_i32(k_split * i32(per_cols)) if use_split_k else i32(0)
        first_row = _rfl_i32(group * i32(tiled.ROWS) + wave * i32(per_unit))

        o0 = f32(0.0)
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
                reader.matrix(e_loc), first_row, lane, per_unit, k_col_start=k_col_start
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

        if fx.const_expr(use_split_k):
            part_base = (group * i32(eff_splits) + k_split) * i32(tiled.ROWS)
            if lane < i32(per_unit):
                bufs.moe_down_part.store(part_base + wave * i32(per_unit) + lane, o0)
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
                    base_b = group * i32(eff_splits * tiled.ROWS) + lane
                    tot = bufs.moe_down_part.vload(base_b, 1)
                    for s in fx.range_constexpr(1, eff_splits):
                        tot = tot + bufs.moe_down_part.vload(
                            base_b + i32(s * tiled.ROWS), 1
                        )
                    pages.moe_down_acc[lane] = tot
                    fx.memory_fence(
                        syncscope=fx.rocdl.SyncScope.Wavefront,
                        ordering=fx.AtomicOrdering.AcqRel,
                    )
                    _push_b1_line(
                        lane,
                        pages,
                        peer,
                        codec,
                        group,
                        per_group,
                        two_shot_gpr=two_shot_gpr,
                    )
        else:
            if lane < i32(per_unit):
                pages.moe_down_acc[wave * i32(per_unit) + lane] = o0
            fx.barrier()
            if wave == i32(0):
                _push_b1_line(
                    lane,
                    pages,
                    peer,
                    codec,
                    group,
                    per_group,
                    two_shot_gpr=two_shot_gpr,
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
    cols: int = tiled.ROWS,
    two_shot_gpr: int = 0,
):
    """Store ``cols``-wide ``pages.moe_down_acc`` to ``bufs.moe_down_part``, arrive on ``moe_down_cnt``,
    and have the last arriver fold ``0..count-1`` into ``peer`` or ``bufs.moe_out`` (direct when ``count == 1``)."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    vecs_per_row = cols // 4
    total_vecs = batch * vecs_per_row

    if fx.const_expr(count == 1):
        if fx.const_expr(peer is not None):
            _push_peer_lines(
                wave,
                lane,
                pages,
                group,
                batch,
                peer,
                codec,
                cols,
                two_shot_gpr=two_shot_gpr,
            )
        else:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                out_vec = fx.Vector.from_elements(
                    [
                        pages.moe_down_acc[tok * i32(cols) + col + i32(e)]
                        for e in range(4)
                    ],
                    dtype=fx.Float32,
                )
                bufs.moe_out.vstore(
                    tok * i32(hidden) + group * i32(cols) + col, out_vec, 4
                )
            fx.barrier()
        return

    part_base = (group * i32(slot_stride) + slot) * i32(batch * cols)
    for v in range(tid, i32(total_vecs), i32(THREADS)):
        tok = v // i32(vecs_per_row)
        col = (v % i32(vecs_per_row)) * i32(4)
        vec4 = fx.Vector.from_elements(
            [pages.moe_down_acc[tok * i32(cols) + col + i32(e)] for e in range(4)],
            dtype=fx.Float32,
        )
        bufs.moe_down_part.vstore(part_base + tok * i32(cols) + col, vec4, 4)

    cnt_idx = group * i32(ROUTER_CNT_STRIDE)
    seen = tiled.arrive(ctx, pages.moe_scan, bufs.moe_down_cnt, cnt_idx)
    if seen == i32(count - 1):
        if tid == i32(0):
            bufs.moe_down_cnt.store(cnt_idx, i32(0))
        if fx.const_expr(peer is not None):
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                total = _sum_down_partials(
                    bufs.moe_down_part, group, count, batch, tok, col, slot_stride, cols
                )
                for e in fx.range_constexpr(4):
                    pages.moe_down_acc[tok * i32(cols) + col + i32(e)] = total[e]
            fx.barrier()
            _push_peer_lines(
                wave,
                lane,
                pages,
                group,
                batch,
                peer,
                codec,
                cols,
                two_shot_gpr=two_shot_gpr,
            )
        else:
            for v in range(tid, i32(total_vecs), i32(THREADS)):
                tok = v // i32(vecs_per_row)
                col = (v % i32(vecs_per_row)) * i32(4)
                total = _sum_down_partials(
                    bufs.moe_down_part, group, count, batch, tok, col, slot_stride, cols
                )
                bufs.moe_out.vstore(
                    tok * i32(hidden) + group * i32(cols) + col, total, 4
                )
            fx.barrier()


@flyc.jit
def _down_run_splitk(
    ctx,
    pages,
    bufs,
    gemm,
    weights,
    wid,
    tid,
    wave,
    j,
    num_items,
    groups_h: int,
    down_splits: int,
    down_slots: int,
    batch: int,
    hidden: int,
    inter: int,
    top_k: int,
    use_mxfp8: bool,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
):
    chunks_i = -(-inter // tiled.CHUNK)
    per = chunks_i // down_splits
    total_units = groups_h * down_splits
    for unit in range(wid, i32(total_units), ctx.workers):
        group = _rfl_i32(unit % i32(groups_h))
        k_split = _rfl_i32(unit // i32(groups_h))
        for idx in range(tid, i32(batch * tiled.ROWS), i32(THREADS)):
            pages.moe_down_acc[idx] = f32(0.0)
        fx.barrier()
        row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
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
                inter,
                top_k,
                k_split=k_split,
                per=per,
                use_mxfp8=use_mxfp8,
            )
        _down_store_and_fold(
            ctx,
            pages,
            bufs,
            group,
            k_split,
            down_splits,
            down_slots,
            batch,
            hidden,
            peer,
            codec,
            two_shot_gpr=two_shot_gpr,
        )


def _item_hbm(bufs, items_base: int, idx):
    at = i32(items_base) + idx * i32(ITEM_WORDS)
    return (
        _rfl_i32(bufs.moe_route.load(at)),
        _rfl_i32(bufs.moe_route.load(at + i32(1))),
        _rfl_i32(bufs.moe_route.load(at + i32(2))),
    )


@flyc.jit
def _item_subslice_for_m0(bufs, tok_base: int, start, n, m0, lane):
    """Return ``(first_j, sub_n)`` (CTA-uniform ``_rfl_i32``) for sorted ``work_tok[start..start+n)``
    intersecting ``[m0, m0 + WIDE_BATCH_TILE)`` (used only by the ``not has_down_part`` fallback)."""
    tok_lo = _rfl_i32(bufs.moe_route.load(i32(tok_base) + start))
    tok_hi = _rfl_i32(bufs.moe_route.load(i32(tok_base) + start + n - i32(1)))
    first_j = i32(0)
    sub_n = i32(0)
    if (tok_hi >= m0) & (tok_lo < m0 + i32(WIDE_BATCH_TILE)):
        in_item = lane < n
        safe_lane = in_item.select(lane, i32(0))
        tok_l = in_item.select(
            bufs.moe_route.load(i32(tok_base) + start + safe_lane), i32(-1)
        )
        hit = in_item & (tok_l >= m0) & (tok_l < m0 + i32(WIDE_BATCH_TILE))
        mask = fx.Int64(fx.rocdl.ballot(T.i64, hit.ir_value()))
        cnt = _rfl_i32(fx.Int64(fly_math.ctpop(mask)).to(fx.Int32))
        if cnt > i32(0):
            first_j = _rfl_i32(fx.Int64(fly_math.cttz(mask)).to(fx.Int32))
            sub_n = cnt
    return first_j, sub_n


@flyc.jit
def _push_peer_lines_chunk(
    wave,
    lane,
    pages,
    group,
    m_chunk,
    m0,
    batch: int,
    peer,
    codec: exchange.LineCodec,
    cols: int,
    two_shot_gpr: int = 0,
):
    per_group = exchange.exchange_lines_per_group(batch)
    chunk_lines = WIDE_BATCH_TILE // exchange.EXCH_TOKENS
    n_sub = cols // tiled.ROWS
    line_base = m_chunk * i32(chunk_lines)
    for tb in range(wave, i32(n_sub * chunk_lines), i32(WAVES)):
        sub = tb // i32(chunk_lines)
        block = tb % i32(chunk_lines)
        g64 = group * i32(n_sub) + sub
        col_off = sub * i32(tiled.ROWS)
        line_in_g = line_base + block
        line_live = line_in_g < i32(per_group)
        safe_line = line_live.select(line_in_g, i32(0))
        token = m0 + block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
        in_capture = line_live & (token < i32(batch))
        local_tok = in_capture.select(token - m0, i32(0))
        col8 = (lane % i32(8)) * i32(8)
        values = [
            in_capture.select(
                pages.moe_down_acc[local_tok * i32(cols) + col_off + col8 + i32(e)],
                f32(0.0),
            )
            for e in range(8)
        ]
        _moe_push_line(
            peer,
            codec,
            g64 * i32(per_group) + safe_line,
            batch,
            lane,
            values,
            in_capture,
            line_live,
            two_shot_gpr=two_shot_gpr,
        )
    fx.barrier()


@flyc.jit
def _down_store_single_wide(
    ctx,
    pages,
    bufs,
    m_chunk,
    m0,
    group,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
    had_item,
    cols: int = tiled.ROWS,
    two_shot_gpr: int = 0,
):
    """Single-split (``count == 1``) direct store/push for ``not has_down_part`` tiny-shape fallback."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    if had_item == i32(0):
        for idx in range(tid, i32(WIDE_BATCH_TILE * cols), i32(THREADS)):
            pages.moe_down_acc[idx] = f32(0.0)
        fx.barrier()
    if fx.const_expr(peer is not None):
        _push_peer_lines_chunk(
            wave,
            lane,
            pages,
            group,
            m_chunk,
            m0,
            batch,
            peer,
            codec,
            cols,
            two_shot_gpr=two_shot_gpr,
        )
    else:
        vecs_per_row = cols // 4
        total_vecs = WIDE_BATCH_TILE * vecs_per_row
        v_layout = fx.make_layout((WIDE_BATCH_TILE, vecs_per_row), (vecs_per_row, 1))
        acc_2d = fx.make_view(
            pages.moe_down_acc.ptr, fx.make_layout((WIDE_BATCH_TILE, cols), (cols, 1))
        )
        for v in range(tid, i32(total_vecs), i32(THREADS)):
            tok, col_vec = fx.idx2crd(v, v_layout).unpack()
            g_tok = m0 + tok
            if (batch % WIDE_BATCH_TILE == 0) or (g_tok < i32(batch)):
                col = col_vec * i32(4)
                out_vec = fx.Vector.from_elements(
                    [acc_2d[tok, col + i32(e)] for e in range(4)], dtype=fx.Float32
                )
                bufs.moe_out.vstore(
                    g_tok * i32(hidden) + group * i32(cols) + col, out_vec, 4
                )
        fx.barrier()


@flyc.jit
def _scatter_down_tile(
    bufs,
    tok,
    wt,
    acc0,
    acc1,
    col0,
    hidden: int,
    live,
    *,
    cnt=None,
    single_vstore: bool = False,
):
    """Scatter-accumulate one lane's 4 (or 2x4) weighted FP32 down outputs into ``bufs.moe_down_part``,
    using coalesced 16-byte ``vstore`` when ``count[tok] == 1`` on EP8+ (``single_vstore=True``)."""
    out0 = [wt * acc0[e] for e in range(4)]
    vec0 = fx.Vector.from_elements(out0, dtype=fx.Float32)
    if fx.const_expr(acc1 is not None):
        out1 = [wt * acc1[e] for e in range(4)]
        vec1 = fx.Vector.from_elements(out1, dtype=fx.Float32)

    base_off = tok * i32(hidden) + col0
    if fx.const_expr(single_vstore):
        if live:
            if cnt == i32(1):
                bufs.moe_down_part.vstore(base_off, vec0, 4)
                if fx.const_expr(acc1 is not None):
                    bufs.moe_down_part.vstore(base_off + i32(16), vec1, 4)
            else:
                for e in fx.range_constexpr(4):
                    bufs.moe_down_part.atomic_add(base_off + i32(e), out0[e])
                    if fx.const_expr(acc1 is not None):
                        bufs.moe_down_part.atomic_add(base_off + i32(16 + e), out1[e])
        return

    if live:
        for e in fx.range_constexpr(4):
            bufs.moe_down_part.atomic_add(base_off + i32(e), out0[e])
            if fx.const_expr(acc1 is not None):
                bufs.moe_down_part.atomic_add(base_off + i32(16 + e), out1[e])


@flyc.jit
def _finalize_down_group(
    ctx,
    bufs,
    group,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
    cols: int,
    two_shot_gpr: int = 0,
):
    """Read ``[batch, cols]`` FP32 from ``bufs.moe_down_part`` (batched loads to hide ``sc1`` latency),
    zero ``moe_down_part`` in-place, and write ``bufs.moe_out`` or push ``PeerLines`` ``peer``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    zero4 = fx.Vector.from_elements([f32(0.0)] * 4, dtype=fx.Float32)
    part_base = bufs.moe_down_part.address(i32(0))
    bufs.moe_down_part._check_writable()

    if fx.const_expr(peer is None):
        vecs_per_row = cols // 4
        out_layout = fx.make_layout((batch, vecs_per_row), (vecs_per_row, 1))
        total_vecs = batch * vecs_per_row
        batch_k = 8
        for v0 in range(tid, i32(total_vecs), i32(THREADS * batch_k)):
            offs_b = []
            lives_b = []
            vals_b = []
            for k in fx.range_constexpr(batch_k):
                v = v0 + i32(k * THREADS)
                live = v < i32(total_vecs)
                safe_v = live.select(v, i32(0))
                tok, col_vec = fx.idx2crd(safe_v, out_layout).unpack()
                real_off = tok * i32(hidden) + group * i32(cols) + col_vec * i32(4)
                eff_off = live.select(real_off, i32(batch * hidden))
                offs_b.append(real_off)
                lives_b.append(live)
                vals_b.append(
                    fx.Vector(
                        mem.load(
                            part_base,
                            eff_off,
                            fx.Float32,
                            4,
                            mem.CachePolicy.AGENT,
                            extent=batch * hidden,
                        )
                    )
                )
            for k in fx.range_constexpr(batch_k):
                if lives_b[k]:
                    bufs.moe_down_part.vstore(offs_b[k], zero4, 4)
                    bufs.moe_out.vstore(offs_b[k], vals_b[k], 4)
        fx.barrier()
        return

    lpg = exchange.exchange_lines_per_group(batch)
    n_sub = cols // tiled.ROWS
    if fx.const_expr(two_shot_gpr > 0):
        for base_tb in range(wave, i32(n_sub * lpg), i32(WAVES * 4)):
            in_ranges = []
            g64s = []
            blocks = []
            in_caps = []
            part_offs = []
            v_los = []
            v_his = []
            for k in fx.range_constexpr(4):
                tb = base_tb + i32(k * WAVES)
                in_range = tb < i32(n_sub * lpg)
                safe_tb = in_range.select(tb, i32(0))
                sub = safe_tb // i32(lpg)
                block = safe_tb % i32(lpg)
                g64 = group * i32(n_sub) + sub
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = in_range & (token < i32(batch))
                col_off = (
                    group * i32(cols) + sub * i32(tiled.ROWS) + (lane % i32(8)) * i32(8)
                )
                if fx.const_expr(batch % exchange.EXCH_TOKENS == 0):
                    safe_tok = in_range.select(token, i32(0))
                    part_off = safe_tok * i32(hidden) + col_off
                    v_lo = bufs.moe_down_part.vload(part_off, 4)
                    v_hi = bufs.moe_down_part.vload(part_off + i32(4), 4)
                else:
                    part_off = in_capture.select(
                        token * i32(hidden) + col_off, i32(batch * hidden)
                    )
                    v_lo = fx.Vector(
                        mem.load(
                            part_base,
                            part_off,
                            fx.Float32,
                            4,
                            mem.CachePolicy.AGENT,
                            extent=batch * hidden,
                        )
                    )
                    v_hi = fx.Vector(
                        mem.load(
                            part_base,
                            part_off + i32(4),
                            fx.Float32,
                            4,
                            mem.CachePolicy.AGENT,
                            extent=batch * hidden,
                        )
                    )
                in_ranges.append(in_range)
                g64s.append(g64)
                blocks.append(block)
                in_caps.append(in_capture)
                part_offs.append(part_off)
                v_los.append(v_lo)
                v_his.append(v_hi)
            for k in fx.range_constexpr(4):
                if fx.const_expr(batch % exchange.EXCH_TOKENS == 0):
                    if in_ranges[k]:
                        bufs.moe_down_part.vstore(part_offs[k], zero4, 4)
                        bufs.moe_down_part.vstore(part_offs[k] + i32(4), zero4, 4)
                else:
                    mem.store(
                        part_base,
                        part_offs[k],
                        zero4,
                        fx.Float32,
                        4,
                        mem.CachePolicy.AGENT,
                        extent=batch * hidden,
                    )
                    mem.store(
                        part_base,
                        part_offs[k] + i32(4),
                        zero4,
                        fx.Float32,
                        4,
                        mem.CachePolicy.AGENT,
                        extent=batch * hidden,
                    )
            for k in fx.range_constexpr(4):
                values = [v_los[k][e] for e in range(4)] + [
                    v_his[k][e] for e in range(4)
                ]
                exchange.push_line_rs(
                    peer,
                    codec,
                    g64s[k] * i32(lpg) + blocks[k],
                    batch,
                    lane,
                    values,
                    in_caps[k],
                    line_live=in_ranges[k],
                    groups_per_rank=two_shot_gpr,
                    publish=False,
                )
            rtm.wait_stores()
            for k in fx.range_constexpr(4):
                exchange.publish_line_rs(
                    peer,
                    batch,
                    g64s[k] * i32(lpg) + blocks[k],
                    lane,
                    line_live=in_ranges[k],
                    groups_per_rank=two_shot_gpr,
                    drained=True,
                )
        fx.barrier()
        return

    for tb in range(wave, i32(n_sub * lpg), i32(WAVES)):
        sub = tb // i32(lpg)
        block = tb % i32(lpg)
        g64 = group * i32(n_sub) + sub
        token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
        in_capture = token < i32(batch)
        col_off = group * i32(cols) + sub * i32(tiled.ROWS) + (lane % i32(8)) * i32(8)
        if fx.const_expr(batch % exchange.EXCH_TOKENS == 0):
            part_off = token * i32(hidden) + col_off
            v_lo = bufs.moe_down_part.vload(part_off, 4)
            v_hi = bufs.moe_down_part.vload(part_off + i32(4), 4)
            bufs.moe_down_part.vstore(part_off, zero4, 4)
            bufs.moe_down_part.vstore(part_off + i32(4), zero4, 4)
        else:
            part_off = in_capture.select(
                token * i32(hidden) + col_off, i32(batch * hidden)
            )
            v_lo = fx.Vector(
                mem.load(
                    part_base,
                    part_off,
                    fx.Float32,
                    4,
                    mem.CachePolicy.AGENT,
                    extent=batch * hidden,
                )
            )
            v_hi = fx.Vector(
                mem.load(
                    part_base,
                    part_off + i32(4),
                    fx.Float32,
                    4,
                    mem.CachePolicy.AGENT,
                    extent=batch * hidden,
                )
            )
            mem.store(
                part_base,
                part_off,
                zero4,
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=batch * hidden,
            )
            mem.store(
                part_base,
                part_off + i32(4),
                zero4,
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=batch * hidden,
            )
        values = [v_lo[e] for e in range(4)] + [v_hi[e] for e in range(4)]
        exchange.push_line(
            peer, codec, g64 * i32(lpg) + block, lane, values, in_capture
        )
    fx.barrier()


@flyc.jit
def _zero_down_output(
    ctx,
    bufs,
    wid,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
):
    """Cooperatively zero ``bufs.moe_out`` or push all-zero ``PeerLines`` when ``num_items == 0``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    zero4 = fx.Vector.from_elements([f32(0.0)] * 4, dtype=fx.Float32)
    if fx.const_expr(peer is None):
        total_vecs = batch * (hidden // 4)
        stride = ctx.workers * i32(THREADS)
        for v in range(wid * i32(THREADS) + tid, i32(total_vecs), stride):
            bufs.moe_out.vstore(v * i32(4), zero4, 4)
        return
    lpg = exchange.exchange_lines_per_group(batch)
    total_lines = (hidden // tiled.ROWS) * lpg
    wave_id = wave * ctx.workers + wid
    stride_waves = ctx.workers * i32(WAVES)
    zeros8 = [f32(0.0)] * 8
    if fx.const_expr(two_shot_gpr > 0):
        for base_line in range(wave_id, i32(total_lines), stride_waves * i32(4)):
            for k in fx.range_constexpr(4):
                line = base_line + i32(k) * stride_waves
                in_range = line < i32(total_lines)
                safe_line = in_range.select(line, i32(0))
                block = safe_line % i32(lpg)
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = in_range & (token < i32(batch))
                exchange.push_line_rs(
                    peer,
                    codec,
                    line,
                    batch,
                    lane,
                    zeros8,
                    in_capture,
                    line_live=in_range,
                    groups_per_rank=two_shot_gpr,
                    publish=False,
                )
            rtm.wait_stores()
            for k in fx.range_constexpr(4):
                line = base_line + i32(k) * stride_waves
                exchange.publish_line_rs(
                    peer,
                    batch,
                    line,
                    lane,
                    line_live=(line < i32(total_lines)),
                    groups_per_rank=two_shot_gpr,
                    drained=True,
                )
        return
    for line in range(wave_id, i32(total_lines), stride_waves):
        block = line % i32(lpg)
        token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
        in_capture = token < i32(batch)
        exchange.push_line(peer, codec, line, lane, zeros8, in_capture)


@flyc.jit
def _flush_grp_cnt_wave0(ctx, bufs, g_base, grp_cnt0, grp_cnt1, num_groups: int):
    """Drain all ``moe_down_part`` stores once after ``for rnd`` and issue wave-0 parallel ``atomic_add``s."""
    rtm.wait_stores()
    fx.barrier()
    tid = ctx.tid
    if tid < i32(LANES):
        lane = tid
        g0 = g_base + lane
        if (grp_cnt0 > i32(0)) & (g0 < i32(num_groups)):
            bufs.moe_down_cnt.atomic_add(g0 * i32(ROUTER_CNT_STRIDE), grp_cnt0)
        g1 = g_base + i32(64) + lane
        if (grp_cnt1 > i32(0)) & (g1 < i32(num_groups)):
            bufs.moe_down_cnt.atomic_add(g1 * i32(ROUTER_CNT_STRIDE), grp_cnt1)


@flyc.jit
def _wait_and_finalize_owned_groups(
    ctx,
    rt,
    pages,
    bufs,
    eff_x,
    xcd_count,
    num_groups: int,
    expected_arrivals,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
    cols: int,
    two_shot_gpr: int = 0,
):
    """Statically finalize groups owned by ``(eff_x, xcd_rank)`` so each CTA finalizes ``<= 1`` group."""
    has_ctrl = hasattr(pages, "control")
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    g_lo = _rfl_i32((eff_x * i32(num_groups)) // i32(8))
    g_hi = _rfl_i32(((eff_x + i32(1)) * i32(num_groups)) // i32(8))
    if xcd_count > i32(0):
        for group in range(g_lo + ctx.xcd_rank, g_hi, xcd_count):
            cnt_idx = group * i32(ROUTER_CNT_STRIDE)
            ok0 = (
                (i32(1) == i32(1))
                if fx.const_expr(stop_on_timeout or not has_ctrl)
                else (pages.control[rtm.WorkerWord.ABORTED] == i32(0))
            )
            if (ctx.tid == i32(0)) & ok0:
                seen = bufs.moe_down_cnt.load(cnt_idx)
                if seen != expected_arrivals:
                    start = rtm.realtime()
                    timed_out = i32(0)
                    while (seen != expected_arrivals) & (timed_out == i32(0)):
                        seen = bufs.moe_down_cnt.load(cnt_idx)
                        if (rtm.realtime() - start > rt.timeout_ticks) & (
                            seen != expected_arrivals
                        ):
                            timed_out = i32(1)
                    if timed_out != i32(0):
                        rtm.handle_timeout(
                            rt.sync,
                            rt.mailbox,
                            pages.control if fx.const_expr(has_ctrl) else None,
                            rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                            stop_on_timeout=stop_on_timeout,
                        )
                bufs.moe_down_cnt.store(cnt_idx, i32(0))
            fx.barrier()
            fx.memory_fence(syncscope=rtm.AGENT, ordering=fx.AtomicOrdering.Acquire)
            ok1 = (
                (i32(1) == i32(1))
                if fx.const_expr(stop_on_timeout or not has_ctrl)
                else (pages.control[rtm.WorkerWord.ABORTED] == i32(0))
            )
            if ok1:
                _finalize_down_group(
                    ctx,
                    bufs,
                    group,
                    batch,
                    hidden,
                    peer,
                    codec,
                    cols,
                    two_shot_gpr=two_shot_gpr,
                )


@flyc.jit
def _arrive_and_finalize_down_group(
    ctx,
    pages,
    bufs,
    group,
    local_cnt,
    expected_arrivals,
    batch: int,
    hidden: int,
    peer,
    codec: exchange.LineCodec,
    cols: int,
    two_shot_gpr: int = 0,
):
    """Drain ``moe_down_part`` atomics, add ``local_cnt`` to ``moe_down_cnt[group]``, and finalize on last arrival."""
    rtm.wait_stores()
    fx.barrier()
    cnt_idx = group * i32(ROUTER_CNT_STRIDE)
    if ctx.tid == i32(0):
        pages.moe_scan[i32(0)] = bufs.moe_down_cnt.atomic_add(cnt_idx, local_cnt)
    fx.barrier()
    seen = _rfl_i32(pages.moe_scan[i32(0)])
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
    if seen + local_cnt == expected_arrivals:
        if ctx.tid == i32(0):
            bufs.moe_down_cnt.store(cnt_idx, i32(0))
        _finalize_down_group(
            ctx,
            bufs,
            group,
            batch,
            hidden,
            peer,
            codec,
            cols,
            two_shot_gpr=two_shot_gpr,
        )


@flyc.jit
def _down_item_mx_wide(
    ctx,
    pages,
    bufs,
    page0,
    page1,
    weights,
    matrix,
    row,
    start,
    n,
    hidden: int,
    inter: int,
    local_experts: int,
    group,
    tok_base: int,
    wt_base: int,
    k_split=None,
    per: int = 0,
    use_mxfp8: bool = False,
    m0=None,
):
    """Compute one expert item (or K-slice) over up to ``WIDE_EXPERT_TOKENS`` (32) tokens and either
    scatter-add FP32 into ``bufs.moe_down_part`` (``m0 is None``) or accumulate into ``pages.moe_down_acc``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_total = -(-inter // tiled.CHUNK) if k_split is None else per
    k_base = i32(0) if k_split is None else k_split * i32(per)
    slice_c = min(WIDE_SLICE_CHUNKS, chunks_total)
    max_r = WIDE_EXPERT_TOKENS if m0 is None else EXPERT_TOKENS
    gemm0 = tiled.Gemm(page0, max_r, tid, mtiles=1, resident=True, mx8=True)
    gemm1 = tiled.Gemm(page1, max_r, tid, mtiles=1, resident=True, mx8=True)
    n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(max_r))
    use_single_vstore = (m0 is None) and (k_split is None) and (local_experts <= 64)

    toks = []
    wts = []
    cnts = []
    n_tiles = 2 if m0 is None else 1
    for t in fx.range_constexpr(n_tiles):
        j_tok = i32(t * tiled.TILE) + j
        safe_j = (j_tok < n_live).select(j_tok, i32(0))
        tok_v = bufs.moe_route.load(i32(tok_base) + start + safe_j)
        toks.append(tok_v)
        wts.append(
            bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(fx.Float32)
        )
        if fx.const_expr(use_single_vstore):
            cnts.append(bufs.moe_route.load(tok_v))

    issue = (
        (lambda k: [weights.issue(matrix, row, k, gemm0.group)])
        if k_split is None
        else _make_slice_issuer(
            weights, matrix, [row], [None], k_split, per, gemm0.group, use_mxfp8
        )
    )
    src_act = lambda tok: start + fx.min(tok, n_live - i32(1))
    out_vs = _run_gemm_mx_dblbuf_pipe(
        page0,
        page1,
        gemm0,
        gemm1,
        issue,
        weights,
        chunks_total,
        slice_c,
        DOWN_DEPTH,
        bufs.moe_act8.address(i32(0)),
        src_act,
        x8_row_bytes(inter),
        k_base,
        tid,
        n_live,
        max_rows=max_r,
    )

    if fx.const_expr(m0 is None):
        col0 = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
        for t in fx.range_constexpr(2):
            j_tok = i32(t * tiled.TILE) + j
            _scatter_down_tile(
                bufs,
                toks[t],
                wts[t],
                out_vs[t],
                None,
                col0,
                hidden,
                j_tok < n_live,
                cnt=cnts[t] if fx.const_expr(use_single_vstore) else None,
                single_vstore=use_single_vstore,
            )
    else:
        if j < n_live:
            col_base = (
                (toks[0] - m0) * i32(tiled.ROWS)
                + wave * i32(tiled.TILE)
                + quad * i32(4)
            )
            for e in fx.range_constexpr(4):
                pages.moe_down_acc[col_base + i32(e)] = (
                    pages.moe_down_acc[col_base + i32(e)] + wts[0] * out_vs[0][e]
                )
        fx.barrier()


@flyc.jit
def _item_hbm_with_hot(bufs, items_base: int, num_items, idx):
    """Load ``(e_local, start, n, is_hot)`` from ``moe_route`` Region 1 (branchless neighbor check)."""
    at = i32(items_base) + idx * i32(ITEM_WORDS)
    e_loc = _rfl_i32(bufs.moe_route.load(at))
    start = _rfl_i32(bufs.moe_route.load(at + i32(1)))
    n = _rfl_i32(bufs.moe_route.load(at + i32(2)))
    has_prev = idx > i32(0)
    has_next = idx + i32(1) < num_items
    prev_e = _rfl_i32(bufs.moe_route.load(has_prev.select(at - i32(ITEM_WORDS), at)))
    next_e = _rfl_i32(bufs.moe_route.load(has_next.select(at + i32(ITEM_WORDS), at)))
    is_hot = _rfl_i32(
        ((has_prev & (e_loc == prev_e)) | (has_next & (e_loc == next_e))).select(
            i32(1), i32(0)
        )
    )
    return e_loc, start, n, is_hot


@flyc.jit
def _wide_xcd_bounds(ctx, pages, total_units, reverse_xcd: bool = False):
    """XCD-local contiguous unit slice ``[u_lo, u_hi)`` and resident CTA count on this XCD."""
    xcd_base = _rfl_i32(ctx.worker - ctx.xcd_rank)
    xcd_count = _rfl_i32(_xcd_count_expr(ctx, pages, ctx.xcd_id))
    eff_base = (
        _rfl_i32(ctx.workers - (xcd_base + xcd_count))
        if fx.const_expr(reverse_xcd)
        else xcd_base
    )
    u_lo = _rfl_i32((eff_base * total_units) // ctx.workers)
    u_hi = _rfl_i32(((eff_base + xcd_count) * total_units) // ctx.workers)
    return u_lo, u_hi, xcd_count


def _wide_xcd_round_unit(u_lo, xcd_rank, xcd_count, rnd, rot_step: int):
    r_eff = ((xcd_rank + rnd * i32(rot_step)) % xcd_count) if rot_step else xcd_rank
    return _rfl_i32(u_lo + rnd * xcd_count + r_eff)


def _xcd_count_expr(ctx, pages, x):
    if hasattr(pages, "control"):
        return pages.control[i32(rtm.WorkerWord.XCD_COUNT_BASE) + x]
    return (ctx.workers + i32(7) - x) // i32(8)


@flyc.jit
def _call_down_item_mx_wide(
    ctx,
    pages,
    bufs,
    page0,
    page1,
    cold_weights,
    hot_weights,
    e_loc,
    row,
    start,
    n,
    H: int,
    I: int,
    E_loc: int,
    group,
    tok_base: int,
    wt_base: int,
    is_hot,
    k_split=None,
    per: int = 0,
    use_mxfp8: bool = False,
    m0=None,
):
    if is_hot != i32(0):
        _down_item_mx_wide(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            hot_weights,
            hot_weights.matrix(e_loc),
            row,
            start,
            n,
            H,
            I,
            E_loc,
            group,
            tok_base,
            wt_base,
            k_split=k_split,
            per=per,
            use_mxfp8=use_mxfp8,
            m0=m0,
        )
    else:
        _down_item_mx_wide(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            cold_weights,
            cold_weights.matrix(e_loc),
            row,
            start,
            n,
            H,
            I,
            E_loc,
            group,
            tok_base,
            wt_base,
            k_split=k_split,
            per=per,
            use_mxfp8=use_mxfp8,
            m0=m0,
        )


@flyc.jit
def _run_moe_down_wide(
    ctx,
    rt,
    pages,
    bufs,
    cold_weights,
    hot_weights,
    wid,
    tid,
    wave,
    lane,
    j,
    B: int,
    H: int,
    I: int,
    E_loc: int,
    K: int,
    use_mxfp8: bool,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
):
    """Expert-major ``moe_down`` for ``rows > 32`` with MALL-resident ``[B, H]`` FP32 scatter-accumulate."""
    work_base, items_base, tok_base, wt_base = _route_offsets(B, K, E_loc)
    num_items = _rfl_i32(bufs.moe_route.load(i32(work_base)))
    has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
    down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
    groups_h = H // tiled.ROWS
    chunks_i = -(-I // tiled.CHUNK)

    if num_items == i32(0):
        _zero_down_output(ctx, bufs, wid, B, H, peer, codec, two_shot_gpr=two_shot_gpr)
    elif fx.const_expr(has_down_part):
        use_split_k = down_splits > 1 and (I % (down_splits * 256) == 0)
        page0 = pages.moe_xs
        if fx.const_expr(use_mxfp8):
            if use_split_k & (num_items * i32(groups_h) < i32(180)):
                per = chunks_i // down_splits
                slice_c_sk = min(WIDE_SLICE_CHUNKS, per)
                buf_sk_bf16 = (
                    gather_bytes_rows(
                        tiled.mx_row_stride(slice_c_sk) * 2, WIDE_EXPERT_TOKENS
                    )
                    // 2
                )
                page1_sk = _shift_wide_page(pages.moe_xs, buf_sk_bf16)
                total_units_sk = num_items * i32(groups_h * down_splits)
                u_lo_sk, u_hi_sk, xcd_count_sk = _wide_xcd_bounds(
                    ctx, pages, total_units_sk, reverse_xcd=False
                )
                g_stride_sk = num_items * i32(down_splits)
                expected_arrivals_sk = g_stride_sk
                cnt_x_sk = u_hi_sk - u_lo_sk
                if (cnt_x_sk > i32(0)) & (xcd_count_sk > i32(0)):
                    g_base_sk = _rfl_i32(u_lo_sk // g_stride_sk)
                    n_rounds_sk = _rfl_i32(
                        (cnt_x_sk + xcd_count_sk - i32(1)) // xcd_count_sk
                    )
                    gc0_sk_o1, gc1_sk_o1 = i32(0), i32(0)
                    for rnd in range(i32(0), n_rounds_sk, i32(1)):
                        u = _wide_xcd_round_unit(
                            u_lo_sk, ctx.xcd_rank, xcd_count_sk, rnd, 11
                        )
                        if u < u_hi_sk:
                            group = _rfl_i32(u // g_stride_sk)
                            rem = _rfl_i32(u % g_stride_sk)
                            k_split = _rfl_i32(rem // num_items)
                            item_idx = _rfl_i32(rem % num_items)
                            row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                            e_loc, start, n, is_hot = _item_hbm_with_hot(
                                bufs, items_base, num_items, item_idx
                            )
                            _call_down_item_mx_wide(
                                ctx,
                                pages,
                                bufs,
                                page0,
                                page1_sk,
                                cold_weights,
                                hot_weights,
                                e_loc,
                                row,
                                start,
                                n,
                                H,
                                I,
                                E_loc,
                                group,
                                tok_base,
                                wt_base,
                                is_hot,
                                k_split=k_split,
                                per=per,
                                use_mxfp8=use_mxfp8,
                            )
                            dg = group - g_base_sk
                            gc0_sk_o1 = (dg == lane).select(
                                gc0_sk_o1 + i32(1), gc0_sk_o1
                            )
                            gc1_sk_o1 = ((dg - i32(64)) == lane).select(
                                gc1_sk_o1 + i32(1), gc1_sk_o1
                            )
                    _flush_grp_cnt_wave0(
                        ctx, bufs, g_base_sk, gc0_sk_o1, gc1_sk_o1, groups_h
                    )
                _wait_and_finalize_owned_groups(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    ctx.xcd_id,
                    xcd_count_sk,
                    groups_h,
                    expected_arrivals_sk,
                    B,
                    H,
                    peer,
                    codec,
                    tiled.ROWS,
                    two_shot_gpr=two_shot_gpr,
                )
            else:
                slice_c_full = min(WIDE_SLICE_CHUNKS, chunks_i)
                buf_bf16 = (
                    gather_bytes_rows(
                        tiled.mx_row_stride(slice_c_full) * 2, WIDE_EXPERT_TOKENS
                    )
                    // 2
                )
                page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
                total_units = num_items * i32(groups_h)
                u_lo, u_hi, xcd_count = _wide_xcd_bounds(
                    ctx, pages, total_units, reverse_xcd=False
                )
                expected_arrivals = num_items
                cnt_x = u_hi - u_lo
                if (cnt_x > i32(0)) & (xcd_count > i32(0)):
                    g_base_o1 = _rfl_i32(u_lo // num_items)
                    n_rounds = _rfl_i32((cnt_x + xcd_count - i32(1)) // xcd_count)
                    gc0_o1, gc1_o1 = i32(0), i32(0)
                    for rnd in range(i32(0), n_rounds, i32(1)):
                        u = _wide_xcd_round_unit(u_lo, ctx.xcd_rank, xcd_count, rnd, 11)
                        if u < u_hi:
                            group = _rfl_i32(u // num_items)
                            item_idx = _rfl_i32(u % num_items)
                            row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                            e_loc, start, n, is_hot = _item_hbm_with_hot(
                                bufs, items_base, num_items, item_idx
                            )
                            _call_down_item_mx_wide(
                                ctx,
                                pages,
                                bufs,
                                page0,
                                page1,
                                cold_weights,
                                hot_weights,
                                e_loc,
                                row,
                                start,
                                n,
                                H,
                                I,
                                E_loc,
                                group,
                                tok_base,
                                wt_base,
                                is_hot,
                            )
                            dg = group - g_base_o1
                            gc0_o1 = (dg == lane).select(gc0_o1 + i32(1), gc0_o1)
                            gc1_o1 = ((dg - i32(64)) == lane).select(
                                gc1_o1 + i32(1), gc1_o1
                            )
                    _flush_grp_cnt_wave0(ctx, bufs, g_base_o1, gc0_o1, gc1_o1, groups_h)
                _wait_and_finalize_owned_groups(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    ctx.xcd_id,
                    xcd_count,
                    groups_h,
                    expected_arrivals,
                    B,
                    H,
                    peer,
                    codec,
                    tiled.ROWS,
                    two_shot_gpr=two_shot_gpr,
                )
        else:
            if use_split_k & (num_items * i32(groups_h) < i32(180)):
                per = chunks_i // down_splits
                slice_c_sk = min(WIDE_SLICE_CHUNKS, per)
                buf_sk_bf16 = (
                    gather_bytes_rows(
                        tiled.mx_row_stride(slice_c_sk) * 2, WIDE_EXPERT_TOKENS
                    )
                    // 2
                )
                page1_sk = _shift_wide_page(pages.moe_xs, buf_sk_bf16)
                total_units_sk = num_items * i32(groups_h * down_splits)
                lo_sk, hi_sk = _wide_unit_bounds(wid, ctx.workers, total_units_sk)
                g_stride_sk = num_items * i32(down_splits)
                expected_arrivals_sk = g_stride_sk
                local_cnt_sk = i32(0)
                for unit in range(lo_sk, hi_sk, i32(1)):
                    group = _rfl_i32(unit // g_stride_sk)
                    rem = _rfl_i32(unit % g_stride_sk)
                    k_split = _rfl_i32(rem // num_items)
                    item_idx = _rfl_i32(rem % num_items)
                    row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    _call_down_item_mx_wide(
                        ctx,
                        pages,
                        bufs,
                        page0,
                        page1_sk,
                        cold_weights,
                        hot_weights,
                        e_loc,
                        row,
                        start,
                        n,
                        H,
                        I,
                        E_loc,
                        group,
                        tok_base,
                        wt_base,
                        is_hot,
                        k_split=k_split,
                        per=per,
                        use_mxfp8=use_mxfp8,
                    )
                    local_cnt_sk = local_cnt_sk + i32(1)
                    end_of_group = _rfl_i32(
                        (
                            (unit + i32(1) == hi_sk)
                            | ((unit + i32(1)) // g_stride_sk != group)
                        ).select(i32(1), i32(0))
                    )
                    if end_of_group != i32(0):
                        _arrive_and_finalize_down_group(
                            ctx,
                            pages,
                            bufs,
                            group,
                            local_cnt_sk,
                            expected_arrivals_sk,
                            B,
                            H,
                            peer,
                            codec,
                            tiled.ROWS,
                            two_shot_gpr=two_shot_gpr,
                        )
                        local_cnt_sk = i32(0)
                    else:
                        fx.barrier()
            else:
                slice_c_full = min(WIDE_SLICE_CHUNKS, chunks_i)
                buf_bf16 = (
                    gather_bytes_rows(
                        tiled.mx_row_stride(slice_c_full) * 2, WIDE_EXPERT_TOKENS
                    )
                    // 2
                )
                page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
                total_units = num_items * i32(groups_h)
                lo, hi = _wide_unit_bounds(wid, ctx.workers, total_units)
                expected_arrivals = num_items
                local_cnt = i32(0)
                for unit in range(lo, hi, i32(1)):
                    group = _rfl_i32(unit // num_items)
                    item_idx = _rfl_i32(unit % num_items)
                    row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    _call_down_item_mx_wide(
                        ctx,
                        pages,
                        bufs,
                        page0,
                        page1,
                        cold_weights,
                        hot_weights,
                        e_loc,
                        row,
                        start,
                        n,
                        H,
                        I,
                        E_loc,
                        group,
                        tok_base,
                        wt_base,
                        is_hot,
                    )
                    local_cnt = local_cnt + i32(1)
                    end_of_group = _rfl_i32(
                        (
                            (unit + i32(1) == hi)
                            | ((unit + i32(1)) // num_items != group)
                        ).select(i32(1), i32(0))
                    )
                    if end_of_group != i32(0):
                        _arrive_and_finalize_down_group(
                            ctx,
                            pages,
                            bufs,
                            group,
                            local_cnt,
                            expected_arrivals,
                            B,
                            H,
                            peer,
                            codec,
                            tiled.ROWS,
                            two_shot_gpr=two_shot_gpr,
                        )
                        local_cnt = i32(0)
                    else:
                        fx.barrier()
    else:
        # Tiny-shape fallback when down_k_splits == 1 (moe_down_part / moe_down_cnt absent in model.py).
        m_chunks = -(-B // WIDE_BATCH_TILE)
        slice_c_tiny = min(WIDE_SLICE_CHUNKS, chunks_i)
        buf_bf16_tiny = mem.gather_bytes(tiled.mx_row_stride(slice_c_tiny) * 2) // 2
        page0_tiny = pages.moe_xs
        page1_tiny = _shift_wide_page(pages.moe_xs, buf_bf16_tiny)
        total_units_tiny = m_chunks * groups_h
        for unit in range(wid, i32(total_units_tiny), ctx.workers):
            m_chunk = _rfl_i32(unit // i32(groups_h))
            group = _rfl_i32(unit % i32(groups_h))
            m0 = _rfl_i32(m_chunk * i32(WIDE_BATCH_TILE))
            row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
            had_item = i32(0)
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                first_j, sub_n = _item_subslice_for_m0(
                    bufs, tok_base, start, n, m0, lane
                )
                if sub_n > i32(0):
                    if had_item == i32(0):
                        for idx in range(
                            tid, i32(WIDE_BATCH_TILE * tiled.ROWS), i32(THREADS)
                        ):
                            pages.moe_down_acc[idx] = f32(0.0)
                        fx.barrier()
                        had_item = i32(1)
                    _call_down_item_mx_wide(
                        ctx,
                        pages,
                        bufs,
                        page0_tiny,
                        page1_tiny,
                        cold_weights,
                        hot_weights,
                        e_loc,
                        row,
                        start + first_j,
                        sub_n,
                        H,
                        I,
                        E_loc,
                        group,
                        tok_base,
                        wt_base,
                        is_hot,
                        m0=m0,
                    )
            _down_store_single_wide(
                ctx,
                pages,
                bufs,
                m_chunk,
                m0,
                group,
                B,
                H,
                peer,
                codec,
                had_item,
                two_shot_gpr=two_shot_gpr,
            )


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
    two_shot_gpr: int = 0,
):
    """Output-group-owned down projection with deterministic FP32 weighted accumulation
    across all local active experts into ``bufs.moe_out [B, H]`` or ``PeerLines`` ``peer``."""
    B = rt.ink_rows
    if fx.const_expr(use_gemv(B)):
        _run_moe_down_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            use_mxfp8=use_mxfp8,
            peer=peer,
            codec=codec,
            two_shot_gpr=two_shot_gpr,
        )
        return
    H = rt.ink_hidden
    I = rt.ink_inter
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)
    if fx.const_expr(B > WIDE_BATCH_TILE):
        wid = _rfl_i32(ctx.worker)
        if fx.const_expr(use_mxfp8):
            cold_fp8 = _make_down_fp8_reader(
                rt, site, policy=mem.CachePolicy.NT, scale_policy=mem.CachePolicy.CACHED
            )
            hot_fp8 = _make_down_fp8_reader(
                rt,
                site,
                policy=mem.CachePolicy.CACHED,
                scale_policy=mem.CachePolicy.CACHED,
            )
            _run_moe_down_fp8_wide(
                ctx,
                rt,
                pages,
                bufs,
                cold_fp8,
                hot_fp8,
                wid,
                tid,
                wave,
                lane,
                j,
                B,
                H,
                I,
                E_loc,
                K,
                peer,
                codec,
                two_shot_gpr=two_shot_gpr,
            )
            return
        cold_weights = _make_down_weights(
            rt,
            site,
            False,
            policy=mem.CachePolicy.NT,
            scale_policy=mem.CachePolicy.CACHED,
        )
        hot_weights = _make_down_weights(
            rt,
            site,
            False,
            policy=mem.CachePolicy.CACHED,
            scale_policy=mem.CachePolicy.CACHED,
        )
        _run_moe_down_wide(
            ctx,
            rt,
            pages,
            bufs,
            cold_weights,
            hot_weights,
            wid,
            tid,
            wave,
            lane,
            j,
            B,
            H,
            I,
            E_loc,
            K,
            False,
            peer,
            codec,
            two_shot_gpr=two_shot_gpr,
        )
        return
    weights = _make_down_weights(rt, site, use_mxfp8)
    wid = _rfl_i32(getattr(ctx, "xcd_worker", ctx.worker))
    down_splits = getattr(rt, "ink_down_k_splits", 1)
    down_shards = down_expert_shards(H, I, B)
    use_split_k = (
        down_splits > 1
        and hasattr(bufs, "moe_down_part")
        and hasattr(bufs, "moe_down_cnt")
    )
    use_expert_shards = use_split_k and down_shards > 1
    down_slots = max(down_splits, down_shards) if use_expert_shards else down_splits
    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))
    groups_h = H // tiled.ROWS
    gemm = tiled.Gemm(
        pages.moe_xs, EXPERT_TOKENS, tid, mtiles=1, resident=True, mx8=True
    )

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
                row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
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
                    two_shot_gpr=two_shot_gpr,
                )
        else:
            _down_run_splitk(
                ctx,
                pages,
                bufs,
                gemm,
                weights,
                wid,
                tid,
                wave,
                j,
                num_items,
                groups_h,
                down_splits,
                down_slots,
                B,
                H,
                I,
                K,
                use_mxfp8,
                peer,
                codec,
                two_shot_gpr=two_shot_gpr,
            )
    elif fx.const_expr(use_split_k):
        _down_run_splitk(
            ctx,
            pages,
            bufs,
            gemm,
            weights,
            wid,
            tid,
            wave,
            j,
            num_items,
            groups_h,
            down_splits,
            down_splits,
            B,
            H,
            I,
            K,
            use_mxfp8,
            peer,
            codec,
            two_shot_gpr=two_shot_gpr,
        )
    else:
        for group in range(wid, i32(groups_h), ctx.workers):
            for idx in range(tid, i32(B * tiled.ROWS), i32(THREADS)):
                pages.moe_down_acc[idx] = f32(0.0)
            fx.barrier()
            row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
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
            _down_store_and_fold(
                ctx,
                pages,
                bufs,
                group,
                i32(0),
                1,
                1,
                B,
                H,
                peer,
                codec,
                two_shot_gpr=two_shot_gpr,
            )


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


def mfma_a8w8(a_fp8, b_fp8, acc, sa, sb, opsel_a: int = 0):
    """Scaled A8W8 MFMA: ``a_fp8`` (8 i32 MXFP8 weights), ``b_fp8`` (8 i32 MXFP8 activations),
    hardware byte selection ``opsel_a`` (0..3) on 32-bit weight scale dword ``sa``."""
    return fx.Vector(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                a_fp8.ir_value(),
                b_fp8.ir_value(),
                acc.ir_value(),
                mx.FMT_FP8,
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
                if k % 2 == 0:
                    scale_cache[k // 2] = self.load_scale_pair(cur0, k // 2)
                w0 = self.load_data(cur0, k)
                w1 = self.load_data(cur1, k)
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
            if k % 2 == 0:
                p = k // 2
                s0_cache[p] = self.load_scale_pair(cur0, p)
                s1_cache[p] = self.load_scale_pair(cur1, p)
            w0 = self.load_data(cur0, k)
            w1 = self.load_data(cur1, k)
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
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = _rfl_i32(ctx.tid) < i32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (pages.control[rtm.WorkerWord.ABORTED] == i32(0)))
    )
    if do_wait:  # noqa: SIM102
        if ctx.tid == i32(0):
            if fx.const_expr(use_iod_ready):
                flag_store = IodFlags(rt.sync, iod.INK_IOD_EXP_DONE_BASE, IOD_EXP_SLOTS)
                slot = item_idx * i32(2)
            else:
                flag_store = bufs.moe_exp_ready
                slot = item_idx * i32(ROUTER_CNT_STRIDE)
            seen = flag_store.load(slot)
            if seen != tag:
                start = rtm.realtime()
                timed_out = i32(0)
                while (seen != tag) & (timed_out == i32(0)):
                    seen = flag_store.load(slot)
                    if (rtm.realtime() - start > rt.timeout_ticks) & (seen != tag):
                        timed_out = i32(1)
                if timed_out != i32(0):
                    rtm.handle_timeout(
                        rt.sync,
                        rt.mailbox,
                        pages.control,
                        rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                        stop_on_timeout=stop_on_timeout,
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
    item_idx,
    row_groups64: int,
    tag,
    use_iod_ready: bool,
):
    """64-row (``mtiles=2``) fused ``gate+up`` A8W4 unit with register-resident ``Situv2``
    and per-expert arrival signaling."""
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
    _gather_x8_slice_lds(
        bufs.moe_x8.address(i32(0)),
        source_row,
        x8_row_bytes(H),
        i32(0),
        chunks,
        pages.moe_xs,
        tid,
        n_live,
        conflict_free=True,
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
    _quantize_act_lds_group(tid, pages, bufs, start, n_live, group64, I, tiled.ROWS)
    _signal_exp_done(ctx, rt, bufs, item_idx, row_groups64, tag, use_iod_ready)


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
    item_idx,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
):
    """64-row Split-K fallback slice when ``num_items < down_shards`` in fused A8W4."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    dst_row_vecs = x8_cf_row_vecs(per)
    cur = weights.cursor(matrix, row, quad)
    k_start_pair = k_split * i32(per // 2)
    src_act = lambda tok: pages.moe_elist[start + fx.min(tok, n - i32(1))]

    pending, pre_scales = _preissue_slice_w2(
        weights, cur, k_start_pair, min(down_depth - 1, per), prefetch_w2
    )
    if fx.const_expr(prefetch_w2):
        fx.rocdl.sched_barrier(0)
    _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)
    _gather_x8_slice_lds(
        bufs.moe_act8.address(i32(0)),
        src_act,
        x8_row_bytes(inter),
        k_split * i32(per),
        per,
        page_x,
        tid,
        n,
        conflict_free=True,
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
def _try_gather_exp(
    ctx,
    rt,
    pages,
    bufs,
    item_idx,
    page,
    tid,
    act8_base,
    act8_row_b: int,
    chunks_i: int,
    tag,
    use_iod_ready: bool,
):
    pref = _try_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)
    if pref != i32(0):
        _e, s, n = _item(pages, item_idx)
        src = lambda tok, _s=s, _n=n: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
        _gather_x8_slice_lds(
            act8_base,
            src,
            act8_row_b,
            i32(0),
            chunks_i,
            page,
            tid,
            n,
            conflict_free=True,
        )
        fx.rocdl.asyncmark()
    return pref


@flyc.jit
def _finish_gather_exp(
    ctx,
    rt,
    pages,
    bufs,
    item_idx,
    pref,
    page,
    tid,
    act8_base,
    act8_row_b: int,
    chunks_i: int,
    tag,
    use_iod_ready: bool,
):
    if pref == i32(0):
        _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)
        _e, s, n = _item(pages, item_idx)
        src = lambda tok, _s=s, _n=n: pages.moe_elist[_s + fx.min(tok, _n - i32(1))]
        _gather_x8_slice_lds(
            act8_base,
            src,
            act8_row_b,
            i32(0),
            chunks_i,
            page,
            tid,
            n,
            conflict_free=True,
        )
        fx.rocdl.asyncmark()
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()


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
    mat0 = weights.matrix(e0)
    if fx.const_expr(prefetch_w2):
        cur0 = weights.cursor(mat0, row0, quad)
        cur1 = weights.cursor(mat0, row1, quad)
        issue0, get_scales0 = weights.make_dual_state(
            cur0, cur1, chunks_i, shared_scale=True
        )
        pre0 = [issue0(k) for k in range(min(down_depth - 1, chunks_i))]
        fx.rocdl.sched_barrier(0)
        pre_state0 = (issue0, get_scales0, pre0)
    else:
        pre_state0 = None

    for idx in range(tid, i32(batch * DOWN_ROWS_128), i32(THREADS)):
        pages.moe_down_acc[idx] = f32(0.0)
    _finish_gather_exp(
        ctx,
        rt,
        pages,
        bufs,
        shard,
        i32(0),
        page0,
        tid,
        act8_base,
        act8_row_b,
        chunks_i,
        tag,
        use_iod_ready,
    )

    idx1 = shard + i32(num_shards)
    pref1 = i32(0)
    if idx1 < num_items:
        pref1 = _try_gather_exp(
            ctx,
            rt,
            pages,
            bufs,
            idx1,
            page1,
            tid,
            act8_base,
            act8_row_b,
            chunks_i,
            tag,
            use_iod_ready,
        )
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
        pre_state=pre_state0,
    )
    if idx1 < num_items:
        _finish_gather_exp(
            ctx,
            rt,
            pages,
            bufs,
            idx1,
            pref1,
            page1,
            tid,
            act8_base,
            act8_row_b,
            chunks_i,
            tag,
            use_iod_ready,
        )

    step2 = i32(2 * num_shards)
    for base_idx in range(idx1, num_items, step2):
        ea, sa, na = _item(pages, base_idx)
        idx_b = base_idx + i32(num_shards)
        pref_b = i32(0)
        if idx_b < num_items:
            pref_b = _try_gather_exp(
                ctx,
                rt,
                pages,
                bufs,
                idx_b,
                page0,
                tid,
                act8_base,
                act8_row_b,
                chunks_i,
                tag,
                use_iod_ready,
            )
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
            _finish_gather_exp(
                ctx,
                rt,
                pages,
                bufs,
                idx_b,
                pref_b,
                page0,
                tid,
                act8_base,
                act8_row_b,
                chunks_i,
                tag,
                use_iod_ready,
            )
            eb2, sb2, nb2 = _item(pages, idx_b)
            idx_c = idx_b + i32(num_shards)
            pref_c = i32(0)
            if idx_c < num_items:
                pref_c = _try_gather_exp(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    idx_c,
                    page1,
                    tid,
                    act8_base,
                    act8_row_b,
                    chunks_i,
                    tag,
                    use_iod_ready,
                )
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
                _finish_gather_exp(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    idx_c,
                    pref_c,
                    page1,
                    tid,
                    act8_base,
                    act8_row_b,
                    chunks_i,
                    tag,
                    use_iod_ready,
                )
    fx.barrier()


def _step_a8w4_mt2_chunk(
    c: int,
    k_glob: int,
    loaded,
    acc_pair,
    get_scales_fn,
    tok_clamped_list,
    dst_row_vecs: int,
    page_x,
    px_i32,
    quad,
    *,
    cur_c: int = 1,
    x_cur=None,
):
    w0, w1 = loaded
    row_bf16 = dst_row_vecs * 8
    row_i32 = dst_row_vecs * 4
    sa0, op0, sa1, op1 = get_scales_fn(k_glob)
    t_tiles = len(tok_clamped_list)

    def _read_b(tok_c, c_idx):
        bf16_base = tok_c * i32(row_bf16) + i32(c_idx * tiled.MX_ROW)
        h0 = page_x.vread(bf16_base + quad * i32(8), 8).bitcast(fx.Int32)
        h1 = page_x.vread(bf16_base + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
        x_words = fx.Vector.from_elements(
            [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
        )
        x_scale = px_i32[
            tok_c * i32(row_i32) + i32(c_idx * (tiled.MX_ROW // 2) + 32) + quad
        ]
        return x_words, x_scale

    x_w, x_s = _read_b(tok_clamped_list[0], c) if x_cur is None else x_cur
    out0 = list(acc_pair[0])
    out1 = list(acc_pair[1])
    x_next = None
    for t in range(t_tiles):
        if t + 1 < t_tiles:
            ahead = _read_b(tok_clamped_list[t + 1], c)
        elif c + 1 < cur_c:
            ahead = _read_b(tok_clamped_list[0], c + 1)
            x_next = ahead
        else:
            ahead = None
        out0[t] = mfma_a8w4(w0, x_w, out0[t], sa0, x_s, opsel_a=op0)
        out1[t] = mfma_a8w4(w1, x_w, out1[t], sa1, x_s, opsel_a=op1)
        if ahead is not None:
            x_w, x_s = ahead
    return [out0, out1], x_next


def _run_a8w4_mt2_dblbuf_pipe(
    page0,
    page1,
    issue_fn,
    get_scales_fn,
    chunks_total: int,
    slice_c: int,
    depth: int,
    src_base,
    src_row_fn,
    src_rb: int,
    tid,
    live_rows,
    tok_clamped_list,
    quad,
    *,
    max_rows: int = WIDE_EXPERT_TOKENS,
    pending=None,
):
    """Plain-Python single/double-buffered K-superchunk pipeline for dual-tile (``mtiles=2``) A8W4
    with 1-chunk-ahead ``ds_read`` prefetch."""
    n_slices = -(-chunks_total // slice_c)
    cur_c0 = min(slice_c, chunks_total)
    _gather_x8_slice_lds(
        src_base,
        src_row_fn,
        src_rb,
        i32(0),
        cur_c0,
        page0,
        tid,
        live_rows,
        conflict_free=True,
        max_rows=max_rows,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    if pending is not None:
        w_ring = list(pending)
    else:
        w_ring = []
        for k in range(min(depth - 1, chunks_total)):
            w_ring.append(issue_fn(k))
            fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    t_tiles = len(tok_clamped_list)
    acc = [
        [tiled.zeros4() for _ in range(t_tiles)],
        [tiled.zeros4() for _ in range(t_tiles)],
    ]
    for s in range(n_slices):
        k0 = s * slice_c
        cur_c = min(slice_c, chunks_total - k0)
        dst_rv = x8_cf_row_vecs(cur_c)
        cur_page = page0 if s % 2 == 0 else page1
        nxt_page = page1 if s % 2 == 0 else page0
        px_i32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
            cur_page.ptr,
        )
        px_i32 = fx.make_view(
            px_i32_ptr, fx.make_layout((max_rows * dst_rv * 4,), (1,))
        )
        if s + 1 < n_slices:
            nxt_k0 = (s + 1) * slice_c
            nxt_c = min(slice_c, chunks_total - nxt_k0)
            _gather_x8_slice_lds(
                src_base,
                src_row_fn,
                src_rb,
                i32(nxt_k0),
                nxt_c,
                nxt_page,
                tid,
                live_rows,
                conflict_free=True,
                max_rows=max_rows,
            )
            fx.rocdl.asyncmark()
        bf16_0 = tok_clamped_list[0] * i32(dst_rv * 8)
        h0_0 = cur_page.vread(bf16_0 + quad * i32(8), 8).bitcast(fx.Int32)
        h1_0 = cur_page.vread(bf16_0 + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
        xw_0 = fx.Vector.from_elements(
            [h0_0[0], h0_0[1], h0_0[2], h0_0[3], h1_0[0], h1_0[1], h1_0[2], h1_0[3]],
            fx.Int32,
        )
        xs_0 = px_i32[tok_clamped_list[0] * i32(dst_rv * 4) + i32(32) + quad]
        x_cur = (xw_0, xs_0)
        for c in range(cur_c):
            k_glob = k0 + c
            if k_glob + (depth - 1) < chunks_total:
                w_ring.append(issue_fn(k_glob + (depth - 1)))
                fx.rocdl.sched_barrier(0)
            acc, x_cur = _step_a8w4_mt2_chunk(
                c,
                k_glob,
                w_ring.pop(0),
                acc,
                get_scales_fn,
                tok_clamped_list,
                dst_rv,
                cur_page,
                px_i32,
                quad,
                cur_c=cur_c,
                x_cur=x_cur,
            )
        if s + 1 < n_slices:
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
    return acc[0], acc[1]


def _run_a8w4_slice_dblbuf_pipe(
    page0,
    page1,
    weights: Mxfp4BurstReader,
    cur,
    k_start_pair,
    per: int,
    slice_c: int,
    depth: int,
    src_base,
    src_row_fn,
    src_rb: int,
    tid,
    live_rows,
    tok_clamped_list,
    quad,
    *,
    max_rows: int = WIDE_EXPERT_TOKENS,
    pending=None,
    pre_scales=None,
):
    """Plain-Python single/double-buffered K-superchunk pipeline for single-tile A8W4 Split-K
    with 1-chunk-ahead ``ds_read`` prefetch."""
    data_ptr, scale_ptr, data_base, scale_base, tile_shift = cur
    k_start = k_start_pair * i32(2)
    n_slices = -(-per // slice_c)
    scale_cache: dict[int, fx.Int32] = {} if pre_scales is None else dict(pre_scales)
    shifted_cache: dict[int, fx.Int32] = {}
    t_tiles = len(tok_clamped_list)

    def _issue(c: int):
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

    cur_c0 = min(slice_c, per)
    _gather_x8_slice_lds(
        src_base,
        src_row_fn,
        src_rb,
        k_start,
        cur_c0,
        page0,
        tid,
        live_rows,
        conflict_free=True,
        max_rows=max_rows,
    )
    fx.rocdl.asyncmark()
    fx.rocdl.sched_barrier(0)
    if pending is not None:
        w_ring = list(pending)
    else:
        w_ring = [_issue(k) for k in range(min(depth - 1, per))]
    fx.rocdl.sched_barrier(0)
    fx.rocdl.wait_asyncmark(0)
    fx.barrier()

    acc0 = [tiled.zeros4() for _ in range(t_tiles)]
    for s in range(n_slices):
        k0 = s * slice_c
        cur_c = min(slice_c, per - k0)
        dst_rv = x8_cf_row_vecs(cur_c)
        cur_page = page0 if s % 2 == 0 else page1
        nxt_page = page1 if s % 2 == 0 else page0
        px_i32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
            cur_page.ptr,
        )
        px_i32 = fx.make_view(
            px_i32_ptr, fx.make_layout((max_rows * dst_rv * 4,), (1,))
        )
        if s + 1 < n_slices:
            nxt_k0 = (s + 1) * slice_c
            nxt_c = min(slice_c, per - nxt_k0)
            _gather_x8_slice_lds(
                src_base,
                src_row_fn,
                src_rb,
                k_start + i32(nxt_k0),
                nxt_c,
                nxt_page,
                tid,
                live_rows,
                conflict_free=True,
                max_rows=max_rows,
            )
            fx.rocdl.asyncmark()
        row_bf16 = dst_rv * 8
        row_i32 = dst_rv * 4

        def _read_b(
            tok_c, c_idx, r_bf16=row_bf16, r_i32=row_i32, p_cur=cur_page, p_i32=px_i32
        ):
            bf16_base = tok_c * i32(r_bf16) + i32(c_idx * tiled.MX_ROW)
            h0 = p_cur.vread(bf16_base + quad * i32(8), 8).bitcast(fx.Int32)
            h1 = p_cur.vread(bf16_base + quad * i32(8) + i32(32), 8).bitcast(fx.Int32)
            x_words = fx.Vector.from_elements(
                [h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]], fx.Int32
            )
            x_scale = p_i32[
                tok_c * i32(r_i32) + i32(c_idx * (tiled.MX_ROW // 2) + 32) + quad
            ]
            return x_words, x_scale

        x_w, x_s = _read_b(tok_clamped_list[0], 0)
        for c in range(cur_c):
            k_glob = k0 + c
            if k_glob + (depth - 1) < per:
                w_ring.append(_issue(k_glob + (depth - 1)))
                fx.rocdl.sched_barrier(0)
            w_data = w_ring.pop(0)
            p = k_glob // 2
            if p not in shifted_cache:
                shifted_cache[p] = scale_cache[p].shrui(tile_shift)
            sa = shifted_cache[p]
            op_a = 2 * (k_glob % 2)
            x_next = None
            for t in range(t_tiles):
                if t + 1 < t_tiles:
                    ahead = _read_b(tok_clamped_list[t + 1], c)
                elif c + 1 < cur_c:
                    ahead = _read_b(tok_clamped_list[0], c + 1)
                    x_next = ahead
                else:
                    ahead = None
                acc0[t] = mfma_a8w4(w_data, x_w, acc0[t], sa, x_s, opsel_a=op_a)
                if ahead is not None:
                    x_w, x_s = ahead
            if x_next is not None:
                x_w, x_s = x_next
        if s + 1 < n_slices:
            fx.rocdl.wait_asyncmark(0)
            fx.barrier()
    return acc0


@flyc.jit
def _quantize_act_lds_wide(
    tid,
    act_ptr,
    bufs,
    start,
    n_live,
    group_idx,
    inter: int,
    width: int,
    stride: int,
    max_tokens: int,
):
    """Conflict-free MXFP8 quantizer for wide ``act_2d[max_tokens, stride]`` (``width = 64``,
    ``stride = 68``). Zero bank conflicts on both ``ds_write_b128`` and ``ds_read_b128``."""
    subs_per_chunk = tiled.CHUNK // width
    act8_stride = x8_row_bf16(inter)
    k_chunk = group_idx // i32(subs_per_chunk)
    sub = group_idx % i32(subs_per_chunk)
    act_2d = fx.make_view(act_ptr, fx.make_layout((max_tokens, stride), (stride, 1)))
    ragged = inter % tiled.CHUNK != 0
    row_groups = -(-inter // width) if ragged else 0
    rem_subs = (subs_per_chunk - (row_groups % subs_per_chunk)) if ragged else 0
    cols_per_tok = width // 8

    # 16 tokens/pass, 1 token per 16 lanes (lane16 < 8 active) -> (4, 0) on ds_read_b128.
    for t_base in fx.range_constexpr(0, max_tokens, WIDE_M16_TOKENS):
        tok_j = tid // i32(16)
        lane16 = tid % i32(16)
        in_half = lane16 < i32(8)
        col8 = lane16 % i32(8)
        row_tok = i32(t_base) + tok_j
        if in_half & (row_tok < n_live):
            vals = [act_2d[row_tok, col8 * i32(8) + i32(e)] for e in range(8)]
            words, code = mx.mxfp8_lanes(vals)
            a = start + row_tok
            base = a * i32(act8_stride) + k_chunk * i32(tiled.MX_ROW)
            col_in_chunk = sub * i32(cols_per_tok) + col8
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
            if fx.const_expr(ragged) and (group_idx == i32(row_groups - 1)):
                zero4 = fx.Vector.from_elements([i32(0), i32(0)], fx.Int32).bitcast(
                    fx.BFloat16
                )
                zero2 = fx.Vector.from_elements([i32(0)], fx.Int32).bitcast(fx.BFloat16)
                for rs in fx.range_constexpr(rem_subs):
                    rc_col = (sub + i32(1 + rs)) * i32(cols_per_tok) + col8
                    bufs.moe_act8.vstore(base + rc_col * i32(4), zero4, 4)
                    if (col8 & i32(3)) == i32(0):
                        bufs.moe_act8.vstore(
                            base + i32(tiled.CHUNK // 2) + (rc_col >> i32(2)) * i32(2),
                            zero2,
                            2,
                        )


@flyc.jit
def _up_unit_mt2_wide(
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
    item_idx,
    row_groups64: int,
    tag,
    use_iod_ready: bool,
    tok_base: int,
):
    """64-row (``mtiles=2``) fused ``gate+up`` A8W4 unit for ``rows > 32`` with ``n <= 16`` (M=16,
    9-chunk ping-pong) fast path, ``17 <= n <= 32`` (M=32, 5-chunk ping-pong) path, and
    conflict-free ``act_2d`` staging (stride 68)."""
    H = rt.ink_hidden
    I = rt.ink_inter
    gate_cap = rt.ink_gate_cap
    up_cap = rt.ink_up_cap
    chunks = H // tiled.CHUNK

    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)

    first = group64 * i32(tiled.ROWS) + wave * i32(tiled.TILE)
    gate_row = first + j
    up_row = gate_row + i32(I)
    cur_g = weights.cursor(matrix, gate_row, quad)
    cur_u = weights.cursor(matrix, up_row, quad)

    n_u = _rfl_i32(n)
    act_i32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
        pages.moe_act_lds.ptr,
    )
    act_i32 = fx.make_view(
        act_i32_ptr, fx.make_layout((WIDE_EXPERT_TOKENS * tiled.ROWS,), (1,))
    )
    n_clamped = fx.min(fx.max(n_u, i32(1)), i32(WIDE_EXPERT_TOKENS))
    if tid < n_clamped:
        act_i32[tid] = bufs.moe_route.load(i32(tok_base) + start + tid)
    fx.barrier()

    col64 = wave * i32(tiled.TILE) + quad * i32(4)

    if n_u <= i32(WIDE_M16_TOKENS):
        issue_fn, get_scales_fn = weights.make_dual_state(
            cur_g, cur_u, chunks, shared_scale=(weights.half != 0)
        )
        n_live = fx.min(fx.max(n_u, i32(1)), i32(WIDE_M16_TOKENS))
        slice_c = min(WIDE_M16_UP_SLICE_CHUNKS, chunks)
        buf_bf16 = gather_bytes_rows(x8_cf_row_vecs(slice_c) * 16, WIDE_M16_TOKENS) // 2
        page0 = pages.moe_xs
        page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
        source_row = lambda tok: act_i32[fx.min(tok, n_live - i32(1))]
        tok_clamped_list = [fx.min(j, n_live - i32(1))]
        gate_vs, up_vs = _run_a8w4_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_fn,
            get_scales_fn,
            chunks,
            slice_c,
            up_depth,
            bufs.moe_x8.address(i32(0)),
            source_row,
            x8_row_bytes(H),
            tid,
            n_live,
            tok_clamped_list,
            quad,
            max_rows=WIDE_M16_TOKENS,
        )
        act_2d = fx.make_view(
            pages.moe_act_lds.ptr, fx.make_layout((WIDE_M16_TOKENS, 68), (68, 1))
        )
        if j < n_live:
            vals = _situ_batch(
                [gate_vs[0][e] for e in range(4)],
                [up_vs[0][e] for e in range(4)],
                gate_cap,
                up_cap,
            )
            for e in fx.range_constexpr(4):
                act_2d[j, col64 + i32(e)] = vals[e]
        fx.barrier()
        _quantize_act_lds_wide(
            tid,
            pages.moe_act_lds.ptr,
            bufs,
            start,
            n_live,
            group64,
            I,
            tiled.ROWS,
            68,
            WIDE_M16_TOKENS,
        )
    else:
        issue_fn, get_scales_fn = weights.make_dual_state(
            cur_g, cur_u, chunks, shared_scale=(weights.half != 0)
        )
        n_live = n_clamped
        slice_c = min(WIDE_M32_SLICE_CHUNKS, chunks)
        buf_bf16 = (
            gather_bytes_rows(x8_cf_row_vecs(slice_c) * 16, WIDE_EXPERT_TOKENS) // 2
        )
        page0 = pages.moe_xs
        page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
        source_row = lambda tok: act_i32[fx.min(tok, n_live - i32(1))]
        tok_clamped_list = [
            fx.min(j, n_live - i32(1)),
            fx.min(i32(tiled.TILE) + j, n_live - i32(1)),
        ]
        gate_vs, up_vs = _run_a8w4_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_fn,
            get_scales_fn,
            chunks,
            slice_c,
            up_depth,
            bufs.moe_x8.address(i32(0)),
            source_row,
            x8_row_bytes(H),
            tid,
            n_live,
            tok_clamped_list,
            quad,
            max_rows=WIDE_EXPERT_TOKENS,
        )
        # Ensure all waves finish reading moe_xs before reusing moe_xs for conflict-free [32, 68] act_2d.
        fx.barrier()
        xs_f32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
            pages.moe_xs.view.ptr,
        )
        act_2d = fx.make_view(
            xs_f32_ptr, fx.make_layout((WIDE_EXPERT_TOKENS, 68), (68, 1))
        )
        for t in fx.range_constexpr(2):
            j_tok = i32(t * tiled.TILE) + j
            if j_tok < n_live:
                vals = _situ_batch(
                    [gate_vs[t][e] for e in range(4)],
                    [up_vs[t][e] for e in range(4)],
                    gate_cap,
                    up_cap,
                )
                for e in fx.range_constexpr(4):
                    act_2d[j_tok, col64 + i32(e)] = vals[e]
        fx.barrier()
        _quantize_act_lds_wide(
            tid,
            xs_f32_ptr,
            bufs,
            start,
            n_live,
            group64,
            I,
            tiled.ROWS,
            68,
            WIDE_EXPERT_TOKENS,
        )
    _signal_exp_done(ctx, rt, bufs, item_idx, row_groups64, tag, use_iod_ready)


@flyc.jit
def _down_mt2_wide_case(
    ctx,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    cur0,
    cur1,
    chunks_i: int,
    down_depth: int,
    hidden: int,
    inter: int,
    start,
    n_u,
    group128,
    tok_base: int,
    wt_base: int,
    *,
    is_m16: bool,
    use_single_vstore: bool = False,
):
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    issue_fn, get_scales_fn = weights.make_dual_state(
        cur0, cur1, chunks_i, shared_scale=True
    )
    max_r = WIDE_M16_TOKENS if is_m16 else WIDE_EXPERT_TOKENS
    n_tiles = 1 if is_m16 else 2
    slice_c = min(
        WIDE_M16_DOWN_SLICE_CHUNKS if is_m16 else WIDE_M32_SLICE_CHUNKS, chunks_i
    )
    n_live = fx.min(fx.max(n_u, i32(1)), i32(max_r))
    toks = []
    wts = []
    cnts = []
    for t in fx.range_constexpr(n_tiles):
        j_tok = i32(t * tiled.TILE) + j
        safe_j = (j_tok < n_live).select(j_tok, i32(0))
        tok_v = bufs.moe_route.load(i32(tok_base) + start + safe_j)
        toks.append(tok_v)
        wts.append(
            bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(fx.Float32)
        )
        if fx.const_expr(use_single_vstore):
            cnts.append(bufs.moe_route.load(tok_v))
    tok_clamped_list = [
        fx.min(i32(t * tiled.TILE) + j, n_live - i32(1)) for t in range(n_tiles)
    ]
    src_act = lambda tok: start + fx.min(tok, n_live - i32(1))
    acc0s, acc1s = _run_a8w4_mt2_dblbuf_pipe(
        page0,
        page0 if is_m16 else page1,
        issue_fn,
        get_scales_fn,
        chunks_i,
        slice_c,
        down_depth,
        bufs.moe_act8.address(i32(0)),
        src_act,
        x8_row_bytes(inter),
        tid,
        n_live,
        tok_clamped_list,
        quad,
        max_rows=max_r,
    )
    col0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32) + quad * i32(4)
    for t in fx.range_constexpr(n_tiles):
        j_tok = i32(t * tiled.TILE) + j
        _scatter_down_tile(
            bufs,
            toks[t],
            wts[t],
            acc0s[t],
            acc1s[t],
            col0,
            hidden,
            j_tok < n_live,
            cnt=cnts[t] if fx.const_expr(use_single_vstore) else None,
            single_vstore=use_single_vstore,
        )


@flyc.jit
def _down_item_mt2_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    matrix,
    row0,
    row1,
    start,
    n,
    group128,
    hidden: int,
    inter: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
    m0=None,
):
    """Compute 128-row A8W4 down projection with ``n <= 16`` (M=16, 18-chunk single-buffer) fast path
    and ``17 <= n <= 32`` (M=32, 5-chunk ping-pong) path, scatter-adding FP32 into ``moe_down_part``."""
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    chunks_i = -(-inter // tiled.CHUNK)
    cur0 = weights.cursor(matrix, row0, quad)
    cur1 = weights.cursor(matrix, row1, quad)

    if fx.const_expr(m0 is not None):
        issue_fn, get_scales_fn = weights.make_dual_state(
            cur0, cur1, chunks_i, shared_scale=True
        )
        n_live = fx.min(fx.max(_rfl_i32(n), i32(1)), i32(EXPERT_TOKENS))
        tok_clamped_list = [fx.min(j, n_live - i32(1))]
        safe_j = (j < n_live).select(j, i32(0))
        tok0 = bufs.moe_route.load(i32(tok_base) + start + safe_j)
        wt0 = bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(fx.Float32)
        src_act = lambda tok: start + fx.min(tok, n_live - i32(1))
        acc0s, acc1s = _run_a8w4_mt2_dblbuf_pipe(
            page0,
            page1,
            issue_fn,
            get_scales_fn,
            chunks_i,
            min(WIDE_SLICE_CHUNKS, chunks_i),
            down_depth,
            bufs.moe_act8.address(i32(0)),
            src_act,
            x8_row_bytes(inter),
            tid,
            n_live,
            tok_clamped_list,
            quad,
            max_rows=EXPERT_TOKENS,
            pending=None,
        )
        if j < n_live:
            col_base0 = (
                (tok0 - m0) * i32(DOWN_ROWS_128) + wave * i32(32) + quad * i32(4)
            )
            for e in fx.range_constexpr(4):
                pages.moe_down_acc[col_base0 + i32(e)] = (
                    pages.moe_down_acc[col_base0 + i32(e)] + wt0 * acc0s[0][e]
                )
                pages.moe_down_acc[col_base0 + i32(16 + e)] = (
                    pages.moe_down_acc[col_base0 + i32(16 + e)] + wt0 * acc1s[0][e]
                )
        fx.barrier()
        return

    use_single_vstore = rt.ink_local_experts <= 64
    n_u = _rfl_i32(n)
    if fx.const_expr(item_idx is not None):
        _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)

    if n_u <= i32(WIDE_M16_TOKENS):
        _down_mt2_wide_case(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            weights,
            cur0,
            cur1,
            chunks_i,
            down_depth,
            hidden,
            inter,
            start,
            n_u,
            group128,
            tok_base,
            wt_base,
            is_m16=True,
            use_single_vstore=use_single_vstore,
        )
    else:
        _down_mt2_wide_case(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            weights,
            cur0,
            cur1,
            chunks_i,
            down_depth,
            hidden,
            inter,
            start,
            n_u,
            group128,
            tok_base,
            wt_base,
            is_m16=False,
            use_single_vstore=use_single_vstore,
        )


@flyc.jit
def _down_slice_wide_case(
    ctx,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    cur,
    k_start_pair,
    per: int,
    down_depth: int,
    hidden: int,
    inter: int,
    start,
    n_u,
    group64,
    tok_base: int,
    wt_base: int,
    pending,
    pre_scales,
    *,
    is_m16: bool,
):
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    quad, j = lane // i32(tiled.TILE), lane % i32(tiled.TILE)
    max_r = WIDE_M16_TOKENS if is_m16 else WIDE_EXPERT_TOKENS
    n_tiles = 1 if is_m16 else 2
    slice_c = min(WIDE_M16_DOWN_SLICE_CHUNKS if is_m16 else WIDE_M32_SLICE_CHUNKS, per)
    n_live = fx.min(fx.max(n_u, i32(1)), i32(max_r))
    toks = []
    wts = []
    for t in fx.range_constexpr(n_tiles):
        j_tok = i32(t * tiled.TILE) + j
        safe_j = (j_tok < n_live).select(j_tok, i32(0))
        tok_v = bufs.moe_route.load(i32(tok_base) + start + safe_j)
        toks.append(tok_v)
        wts.append(
            bufs.moe_route.load(i32(wt_base) + start + safe_j).bitcast(fx.Float32)
        )
    tok_clamped_list = [
        fx.min(i32(t * tiled.TILE) + j, n_live - i32(1)) for t in range(n_tiles)
    ]
    src_act = lambda tok: start + fx.min(tok, n_live - i32(1))
    acc0s = _run_a8w4_slice_dblbuf_pipe(
        page0,
        page1,
        weights,
        cur,
        k_start_pair,
        per,
        slice_c,
        down_depth,
        bufs.moe_act8.address(i32(0)),
        src_act,
        x8_row_bytes(inter),
        tid,
        n_live,
        tok_clamped_list,
        quad,
        max_rows=max_r,
        pending=pending,
        pre_scales=pre_scales,
    )
    col0 = group64 * i32(tiled.ROWS) + wave * i32(tiled.TILE) + quad * i32(4)
    for t in fx.range_constexpr(n_tiles):
        j_tok = i32(t * tiled.TILE) + j
        _scatter_down_tile(
            bufs,
            toks[t],
            wts[t],
            acc0s[t],
            None,
            col0,
            hidden,
            j_tok < n_live,
            single_vstore=False,
        )


@flyc.jit
def _down_item_a8w4_slice_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    weights: Mxfp4BurstReader,
    matrix,
    row,
    start,
    n,
    group64,
    hidden: int,
    inter: int,
    k_split,
    per: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    item_idx,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
):
    """64-row K-split A8W4 down slice for ``rows > 32`` with ``n <= 16`` (M=16) fast path."""
    tid = ctx.tid
    lane = tid % i32(LANES)
    quad = lane // i32(tiled.TILE)
    n_u = _rfl_i32(n)
    cur = weights.cursor(matrix, row, quad)
    k_start_pair = k_split * i32(per // 2)
    pending, pre_scales = _preissue_slice_w2(
        weights, cur, k_start_pair, min(down_depth - 1, per), prefetch_w2
    )
    if fx.const_expr(prefetch_w2):
        fx.rocdl.sched_barrier(0)
    _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)

    if n_u <= i32(WIDE_M16_TOKENS):
        _down_slice_wide_case(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            weights,
            cur,
            k_start_pair,
            per,
            down_depth,
            hidden,
            inter,
            start,
            n_u,
            group64,
            tok_base,
            wt_base,
            pending,
            pre_scales,
            is_m16=True,
        )
    else:
        _down_slice_wide_case(
            ctx,
            pages,
            bufs,
            page0,
            page1,
            weights,
            cur,
            k_start_pair,
            per,
            down_depth,
            hidden,
            inter,
            start,
            n_u,
            group64,
            tok_base,
            wt_base,
            pending,
            pre_scales,
            is_m16=False,
        )


@flyc.jit
def _call_up_unit_mt2_wide(
    ctx,
    rt,
    pages,
    bufs,
    cold_weights: Mxfp4BurstReader,
    hot_weights: Mxfp4BurstReader,
    e_loc,
    start,
    n,
    group64,
    up_depth: int,
    item_idx,
    row_groups64: int,
    tag,
    use_iod_ready: bool,
    tok_base: int,
    is_hot,
):
    if is_hot != i32(0):
        _up_unit_mt2_wide(
            ctx,
            rt,
            pages,
            bufs,
            hot_weights,
            hot_weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
            item_idx=item_idx,
            row_groups64=row_groups64,
            tag=tag,
            use_iod_ready=use_iod_ready,
            tok_base=tok_base,
        )
    else:
        _up_unit_mt2_wide(
            ctx,
            rt,
            pages,
            bufs,
            cold_weights,
            cold_weights.matrix(e_loc),
            start,
            n,
            group64,
            up_depth,
            item_idx=item_idx,
            row_groups64=row_groups64,
            tag=tag,
            use_iod_ready=use_iod_ready,
            tok_base=tok_base,
        )


@flyc.jit
def _call_down_item_a8w4_slice_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1_sk,
    cold_weights: Mxfp4BurstReader,
    hot_weights: Mxfp4BurstReader,
    e_loc,
    row,
    start,
    n,
    group,
    H: int,
    I: int,
    k_split,
    per: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    item_idx,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
    is_hot,
):
    if is_hot != i32(0):
        _down_item_a8w4_slice_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1_sk,
            hot_weights,
            hot_weights.matrix(e_loc),
            row,
            start,
            n,
            group,
            H,
            I,
            k_split,
            per,
            down_depth,
            tok_base,
            wt_base,
            item_idx,
            tag,
            use_iod_ready,
            prefetch_w2,
        )
    else:
        _down_item_a8w4_slice_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1_sk,
            cold_weights,
            cold_weights.matrix(e_loc),
            row,
            start,
            n,
            group,
            H,
            I,
            k_split,
            per,
            down_depth,
            tok_base,
            wt_base,
            item_idx,
            tag,
            use_iod_ready,
            prefetch_w2,
        )


@flyc.jit
def _call_down_item_mt2_wide(
    ctx,
    rt,
    pages,
    bufs,
    page0,
    page1,
    cold_weights: Mxfp4BurstReader,
    hot_weights: Mxfp4BurstReader,
    e_loc,
    row0,
    row1,
    start,
    n,
    group128,
    H: int,
    I: int,
    down_depth: int,
    tok_base: int,
    wt_base: int,
    is_hot,
    item_idx=None,
    tag=None,
    use_iod_ready: bool = False,
    prefetch_w2: bool = True,
    m0=None,
):
    if is_hot != i32(0):
        _down_item_mt2_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            hot_weights,
            hot_weights.matrix(e_loc),
            row0,
            row1,
            start,
            n,
            group128,
            H,
            I,
            down_depth,
            tok_base,
            wt_base,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )
    else:
        _down_item_mt2_wide(
            ctx,
            rt,
            pages,
            bufs,
            page0,
            page1,
            cold_weights,
            cold_weights.matrix(e_loc),
            row0,
            row1,
            start,
            n,
            group128,
            H,
            I,
            down_depth,
            tok_base,
            wt_base,
            item_idx=item_idx,
            tag=tag,
            use_iod_ready=use_iod_ready,
            prefetch_w2=prefetch_w2,
            m0=m0,
        )


@flyc.jit
def _run_fused_fp4_wide(
    ctx,
    rt,
    pages,
    bufs,
    up_weights: Mxfp4BurstReader,
    dn_weights: Mxfp4BurstReader,
    wid,
    dn_wid,
    tid,
    wave,
    lane,
    j,
    B: int,
    H: int,
    I: int,
    E_loc: int,
    K: int,
    up_depth: int,
    down_depth: int,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
    *,
    up_hot_weights: Mxfp4BurstReader | None = None,
    dn_hot_weights: Mxfp4BurstReader | None = None,
):
    """Fused ``mt2_up -> mt2_down`` for ``rows > 32``: 32-token items, selective NT/CACHED weights,
    per-item handover, and FP32 scatter-accumulate."""
    work_base, items_base, tok_base, wt_base = _route_offsets(B, K, E_loc)
    num_items = _rfl_i32(bufs.moe_route.load(i32(work_base)))
    up_hot_w = up_weights if up_hot_weights is None else up_hot_weights
    dn_hot_w = dn_weights if dn_hot_weights is None else dn_hot_weights
    if num_items == i32(0):
        _zero_down_output(
            ctx, bufs, dn_wid, B, H, peer, codec, two_shot_gpr=two_shot_gpr
        )
    else:
        _run_fused_fp4_wide_active(
            ctx,
            rt,
            pages,
            bufs,
            up_weights,
            dn_weights,
            up_hot_w,
            dn_hot_w,
            wid,
            dn_wid,
            tid,
            wave,
            lane,
            j,
            B,
            H,
            I,
            up_depth,
            down_depth,
            tag,
            use_iod_ready,
            prefetch_w2,
            peer,
            codec,
            two_shot_gpr,
            items_base,
            tok_base,
            wt_base,
            num_items,
        )


@flyc.jit
def _run_fused_fp4_wide_active(
    ctx,
    rt,
    pages,
    bufs,
    up_weights: Mxfp4BurstReader,
    dn_weights: Mxfp4BurstReader,
    up_hot_w: Mxfp4BurstReader,
    dn_hot_w: Mxfp4BurstReader,
    wid,
    dn_wid,
    tid,
    wave,
    lane,
    j,
    B: int,
    H: int,
    I: int,
    up_depth: int,
    down_depth: int,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int,
    items_base: int,
    tok_base: int,
    wt_base: int,
    num_items,
):
    row_groups64 = I // tiled.ROWS
    total_up_units = num_items * i32(row_groups64)
    lo_up, hi_up = _wide_unit_bounds(wid, ctx.workers, total_up_units)
    for unit in range(lo_up, hi_up, i32(1)):
        group64 = _rfl_i32(unit // num_items)
        item_idx = _rfl_i32(unit % num_items)
        e_loc, start, n, is_hot = _item_hbm_with_hot(
            bufs, items_base, num_items, item_idx
        )
        _call_up_unit_mt2_wide(
            ctx,
            rt,
            pages,
            bufs,
            up_weights,
            up_hot_w,
            e_loc,
            start,
            n,
            group64,
            up_depth,
            item_idx,
            row_groups64,
            tag,
            use_iod_ready,
            tok_base,
            is_hot,
        )

    has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
    down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
    groups_128 = H // DOWN_ROWS_128
    groups_64 = H // tiled.ROWS
    chunks_i = -(-I // tiled.CHUNK)

    if fx.const_expr(has_down_part):
        page0 = pages.moe_xs
        use_split_k = down_splits > 1 and (I % (down_splits * 256) == 0)
        if use_split_k & (num_items * i32(groups_128) < i32(180)):
            per = chunks_i // down_splits
            slice_c_sk = min(WIDE_M32_SLICE_CHUNKS, per)
            buf_sk_bf16 = (
                gather_bytes_rows(x8_cf_row_vecs(slice_c_sk) * 16, WIDE_EXPERT_TOKENS)
                // 2
            )
            page1_sk = _shift_wide_page(pages.moe_xs, buf_sk_bf16)
            total_units_sk = num_items * i32(groups_64 * down_splits)
            lo_dn_sk, hi_dn_sk = _wide_unit_bounds(dn_wid, ctx.workers, total_units_sk)
            g_stride_sk = num_items * i32(down_splits)
            expected_arrivals_sk = g_stride_sk
            local_cnt_sk = i32(0)
            for unit in range(lo_dn_sk, hi_dn_sk, i32(1)):
                group = _rfl_i32(unit // g_stride_sk)
                rem = _rfl_i32(unit % g_stride_sk)
                k_split = _rfl_i32(rem // num_items)
                item_idx = _rfl_i32(rem % num_items)
                row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                _call_down_item_a8w4_slice_wide(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    page1_sk,
                    dn_weights,
                    dn_hot_w,
                    e_loc,
                    row,
                    start,
                    n,
                    group,
                    H,
                    I,
                    k_split,
                    per,
                    down_depth,
                    tok_base,
                    wt_base,
                    item_idx,
                    tag,
                    use_iod_ready,
                    prefetch_w2,
                    is_hot,
                )
                local_cnt_sk = local_cnt_sk + i32(1)
                end_of_group = _rfl_i32(
                    (
                        (unit + i32(1) == hi_dn_sk)
                        | ((unit + i32(1)) // g_stride_sk != group)
                    ).select(i32(1), i32(0))
                )
                if end_of_group != i32(0):
                    _arrive_and_finalize_down_group(
                        ctx,
                        pages,
                        bufs,
                        group,
                        local_cnt_sk,
                        expected_arrivals_sk,
                        B,
                        H,
                        peer,
                        codec,
                        tiled.ROWS,
                        two_shot_gpr=two_shot_gpr,
                    )
                    local_cnt_sk = i32(0)
                else:
                    fx.barrier()
        else:
            slice_c_dn_full = min(WIDE_M32_SLICE_CHUNKS, chunks_i)
            buf_bf16_full = (
                gather_bytes_rows(
                    x8_cf_row_vecs(slice_c_dn_full) * 16, WIDE_EXPERT_TOKENS
                )
                // 2
            )
            page1_full = _shift_wide_page(pages.moe_xs, buf_bf16_full)
            total_units_full = num_items * i32(groups_128)
            lo_dn, hi_dn = _wide_unit_bounds(dn_wid, ctx.workers, total_units_full)
            expected_arrivals_full = num_items
            local_cnt = i32(0)
            for unit in range(lo_dn, hi_dn, i32(1)):
                group128 = _rfl_i32(unit // num_items)
                item_idx = _rfl_i32(unit % num_items)
                first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
                row0 = first0 + j
                row1 = first0 + i32(16) + j
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                _call_down_item_mt2_wide(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    page0,
                    page1_full,
                    dn_weights,
                    dn_hot_w,
                    e_loc,
                    row0,
                    row1,
                    start,
                    n,
                    group128,
                    H,
                    I,
                    down_depth,
                    tok_base,
                    wt_base,
                    is_hot,
                    item_idx=item_idx,
                    tag=tag,
                    use_iod_ready=use_iod_ready,
                    prefetch_w2=prefetch_w2,
                )
                local_cnt = local_cnt + i32(1)
                end_of_group = _rfl_i32(
                    (
                        (unit + i32(1) == hi_dn)
                        | ((unit + i32(1)) // num_items != group128)
                    ).select(i32(1), i32(0))
                )
                if end_of_group != i32(0):
                    _arrive_and_finalize_down_group(
                        ctx,
                        pages,
                        bufs,
                        group128,
                        local_cnt,
                        expected_arrivals_full,
                        B,
                        H,
                        peer,
                        codec,
                        DOWN_ROWS_128,
                        two_shot_gpr=two_shot_gpr,
                    )
                    local_cnt = i32(0)
                else:
                    fx.barrier()
    else:
        # Tiny-shape fallback when down_k_splits == 1 (moe_down_part / moe_down_cnt absent in model.py).
        m_chunks = -(-B // WIDE_BATCH_TILE)
        slice_c_dn_tiny = min(WIDE_SLICE_CHUNKS, chunks_i)
        buf_bf16_tiny = mem.gather_bytes(x8_cf_row_vecs(slice_c_dn_tiny) * 16) // 2
        page0_tiny = pages.moe_xs
        page1_tiny = _shift_wide_page(pages.moe_xs, buf_bf16_tiny)
        total_units_tiny = m_chunks * groups_128
        for unit in range(dn_wid, i32(total_units_tiny), ctx.workers):
            m_chunk = _rfl_i32(unit // i32(groups_128))
            group128 = _rfl_i32(unit % i32(groups_128))
            m0 = _rfl_i32(m_chunk * i32(WIDE_BATCH_TILE))
            first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
            row0 = first0 + j
            row1 = first0 + i32(16) + j
            had_item = i32(0)
            for item_idx in range(i32(0), num_items, i32(1)):
                e_loc, start, n, is_hot = _item_hbm_with_hot(
                    bufs, items_base, num_items, item_idx
                )
                first_j, sub_n = _item_subslice_for_m0(
                    bufs, tok_base, start, n, m0, lane
                )
                if sub_n > i32(0):
                    if had_item == i32(0):
                        for idx in range(
                            tid, i32(WIDE_BATCH_TILE * DOWN_ROWS_128), i32(THREADS)
                        ):
                            pages.moe_down_acc[idx] = f32(0.0)
                        fx.barrier()
                        had_item = i32(1)
                    _wait_exp_ready(ctx, rt, pages, bufs, item_idx, tag, use_iod_ready)
                    _call_down_item_mt2_wide(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        page0_tiny,
                        page1_tiny,
                        dn_weights,
                        dn_hot_w,
                        e_loc,
                        row0,
                        row1,
                        start + first_j,
                        sub_n,
                        group128,
                        H,
                        I,
                        down_depth,
                        tok_base,
                        wt_base,
                        is_hot,
                        m0=m0,
                    )
            _down_store_single_wide(
                ctx,
                pages,
                bufs,
                m_chunk,
                m0,
                group128,
                B,
                H,
                peer,
                codec,
                had_item,
                cols=DOWN_ROWS_128,
                two_shot_gpr=two_shot_gpr,
            )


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
    two_shot_gpr: int = 0,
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

    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        if fx.const_expr(B <= WIDE_BATCH_TILE):
            iod.poll_iod_range(
                ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, B, 4, tag1
            )
        else:
            iod.poll_iod_one(
                ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, 4, i32(0), tag1
            )

    w13 = ink_engine.weight(rt, WeightKind.MOE_W13, site.position)
    w13s = ink_engine.weight(rt, WeightKind.MOE_W13_SCALE, site.position)
    w2 = ink_engine.weight(rt, WeightKind.MOE_W2, site.position)
    w2s = ink_engine.weight(rt, WeightKind.MOE_W2_SCALE, site.position)
    cols = -(-I // tiled.CHUNK) * tiled.CHUNK

    wid = _rfl_i32(
        ctx.worker if B > WIDE_BATCH_TILE else getattr(ctx, "xcd_worker", ctx.worker)
    )
    dn_wid = (
        _rfl_i32((ctx.workers - i32(1)) - wid) if fx.const_expr(balance_cta) else wid
    )
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)

    if fx.const_expr(B > WIDE_BATCH_TILE):
        up_cold = Mxfp4BurstReader(
            w13,
            w13s,
            2 * I,
            H,
            data_policy=mem.CachePolicy.NT,
            scale_policy=mem.CachePolicy.CACHED,
            gate_up=pad,
        )
        dn_cold = Mxfp4BurstReader(
            w2,
            w2s,
            H,
            cols,
            data_policy=mem.CachePolicy.NT,
            scale_policy=mem.CachePolicy.CACHED,
        )
        up_hot = Mxfp4BurstReader(
            w13,
            w13s,
            2 * I,
            H,
            data_policy=mem.CachePolicy.CACHED,
            scale_policy=mem.CachePolicy.CACHED,
            gate_up=pad,
        )
        dn_hot = Mxfp4BurstReader(
            w2,
            w2s,
            H,
            cols,
            data_policy=mem.CachePolicy.CACHED,
            scale_policy=mem.CachePolicy.CACHED,
        )
        _run_fused_fp4_wide(
            ctx,
            rt,
            pages,
            bufs,
            up_cold,
            dn_cold,
            wid,
            dn_wid,
            tid,
            wave,
            lane,
            j,
            B,
            H,
            I,
            E_loc,
            K,
            up_depth,
            down_depth,
            tag,
            use_iod_ready,
            prefetch_w2,
            peer,
            codec,
            two_shot_gpr=two_shot_gpr,
            up_hot_weights=up_hot,
            dn_hot_weights=dn_hot,
        )
        return

    w_policy = mem.CachePolicy.NT
    up_weights = Mxfp4BurstReader(
        w13, w13s, 2 * I, H, data_policy=w_policy, scale_policy=w_policy, gate_up=pad
    )
    dn_weights = Mxfp4BurstReader(
        w2, w2s, H, cols, data_policy=w_policy, scale_policy=w_policy
    )

    num_items = _rfl_i32(_build_local_lists(ctx, pages, bufs, B, E_loc, K))

    # --- Part 1: mt2_up (64-row, row_groups64 arrivals/expert) ---
    row_groups64 = I // tiled.ROWS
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

    chunks_i = -(-I // tiled.CHUNK)
    buf_bf16 = mem.gather_bytes(x8_cf_row_vecs(chunks_i) * 16) // 2
    page0 = pages.moe_xs
    page1 = _shift_wide_page(pages.moe_xs, buf_bf16)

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
            _down_store_and_fold(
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
                cols=DOWN_ROWS_128,
                two_shot_gpr=two_shot_gpr,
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
            row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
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
                two_shot_gpr=two_shot_gpr,
            )


@flyc.jit
def _run_fused_fp8_wide(
    ctx,
    rt,
    pages,
    bufs,
    up_weights: Mxfp8BurstReader,
    dn_weights: Mxfp8BurstReader,
    up_hot_w: Mxfp8BurstReader,
    dn_hot_w: Mxfp8BurstReader,
    wid,
    dn_wid,
    tid,
    wave,
    lane,
    j,
    B: int,
    H: int,
    I: int,
    E_loc: int,
    K: int,
    up_depth: int,
    down_depth: int,
    tag,
    use_iod_ready: bool,
    prefetch_w2: bool,
    peer,
    codec: exchange.LineCodec,
    two_shot_gpr: int = 0,
):
    """Fused ``mt2_up -> mt2_down`` for wide MXFP8 (``rows > 32``): 32-token items with
    ``n <= 16`` M=16 fast path, per-expert selective ``NT`` data / ``CACHED`` scale policy,
    per-item ready handover (IOD or HBM ``moe_exp_ready``), reverse CTA balancing, and
    expert-major FP32 scatter-accumulate."""
    work_base, items_base, tok_base, wt_base = _route_offsets(B, K, E_loc)
    num_items = _rfl_i32(bufs.moe_route.load(i32(work_base)))
    swz = FP8_WIDE_SWIZZLE_XOR
    if num_items == i32(0):
        _zero_down_output(
            ctx, bufs, dn_wid, B, H, peer, codec, two_shot_gpr=two_shot_gpr
        )
    else:
        row_groups64 = I // tiled.ROWS
        total_up_units = num_items * i32(row_groups64)
        lo_up, hi_up = _wide_unit_bounds(wid, ctx.workers, total_up_units)
        for unit in range(lo_up, hi_up, i32(1)):
            group64 = _rfl_i32(unit // num_items)
            item_idx = _rfl_i32(unit % num_items)
            e_loc, start, n, is_hot = _item_hbm_with_hot(
                bufs, items_base, num_items, item_idx
            )
            _call_up_unit_mt2_fp8_wide(
                ctx,
                rt,
                pages,
                bufs,
                up_weights,
                up_hot_w,
                e_loc,
                start,
                n,
                group64,
                up_depth,
                tok_base,
                is_hot,
                item_idx=item_idx,
                row_groups64=row_groups64,
                tag=tag,
                use_iod_ready=use_iod_ready,
            )

        has_down_part = hasattr(bufs, "moe_down_part") and hasattr(bufs, "moe_down_cnt")
        down_splits = getattr(rt, "ink_down_k_splits", 1) if has_down_part else 1
        groups_128 = H // DOWN_ROWS_128
        groups_64 = H // tiled.ROWS
        chunks_i = -(-I // tiled.CHUNK)

        if fx.const_expr(has_down_part):
            use_split_k = down_splits > 1 and (I % (down_splits * 256) == 0)
            if use_split_k & (num_items * i32(groups_128) < i32(180)):
                per = chunks_i // down_splits
                slice_c_sk = min(WIDE_SLICE_CHUNKS, per)
                buf_sk_bf16 = (
                    gather_bytes_rows(
                        _x8_stage_vecs(slice_c_sk, conflict_free=True, swizzle_xor=swz)
                        * 16,
                        WIDE_EXPERT_TOKENS,
                    )
                    // 2
                )
                page0 = pages.moe_xs
                page1_sk = _shift_wide_page(pages.moe_xs, buf_sk_bf16)
                total_units = num_items * i32(groups_64 * down_splits)
                lo_dn, hi_dn = _wide_unit_bounds(dn_wid, ctx.workers, total_units)
                g_stride = num_items * i32(down_splits)
                expected_arrivals = g_stride
                local_cnt = i32(0)
                for unit in range(lo_dn, hi_dn, i32(1)):
                    group = _rfl_i32(unit // g_stride)
                    rem = _rfl_i32(unit % g_stride)
                    k_split = _rfl_i32(rem // num_items)
                    item_idx = _rfl_i32(rem % num_items)
                    row = group * i32(tiled.ROWS) + wave * i32(tiled.TILE) + j
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    _call_down_item_a8w8_mt1_wide(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        page0,
                        page1_sk,
                        dn_weights,
                        dn_hot_w,
                        e_loc,
                        row,
                        start,
                        n,
                        H,
                        I,
                        group,
                        tok_base,
                        wt_base,
                        is_hot,
                        k_split=k_split,
                        per=per,
                        down_depth=down_depth,
                        item_idx=item_idx,
                        tag=tag,
                        use_iod_ready=use_iod_ready,
                        prefetch_w2=prefetch_w2,
                    )
                    local_cnt = local_cnt + i32(1)
                    end_of_group = _rfl_i32(
                        (
                            (unit + i32(1) == hi_dn)
                            | ((unit + i32(1)) // g_stride != group)
                        ).select(i32(1), i32(0))
                    )
                    if end_of_group != i32(0):
                        _arrive_and_finalize_down_group(
                            ctx,
                            pages,
                            bufs,
                            group,
                            local_cnt,
                            expected_arrivals,
                            B,
                            H,
                            peer,
                            codec,
                            tiled.ROWS,
                            two_shot_gpr=two_shot_gpr,
                        )
                        local_cnt = i32(0)
                    else:
                        fx.barrier()
            else:
                slice_c_dn = min(WIDE_SLICE_CHUNKS, chunks_i)
                buf_bf16 = (
                    gather_bytes_rows(
                        _x8_stage_vecs(slice_c_dn, conflict_free=True, swizzle_xor=swz)
                        * 16,
                        WIDE_EXPERT_TOKENS,
                    )
                    // 2
                )
                page0 = pages.moe_xs
                page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
                total_units = num_items * i32(groups_128)
                lo_dn, hi_dn = _wide_unit_bounds(dn_wid, ctx.workers, total_units)
                expected_arrivals = num_items
                local_cnt = i32(0)
                for unit in range(lo_dn, hi_dn, i32(1)):
                    group128 = _rfl_i32(unit // num_items)
                    item_idx = _rfl_i32(unit % num_items)
                    first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
                    row0 = first0 + j
                    row1 = first0 + i32(16) + j
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    _call_down_item_mt2_fp8_wide(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        page0,
                        page1,
                        dn_weights,
                        dn_hot_w,
                        e_loc,
                        row0,
                        row1,
                        start,
                        n,
                        group128,
                        H,
                        I,
                        down_depth,
                        tok_base,
                        wt_base,
                        is_hot,
                        item_idx=item_idx,
                        tag=tag,
                        use_iod_ready=use_iod_ready,
                        prefetch_w2=prefetch_w2,
                    )
                    local_cnt = local_cnt + i32(1)
                    end_of_group = _rfl_i32(
                        (
                            (unit + i32(1) == hi_dn)
                            | ((unit + i32(1)) // num_items != group128)
                        ).select(i32(1), i32(0))
                    )
                    if end_of_group != i32(0):
                        _arrive_and_finalize_down_group(
                            ctx,
                            pages,
                            bufs,
                            group128,
                            local_cnt,
                            expected_arrivals,
                            B,
                            H,
                            peer,
                            codec,
                            DOWN_ROWS_128,
                            two_shot_gpr=two_shot_gpr,
                        )
                        local_cnt = i32(0)
                    else:
                        fx.barrier()
        else:
            m_chunks = -(-B // WIDE_BATCH_TILE)
            slice_c_dn = min(WIDE_SLICE_CHUNKS, chunks_i)
            buf_bf16 = (
                mem.gather_bytes(
                    _x8_stage_vecs(slice_c_dn, conflict_free=True, swizzle_xor=swz) * 16
                )
                // 2
            )
            page0 = pages.moe_xs
            page1 = _shift_wide_page(pages.moe_xs, buf_bf16)
            total_units = m_chunks * groups_128
            for unit in range(dn_wid, i32(total_units), ctx.workers):
                m_chunk = _rfl_i32(unit // i32(groups_128))
                group128 = _rfl_i32(unit % i32(groups_128))
                m0 = _rfl_i32(m_chunk * i32(WIDE_BATCH_TILE))
                first0 = group128 * i32(DOWN_ROWS_128) + wave * i32(32)
                row0 = first0 + j
                row1 = first0 + i32(16) + j
                had_item = i32(0)
                for item_idx in range(i32(0), num_items, i32(1)):
                    e_loc, start, n, is_hot = _item_hbm_with_hot(
                        bufs, items_base, num_items, item_idx
                    )
                    first_j, sub_n = _item_subslice_for_m0(
                        bufs, tok_base, start, n, m0, lane
                    )
                    if sub_n > i32(0):
                        if had_item == i32(0):
                            for idx in range(
                                tid, i32(WIDE_BATCH_TILE * DOWN_ROWS_128), i32(THREADS)
                            ):
                                pages.moe_down_acc[idx] = f32(0.0)
                            fx.barrier()
                            had_item = i32(1)
                        _wait_exp_ready(
                            ctx, rt, pages, bufs, item_idx, tag, use_iod_ready
                        )
                        _call_down_item_mt2_fp8_wide(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            page0,
                            page1,
                            dn_weights,
                            dn_hot_w,
                            e_loc,
                            row0,
                            row1,
                            start + first_j,
                            sub_n,
                            group128,
                            H,
                            I,
                            down_depth,
                            tok_base,
                            wt_base,
                            is_hot,
                            m0=m0,
                        )
                _down_store_single_wide(
                    ctx,
                    pages,
                    bufs,
                    m_chunk,
                    m0,
                    group128,
                    B,
                    H,
                    peer,
                    codec,
                    had_item,
                    cols=DOWN_ROWS_128,
                    two_shot_gpr=two_shot_gpr,
                )


@flyc.jit
def run_moe_up_down_fused_fp8(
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
    up_depth: int = MT2_FP8_UP_DEPTH,
    down_depth: int = MT2_FP8_DOWN_DEPTH,
    prefetch_w2: bool = True,
    balance_cta: bool = True,
    two_shot_gpr: int = 0,
):
    """Single-phase fused ``mt2_up -> mt2_down`` for wide MXFP8 (``rows > 32``,
    ``H % 128 == 0``, ``I % 64 == 0``): 0 ``Sync.GRID``, per-item ready handover
    (``IodFlags`` or HBM ``moe_exp_ready``), ``w2`` prefetch, ``n <= 16`` M=16 fast path,
    per-expert selective ``NT`` data / ``CACHED`` scale policy, and reverse CTA balancing."""
    B = rt.ink_rows
    H = rt.ink_hidden
    I = rt.ink_inter
    if fx.const_expr(
        not (B > WIDE_BATCH_TILE and H % DOWN_ROWS_128 == 0 and I % tiled.ROWS == 0)
    ):
        raise ValueError(
            f"run_moe_up_down_fused_fp8 requires B > {WIDE_BATCH_TILE}, H % 128 == 0, I % 64 == 0; got B={B}, H={H}, I={I}"
        )
    E_loc = rt.ink_local_experts
    K = rt.ink_top_k
    use_iod_ready = use_iod_exp_ready(E_loc, B, K)
    tag = iod.iod_step_pos_tag(step, site, sub_id=2)

    if fx.const_expr(wait_route_iod and rtm.IOD_SYNC):
        tag1 = iod.iod_step_pos_tag(step, site, sub_id=1)
        iod.poll_iod_one(
            ctx, rt, pages.control, iod.INK_IOD_ROUTE_READY_BASE, 4, i32(0), tag1
        )

    up_weights = _make_up_fp8_reader(
        rt, site, policy=mem.CachePolicy.NT, scale_policy=mem.CachePolicy.CACHED
    )
    up_hot_w = _make_up_fp8_reader(
        rt, site, policy=mem.CachePolicy.CACHED, scale_policy=mem.CachePolicy.CACHED
    )
    dn_weights = _make_down_fp8_reader(
        rt, site, policy=mem.CachePolicy.NT, scale_policy=mem.CachePolicy.CACHED
    )
    dn_hot_w = _make_down_fp8_reader(
        rt, site, policy=mem.CachePolicy.CACHED, scale_policy=mem.CachePolicy.CACHED
    )
    wid = _rfl_i32(ctx.worker)
    dn_wid = (
        _rfl_i32((ctx.workers - i32(1)) - wid) if fx.const_expr(balance_cta) else wid
    )
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    j = lane % i32(tiled.TILE)
    _run_fused_fp8_wide(
        ctx,
        rt,
        pages,
        bufs,
        up_weights,
        dn_weights,
        up_hot_w,
        dn_hot_w,
        wid,
        dn_wid,
        tid,
        wave,
        lane,
        j,
        B,
        H,
        I,
        E_loc,
        K,
        up_depth,
        down_depth,
        tag,
        use_iod_ready,
        prefetch_w2,
        peer,
        codec,
        two_shot_gpr=two_shot_gpr,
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
    "MAX_DOWN_K_SPLITS",
    "MAX_IOD_ROUTER_UNITS",
    "MAX_ROUTER_UNITS",
    "MT2_DOWN_DEPTH",
    "MT2_FP8_DOWN_DEPTH",
    "MT2_FP8_UP_DEPTH",
    "MT2_UP_DEPTH",
    "ROUTER_CNT_STRIDE",
    "ROUTER_GEMV_GROUPS",
    "UP_DEPTH",
    "WIDE_BATCH_TILE",
    "WIDE_EXPERT_TOKENS",
    "WIDE_SLICE_CHUNKS",
    "Mxfp4BurstReader",
    "Mxfp8BurstReader",
    "can_fuse_fp4_moe",
    "can_fuse_fp8_moe",
    "down_expert_shards",
    "down_k_splits",
    "expert_tokens_for",
    "mask_words",
    "max_local_items",
    "mfma_a8w4",
    "mfma_a8w8",
    "moe_buffers",
    "moe_constants",
    "moe_pages",
    "moe_router_ep",
    "preload_router_disjoint",
    "preload_router_first_row",
    "quantize_x8_row",
    "route_words",
    "router_active_ctas",
    "router_gemv_groups",
    "router_gemv_splits",
    "router_plan",
    "run_moe_down",
    "run_moe_up",
    "run_moe_up_down_fused_fp4",
    "run_moe_up_down_fused_fp8",
    "use_gemv",
    "use_iod_exp_ready",
    "use_mt2_fp4",
    "use_mt2_fp8_wide",
    "wide_router_plan",
    "x8_cf_row_vecs",
    "x8_row_bf16",
    "x8_row_bytes",
]
