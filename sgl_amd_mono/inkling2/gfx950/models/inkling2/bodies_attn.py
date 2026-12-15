# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Small attention phases: ``plan_global_splits``, ``attn_proj_prep``, ``attend_relbias``, and ``attn_wo``.

Supports both local sliding-window (SWA-1024) and global full-context GQA layers
at TP8 native geometry (``H=4608, 6Q/1KV, D=128, d_rel=16, rel_extent=1024``),
wider TP shards (``local_kv_heads >= 1``), and mini presets.

``Slice``-testable phases with zero separate K-split reduce or attention merge phases:

0. ``plan_global_splits`` (prologue 1-wave ragged worklist builder, once per step):
   Reads ``ink_positions[0..rows-1]`` (``pos < 0`` marks padded/inactive rows) on
   worker 0 / thread 0 and writes a compact 256-worker worklist ``ink_global_work``
   (``256 * 8 = 2048`` i32 = 8 KiB) capping each live ``(row, kvh)`` pair at
   ``ceil(toks / MIN_TOKS_PER_SPLIT)`` splits (leaving unused workers marked
   ``valid=0, row_splits=-1`` for 1-cycle exit) and proportionally scaling across
   all 256 contiguous worker slots when total capped splits exceed 256, with an
   automatic 1-split-per-pair fallback when ``live_pairs > workers``. Reused by
   all 8 global layers.
1. ``attn_proj_prep`` (``attn_proj_prep_local`` / ``attn_proj_prep_global``):
   BF16 K-split projections across up to 256 CUs for ``K, V, Q, R, gate`` plus
   inline side projections for ``sink`` (and on global layers ``k_sconv_dyn_proj``
   and ``v_sconv_dyn_proj``). Each head-group's last K-split arriver folds partials
   and runs the inline prep epilogue:
   - ``Q``: learned ``q_clip_scale`` + FP32 ``L2Clip(16*sqrt(2))`` + global ``LogScale``
   - ``R``: learned ``r_clip_scale`` + FP32 ``L2Clip(8.0)`` + global ``LogScale``
   - ``K``: canonical ``sconv.py`` W=4 static (``/sqrt(5)``) or dynamic (``/3.0``)
     ShortConv + unscaled FP32 ``L2Clip(16*sqrt(2))`` + paged BF16 K-cache write
   - ``V``: canonical ``sconv.py`` W=4 static (``/sqrt(5)``) or dynamic (``/3.0``)
     ShortConv + unweighted ``RMSNorm(eps=1e-6)`` + paged BF16 V-cache write
   - ``gate`` / ``sink`` direct outputs + optional IOD-local ``INK_IOD_KV_READY_BASE`` signal.
2. ``attend_relbias`` (``attend_relbias_local`` / ``attend_relbias_global``):
   Decode attention across 256 CUs (down to ``B=1``) over paged BF16 KV cache
   with no RoPE, zero-branch far-context fast loop for ``dist >= rel_extent`` and
   exact on-the-fly dynamic relative-position bias
   ``b(p, j, h) = dot(r[p, h], rel_proj[:, p - j])`` for ``0 <= p - j < rel_extent``,
   and fused online-softmax merge with per-token sink and sigmoid output gate:
   ``o_gated = o * sigmoid(gate) * sigmoid(LSE - sink)``.
   Global layers default to ragged worklist execution (``ragged_global=True``)
   with ``wid``-indexed compact partials (``[2 * 256, gqa, 128]`` = 1.5 MiB max)
   and dynamic last-arriver merge (direct write for 1 split, 1-level merge for
   ``2..16`` splits, 2-level ``MERGE_FAN=16`` parallel tree merge for ``17..256``).
3. ``attn_wo``:
   BF16 output projection ``wo [H, local_q_heads * head_dim]`` across up to 256 CUs
   with inline K-split fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fm
from flydsl.expr.typing import T

from ... import formats
from ... import runtime_core as rtm
from ...blocks import act, exchange, gemv, mem, tiled
from ...blocks.pages import CONTROL, wave_scratch_pages
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...blocks.tiled import CHUNK, ROWS, TILE
from ...runtime_iod import IodFlags
from ...spec import Buffer, DType, LayerSpec, Page, Phase, Scope, Sync
from . import engine as eng
from . import iod, sconv
from .engine import Inkling2Engine, StateKind, WeightKind

HEAD_DIM = 128
D_REL = 16
VERIFY_R_STRIDE = 20  # 20 bf16 = 40 B (8B-aligned, bank-conflict-free ds_read_b64)
VERIFY_RP_STRIDE = 20  # 20 bf16 = 40 B (8B-aligned, bank-conflict-free ds_read_b64)
R_HEADS_PER_GROUP = HEAD_DIM // D_REL  # 8
SIDE_MAX = 8
MERGE_FAN = 16
MAX_KV_SPLITS = MERGE_FAN * MERGE_FAN  # 256
MAX_GLOBAL_WORK = 256
MIN_TOKS_PER_SPLIT = 64
GLOBAL_WORK_STRIDE = (
    8  # [row, kvh, tok_start, tok_end, split_idx, row_splits, pair_base, valid]
)
PLAN_GLOBAL_LDS = Page("ink_plan_lds", DType.I32, MAX_GLOBAL_WORK * 4)
RESIDENT_MAX_CHUNKS = 14
NEG_LOG2 = -1e30

GEMV_MAX_BATCH = 4
"""Maximum decode batch (``rows = requests * q``) routed to wave-owned contiguous-row BF16 GEMV."""
HP_MAX_BATCH = 32
"""Maximum decode batch routed to head-parallel short/medium-ctx attention and spatial ``gate_attn || attend``."""
PROJ_GEMV_ROWS_PER_WAVE = 2
PROJ_GEMV_ROWS_PER_CTA = WAVES * PROJ_GEMV_ROWS_PER_WAVE  # 8
PROJ_GEMV_CTAS_PER_128 = HEAD_DIM // PROJ_GEMV_ROWS_PER_CTA  # 16
QKVRS_GEMV_ROWS_PER_CTA = 8
"""Rows per CTA for Stage-1 Q/K/V/R/sink GEMV in ``run_attn_proj_and_attend_gemv`` (4 or 8)."""
GATE_GEMV_ROWS_PER_CTA = 8
"""Rows per CTA for concurrent Stage-2 ``gate_attn`` GEMV in ``run_attn_proj_and_attend_gemv`` (4 or 8)."""
SHORT_CTX_MAX_TOKS = 1024
"""Maximum per-row token span routed to head-parallel (``S_h = 1..16``) attention at ``B <= 4``."""
WO_GEMV_CTAS_PER_64 = 3
"""CTAs per 64-row ``attn_wo`` group for ``PeerLines``/IOD modes at ``rows <= GEMV_MAX_BATCH`` (1=72, 2=144, 3=216)."""


def _choose_splits(
    groups: int, k: int, *, mtiles: int = 1, max_units: int = 256
) -> int:
    """Largest divisor of ``k // CHUNK`` keeping ``groups * s <= max_units`` and resident when possible."""
    chunks = -(-k // CHUNK)
    divisors = [s for s in range(1, chunks + 1) if chunks % s == 0]
    resident = [s for s in divisors if (chunks // s) * mtiles <= RESIDENT_MAX_CHUNKS]
    pool = resident or divisors
    one_wave = [s for s in pool if groups * s <= max_units]
    if one_wave:
        return max(one_wave)
    return min(pool, key=lambda s: (groups * s, s))


def _choose_kv_splits(
    rows: int, hkv: int, is_global: bool, *, target_cus: int = 256
) -> int:
    """Power-of-2 split-KV count filling ``target_cus`` down to ``B=1`` (local SWA capped to 1-level merge)."""
    cap = 128 if is_global else MERGE_FAN
    raw = max(1, min(cap, target_cus // max(1, rows * hkv)))
    return 1 << (raw.bit_length() - 1)


@dataclass(frozen=True)
class AttnConfig:
    """Trace-time geometry and tuning knobs for Inkling-2-Small attention phases."""

    engine: Inkling2Engine
    is_global: bool = False
    ragged_global: bool = True
    proj_splits: int | None = None
    wo_splits: int | None = None
    kv_splits: int | None = None
    signal_iod_kv_ready: bool | None = None
    use_iod_kv_handoff: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.engine, Inkling2Engine):
            raise TypeError("engine must be an Inkling2Engine")
        c = self.engine.config
        if c.head_dim != HEAD_DIM:
            raise ValueError(
                f"Inkling-2 attention requires head_dim={HEAD_DIM}, got {c.head_dim}"
            )
        if c.d_rel != D_REL:
            raise ValueError(
                f"Inkling-2 attention requires d_rel={D_REL}, got {c.d_rel}"
            )
        if c.hidden_size % CHUNK:
            raise ValueError(
                f"hidden_size ({c.hidden_size}) must be a multiple of {CHUNK}"
            )
        if (c.local_q_heads * HEAD_DIM) % CHUNK:
            raise ValueError("local_q_heads * head_dim must be a multiple of 128")
        if self.proj_splits is not None:
            chunks = c.hidden_size // CHUNK
            if (
                type(self.proj_splits) is not int
                or self.proj_splits < 1
                or chunks % self.proj_splits
            ):
                raise ValueError(
                    f"proj_splits ({self.proj_splits}) must divide hidden_size // 128 ({chunks})"
                )
        if self.wo_splits is not None:
            chunks = (c.local_q_heads * HEAD_DIM) // CHUNK
            if (
                type(self.wo_splits) is not int
                or self.wo_splits < 1
                or chunks % self.wo_splits
            ):
                raise ValueError(
                    f"wo_splits ({self.wo_splits}) must divide local_q_heads * head_dim // 128 ({chunks})"
                )
        if self.kv_splits is not None:
            s = self.kv_splits
            if type(s) is not int or not 1 <= s <= MAX_KV_SPLITS or (s & (s - 1)):
                raise ValueError(
                    f"kv_splits ({s}) must be a power of two in [1, {MAX_KV_SPLITS}]"
                )
        if self.use_iod_kv_handoff and not self.eff_signal_iod:
            raise ValueError(
                "use_iod_kv_handoff=True requires signal_iod_kv_ready=True and <= 32 proj groups"
            )

    @property
    def c(self):
        return self.engine.config

    @property
    def rows(self) -> int:
        return self.engine.rows

    @property
    def r_groups(self) -> int:
        return -(-(self.c.local_q_heads * D_REL) // HEAD_DIM)

    @property
    def total_proj_groups(self) -> int:
        return 2 * self.c.local_kv_heads + 2 * self.c.local_q_heads + self.r_groups

    @property
    def eff_proj_splits(self) -> int:
        if self.proj_splits is not None:
            return self.proj_splits
        return _choose_splits(self.total_proj_groups, self.c.hidden_size, mtiles=2)

    @property
    def eff_wo_splits(self) -> int:
        if self.wo_splits is not None:
            return self.wo_splits
        wo_groups = -(-self.c.hidden_size // ROWS)
        return _choose_splits(wo_groups, self.c.local_q_heads * HEAD_DIM, mtiles=1)

    @property
    def eff_kv_splits(self) -> int:
        if self.kv_splits is not None:
            return self.kv_splits
        seqs = self.engine.requests if self.engine.q > 1 else self.rows
        return _choose_kv_splits(seqs, self.c.local_kv_heads, self.is_global)

    @property
    def eff_ragged_global(self) -> bool:
        return bool(self.is_global and self.ragged_global)

    @property
    def eff_signal_iod(self) -> bool:
        if self.signal_iod_kv_ready is not None:
            if self.signal_iod_kv_ready and self.total_proj_groups > 32:
                raise ValueError(
                    f"IOD KV-ready region holds at most 32 groups, got {self.total_proj_groups}"
                )
            return self.signal_iod_kv_ready
        return bool(self.engine.use_iod_flags and self.total_proj_groups <= 32)


def constants(cfg: AttnConfig) -> dict[str, int | float | bool]:
    """Flat scalar compile-time constants for Inkling-2-Small attention phases."""
    c = cfg.c
    return {
        "ink_attn_rows": cfg.rows,
        "ink_attn_requests": cfg.engine.requests,
        "ink_attn_q": cfg.engine.q,
        "ink_attn_hidden": c.hidden_size,
        "ink_attn_hq": c.local_q_heads,
        "ink_attn_hkv": c.local_kv_heads,
        "ink_attn_gqa": c.gqa_ratio,
        "ink_attn_rel_extent": c.rel_extent,
        "ink_attn_window": c.sliding_window_size,
        "ink_attn_qk_clip": float(c.qk_l2_clip_threshold),
        "ink_attn_r_clip": float(c.rel_l2_clip_threshold),
        "ink_attn_log_alpha": float(c.log_scaling_alpha),
        "ink_attn_log_nfloor": float(c.log_scaling_n_floor),
        "ink_attn_eps": float(c.rms_norm_eps),
        "ink_attn_scale": float(c.attn_scale),
        "ink_attn_kv_page_tokens": cfg.engine.kv_page_tokens,
        "ink_attn_kv_table_width": cfg.engine.kv_table_width,
        "ink_attn_kv_nhd": bool(cfg.engine.kv_layout_nhd),
        "ink_attn_kv_direct": bool(cfg.engine.kv_direct_req_to_token),
        "ink_attn_kv_hybrid_swa": bool(cfg.engine.kv_hybrid_swa),
        "ink_attn_sconv_slots": cfg.engine.sconv_slots,
        "ink_attn_sconv_state_f32": cfg.engine.sconv_state_dtype is DType.F32,
        "ink_attn_sconv_weight_f32": cfg.engine.sconv_weight_dtype is DType.F32,
        "ink_attn_sconv_time_first": bool(cfg.engine.sconv_time_first),
        "ink_attn_sconv_track": bool(cfg.engine.sconv_track_enabled),
        "ink_attn_sconv_window_dedup": bool(
            getattr(cfg.engine, "sconv_window_dedup", True)
        ),
        "ink_attn_sconv_window_reqs": int(
            getattr(cfg.engine, "effective_sconv_window_reqs", cfg.engine.requests)
        ),
        "ink_attn_sconv_slot_zero_guard": bool(
            getattr(cfg.engine, "sconv_slot_zero_guard", False)
        ),
        "ink_attn_proj_splits": cfg.eff_proj_splits,
        "ink_attn_wo_splits": cfg.eff_wo_splits,
        "ink_attn_kv_splits": cfg.eff_kv_splits,
        "ink_attn_ragged_global": cfg.eff_ragged_global,
        "ink_attn_signal_iod": cfg.eff_signal_iod,
        "ink_attn_wait_iod": cfg.use_iod_kv_handoff,
    }


def buffers(cfg: AttnConfig) -> dict[str, Buffer]:
    """Global ``Scope.DEVICE`` buffers for Inkling-2-Small attention phases."""
    c = cfg.c
    rows = cfg.rows
    H = c.hidden_size
    Hq = c.local_q_heads
    Hkv = c.local_kv_heads
    Dq = Hq * HEAD_DIM

    proj_splits = cfg.eff_proj_splits
    total_groups = cfg.total_proj_groups
    proj_part = proj_splits * rows * total_groups * (HEAD_DIM + SIDE_MAX)
    wo_groups = -(-H // ROWS)
    wo_part = cfg.eff_wo_splits * rows * wo_groups * ROWS
    kv_splits = cfg.eff_kv_splits
    kv_table_elems = (
        (cfg.engine.requests + 1)
        if cfg.engine.kv_direct_req_to_token
        else (cfg.engine.requests * cfg.engine.kv_table_width)
    )

    res: dict[str, Buffer] = {
        "x_q": Buffer("ink_x_q", DType.BF16, Scope.DEVICE, rows * H),
        "positions": Buffer("ink_positions", DType.I32, Scope.DEVICE, rows),
        "kv_table": Buffer("ink_kv_table", DType.I32, Scope.DEVICE, kv_table_elems),
        "sconv_slot": Buffer(
            "ink_sconv_slot", DType.I32, Scope.DEVICE, cfg.engine.requests
        ),
        "q": Buffer("ink_q", DType.BF16, Scope.DEVICE, rows * Dq),
        "r": Buffer("ink_r", DType.F32, Scope.DEVICE, rows * Hq * D_REL),
        "gate": Buffer("ink_gate", DType.BF16, Scope.DEVICE, rows * Dq),
        "sink": Buffer("ink_sink", DType.F32, Scope.DEVICE, rows * Hq),
        "attn_o": Buffer("ink_attn_o", DType.BF16, Scope.DEVICE, rows * Dq),
        "wo_out": Buffer("ink_wo_out", DType.BF16, Scope.DEVICE, rows * H),
        "gemm_part": Buffer(
            "ink_gemm_part", DType.F32, Scope.DEVICE, max(proj_part, wo_part)
        ),
        "gemm_cnt": Buffer(
            "ink_gemm_cnt", DType.I32, Scope.DEVICE, max(total_groups + 1, wo_groups)
        ),
    }
    if cfg.engine.sconv_track_enabled:
        res["sconv_track_slot"] = Buffer(
            "ink_sconv_track_slot", DType.I32, Scope.DEVICE, cfg.engine.requests
        )
    if cfg.is_global:
        res["x_k"] = Buffer("ink_x_k", DType.BF16, Scope.DEVICE, rows * H)
        res["x_v"] = Buffer("ink_x_v", DType.BF16, Scope.DEVICE, rows * H)
    if cfg.eff_ragged_global:
        m_q = c.gqa_ratio * cfg.engine.q
        res["global_work"] = Buffer(
            "ink_global_work",
            DType.I32,
            Scope.DEVICE,
            MAX_GLOBAL_WORK * GLOBAL_WORK_STRIDE,
        )
        res["attn_part"] = Buffer(
            "ink_attn_part",
            DType.F32,
            Scope.DEVICE,
            2 * MAX_GLOBAL_WORK * m_q * HEAD_DIM,
        )
        res["attn_ml"] = Buffer(
            "ink_attn_ml", DType.F32, Scope.DEVICE, 2 * MAX_GLOBAL_WORK * m_q * 2
        )
        res["attn_cnt"] = Buffer(
            "ink_attn_cnt", DType.I32, Scope.DEVICE, MAX_GLOBAL_WORK + rows * Hkv
        )
    elif kv_splits > 1:
        res["attn_part"] = Buffer(
            "ink_attn_part", DType.F32, Scope.DEVICE, rows * kv_splits * Dq
        )
        res["attn_ml"] = Buffer(
            "ink_attn_ml", DType.F32, Scope.DEVICE, rows * kv_splits * Hq * 2
        )
        res["attn_cnt"] = Buffer(
            "ink_attn_cnt", DType.I32, Scope.DEVICE, rows * Hkv * (MERGE_FAN + 1)
        )
    return res


def make_plan_global_splits_phase(
    cfg: AttnConfig,
    *,
    sync_before: Sync = Sync.GRID,
    plan_lds: Page | None = None,
) -> Phase:
    """Build a standalone ``plan_global_splits`` prologue ``Phase`` for ragged global attention."""
    b = buffers(cfg)
    if "global_work" not in b:
        raise ValueError(
            "make_plan_global_splits_phase requires is_global=True and ragged_global=True"
        )
    lds = PLAN_GLOBAL_LDS if plan_lds is None else plan_lds
    return Phase(
        "plan_global_splits",
        plan_global_splits,
        pages=(lds,),
        reads=(b["positions"],),
        writes=(b["global_work"],),
        sync_before=sync_before,
    )


def _proj_resident(cfg: AttnConfig) -> tuple[bool, int]:
    if cfg.rows <= GEMV_MAX_BATCH:
        return True, cfg.c.hidden_size // CHUNK
    chunks = cfg.c.hidden_size // CHUNK
    per = chunks // cfg.eff_proj_splits
    gate_splits = _choose_gate_tiled_splits(
        cfg.c.local_q_heads, cfg.c.hidden_size, cfg.eff_proj_splits
    )
    gate_per = chunks // gate_splits
    per_res = per if per * 2 <= RESIDENT_MAX_CHUNKS else 0
    gate_res = (
        gate_per
        if (cfg.rows <= HP_MAX_BATCH and gate_per * 2 <= RESIDENT_MAX_CHUNKS)
        else 0
    )
    need_per = max(per_res, gate_res)
    return need_per > 0, need_per


def _wo_resident(cfg: AttnConfig) -> tuple[bool, int]:
    if cfg.rows <= GEMV_MAX_BATCH:
        return True, (cfg.c.local_q_heads * HEAD_DIM) // CHUNK
    per = ((cfg.c.local_q_heads * HEAD_DIM) // CHUNK) // cfg.eff_wo_splits
    res = per <= RESIDENT_MAX_CHUNKS
    return res, per if res else 0


def use_q1_mfma(rows: int, q: int, gqa: int, page_tokens: int, kv_nhd: bool) -> bool:
    """Whether ``q=1`` decode attention (``rows >= 4``) uses the single-tile 6-head BF16 MFMA path."""
    return (
        (q == 1)
        and (rows >= 4)
        and (gqa == 6)
        and kv_nhd
        and (page_tokens >= 16)
        and (page_tokens % 16 == 0)
    )


def attn_lds_count(gqa: int, q: int = 1, *, q1_mfma: bool = False) -> int:
    """F32 element count for ``ink_attn_lds`` (covers wave-merge for ``q=1``, 18 KiB MFMA6 for wide ``q=1``
    NHD paged decode, and MFMA V/R/RP + 16-row merge for ``q>1``)."""
    base = WAVES * gqa * (HEAD_DIM + 2)
    if q <= 1:
        if q1_mfma:
            phase_a = WAVES * 16 * HEAD_DIM // 2 + WAVES * 16 * D_REL // 2
            return max(base, phase_a)
        return base
    m_q = gqa * q
    phase_a = (
        WAVES * 16 * HEAD_DIM // 2
        + (m_q * VERIFY_R_STRIDE + WAVES * 32 * VERIFY_RP_STRIDE + 1) // 2
    )
    phase_b = WAVES * TILE * (HEAD_DIM + 2)
    return max(base, phase_a, phase_b)


def attn_lds_page(cfg: AttnConfig) -> Page:
    """Build the ``ink_attn_lds`` page sized for ``cfg`` (``q=1`` decode, wide ``q=1`` MFMA6, or ``q>1`` verify)."""
    q1_mfma = use_q1_mfma(
        cfg.rows,
        cfg.engine.q,
        cfg.c.gqa_ratio,
        cfg.engine.kv_page_tokens,
        cfg.engine.kv_layout_nhd,
    )
    return Page(
        "ink_attn_lds",
        DType.F32,
        attn_lds_count(cfg.c.gqa_ratio, cfg.engine.q, q1_mfma=q1_mfma),
    )


def make_phases(
    cfg: AttnConfig,
    *,
    include_plan: bool = False,
) -> tuple[tuple[Phase, ...], tuple[tuple[Page, ...], ...]]:
    """Build the attention ``Phase`` specs (optionally prefixed with ``plan_global_splits``) and LDS alias groups."""
    b = buffers(cfg)
    word = wave_scratch_pages(WAVES).arg_idx

    _, proj_stage_chunks = _proj_resident(cfg)
    proj_stage = tiled.stage_page("ink_attn_stage", cfg.rows, proj_stage_chunks)
    min_f32_stage_bf16 = cfg.rows * HEAD_DIM * 2
    if proj_stage.count < min_f32_stage_bf16:
        proj_stage = Page("ink_attn_stage", DType.BF16, min_f32_stage_bf16)
    side_lds = Page("ink_side_lds", DType.F32, cfg.rows * SIDE_MAX)

    attn_lds = attn_lds_page(cfg)

    _, wo_stage_chunks = _wo_resident(cfg)
    wo_stage = tiled.stage_page("ink_wo_stage", cfg.rows, wo_stage_chunks)

    proj_reads = (
        (b["x_q"],)
        + ((b["x_k"], b["x_v"]) if cfg.is_global else ())
        + (
            b["positions"],
            b["kv_table"],
            b["sconv_slot"],
        )
        + ((b["sconv_track_slot"],) if "sconv_track_slot" in b else ())
    )
    proj_writes = (b["q"], b["r"], b["gate"], b["sink"], b["gemm_part"], b["gemm_cnt"])
    proj_body = attn_proj_prep_global if cfg.is_global else attn_proj_prep_local

    base_attend_reads = (
        (b["positions"], b["kv_table"])
        if cfg.use_iod_kv_handoff
        else (b["q"], b["r"], b["gate"], b["sink"], b["positions"], b["kv_table"])
    )
    attend_reads = base_attend_reads + (
        (b["global_work"],) if cfg.eff_ragged_global else ()
    )
    has_partials = cfg.eff_ragged_global or cfg.eff_kv_splits > 1
    attend_writes = (b["attn_o"],) + (
        (b["attn_part"], b["attn_ml"], b["attn_cnt"]) if has_partials else ()
    )
    attend_body = attend_relbias_global if cfg.is_global else attend_relbias_local
    attend_sync = Sync.WORKGROUP if cfg.use_iod_kv_handoff else Sync.GRID

    phases_list: list[Phase] = []
    alias_pages: list[Page] = []
    if include_plan and cfg.eff_ragged_global:
        phases_list.append(make_plan_global_splits_phase(cfg))
        alias_pages.append(PLAN_GLOBAL_LDS)

    phases_list.extend(
        [
            Phase(
                "attn_proj_prep",
                proj_body,
                pages=(proj_stage, side_lds, word),
                reads=proj_reads,
                writes=proj_writes,
                sync_before=Sync.GRID,
            ),
            Phase(
                "attend_relbias",
                attend_body,
                pages=(attn_lds, word, CONTROL),
                reads=attend_reads,
                writes=attend_writes,
                sync_before=attend_sync,
            ),
            Phase(
                "attn_wo",
                attn_wo,
                pages=(wo_stage, word),
                reads=(b["attn_o"],),
                writes=(b["wo_out"], b["gemm_part"], b["gemm_cnt"]),
                sync_before=Sync.GRID,
            ),
        ]
    )
    alias_pages.extend([proj_stage, attn_lds, wo_stage])
    return tuple(phases_list), (tuple(alias_pages),)


def make_layer(
    cfg: AttnConfig, *, name: str | None = None, include_plan: bool = False
) -> LayerSpec:
    """Build a standalone ``Slice``-testable ``LayerSpec`` for Inkling-2-Small attention."""
    phases, aliases = make_phases(cfg, include_plan=include_plan)
    layer_name = name or (
        "inkling2_attn_global" if cfg.is_global else "inkling2_attn_local"
    )
    return LayerSpec(layer_name, phases, aliases=aliases)


# ---------------------------------------------------------------------------
# Device math & addressing primitives (self-contained for Track 3 isolation)
# ---------------------------------------------------------------------------


def _rfl(x) -> fx.Int32:
    return mem.readfirstlane(fx.Int32(x))


def _u64(addr: fx.Int64) -> fx.Int64:
    lo = _rfl(addr & fx.Int64(0xFFFFFFFF))
    hi = _rfl((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _fmax(a, b):
    return fx.max(fx.Float32(a), fx.Float32(b))


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(T.f32, fx.Float32(x).ir_value()))


def _dot2_bf16(a_pair, b_pair, acc):
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16(
            T.f32,
            a_pair.ir_value(),
            b_pair.ir_value(),
            fx.Float32(acc).ir_value(),
            clamp=False,
        ).result
    )


def _log_scale_tau(pos, alpha: float, n_floor: float):
    """``tau(p) = 1 + alpha * ln(max((p + 1) / n_floor, 1))``."""
    ratio = (pos.to(fx.Float32) + f32(1.0)) * f32(1.0 / n_floor)
    clamped = (ratio > f32(1.0)).select(ratio, f32(1.0))
    log2_val = fx.Float32(fx.rocdl.log(T.f32, clamped.ir_value()))
    return f32(1.0) + f32(alpha * act.LN2) * log2_val


def _l2_clip_wave(v0, v1, threshold: float):
    """Wave64 FP32 ``L2Clip`` on a 128-dim head (2 elements per lane)."""
    sq = mem.wave_sum(v0 * v0 + v1 * v1)
    norm = fm.sqrt(sq)
    scale = f32(threshold) / (norm + f32(1e-6))
    factor = (scale < f32(1.0)).select(scale, f32(1.0))
    return v0 * factor, v1 * factor


def _l2_clip_group8(v0, v1, threshold: float):
    """8-lane DPP FP32 ``L2Clip`` on a 16-dim ``d_rel`` head (2 elements per lane)."""
    sq = mem.group_reduce(v0 * v0 + v1 * v1, lambda a, b: a + b, 8)
    norm = fm.sqrt(sq)
    scale = f32(threshold) / (norm + f32(1e-6))
    factor = (scale < f32(1.0)).select(scale, f32(1.0))
    return v0 * factor, v1 * factor


def _l2_clip_row16_vec8(v: fx.Vector, threshold: float) -> fx.Vector:
    """16-lane DPP FP32 ``L2Clip`` on a 128-dim head (8 elements per lane in lanes 0..15)."""
    lane_sq = f32(0.0)
    for e in range(8):
        lane_sq = fm.fma(v[e], v[e], lane_sq)
    sq = mem.row_reduce(lane_sq, lambda a, b: a + b)
    norm = fm.sqrt(sq)
    scale = f32(threshold) / (norm + f32(1e-6))
    factor = (scale < f32(1.0)).select(scale, f32(1.0))
    return fx.Vector.from_elements([v[e] * factor for e in range(8)], dtype=fx.Float32)


def _rms_norm_row16_vec8(v: fx.Vector, eps: float) -> fx.Vector:
    """16-lane DPP FP32 unweighted ``RMSNorm`` on a 128-dim head (8 elements per lane in lanes 0..15)."""
    lane_sq = f32(0.0)
    for e in range(8):
        lane_sq = fm.fma(v[e], v[e], lane_sq)
    msq = mem.row_reduce(lane_sq, lambda a, b: a + b) * f32(1.0 / float(HEAD_DIM))
    rstd = fm.rsqrt(msq + f32(eps), fastmath="afn")
    return fx.Vector.from_elements([v[e] * rstd for e in range(8)], dtype=fx.Float32)


# ---------------------------------------------------------------------------
# Phase 0: plan_global_splits (prologue 1-wave ragged worklist builder)
# ---------------------------------------------------------------------------


@flyc.jit
def run_plan_global_splits(
    ctx,
    positions,
    global_work,
    plan_lds,
    rows: int,
    hkv: int,
    q_width: int = 1,
):
    """Prologue parallel minimax ragged worklist builder for global attention.

    Writes ``MAX_GLOBAL_WORK`` 8-word entries into ``global_work``:
    ``[seq, kvh, tok_start, tok_end, split_idx, row_splits, pair_base, valid]``
    where ``seq`` is ``row`` for ``q_width == 1`` and ``req`` (sharing KV across
    all ``q_width`` draft tokens) for ``q_width > 1``.
    - ``live_pairs == 0``: ``row_splits = -1, valid = 0`` for all workers.
    - ``0 < live_pairs <= active_workers``: each pair is capped at
      ``max_s = max(1, ceil(tok_len / MIN_TOKS_PER_SPLIT))``. When
      ``sum(max_s) <= active_workers``, each pair receives ``max_s`` splits and
      unused workers ``[sum(max_s) .. MAX_GLOBAL_WORK-1]`` get
      ``row_splits = -1, valid = 0`` for immediate exit; otherwise all
      ``active_workers`` slots are distributed via parallel binary search on the
      per-CTA token cap (minimizing ``max_p ceil(tok_len[p] / s[p])``) clamped
      to ``[1, max_s]`` with exact sum ``active_workers`` on contiguous slots.
    - ``live_pairs > active_workers``: ``row_splits = 0, valid = 0`` sentinel triggering
      1-split-per-pair strided fallback in ``attend_relbias_global``.
    """
    if ctx.worker == i32(0):
        tid = ctx.tid
        wave = _rfl(tid // i32(LANES))
        lane = tid % i32(LANES)
        active_workers = _rfl(
            (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
                ctx.workers, i32(MAX_GLOBAL_WORK)
            )
        )
        seqs = rows // q_width
        max_pairs = seqs * hkv

        if wave == i32(0):
            live_pairs = i32(0)
            total_toks = i32(0)
            total_capped = i32(0)
            max_tok_len = i32(0)
            for seq in range(i32(0), i32(seqs)):
                if fx.const_expr(q_width == 1):
                    pos = _rfl(positions.load(seq))
                else:
                    pos = i32(-1)
                    for qi in fx.range_constexpr(q_width):
                        p_q = _rfl(positions.load(seq * i32(q_width) + i32(qi)))
                        pos = (p_q > pos).select(p_q, pos)
                if pos >= i32(0):
                    tok_len = pos + i32(1)
                    pair_max = (tok_len + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                        MIN_TOKS_PER_SPLIT
                    )
                    pair_max = (pair_max > i32(1)).select(pair_max, i32(1))
                    max_tok_len = (tok_len > max_tok_len).select(tok_len, max_tok_len)
                    for kvh in range(i32(0), i32(hkv)):
                        if (live_pairs < active_workers) & (lane == i32(0)):
                            plan_lds[live_pairs] = seq
                            plan_lds[i32(MAX_GLOBAL_WORK) + live_pairs] = kvh
                            plan_lds[i32(2 * MAX_GLOBAL_WORK) + live_pairs] = tok_len
                        live_pairs = live_pairs + i32(1)
                        total_toks = total_toks + tok_len
                        total_capped = total_capped + pair_max
            if lane == i32(0):
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(0)] = live_pairs
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(1)] = total_capped
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(2)] = total_toks
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(3)] = max_tok_len
        fx.barrier()

        live_pairs = _rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(0)])
        total_capped = _rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(1)])
        total_toks = _rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(2)])
        max_tok_len = _rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(3)])
        fx.barrier()

        zeros4 = fx.Vector.from_elements(
            [i32(0), i32(0), i32(0), i32(0)], dtype=fx.Int32
        )
        empty_hi = fx.Vector.from_elements(
            [i32(0), i32(-1), i32(0), i32(0)], dtype=fx.Int32
        )
        if live_pairs == i32(0):
            off = tid * i32(GLOBAL_WORK_STRIDE)
            global_work.vstore(off, zeros4, 4)
            global_work.vstore(off + i32(4), empty_hi, 4)
        elif live_pairs > active_workers:
            off = tid * i32(GLOBAL_WORK_STRIDE)
            global_work.vstore(off, zeros4, 4)
            global_work.vstore(off + i32(4), zeros4, 4)
        else:
            is_live = tid < live_pairs
            my_tok = is_live.select(plan_lds[i32(2 * MAX_GLOBAL_WORK) + tid], i32(0))
            my_max_raw = (my_tok + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                MIN_TOKS_PER_SPLIT
            )
            my_max_s = is_live.select(
                (my_max_raw > i32(1)).select(my_max_raw, i32(1)), i32(0)
            )

            used_workers = (total_capped < active_workers).select(
                total_capped, active_workers
            )
            if total_capped <= active_workers:
                if is_live:
                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = my_max_s
                fx.barrier()
            elif live_pairs == active_workers:
                if is_live:
                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = i32(1)
                fx.barrier()
            else:
                avg_lo = (total_toks + active_workers - i32(1)) // active_workers
                lo_init = (avg_lo > i32(MIN_TOKS_PER_SPLIT)).select(
                    avg_lo, i32(MIN_TOKS_PER_SPLIT)
                )
                hi_init = (max_tok_len > lo_init).select(max_tok_len, lo_init)
                if fx.const_expr(max_pairs <= LANES):
                    if wave == i32(0):
                        lo = lo_init
                        hi = hi_init
                        # Fast-path uniform batches: check exact lower bound before binary search.
                        need0_raw = (my_tok + lo - i32(1)) // lo
                        need0 = (need0_raw > i32(1)).select(need0_raw, i32(1))
                        need0 = (need0 < my_max_s).select(need0, my_max_s)
                        need0 = is_live.select(need0, i32(0))
                        sum0 = _rfl(mem.wave_reduce(need0, lambda a, b: a + b))
                        if sum0 <= active_workers:
                            hi = lo
                        while lo < hi:
                            mid = (lo + hi) >> i32(1)
                            need_raw = (my_tok + mid - i32(1)) // mid
                            need = (need_raw > i32(1)).select(need_raw, i32(1))
                            need = (need < my_max_s).select(need, my_max_s)
                            need = is_live.select(need, i32(0))
                            need_sum = _rfl(mem.wave_reduce(need, lambda a, b: a + b))
                            if need_sum <= active_workers:
                                hi = mid
                            else:
                                lo = mid + i32(1)
                        opt_cap = lo
                        s_raw = (my_tok + opt_cap - i32(1)) // opt_cap
                        s_i = (s_raw > i32(1)).select(s_raw, i32(1))
                        s_i = (s_i < my_max_s).select(s_i, my_max_s)
                        s_i = is_live.select(s_i, i32(0))
                        sum_s = _rfl(mem.wave_reduce(s_i, lambda a, b: a + b))
                        if is_live:
                            plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = s_i
                        if lane == i32(0):
                            plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES)] = opt_cap
                            plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES + 1)] = sum_s
                    fx.barrier()
                    if tid == i32(0):
                        opt_cap = plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES)]
                        sum_s = plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES + 1)]
                        rem = active_workers - sum_s
                        if rem > i32(0):
                            prev_cap = opt_cap - i32(1)
                            for p in range(i32(0), live_pairs):
                                if rem > i32(0):
                                    tok_p = plan_lds[i32(2 * MAX_GLOBAL_WORK) + p]
                                    ms_p = (tok_p + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                                        MIN_TOKS_PER_SPLIT
                                    )
                                    ms_p = (ms_p > i32(1)).select(ms_p, i32(1))
                                    s_cur = plan_lds[i32(3 * MAX_GLOBAL_WORK) + p]
                                    np_raw = (tok_p + prev_cap - i32(1)) // prev_cap
                                    np_val = (np_raw > i32(1)).select(np_raw, i32(1))
                                    np_val = (np_val < ms_p).select(np_val, ms_p)
                                    delta = np_val - s_cur
                                    add = (delta < rem).select(delta, rem)
                                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + p] = s_cur + add
                                    rem = rem - add
                    fx.barrier()
                else:
                    lo = lo_init
                    hi = hi_init
                    while lo < hi:
                        mid = (lo + hi) >> i32(1)
                        need_raw = (my_tok + mid - i32(1)) // mid
                        need = (need_raw > i32(1)).select(need_raw, i32(1))
                        need = (need < my_max_s).select(need, my_max_s)
                        need = is_live.select(need, i32(0))
                        w_sum = _rfl(mem.wave_reduce(need, lambda a, b: a + b))
                        if lane == i32(0):
                            plan_lds[i32(3 * MAX_GLOBAL_WORK) + wave] = w_sum
                        fx.barrier()
                        need_sum = _rfl(
                            plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(0)]
                            + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(1)]
                            + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(2)]
                            + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(3)]
                        )
                        fx.barrier()
                        if need_sum <= active_workers:
                            hi = mid
                        else:
                            lo = mid + i32(1)
                    opt_cap = lo
                    s_raw = (my_tok + opt_cap - i32(1)) // opt_cap
                    s_i = (s_raw > i32(1)).select(s_raw, i32(1))
                    s_i = (s_i < my_max_s).select(s_i, my_max_s)
                    s_i = is_live.select(s_i, i32(0))
                    w_sum = _rfl(mem.wave_reduce(s_i, lambda a, b: a + b))
                    if lane == i32(0):
                        plan_lds[i32(3 * MAX_GLOBAL_WORK) + wave] = w_sum
                    fx.barrier()
                    sum_s = _rfl(
                        plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(0)]
                        + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(1)]
                        + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(2)]
                        + plan_lds[i32(3 * MAX_GLOBAL_WORK) + i32(3)]
                    )
                    fx.barrier()
                    if is_live:
                        plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = s_i
                    fx.barrier()
                    if tid == i32(0):
                        rem = active_workers - sum_s
                        if rem > i32(0):
                            prev_cap = opt_cap - i32(1)
                            for p in range(i32(0), live_pairs):
                                if rem > i32(0):
                                    tok_p = plan_lds[i32(2 * MAX_GLOBAL_WORK) + p]
                                    ms_p = (tok_p + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(
                                        MIN_TOKS_PER_SPLIT
                                    )
                                    ms_p = (ms_p > i32(1)).select(ms_p, i32(1))
                                    s_cur = plan_lds[i32(3 * MAX_GLOBAL_WORK) + p]
                                    np_raw = (tok_p + prev_cap - i32(1)) // prev_cap
                                    np_val = (np_raw > i32(1)).select(np_raw, i32(1))
                                    np_val = (np_val < ms_p).select(np_val, ms_p)
                                    delta = np_val - s_cur
                                    add = (delta < rem).select(delta, rem)
                                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + p] = s_cur + add
                                    rem = rem - add
                    fx.barrier()

            # Convert s_i[0..live_pairs-1] in place to exclusive prefix sums pair_base[0..live_pairs-1].
            if tid == i32(0):
                cursor = i32(0)
                for p in range(i32(0), live_pairs):
                    s_p = plan_lds[i32(3 * MAX_GLOBAL_WORK) + p]
                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + p] = cursor
                    cursor = cursor + s_p
            fx.barrier()

            # All 256 threads write global_work[tid] in parallel.
            off = tid * i32(GLOBAL_WORK_STRIDE)
            if tid < used_workers:
                lo_p = i32(0)
                hi_p = live_pairs - i32(1)
                while lo_p < hi_p:
                    mid_p = (lo_p + hi_p + i32(1)) >> i32(1)
                    if plan_lds[i32(3 * MAX_GLOBAL_WORK) + mid_p] <= tid:
                        lo_p = mid_p
                    else:
                        hi_p = mid_p - i32(1)
                p = lo_p
                pair_base = plan_lds[i32(3 * MAX_GLOBAL_WORK) + p]
                next_p = (p + i32(1) < live_pairs).select(
                    p + i32(1), live_pairs - i32(1)
                )
                next_base = (p + i32(1) < live_pairs).select(
                    plan_lds[i32(3 * MAX_GLOBAL_WORK) + next_p],
                    used_workers,
                )
                s_i = next_base - pair_base
                sp = tid - pair_base
                r = plan_lds[p]
                kvh = plan_lds[i32(MAX_GLOBAL_WORK) + p]
                tok_len = plan_lds[i32(2 * MAX_GLOBAL_WORK) + p]
                # Align interior split boundaries to 16-token KV pages so splits stay in the
                # double-buffered full-page loop without leading/trailing partial-page overhead.
                total_pages = (tok_len + i32(15)) // i32(16)
                base_pages = total_pages // s_i
                extra_pages = total_pages - base_pages * s_i
                is_extra = sp < extra_pages
                p_start = is_extra.select(
                    sp * (base_pages + i32(1)), extra_pages + sp * base_pages
                )
                p_cnt = is_extra.select(base_pages + i32(1), base_pages)
                t_start = p_start * i32(16)
                t_start = (t_start > tok_len).select(tok_len, t_start)
                t_end = (p_start + p_cnt) * i32(16)
                t_end = (t_end > tok_len).select(tok_len, t_end)
                w0 = fx.Vector.from_elements([r, kvh, t_start, t_end], dtype=fx.Int32)
                w1 = fx.Vector.from_elements(
                    [sp, s_i, pair_base, i32(1)], dtype=fx.Int32
                )
                global_work.vstore(off, w0, 4)
                global_work.vstore(off + i32(4), w1, 4)
            else:
                global_work.vstore(off, zeros4, 4)
                global_work.vstore(off + i32(4), empty_hi, 4)


@flyc.jit
def plan_global_splits(ctx, rt, pages, bufs, *, site, step):
    """Standalone prologue ``Phase`` building ``ink_global_work`` once per step."""
    run_plan_global_splits(
        ctx,
        bufs.ink_positions,
        bufs.ink_global_work,
        pages.ink_plan_lds,
        rt.ink_attn_rows,
        rt.ink_attn_hkv,
        rt.ink_attn_q,
    )
    fx.barrier()


def _readlane_u64(addr: fx.Int64, lane_idx: int) -> fx.Int64:
    """Broadcast lane ``lane_idx``'s 64-bit value to a wave-uniform SGPR pair."""
    lo = mem.readlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)), lane_idx)
    hi = mem.readlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)), lane_idx)
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _kv_layout_params(kvh, Hkv: int, page_tokens: int, kv_nhd: bool):
    """Return ``(kvh_off_bytes_i64, tok_stride_elems_int)`` for HND or NHD layout."""
    if kv_nhd:
        return fx.Int64(_rfl(kvh) * i32(HEAD_DIM * 2)), Hkv * HEAD_DIM
    return fx.Int64(_rfl(kvh) * i32(page_tokens * HEAD_DIM * 2)), HEAD_DIM


def _kv_slot_byte_offset(
    slot: fx.Int32, kvh: fx.Int32, Hkv: int, page_tokens: int, kv_nhd: bool
) -> fx.Int64:
    """64-bit byte offset of physical token ``slot``, head ``kvh``, dim ``0`` from ``kv_base``."""
    if kv_nhd or page_tokens == 1:
        return (fx.Int64(slot) * fx.Int64(Hkv) + fx.Int64(kvh)) * fx.Int64(HEAD_DIM * 2)
    phys_page = slot // i32(page_tokens)
    page_off = slot % i32(page_tokens)
    return fx.Int64(phys_page) * fx.Int64(Hkv * page_tokens * HEAD_DIM * 2) + fx.Int64(
        (kvh * i32(page_tokens) + page_off) * i32(HEAD_DIM * 2)
    )


def _kv_page_bases_from_slot(
    k_cache_base: fx.Int64,
    v_cache_base: fx.Int64,
    page_base_slot: fx.Int32,
    kvh_off_bytes: fx.Int64,
    Hkv: int,
    page_tokens: int,
    kv_nhd: bool,
):
    """Wave-uniform 64-bit K and V byte bases for ``[phys_page, kvh, 0, 0]`` (HND) or ``[page_base_slot, kvh, 0]`` (NHD)."""
    if kv_nhd:
        off = fx.Int64(page_base_slot) * fx.Int64(Hkv * HEAD_DIM * 2) + kvh_off_bytes
    else:
        phys_page = page_base_slot // i32(page_tokens)
        off = (
            fx.Int64(phys_page) * fx.Int64(Hkv * page_tokens * HEAD_DIM * 2)
            + kvh_off_bytes
        )
    return _u64(k_cache_base + off), _u64(v_cache_base + off)


def _kv_req_setup(
    kv_table,
    r2t_base: fx.Int64,
    f2s_base: fx.Int64,
    req: fx.Int32,
    *,
    requests: int,
    table_width: int,
    kv_direct: bool,
):
    """Return wave-uniform ``(row_base_u64, row_width_s32, f2s_base_u64)`` for request ``req``."""
    if kv_direct:
        req_pool_idx = _rfl(kv_table.load(req))
        req_pool_idx = (req_pool_idx < i32(0)).select(i32(0), req_pool_idx)
        row_width = _rfl(kv_table.load(i32(requests)))
        row_width = (row_width < i32(1)).select(i32(1), row_width)
        row_base = _u64(
            r2t_base + fx.Int64(req_pool_idx) * fx.Int64(row_width) * fx.Int64(4)
        )
        return row_base, row_width, f2s_base
    kv_table_base = _u64(kv_table.address(i32(0)))
    row_base = _u64(
        kv_table_base + fx.Int64(_rfl(req)) * fx.Int64(table_width) * fx.Int64(4)
    )
    return row_base, i32(table_width), f2s_base


@flyc.jit
def _translate_swa_slot(
    f2s_base: fx.Int64, full_slot: fx.Int32, uniform: bool
) -> fx.Int32:
    """Translate full physical token slot -> SWA physical token slot via int64 LUT ``f2s_base``.

    Returns ``0`` safely when ``f2s_base == 0``, ``full_slot < 0``, or the mapped value is ``< 0``.
    """
    slot = i32(0)
    if f2s_base != fx.Int64(0):
        full_ok = full_slot >= i32(0)
        safe_full = full_ok.select(full_slot, i32(0))
        swa_i64 = mem.load(f2s_base, safe_full, fx.Int64, 1, mem.CachePolicy.CACHED)
        slot = (full_ok & (swa_i64 >= fx.Int64(0))).select(swa_i64.to(fx.Int32), i32(0))
    if fx.const_expr(uniform):
        return _rfl(slot)
    return slot


@flyc.jit
def _translate_4_swa_slots(
    f2s_base: fx.Int64, f0: fx.Int32, f1: fx.Int32, f2: fx.Int32, f3: fx.Int32
):
    """Translate 4 wave-uniform full slots -> 4 SWA slots with parallel batched ``f2s`` loads."""
    s0, s1, s2, s3 = i32(0), i32(0), i32(0), i32(0)
    if f2s_base != fx.Int64(0):
        ok0, ok1, ok2, ok3 = f0 >= i32(0), f1 >= i32(0), f2 >= i32(0), f3 >= i32(0)
        r0 = mem.load(
            f2s_base, ok0.select(f0, i32(0)), fx.Int64, 1, mem.CachePolicy.CACHED
        )
        r1 = mem.load(
            f2s_base, ok1.select(f1, i32(0)), fx.Int64, 1, mem.CachePolicy.CACHED
        )
        r2 = mem.load(
            f2s_base, ok2.select(f2, i32(0)), fx.Int64, 1, mem.CachePolicy.CACHED
        )
        r3 = mem.load(
            f2s_base, ok3.select(f3, i32(0)), fx.Int64, 1, mem.CachePolicy.CACHED
        )
        fx.rocdl.sched_barrier(0)
        s0 = _rfl((ok0 & (r0 >= fx.Int64(0))).select(r0.to(fx.Int32), i32(0)))
        s1 = _rfl((ok1 & (r1 >= fx.Int64(0))).select(r1.to(fx.Int32), i32(0)))
        s2 = _rfl((ok2 & (r2 >= fx.Int64(0))).select(r2.to(fx.Int32), i32(0)))
        s3 = _rfl((ok3 & (r3 >= fx.Int64(0))).select(r3.to(fx.Int32), i32(0)))
    return s0, s1, s2, s3


def _load_table_entry_raw(
    row_base: fx.Int64, row_width: fx.Int32, idx: fx.Int32
) -> fx.Int32:
    """Issue a ``CACHED`` load of ``row_base[clamp(idx, 0, row_width - 1)]`` without draining ``vmcnt``."""
    safe = (idx < i32(0)).select(i32(0), idx)
    safe = (safe >= row_width).select(row_width - i32(1), safe)
    return mem.load(row_base, safe, fx.Int32, 1, mem.CachePolicy.CACHED)


def _resolve_page_base_slot_from_raw(
    raw_entry: fx.Int32,
    p_start: fx.Int32,
    f2s_base: fx.Int64,
    *,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
) -> fx.Int32:
    """Resolve raw table entry into wave-uniform ``page_base_slot = phys_page * page_tokens >= 0``."""
    val = _rfl(raw_entry)
    if kv_direct:
        if use_swa_lut:
            slot_rep = _translate_swa_slot(f2s_base, val, True)
        else:
            slot_rep = (val >= i32(0)).select(val, i32(0))
        base = slot_rep - _rfl(p_start)
        return (base < i32(0)).select(i32(0), base)
    phys_ok = val >= i32(0)
    phys = phys_ok.select(val, i32(0))
    if use_swa_lut:
        full_rep = phys_ok.select(phys * i32(page_tokens) + _rfl(p_start), i32(-1))
        slot_rep = _translate_swa_slot(f2s_base, full_rep, True)
        base = slot_rep - _rfl(p_start)
        return (base < i32(0)).select(i32(0), base)
    return phys * i32(page_tokens)


def _resolve_4_page_base_slots_from_raw(
    raw_entries,
    f2s_base: fx.Int64,
    *,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
):
    """Resolve 4 wave-uniform raw table entries (``p_start = 0``) into 4 ``page_base_slot``s."""
    v0, v1, v2, v3 = (
        _rfl(raw_entries[0]),
        _rfl(raw_entries[1]),
        _rfl(raw_entries[2]),
        _rfl(raw_entries[3]),
    )
    if kv_direct:
        if use_swa_lut:
            return list(_translate_4_swa_slots(f2s_base, v0, v1, v2, v3))
        return [(v >= i32(0)).select(v, i32(0)) for v in (v0, v1, v2, v3)]
    if use_swa_lut:
        fs = [
            (v >= i32(0)).select(v * i32(page_tokens), i32(-1))
            for v in (v0, v1, v2, v3)
        ]
        return list(_translate_4_swa_slots(f2s_base, fs[0], fs[1], fs[2], fs[3]))
    return [
        (v >= i32(0)).select(v, i32(0)) * i32(page_tokens) for v in (v0, v1, v2, v3)
    ]


def _lookup_page_base_slot(
    row_base: fx.Int64,
    row_width: fx.Int32,
    f2s_base: fx.Int64,
    lp: fx.Int32,
    p_start: fx.Int32,
    *,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
) -> fx.Int32:
    """Wave-uniform lookup of ``page_base_slot`` for logical page ``lp`` with live in-page start ``p_start``."""
    idx = (lp * i32(page_tokens) + p_start) if kv_direct else lp
    raw = _load_table_entry_raw(row_base, row_width, idx)
    return _resolve_page_base_slot_from_raw(
        raw,
        p_start,
        f2s_base,
        page_tokens=page_tokens,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
    )


def _lookup_token_slot_uniform(
    row_base: fx.Int64,
    row_width: fx.Int32,
    f2s_base: fx.Int64,
    tok_idx: fx.Int32,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
):
    """Wave-uniform lookup of physical token slot for logical token ``tok_idx``.

    Returns ``(safe_slot_s32, write_ok_bool)`` where ``write_ok`` requires ``slot > 0`` when ``use_swa_lut=True``.
    """
    t_clamped = (tok_idx < i32(0)).select(i32(0), tok_idx)
    if kv_direct:
        full_slot = _rfl(_load_table_entry_raw(row_base, row_width, t_clamped))
        if use_swa_lut:
            swa_slot = _translate_swa_slot(f2s_base, full_slot, True)
            return swa_slot, swa_slot > i32(0)
        valid = full_slot >= i32(0)
        return valid.select(full_slot, i32(0)), valid
    lp = t_clamped // i32(page_tokens)
    phys_page = _rfl(_load_table_entry_raw(row_base, row_width, lp))
    valid = phys_page >= i32(0)
    phys_safe = valid.select(phys_page, i32(0))
    page_off = _rfl(t_clamped % i32(page_tokens))
    full_slot = phys_safe * i32(page_tokens) + page_off
    if use_swa_lut:
        swa_slot = _translate_swa_slot(f2s_base, valid.select(full_slot, i32(-1)), True)
        return swa_slot, swa_slot > i32(0)
    return full_slot, valid


def _lookup_token_slot_lane(
    row_base: fx.Int64,
    row_width: fx.Int32,
    f2s_base: fx.Int64,
    tok_idx: fx.Int32,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
) -> fx.Int32:
    """Per-lane lookup of physical token slot (clamped ``>= 0``) for a wave-uniform request."""
    t_clamped = (tok_idx < i32(0)).select(i32(0), tok_idx)
    if kv_direct:
        full_slot = _load_table_entry_raw(row_base, row_width, t_clamped)
        if use_swa_lut:
            return _translate_swa_slot(f2s_base, full_slot, False)
        return (full_slot >= i32(0)).select(full_slot, i32(0))
    lp = t_clamped // i32(page_tokens)
    phys_page = _load_table_entry_raw(row_base, row_width, lp)
    valid = phys_page >= i32(0)
    phys_safe = valid.select(phys_page, i32(0))
    page_off = t_clamped % i32(page_tokens)
    full_slot = phys_safe * i32(page_tokens) + page_off
    if use_swa_lut:
        return _translate_swa_slot(f2s_base, valid.select(full_slot, i32(-1)), False)
    return full_slot


def _kv_token_addr_lane(
    kv_base: fx.Int64,
    kv_table,
    r2t_base: fx.Int64,
    f2s_base: fx.Int64,
    req: fx.Int32,
    kvh: fx.Int32,
    pos: fx.Int32,
    *,
    requests: int,
    Hkv: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
):
    """Per-lane 64-bit KV token byte address + write validity for ``parallel_kv16``."""
    t_clamped = (pos < i32(0)).select(i32(0), pos)
    if kv_direct:
        req_pool_idx = kv_table.load(req)
        req_pool_idx = (req_pool_idx < i32(0)).select(i32(0), req_pool_idx)
        row_width = _rfl(kv_table.load(i32(requests)))
        row_width = (row_width < i32(1)).select(i32(1), row_width)
        t_safe = (t_clamped >= row_width).select(row_width - i32(1), t_clamped)
        r2t_addr = r2t_base + (
            fx.Int64(req_pool_idx) * fx.Int64(row_width) + fx.Int64(t_safe)
        ) * fx.Int64(4)
        full_slot = mem.gather(r2t_addr, fx.Int32, 1)
        if use_swa_lut:
            slot = _translate_swa_slot(f2s_base, full_slot, False)
            write_ok = slot > i32(0)
        else:
            write_ok = full_slot >= i32(0)
            slot = write_ok.select(full_slot, i32(0))
    else:
        lp = t_clamped // i32(page_tokens)
        lp = (lp >= i32(table_width)).select(i32(table_width - 1), lp)
        phys_page = kv_table.load(req * i32(table_width) + lp)
        valid = phys_page >= i32(0)
        phys_safe = valid.select(phys_page, i32(0))
        page_off = t_clamped % i32(page_tokens)
        full_slot = phys_safe * i32(page_tokens) + page_off
        if use_swa_lut:
            slot = _translate_swa_slot(
                f2s_base, valid.select(full_slot, i32(-1)), False
            )
            write_ok = slot > i32(0)
        else:
            slot = full_slot
            write_ok = valid
    tok_addr = kv_base + _kv_slot_byte_offset(slot, kvh, Hkv, page_tokens, kv_nhd)
    return tok_addr, write_ok


def _gather_bf16_8(addr: fx.Int64, policy: mem.CachePolicy) -> fx.Vector:
    """Per-lane 64-bit global load of 8 consecutive BF16 elements (16 B) honoring ``CACHED`` vs ``AGENT``."""
    if policy == mem.CachePolicy.AGENT:
        p64 = fx.PointerType.get(
            fx.Int64.ir_type, address_space=fx.AddressSpace.Global, alignment=8
        )
        lo64 = fx.generic_load(
            fx.inttoptr(p64, addr),
            dtype=fx.Int64,
            memory_order=rtm.MONOTONIC,
            syncscope=rtm.AGENT,
        )
        hi64 = fx.generic_load(
            fx.inttoptr(p64, addr + fx.Int64(8)),
            dtype=fx.Int64,
            memory_order=rtm.MONOTONIC,
            syncscope=rtm.AGENT,
        )
        return fx.Vector.from_elements([lo64, hi64], dtype=fx.Int64).bitcast(
            fx.BFloat16
        )
    return fx.Vector(mem.gather(addr, fx.BFloat16, 8))


# ---------------------------------------------------------------------------
# Phase 1: attn_proj_prep
# ---------------------------------------------------------------------------


def _side_operands_resident(page, c_i32, per: int, t: int, rows: int, lane):
    """Read the 4 MFMA B-operand slices for token tile ``t`` at chunk ``c_i32`` from resident ``ink_attn_stage``."""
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
def _side_proj_slice_mfma_4w(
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
):
    """4-wave chunk-parallel 16x16x32 BF16 MFMA side projection reading resident X straight from ``page``.

    Wave ``w`` handles chunks ``w, w + 4, ... < per`` in parallel (0 global X loads), reduces across
    active waves in bank-conflict-free ``stage_f32`` (stride 9 f32 = 36 B), and writes 16B-aligned
    ``vstore4`` directly into ``ink_gemm_part`` (or ``side_lds`` when ``splits == 1``).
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
            b_ops = _side_operands_resident(page, c_i32, per, 0, rows, lane)
            for t in fx.range_constexpr(tiles):
                b_next = (
                    _side_operands_resident(page, c_i32, per, t + 1, rows, lane)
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
                            * i32(SIDE_MAX)
                            + s_base
                        )
                        gemm_part.vstore(at, s_acc[t], 4)
                    else:
                        for e in fx.range_constexpr(4):
                            side_lds[tok * i32(SIDE_MAX) + s_base + i32(e)] = s_acc[t][
                                e
                            ]
    else:
        fx.barrier()
        red_stride = (
            SIDE_MAX + 1
        )  # 9 f32 (36 B) -> 0 bank conflicts; max 36 * rows <= 128 * rows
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
                            * i32(SIDE_MAX)
                            + s_base
                        )
                        gemm_part.vstore(
                            at, fx.Vector.from_elements(vals, fx.Float32), 4
                        )
                    else:
                        for e in fx.range_constexpr(4):
                            side_lds[tok * i32(SIDE_MAX) + s_base + i32(e)] = vals[e]


@flyc.jit
def _side_proj_slice(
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
):
    """Compute partial dots for up to 8 side rows (``sink`` or ``k/v_sconv_dyn_proj``) over ``[k_lo, k_hi)``."""
    for s_pass in fx.range_constexpr(2):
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
                            * i32(SIDE_MAX)
                            + s_idx
                        )
                        gemm_part.store(at, total)
                    else:
                        side_lds[i32(b * SIDE_MAX) + s_idx] = total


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
):
    if fx.const_expr(from_part_single):
        return gemm_part.load(
            i32(side_part_off) + (b * i32(total_groups) + group) * i32(SIDE_MAX) + s_idx
        )
    if fx.const_expr(splits == 1):
        return side_lds[b * i32(SIDE_MAX) + s_idx]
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
):
    if fx.const_expr(from_part_single):
        row_stride = total_groups * HEAD_DIM
        ld = gemm_part.vload(b * i32(row_stride) + group * i32(HEAD_DIM) + d0, 2)
        return ld[0], ld[1]
    if fx.const_expr(splits == 1):
        off = b * i32(HEAD_DIM) + d0
        return stage_f32[off], stage_f32[off + i32(1)]
    row_stride = total_groups * HEAD_DIM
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
        off = b * i32(HEAD_DIM) + d8
        return fx.Vector.from_elements(
            [stage_f32[off + i32(e)] for e in range(8)], dtype=fx.Float32
        )
    row_stride = total_groups * HEAD_DIM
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
):
    """Wave-owned inline prep epilogue for one completed 128-row projection group."""
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    d0 = lane * i32(2)
    lane16 = lane < i32(16)
    d8 = lane16.select(lane * i32(8), i32(0))

    rows = rt.ink_attn_rows
    requests = rt.ink_attn_requests
    q_width = rt.ink_attn_q
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    Dkv = Hkv * HEAD_DIM
    sconv_slots = rt.ink_attn_sconv_slots
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    total_groups = 2 * Hkv + 2 * Hq + r_groups
    splits = 1 if from_part_single else rt.ink_attn_proj_splits
    side_part_off = splits * rows * total_groups * HEAD_DIM

    k_end = Hkv
    v_end = 2 * Hkv
    q_end = v_end + Hq
    r_end = q_end + r_groups

    layer_idx = site.position
    is_k = group < i32(k_end)
    is_v = (group >= i32(k_end)) & (group < i32(v_end))
    is_q = (group >= i32(v_end)) & (group < i32(q_end))
    is_r = (group >= i32(q_end)) & (group < i32(r_end))

    # Each wave owns requests req = wave, wave + 4, ... and steps q_width tokens sequentially
    # so ShortConv state updates stay causal and race-free even when q > 1.
    # For K/V when q_width == 1 and requests > WAVES, map all 16 rows in parallel across 16-lane
    # row-groups (tid // 16, tid % 16) so 100% of threads stay active instead of 25%.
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
    kv_hybrid_swa = bool(getattr(rt, "ink_attn_kv_hybrid_swa", False))
    use_swa_lut = bool(kv_hybrid_swa and (not is_global))
    r2t_base = (
        _u64(eng.state(rt, StateKind.KV_REQ_TO_TOKEN, 0)) if kv_direct else fx.Int64(0)
    )
    f2s_base = (
        _u64(eng.state(rt, StateKind.KV_FULL_TO_SWA, 0)) if use_swa_lut else fx.Int64(0)
    )
    parallel_kv16 = (q_width == 1) and (requests > WAVES)

    if fx.const_expr(q_width > 1):
        if is_k | is_v:
            for r_it in fx.range_constexpr(-(-requests // WAVES)):
                req = i32(r_it * WAVES) + wave
                if req < i32(requests):
                    slot = _rfl(bufs.ink_sconv_slot.load(req))
                    kv_row_base, kv_row_width, kv_f2s_base = _kv_req_setup(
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
                        )
                        for qi in range(q_width)
                    ]
                    if is_k:
                        k_sconv_w = _u64(
                            eng.weight(rt, WeightKind.K_SCONV_W, layer_idx)
                        )
                        k_sconv_st = _u64(
                            eng.state(rt, StateKind.K_SCONV_STATE, layer_idx)
                        )
                        k_win = (
                            _u64(eng.state(rt, StateKind.K_SCONV_WINDOW, layer_idx))
                            if k_win_base is None
                            else _u64(k_win_base)
                        )
                        req_win = (k_win != fx.Int64(0)).select(req, i32(-1))
                        k_cache_base = _u64(
                            eng.state(rt, StateKind.KV_K_CACHE, layer_idx)
                        )
                        kvh = group
                        c8 = kvh * i32(HEAD_DIM) + d8
                        if fx.const_expr(is_global):
                            dyn_vecs = [
                                (
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(0),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(1),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(2),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(3),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                )
                                for qi in range(q_width)
                            ]
                            y_vecs = sconv.dynamic_short_conv_verify_vec8(
                                x_vecs,
                                dyn_vecs,
                                k_sconv_st,
                                k_win,
                                slot,
                                req_win,
                                c8,
                                k_sconv_w,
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
                                k_sconv_st,
                                k_win,
                                slot,
                                req_win,
                                c8,
                                k_sconv_w,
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
                        for qi in fx.range_constexpr(q_width):
                            pos_q = pos_list[qi]
                            live_q = pos_q >= i32(0)
                            kc_vec = _l2_clip_row16_vec8(
                                y_vecs[qi], rt.ink_attn_qk_clip
                            )
                            slot_q, slot_ok = _lookup_token_slot_uniform(
                                kv_row_base,
                                kv_row_width,
                                kv_f2s_base,
                                pos_q,
                                rt.ink_attn_kv_page_tokens,
                                kv_direct,
                                use_swa_lut,
                            )
                            tok_addr = _u64(
                                k_cache_base
                                + _kv_slot_byte_offset(
                                    slot_q, kvh, Hkv, rt.ink_attn_kv_page_tokens, kv_nhd
                                )
                            )
                            if live_q & slot_ok & lane16:
                                mem.store(
                                    tok_addr,
                                    d8,
                                    kc_vec.to(fx.BFloat16),
                                    fx.BFloat16,
                                    8,
                                    mem.CachePolicy.AGENT,
                                )
                    else:
                        v_sconv_w = _u64(
                            eng.weight(rt, WeightKind.V_SCONV_W, layer_idx)
                        )
                        v_sconv_st = _u64(
                            eng.state(rt, StateKind.V_SCONV_STATE, layer_idx)
                        )
                        v_win = (
                            _u64(eng.state(rt, StateKind.V_SCONV_WINDOW, layer_idx))
                            if v_win_base is None
                            else _u64(v_win_base)
                        )
                        req_win = (v_win != fx.Int64(0)).select(req, i32(-1))
                        v_cache_base = _u64(
                            eng.state(rt, StateKind.KV_V_CACHE, layer_idx)
                        )
                        kvh = group - i32(k_end)
                        c8 = kvh * i32(HEAD_DIM) + d8
                        if fx.const_expr(is_global):
                            dyn_vecs = [
                                (
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(0),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(1),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(2),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                    _fold_side_val(
                                        bufs.ink_gemm_part,
                                        pages.ink_side_lds,
                                        req * i32(q_width) + i32(qi),
                                        group,
                                        i32(3),
                                        rows,
                                        total_groups,
                                        splits,
                                        side_part_off,
                                        from_part_single,
                                    ),
                                )
                                for qi in range(q_width)
                            ]
                            y_vecs = sconv.dynamic_short_conv_verify_vec8(
                                x_vecs,
                                dyn_vecs,
                                v_sconv_st,
                                v_win,
                                slot,
                                req_win,
                                c8,
                                v_sconv_w,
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
                                v_sconv_st,
                                v_win,
                                slot,
                                req_win,
                                c8,
                                v_sconv_w,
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
                        for qi in fx.range_constexpr(q_width):
                            pos_q = pos_list[qi]
                            live_q = pos_q >= i32(0)
                            vc_vec = _rms_norm_row16_vec8(y_vecs[qi], rt.ink_attn_eps)
                            slot_q, slot_ok = _lookup_token_slot_uniform(
                                kv_row_base,
                                kv_row_width,
                                kv_f2s_base,
                                pos_q,
                                rt.ink_attn_kv_page_tokens,
                                kv_direct,
                                use_swa_lut,
                            )
                            tok_addr = _u64(
                                v_cache_base
                                + _kv_slot_byte_offset(
                                    slot_q, kvh, Hkv, rt.ink_attn_kv_page_tokens, kv_nhd
                                )
                            )
                            if live_q & slot_ok & lane16:
                                mem.store(
                                    tok_addr,
                                    d8,
                                    vc_vec.to(fx.BFloat16),
                                    fx.BFloat16,
                                    8,
                                    mem.CachePolicy.AGENT,
                                )
        else:
            for b_it in fx.range_constexpr(-(-rows // WAVES)):
                b = i32(b_it * WAVES) + wave
                if b < i32(rows):
                    pos = _rfl(bufs.ink_positions.load(b))
                    live = pos >= i32(0)
                    if is_q:
                        q_clip_base = _u64(
                            eng.weight(rt, WeightKind.Q_CLIP_SCALE, layer_idx)
                        )
                        h = group - i32(v_end)
                        sc = fx.Vector(
                            mem.load(
                                q_clip_base, h * i32(HEAD_DIM) + d0, fx.BFloat16, 2
                            )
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
                        )
                        qc0, qc1 = _l2_clip_wave(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_qk_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
                                f32(1.0),
                            )
                            qc0, qc1 = qc0 * tau, qc1 * tau
                        bufs.ink_q.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([qc0, qc1], fx.Float32),
                            2,
                        )
                    elif is_r:
                        r_clip_base = _u64(
                            eng.weight(rt, WeightKind.R_CLIP_SCALE, layer_idx)
                        )
                        rg = group - i32(q_end)
                        sub_h = lane // i32(8)
                        d_in_h = (lane % i32(8)) * i32(2)
                        h = rg * i32(R_HEADS_PER_GROUP) + sub_h
                        h_ok = h < i32(Hq)
                        h_safe = h_ok.select(h, i32(0))
                        sc = fx.Vector(
                            mem.load(
                                r_clip_base,
                                h_safe * i32(D_REL) + d_in_h,
                                fx.BFloat16,
                                2,
                            )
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
                        )
                        rc0, rc1 = _l2_clip_group8(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_r_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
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
                        )
                        h = group - i32(r_end)
                        bufs.ink_gate.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([v0, v1], fx.Float32),
                            2,
                        )
        return

    if fx.const_expr(parallel_kv16):
        if is_k | is_v:
            r16 = ctx.tid // i32(16)
            l16 = ctx.tid % i32(16)
            d8_p = l16 * i32(8)
            sub_id = lane // i32(16)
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
                    k_sconv_w = _u64(eng.weight(rt, WeightKind.K_SCONV_W, layer_idx))
                    k_sconv_st = _u64(eng.state(rt, StateKind.K_SCONV_STATE, layer_idx))
                    k_cache_base = _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx))
                    kvh = group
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
                    )
                    tok_addr_p, slot_ok_p = _kv_token_addr_lane(
                        k_cache_base,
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
                        dyn0 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(0),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn1 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(1),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn2 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(2),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn3 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(3),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn_vec4 = fx.Vector.from_elements(
                            [dyn0, dyn1, dyn2, dyn3], dtype=fx.Float32
                        )
                        y_vec = sconv.dynamic_short_conv_vec8(
                            x_vec,
                            k_sconv_st,
                            slot_p,
                            c8,
                            k_sconv_w,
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
                            k_sconv_st,
                            slot_p,
                            c8,
                            k_sconv_w,
                            Dkv,
                            sconv_slots,
                            live_p,
                            state_elem=sc_state_elem,
                            weight_elem=sc_weight_elem,
                            time_first=sc_time_first,
                            slot_zero_guard=sc_slot_zero_guard,
                            track_slot=track_slot_p,
                        )
                    kc_bf16 = _l2_clip_row16_vec8(y_vec, rt.ink_attn_qk_clip).to(
                        fx.BFloat16
                    )
                    write_live = live_p & slot_ok_p
                    for sub in fx.range_constexpr(4):
                        sub_addr = _readlane_u64(tok_addr_p, sub * 16)
                        eff_d8 = (write_live & (sub_id == i32(sub))).select(
                            d8_p, i32(HEAD_DIM)
                        )
                        mem.store(
                            sub_addr,
                            eff_d8,
                            kc_bf16,
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                            extent=HEAD_DIM,
                        )
                else:
                    v_sconv_w = _u64(eng.weight(rt, WeightKind.V_SCONV_W, layer_idx))
                    v_sconv_st = _u64(eng.state(rt, StateKind.V_SCONV_STATE, layer_idx))
                    v_cache_base = _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx))
                    kvh = group - i32(k_end)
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
                    )
                    tok_addr_p, slot_ok_p = _kv_token_addr_lane(
                        v_cache_base,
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
                        dyn0 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(0),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn1 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(1),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn2 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(2),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn3 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            safe_req,
                            group,
                            i32(3),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn_vec4 = fx.Vector.from_elements(
                            [dyn0, dyn1, dyn2, dyn3], dtype=fx.Float32
                        )
                        y_vec = sconv.dynamic_short_conv_vec8(
                            x_vec,
                            v_sconv_st,
                            slot_p,
                            c8,
                            v_sconv_w,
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
                            v_sconv_st,
                            slot_p,
                            c8,
                            v_sconv_w,
                            Dkv,
                            sconv_slots,
                            live_p,
                            state_elem=sc_state_elem,
                            weight_elem=sc_weight_elem,
                            time_first=sc_time_first,
                            slot_zero_guard=sc_slot_zero_guard,
                            track_slot=track_slot_p,
                        )
                    vc_bf16 = _rms_norm_row16_vec8(y_vec, rt.ink_attn_eps).to(
                        fx.BFloat16
                    )
                    write_live = live_p & slot_ok_p
                    for sub in fx.range_constexpr(4):
                        sub_addr = _readlane_u64(tok_addr_p, sub * 16)
                        eff_d8 = (write_live & (sub_id == i32(sub))).select(
                            d8_p, i32(HEAD_DIM)
                        )
                        mem.store(
                            sub_addr,
                            eff_d8,
                            vc_bf16,
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                            extent=HEAD_DIM,
                        )
        else:
            for r_it in fx.range_constexpr(-(-requests // WAVES)):
                req = i32(r_it * WAVES) + wave
                if req < i32(requests):
                    b = req
                    pos = _rfl(bufs.ink_positions.load(b))
                    live = pos >= i32(0)
                    if is_q:
                        q_clip_base = _u64(
                            eng.weight(rt, WeightKind.Q_CLIP_SCALE, layer_idx)
                        )
                        h = group - i32(v_end)
                        sc = fx.Vector(
                            mem.load(
                                q_clip_base, h * i32(HEAD_DIM) + d0, fx.BFloat16, 2
                            )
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
                        )
                        qc0, qc1 = _l2_clip_wave(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_qk_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
                                f32(1.0),
                            )
                            qc0, qc1 = qc0 * tau, qc1 * tau
                        bufs.ink_q.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([qc0, qc1], fx.Float32),
                            2,
                        )
                    elif is_r:
                        r_clip_base = _u64(
                            eng.weight(rt, WeightKind.R_CLIP_SCALE, layer_idx)
                        )
                        rg = group - i32(q_end)
                        sub_h = lane // i32(8)
                        d_in_h = (lane % i32(8)) * i32(2)
                        h = rg * i32(R_HEADS_PER_GROUP) + sub_h
                        h_ok = h < i32(Hq)
                        h_safe = h_ok.select(h, i32(0))
                        sc = fx.Vector(
                            mem.load(
                                r_clip_base,
                                h_safe * i32(D_REL) + d_in_h,
                                fx.BFloat16,
                                2,
                            )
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
                        )
                        rc0, rc1 = _l2_clip_group8(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_r_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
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
                        )
                        h = group - i32(r_end)
                        bufs.ink_gate.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([v0, v1], fx.Float32),
                            2,
                        )
        return

    for r_it in fx.range_constexpr(-(-requests // WAVES)):
        req = i32(r_it * WAVES) + wave
        if req < i32(requests):
            slot = _rfl(bufs.ink_sconv_slot.load(req))
            track_slot = _rfl(bufs.ink_sconv_track_slot.load(req)) if sc_track else None
            kv_row_base, kv_row_width, kv_f2s_base = _kv_req_setup(
                bufs.ink_kv_table,
                r2t_base,
                f2s_base,
                req,
                requests=requests,
                table_width=rt.ink_attn_kv_table_width,
                kv_direct=kv_direct,
            )
            for qi in fx.range_constexpr(q_width):
                b = req * i32(q_width) + i32(qi)
                pos = _rfl(bufs.ink_positions.load(b))
                live = pos >= i32(0)

                if is_k:
                    k_sconv_w = _u64(eng.weight(rt, WeightKind.K_SCONV_W, layer_idx))
                    k_sconv_st = _u64(eng.state(rt, StateKind.K_SCONV_STATE, layer_idx))
                    k_cache_base = _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx))
                    kvh = group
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
                    )
                    tok_slot, slot_ok = _lookup_token_slot_uniform(
                        kv_row_base,
                        kv_row_width,
                        kv_f2s_base,
                        pos,
                        rt.ink_attn_kv_page_tokens,
                        kv_direct,
                        use_swa_lut,
                    )
                    tok_addr = _u64(
                        k_cache_base
                        + _kv_slot_byte_offset(
                            tok_slot, kvh, Hkv, rt.ink_attn_kv_page_tokens, kv_nhd
                        )
                    )
                    if fx.const_expr(is_global):
                        dyn0 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(0),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn1 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(1),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn2 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(2),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn3 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(3),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn_vec4 = fx.Vector.from_elements(
                            [dyn0, dyn1, dyn2, dyn3], dtype=fx.Float32
                        )
                        y_vec = sconv.dynamic_short_conv_vec8(
                            x_vec,
                            k_sconv_st,
                            slot,
                            c8,
                            k_sconv_w,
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
                            k_sconv_st,
                            slot,
                            c8,
                            k_sconv_w,
                            Dkv,
                            sconv_slots,
                            lane_active,
                            state_elem=sc_state_elem,
                            weight_elem=sc_weight_elem,
                            time_first=sc_time_first,
                            slot_zero_guard=sc_slot_zero_guard,
                            track_slot=track_slot,
                        )
                    kc_vec = _l2_clip_row16_vec8(y_vec, rt.ink_attn_qk_clip)
                    if live & slot_ok & lane16:
                        mem.store(
                            tok_addr,
                            d8,
                            kc_vec.to(fx.BFloat16),
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                        )
                elif is_v:
                    v_sconv_w = _u64(eng.weight(rt, WeightKind.V_SCONV_W, layer_idx))
                    v_sconv_st = _u64(eng.state(rt, StateKind.V_SCONV_STATE, layer_idx))
                    v_cache_base = _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx))
                    kvh = group - i32(k_end)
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
                    )
                    tok_slot, slot_ok = _lookup_token_slot_uniform(
                        kv_row_base,
                        kv_row_width,
                        kv_f2s_base,
                        pos,
                        rt.ink_attn_kv_page_tokens,
                        kv_direct,
                        use_swa_lut,
                    )
                    tok_addr = _u64(
                        v_cache_base
                        + _kv_slot_byte_offset(
                            tok_slot, kvh, Hkv, rt.ink_attn_kv_page_tokens, kv_nhd
                        )
                    )
                    if fx.const_expr(is_global):
                        dyn0 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(0),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn1 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(1),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn2 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(2),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn3 = _fold_side_val(
                            bufs.ink_gemm_part,
                            pages.ink_side_lds,
                            b,
                            group,
                            i32(3),
                            rows,
                            total_groups,
                            splits,
                            side_part_off,
                            from_part_single,
                        )
                        dyn_vec4 = fx.Vector.from_elements(
                            [dyn0, dyn1, dyn2, dyn3], dtype=fx.Float32
                        )
                        y_vec = sconv.dynamic_short_conv_vec8(
                            x_vec,
                            v_sconv_st,
                            slot,
                            c8,
                            v_sconv_w,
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
                            v_sconv_st,
                            slot,
                            c8,
                            v_sconv_w,
                            Dkv,
                            sconv_slots,
                            lane_active,
                            state_elem=sc_state_elem,
                            weight_elem=sc_weight_elem,
                            time_first=sc_time_first,
                            slot_zero_guard=sc_slot_zero_guard,
                            track_slot=track_slot,
                        )
                    vc_vec = _rms_norm_row16_vec8(y_vec, rt.ink_attn_eps)
                    if live & slot_ok & lane16:
                        mem.store(
                            tok_addr,
                            d8,
                            vc_vec.to(fx.BFloat16),
                            fx.BFloat16,
                            8,
                            mem.CachePolicy.AGENT,
                        )
                else:
                    if is_q:
                        q_clip_base = _u64(
                            eng.weight(rt, WeightKind.Q_CLIP_SCALE, layer_idx)
                        )
                        h = group - i32(v_end)
                        sc = fx.Vector(
                            mem.load(
                                q_clip_base, h * i32(HEAD_DIM) + d0, fx.BFloat16, 2
                            )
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
                        )
                        qc0, qc1 = _l2_clip_wave(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_qk_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
                                f32(1.0),
                            )
                            qc0, qc1 = qc0 * tau, qc1 * tau
                        bufs.ink_q.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([qc0, qc1], fx.Float32),
                            2,
                        )
                    elif is_r:
                        r_clip_base = _u64(
                            eng.weight(rt, WeightKind.R_CLIP_SCALE, layer_idx)
                        )
                        rg = group - i32(q_end)
                        sub_h = lane // i32(8)
                        d_in_h = (lane % i32(8)) * i32(2)
                        h = rg * i32(R_HEADS_PER_GROUP) + sub_h
                        h_ok = h < i32(Hq)
                        h_safe = h_ok.select(h, i32(0))
                        sc = fx.Vector(
                            mem.load(
                                r_clip_base,
                                h_safe * i32(D_REL) + d_in_h,
                                fx.BFloat16,
                                2,
                            )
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
                        )
                        rc0, rc1 = _l2_clip_group8(
                            v0 * sc[0], v1 * sc[1], rt.ink_attn_r_clip
                        )
                        if fx.const_expr(is_global):
                            tau = live.select(
                                _log_scale_tau(
                                    pos, rt.ink_attn_log_alpha, rt.ink_attn_log_nfloor
                                ),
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
                        )
                        h = group - i32(r_end)
                        bufs.ink_gate.vstore(
                            (b * i32(Hq) + h) * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([v0, v1], fx.Float32),
                            2,
                        )


# ---------------------------------------------------------------------------
# Phase 1 GEMV fast path (rows <= GEMV_MAX_BATCH): wave-owned contiguous BF16
# ---------------------------------------------------------------------------


class _NTBF16Codec(gemv.Codec):
    """BF16 ``gemv.Codec`` streaming weights with ``CachePolicy.NT`` to avoid L2/L1 thrashing."""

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


PROJ_GEMV_USE_NT = True
PROJ_GEMV_LOCAL_XCD = False
WO_GEMV_USE_NT = False


def _bf16_raw_to_pairs(raw):
    """Unpack an 8-element BF16 vector (16 bytes) into 4 packed ``vec2<bf16>`` pairs for ``v_dot2``."""
    words = fx.Vector(raw).bitcast(fx.Int32)
    return [
        fx.Vector.from_elements([words[i]], fx.Int32).bitcast(fx.BFloat16)
        for i in range(4)
    ]


def _finish_pending_split_lds(pending: gemv.Pending, page, x_offsets):
    """Finish a 2-row ``gemv.Pending`` one row at a time so ``row0`` dots overlap ``row1`` HBM loads."""
    out = []
    for reader in pending.readers:
        acc = [f32(0.0) for _ in x_offsets]
        vec = reader.codec.vec
        for i, kk in enumerate(reader.ks):
            w = reader.pairs(i)
            for j, xo in enumerate(x_offsets):
                xs = gemv._page_pairs(page, xo + kk, vec)
                acc[j] = reader.add(acc[j], i, w, xs)
        out.append([mem.wave_sum(a) for a in acc])
    return out


def _finish_pending_split_regx(pending: gemv.Pending, x_pairs):
    """Finish a 2-row ``gemv.Pending`` against register-resident ``x_pairs[chunk][pair]`` (``rows == 1``, zero LDS)."""
    out = []
    for reader in pending.readers:
        acc = f32(0.0)
        for i in range(len(reader.ks)):
            w = reader.pairs(i)
            xs = x_pairs[i]
            part = f32(0.0)
            for e in range(4):
                part = _dot2_bf16(w[e], xs[e], part)
            acc = acc + part
        out.append([mem.wave_sum(acc)])
    return out


def _load_reg_x_proj(lane, x_base, H: int):
    """Load one wave's ``H // 512`` contiguous 16B chunks of ``x`` directly into VGPRs (``AGENT`` coherent)."""
    chunks = H // (LANES * 8)
    raw = [
        mem.load(
            x_base,
            i32(c * LANES * 8) + lane * i32(8),
            fx.BFloat16,
            8,
            mem.CachePolicy.AGENT,
        )
        for c in range(chunks)
    ]
    fx.rocdl.sched_barrier(0)
    return raw


def _stage_x_load(tid, x_base, count: int):
    """Issue coherent ``AGENT`` 16-byte activation loads for ``gemv.stage_write``."""
    loads = []
    for it in range(-(-count // (mem.VEC * THREADS))):
        idx = i32(it * mem.VEC * THREADS) + tid * i32(mem.VEC)
        loads.append(
            fx.Vector(
                mem.load(
                    x_base,
                    (idx < i32(count)).select(idx, i32(0)),
                    fx.BFloat16,
                    mem.VEC,
                    mem.CachePolicy.AGENT,
                )
            )
        )
    # Prevent the machine scheduler from sinking activation loads below weight loads.
    fx.rocdl.sched_barrier(0)
    return loads


def _proj_gemv_layout(Hq: int, Hkv: int, is_global: bool):
    """Compile-time CTA unit boundaries for wave-owned ``attn_proj_prep`` GEMV (8 rows/CTA = 2 rows/wave)."""
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    total_groups = 2 * Hkv + 2 * Hq + r_groups
    k_ctas = PROJ_GEMV_CTAS_PER_128 + (1 if is_global else 0)
    v_ctas = PROJ_GEMV_CTAS_PER_128 + (1 if is_global else 0)
    q_ctas = PROJ_GEMV_CTAS_PER_128
    g_ctas = PROJ_GEMV_CTAS_PER_128
    r_last_rows = Hq * D_REL - (r_groups - 1) * HEAD_DIM
    r_last_ctas = r_last_rows // PROJ_GEMV_ROWS_PER_CTA
    r_full_ctas = (r_groups - 1) * (PROJ_GEMV_CTAS_PER_128 + 1)
    u_k_end = Hkv * k_ctas
    u_v_end = u_k_end + Hkv * v_ctas
    u_q_end = u_v_end + Hq * q_ctas
    u_r_end = u_q_end + r_full_ctas + (r_last_ctas + 1)
    total_units = u_r_end + Hq * g_ctas
    return (
        r_groups,
        total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        g_ctas,
        r_last_ctas,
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


def _proj_gemv_decode(unit, wave, H: int, Hq: int, Hkv: int, is_global: bool, bases):
    """Decode one CTA-uniform GEMV unit into wave-uniform matrix/row addresses and epilogue metadata."""
    (
        r_groups,
        _total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        g_ctas,
        r_last_ctas,
        r_full_ctas,
        u_k_end,
        u_v_end,
        u_q_end,
        u_r_end,
        _total_units,
    ) = _proj_gemv_layout(Hq, Hkv, is_global)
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

    u = _rfl(unit)
    k_end = Hkv
    v_end = 2 * Hkv
    q_end = v_end + Hq
    r_end = q_end + r_groups

    is_k = u < i32(u_k_end)
    is_v = (u >= i32(u_k_end)) & (u < i32(u_v_end))
    is_q = (u >= i32(u_v_end)) & (u < i32(u_q_end))
    is_r = (u >= i32(u_q_end)) & (u < i32(u_r_end))
    is_gate = u >= i32(u_r_end)

    k_h = u // i32(k_ctas)
    k_sub = u % i32(k_ctas)
    uv = u - i32(u_k_end)
    v_h = uv // i32(v_ctas)
    v_sub = uv % i32(v_ctas)
    uq = u - i32(u_v_end)
    q_h = uq // i32(q_ctas)
    q_sub = uq % i32(q_ctas)
    ur = u - i32(u_q_end)
    if r_groups > 1:
        in_full_r = ur < i32(r_full_ctas)
        rg = in_full_r.select(ur // i32(PROJ_GEMV_CTAS_PER_128 + 1), i32(r_groups - 1))
        r_sub = in_full_r.select(
            ur % i32(PROJ_GEMV_CTAS_PER_128 + 1), ur - i32(r_full_ctas)
        )
        is_sink = is_r & in_full_r.select(
            r_sub == i32(PROJ_GEMV_CTAS_PER_128), r_sub == i32(r_last_ctas)
        )
        r_arr = in_full_r.select(i32(PROJ_GEMV_CTAS_PER_128 + 1), i32(r_last_ctas + 1))
    else:
        rg = i32(0)
        r_sub = ur
        is_sink = is_r & (r_sub == i32(r_last_ctas))
        r_arr = i32(r_last_ctas + 1)
    ug = u - i32(u_r_end)
    g_h = ug // i32(g_ctas)
    g_sub = ug % i32(g_ctas)

    group = is_k.select(
        k_h,
        is_v.select(
            i32(k_end) + v_h,
            is_q.select(
                i32(v_end) + q_h, is_r.select(i32(q_end) + rg, i32(r_end) + g_h)
            ),
        ),
    )
    sub = is_k.select(
        k_sub, is_v.select(v_sub, is_q.select(q_sub, is_r.select(r_sub, g_sub)))
    )
    arrivals = is_k.select(
        i32(k_ctas),
        is_v.select(
            i32(v_ctas), is_q.select(i32(q_ctas), is_r.select(r_arr, i32(g_ctas)))
        ),
    )

    head_idx = is_k.select(
        k_h, is_v.select(v_h, is_q.select(q_h, is_r.select(rg, g_h)))
    )
    norm_r0 = (
        head_idx * i32(HEAD_DIM)
        + sub * i32(PROJ_GEMV_ROWS_PER_CTA)
        + wave * i32(PROJ_GEMV_ROWS_PER_WAVE)
    )
    norm_r1 = norm_r0 + i32(1)

    sh0 = rg * i32(R_HEADS_PER_GROUP) + wave * i32(PROJ_GEMV_ROWS_PER_WAVE)
    sh1 = sh0 + i32(1)
    sink_r0 = (sh0 < i32(Hq)).select(sh0, i32(Hq - 1))
    sink_r1 = (sh1 < i32(Hq)).select(sh1, i32(Hq - 1))

    if is_global:
        is_k_dyn = is_k & (k_sub == i32(PROJ_GEMV_CTAS_PER_128))
        is_v_dyn = is_v & (v_sub == i32(PROJ_GEMV_CTAS_PER_128))
        is_dyn = is_k_dyn | is_v_dyn
        dyn_r = is_k_dyn.select(k_h, v_h) * i32(4) + wave
        x_kind = is_k.select(i32(1), is_v.select(i32(2), i32(0)))
        w_base = is_k_dyn.select(
            k_dyn_base,
            is_v_dyn.select(
                v_dyn_base,
                is_k.select(
                    wk_base,
                    is_v.select(
                        wv_base,
                        is_q.select(
                            wq_base,
                            is_sink.select(
                                wsink_base, is_r.select(wr_base, wgate_base)
                            ),
                        ),
                    ),
                ),
            ),
        )
        r0 = is_dyn.select(dyn_r, is_sink.select(sink_r0, norm_r0))
        r1 = is_dyn.select(dyn_r, is_sink.select(sink_r1, norm_r1))
    else:
        is_dyn = i32(0) != i32(0)
        x_kind = i32(0)
        w_base = is_k.select(
            wk_base,
            is_v.select(
                wv_base,
                is_q.select(
                    wq_base,
                    is_sink.select(wsink_base, is_r.select(wr_base, wgate_base)),
                ),
            ),
        )
        r0 = is_sink.select(sink_r0, norm_r0)
        r1 = is_sink.select(sink_r1, norm_r1)

    w_base = _u64(w_base)
    row_bytes = H * 2
    row0_base = _u64(w_base + fx.Int64(r0) * fx.Int64(row_bytes))
    row1_base = _u64(w_base + fx.Int64(r1) * fx.Int64(row_bytes))
    return (
        group,
        sub,
        arrivals,
        is_gate,
        is_sink,
        is_dyn,
        x_kind,
        row0_base,
        row1_base,
        sh0,
        sh1,
        g_h,
    )


def preload_attn_proj_first_row(ctx, rt, *, site, is_global: bool) -> gemv.Pending:
    """Issue this CTA's first ``attn_proj_prep`` GEMV unit weight loads (2 contiguous BF16 rows/wave).

    Intended for complementary-CU overlap in ``model.py`` (e.g. issuing on ``ctx.xcd_worker >= NA``
    while ``ar_pre`` runs on ``0..NA-1``) and passed into ``attn_proj_prep_local`` /
    ``attn_proj_prep_global`` via ``preloaded=...``.
    """
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    total_units = _proj_gemv_layout(Hq, Hkv, is_global)[-1]
    wid = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    live = wid < i32(total_units)
    safe_u = live.select(wid, i32(0))
    safe_lane = live.select(lane, i32(0))
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, _, row0_base, row1_base, _, _, _ = _proj_gemv_decode(
        safe_u, wave, H, Hq, Hkv, is_global, bases
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    return gemv.issue(
        safe_lane,
        [gemv.Row(row0_base, None, codec), gemv.Row(row1_base, None, codec)],
        H,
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
    is_global: bool,
    rows: int,
    H: int,
    Hq: int,
    total_groups: int,
    x_pairs=None,
):
    """Finish ``gemv.Pending``, store wave outputs, arrive on ``ink_gemm_cnt``, and run inline prep epilogue."""
    if fx.const_expr(x_pairs is not None):
        acc = _finish_pending_split_regx(pending, x_pairs)
    else:
        x_offsets = [i32(b * H) for b in range(rows)]
        acc = _finish_pending_split_lds(pending, pages.ink_attn_stage, x_offsets)
    side_part_off = rows * total_groups * HEAD_DIM
    local_r0 = sub * i32(PROJ_GEMV_ROWS_PER_CTA) + wave * i32(PROJ_GEMV_ROWS_PER_WAVE)

    if lane == i32(0):
        if is_gate:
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
                bufs.ink_gemm_part.vstore(
                    at,
                    fx.Vector.from_elements([acc[0][b], acc[1][b]], fx.Float32),
                    2,
                )

    cnt_stride = 4 if total_groups * 4 <= max(total_groups, H // ROWS) else 1
    cnt_idx = group * i32(cnt_stride)

    if is_gate:
        if fx.const_expr(rt.ink_attn_signal_iod):
            seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx)
            if seen == arrivals - i32(1):
                if ctx.tid == i32(0):
                    bufs.ink_gemm_cnt.store(cnt_idx, i32(0))
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    total_groups * 4,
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
            if fx.const_expr(rt.ink_attn_signal_iod):
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    total_groups * 4,
                    group * i32(4),
                    iod_tag,
                    ctx.tid,
                )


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
    """Wave-owned contiguous-row BF16 GEMV for ``attn_proj_prep`` at ``rows <= GEMV_MAX_BATCH``.

    At ``rows == 1`` with ``H % 512 == 0`` and ``H <= 4608``, keeps ``x`` directly in VGPRs
    (zero LDS staging, zero workgroup barrier) with ``AGENT``-coherent loads and overlaps
    ``row0`` dots with ``row1`` HBM weight loads; for ``rows = 2..4`` stages ``rows * H`` BF16
    once into ``ink_attn_stage``. Writes ``gate``/``sink`` directly with zero Split-K partials,
    and hands completed 128-row ``K/V/Q/R`` groups (1 single L2-hot slab in ``ink_gemm_part``)
    straight to ``_prep_group_epilogue``.
    """
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    layout = _proj_gemv_layout(Hq, Hkv, is_global)
    total_groups = layout[1]
    total_units = layout[-1]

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
    use_regx = (rows == 1) and (H % (LANES * 8) == 0) and (H <= 4608)
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * HEAD_DIM,), (1,)))

    if fx.const_expr(preloaded is None):
        if fx.const_expr(use_regx):
            for unit in range(wid, i32(total_units), ctx.workers):
                (
                    group,
                    sub,
                    arrivals,
                    is_gate,
                    is_sink,
                    is_dyn,
                    x_kind,
                    row0_base,
                    row1_base,
                    sh0,
                    sh1,
                    g_h,
                ) = _proj_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases)
                x_base = (
                    _u64(
                        (x_kind == i32(1)).select(
                            xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                        )
                    )
                    if is_global
                    else xq_base
                )
                x_raw = _load_reg_x_proj(lane, x_base, H)
                pending = gemv.issue(
                    lane,
                    [
                        gemv.Row(row0_base, None, codec),
                        gemv.Row(row1_base, None, codec),
                    ],
                    H,
                )
                x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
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
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    total_groups=total_groups,
                    x_pairs=x_pairs,
                )
        else:
            staged_kind = i32(-1)
            for unit in range(wid, i32(total_units), ctx.workers):
                (
                    group,
                    sub,
                    arrivals,
                    is_gate,
                    is_sink,
                    is_dyn,
                    x_kind,
                    row0_base,
                    row1_base,
                    sh0,
                    sh1,
                    g_h,
                ) = _proj_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases)
                if x_kind != staged_kind:
                    if staged_kind >= i32(0):
                        fx.barrier()
                    x_base = (
                        _u64(
                            (x_kind == i32(1)).select(
                                xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                            )
                        )
                        if is_global
                        else xq_base
                    )
                    x_loads = _stage_x_load(ctx.tid, x_base, stage_count)
                    pending = gemv.issue(
                        lane,
                        [
                            gemv.Row(row0_base, None, codec),
                            gemv.Row(row1_base, None, codec),
                        ],
                        H,
                    )
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    staged_kind = x_kind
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                    )
                else:
                    pending = gemv.issue(
                        lane,
                        [
                            gemv.Row(row0_base, None, codec),
                            gemv.Row(row1_base, None, codec),
                        ],
                        H,
                    )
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                    )
        return

    start = (
        wid + ctx.workers
    )  # ahead of the first unit: avoids MLIR block-merging into an irreducible loop
    if wid < i32(total_units):
        (
            group,
            sub,
            arrivals,
            is_gate,
            is_sink,
            is_dyn,
            x_kind,
            row0_base,
            row1_base,
            sh0,
            sh1,
            g_h,
        ) = _proj_gemv_decode(wid, wave, H, Hq, Hkv, is_global, bases)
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
            x_raw = _load_reg_x_proj(lane, x_base, H)
            if fx.const_expr(preloaded_from <= 0):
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
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    total_groups=total_groups,
                    x_pairs=[_bf16_raw_to_pairs(r) for r in x_raw],
                )
            else:
                if wid >= i32(preloaded_from):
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                        x_pairs=[_bf16_raw_to_pairs(r) for r in x_raw],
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
                        gemv.issue(
                            lane,
                            [
                                gemv.Row(row0_base, None, codec),
                                gemv.Row(row1_base, None, codec),
                            ],
                            H,
                        ),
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                        x_pairs=[_bf16_raw_to_pairs(r) for r in x_raw],
                    )

            x_pairs_loop = [_bf16_raw_to_pairs(r) for r in x_raw]
            for unit in range(start, i32(total_units), ctx.workers):
                (
                    group,
                    sub,
                    arrivals,
                    is_gate,
                    is_sink,
                    is_dyn,
                    x_kind_u,
                    row0_base,
                    row1_base,
                    sh0,
                    sh1,
                    g_h,
                ) = _proj_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases)
                if fx.const_expr(is_global):
                    x_base_u = _u64(
                        (x_kind_u == i32(1)).select(
                            xk_base, (x_kind_u == i32(2)).select(xv_base, xq_base)
                        )
                    )
                    x_raw_u = _load_reg_x_proj(lane, x_base_u, H)
                    _retire_proj_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        gemv.issue(
                            lane,
                            [
                                gemv.Row(row0_base, None, codec),
                                gemv.Row(row1_base, None, codec),
                            ],
                            H,
                        ),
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                        x_pairs=[_bf16_raw_to_pairs(r) for r in x_raw_u],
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
                        gemv.issue(
                            lane,
                            [
                                gemv.Row(row0_base, None, codec),
                                gemv.Row(row1_base, None, codec),
                            ],
                            H,
                        ),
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                        x_pairs=x_pairs_loop,
                    )
        else:
            # Issue activation staging loads first so vmcnt does not stall on the weight loads.
            x_loads = _stage_x_load(ctx.tid, x_base, stage_count)
            if fx.const_expr(preloaded_from <= 0):
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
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
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    total_groups=total_groups,
                )
            else:
                if wid >= i32(preloaded_from):
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                    )
                else:
                    pending_lds = gemv.issue(
                        lane,
                        [
                            gemv.Row(row0_base, None, codec),
                            gemv.Row(row1_base, None, codec),
                        ],
                        H,
                    )
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _retire_proj_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        pending_lds,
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
                    )

            staged_kind_pre = x_kind
            for unit in range(start, i32(total_units), ctx.workers):
                (
                    group,
                    sub,
                    arrivals,
                    is_gate,
                    is_sink,
                    is_dyn,
                    x_kind,
                    row0_base,
                    row1_base,
                    sh0,
                    sh1,
                    g_h,
                ) = _proj_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases)
                if fx.const_expr(is_global):
                    if x_kind != staged_kind_pre:
                        fx.barrier()
                        x_base_u = _u64(
                            (x_kind == i32(1)).select(
                                xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                            )
                        )
                        x_loads_u = _stage_x_load(ctx.tid, x_base_u, stage_count)
                        pending_u = gemv.issue(
                            lane,
                            [
                                gemv.Row(row0_base, None, codec),
                                gemv.Row(row1_base, None, codec),
                            ],
                            H,
                        )
                        gemv.stage_write(
                            ctx.tid,
                            pages.ink_attn_stage,
                            i32(0),
                            x_loads_u,
                            stage_count,
                        )
                        fx.barrier()
                        staged_kind_pre = x_kind
                        _retire_proj_gemv_unit(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            site,
                            wave,
                            lane,
                            pending_u,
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
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            total_groups=total_groups,
                        )
                    else:
                        pending_u = gemv.issue(
                            lane,
                            [
                                gemv.Row(row0_base, None, codec),
                                gemv.Row(row1_base, None, codec),
                            ],
                            H,
                        )
                        _retire_proj_gemv_unit(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            site,
                            wave,
                            lane,
                            pending_u,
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
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            total_groups=total_groups,
                        )
                else:
                    pending_u = gemv.issue(
                        lane,
                        [
                            gemv.Row(row0_base, None, codec),
                            gemv.Row(row1_base, None, codec),
                        ],
                        H,
                    )
                    _retire_proj_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        pending_u,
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
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        total_groups=total_groups,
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

    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    total_groups = 2 * Hkv + 2 * Hq + r_groups
    splits = rt.ink_attn_proj_splits
    chunks = H // CHUNK
    per = chunks // splits
    resident = per * 2 <= RESIDENT_MAX_CHUNKS
    total_units = total_groups * splits

    k_end = Hkv
    v_end = 2 * Hkv
    q_end = v_end + Hq
    r_end = q_end + r_groups
    side_part_off = splits * rows * total_groups * HEAD_DIM

    layer_idx = site.position
    wq_base = _u64(eng.weight(rt, WeightKind.ATTN_Q, layer_idx))
    wk_base = _u64(eng.weight(rt, WeightKind.ATTN_K, layer_idx))
    wv_base = _u64(eng.weight(rt, WeightKind.ATTN_V, layer_idx))
    wr_base = _u64(eng.weight(rt, WeightKind.ATTN_R, layer_idx))
    wgate_base = _u64(eng.weight(rt, WeightKind.ATTN_GATE, layer_idx))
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
    gemm = tiled.Gemm(pages.ink_attn_stage, rows, ctx.tid, mtiles=2, resident=resident)
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * HEAD_DIM,), (1,)))

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    iod_tag = iod.iod_step_pos_tag(step, site, sub_id=0)

    for unit in range(ctx.worker, i32(total_units), ctx.workers):
        group = _rfl(unit % i32(total_groups))
        split = _rfl(unit // i32(total_groups))

        is_k = group < i32(k_end)
        is_v = (group >= i32(k_end)) & (group < i32(v_end))
        is_q = (group >= i32(v_end)) & (group < i32(q_end))
        is_r = (group >= i32(q_end)) & (group < i32(r_end))

        w_base = is_k.select(
            wk_base,
            is_v.select(
                wv_base, is_q.select(wq_base, is_r.select(wr_base, wgate_base))
            ),
        )
        w_base = _u64(w_base)

        local_group = is_k.select(
            group,
            is_v.select(
                group - i32(k_end),
                is_q.select(
                    group - i32(v_end),
                    is_r.select(group - i32(q_end), group - i32(r_end)),
                ),
            ),
        )
        w_rows = is_k.select(
            i32(Hkv * HEAD_DIM),
            is_v.select(
                i32(Hkv * HEAD_DIM),
                is_q.select(
                    i32(Hq * HEAD_DIM), is_r.select(i32(Hq * D_REL), i32(Hq * HEAD_DIM))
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

        acc = gemm.run(_src, weights, w_base, row_tiles, split * i32(per), per)

        # Compute side-projection partials (sink for R groups; dyn_proj for global K/V groups).
        k_lo = split * i32(per * CHUNK)
        k_hi = (split + i32(1)) * i32(per * CHUNK)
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
            if has_side:
                _side_proj_slice(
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
                )
        else:
            if is_r:
                _side_proj_slice(
                    wave,
                    lane,
                    wsink_base,
                    xq_base,
                    rg_idx * i32(R_HEADS_PER_GROUP),
                    r_cnt,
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
                )

        if fx.const_expr(splits > 1):
            row_stride = total_groups * HEAD_DIM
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
            if seen == i32(splits - 1):
                if ctx.tid == i32(0):
                    bufs.ink_gemm_cnt.store(group, i32(0))
                _prep_group_epilogue(
                    ctx, rt, pages, bufs, site, group, stage_f32, is_global=is_global
                )
                if fx.const_expr(rt.ink_attn_signal_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_KV_READY_BASE,
                        total_groups * 4,
                        group * i32(4),
                        iod_tag,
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
                        for e in fx.range_constexpr(4):
                            stage_f32[tok * i32(HEAD_DIM) + local_r + i32(e)] = acc[mt][
                                t
                            ][e]
            fx.barrier()
            _prep_group_epilogue(
                ctx, rt, pages, bufs, site, group, stage_f32, is_global=is_global
            )
            fx.barrier()
            if fx.const_expr(rt.ink_attn_signal_iod):
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    total_groups * 4,
                    group * i32(4),
                    iod_tag,
                    ctx.tid,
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


# ---------------------------------------------------------------------------
# Phase 2: attend_relbias (split-KV decode attention + fused sink & sigmoid gate)
# ---------------------------------------------------------------------------


def _write_gated_head_loaded(
    bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq: int
):
    """Apply fused ``o * sigmoid(gate) * sigmoid(LSE - sink)`` using pre-loaded ``(sink, g_raw)``."""
    sink_log2 = sink * f32(act.LOG2E)
    has_tok = den > f32(0.0)
    peak = _fmax(top, sink_log2)
    keep = has_tok.select(_exp2(top - peak), f32(0.0))
    total_den = den * keep + _exp2(sink_log2 - peak)
    inv = has_tok.select(keep / total_den, f32(0.0))

    g = g_raw.to(fx.Float32)
    y0 = has_tok.select(o0 * inv * act.sigmoid(g[0]), f32(0.0))
    y1 = has_tok.select(o1 * inv * act.sigmoid(g[1]), f32(0.0))
    bufs.ink_attn_o.vstore(
        (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
        fx.Vector.from_elements([y0, y1], fx.Float32),
        2,
    )


@flyc.jit
def _write_gated_head(
    bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq: int
):
    """Apply fused ``o * sigmoid(gate) * sigmoid(LSE - sink)`` (overflow-safe) and store to ``ink_attn_o``."""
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
    fx.rocdl.sched_barrier(0)
    _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)


def _reduce_loaded_partials(mls, pvs, count: int):
    """Reduce ``count`` pre-loaded ``(ml, pv)`` pairs into ``(top, den, o0, o1)``."""
    top = f32(NEG_LOG2)
    for k in fx.range_constexpr(count):
        has_k = mls[k][1] > f32(0.0)
        top = has_k.select(_fmax(top, mls[k][0]), top)

    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    for k in fx.range_constexpr(count):
        has_k = mls[k][1] > f32(0.0)
        w = has_k.select(_exp2(mls[k][0] - top), f32(0.0))
        den = den + w * mls[k][1]
        o0 = has_k.select(fm.fma(w, pvs[k][0], o0), o0)
        o1 = has_k.select(fm.fma(w, pvs[k][1], o1), o1)
    return top, den, o0, o1


@flyc.jit
def _merge_splits_for_head(bufs, slot_head, first, stride: int, count: int, d0):
    """Merge ``count`` (<= ``MERGE_FAN``) split-KV partials for one head at dims ``(d0, d0+1)``."""
    mls = [
        bufs.ink_attn_ml.vload((slot_head + first + i32(k * stride)) * i32(2), 2)
        for k in range(count)
    ]
    pvs = [
        bufs.ink_attn_part.vload(
            (slot_head + first + i32(k * stride)) * i32(HEAD_DIM) + d0, 2
        )
        for k in range(count)
    ]
    fx.rocdl.sched_barrier(0)
    return _reduce_loaded_partials(mls, pvs, count)


@flyc.jit
def _merge_splits_all_heads(
    bufs,
    sink_base,
    gate_base,
    row,
    kvh,
    wave,
    lane,
    d0,
    first,
    stride: int,
    count: int,
    Hq: int,
    gqa: int,
    kv_splits: int,
    write_gated: bool,
):
    """Merge ``count`` static split-KV partials across all ``gqa`` heads, overlapping multi-head + sink/gate loads."""
    n_iters = -(-gqa // WAVES)
    if fx.const_expr(n_iters == 2 and gqa >= WAVES):
        h0 = wave
        h1 = wave + i32(WAVES)
        head0 = kvh * i32(gqa) + h0
        slot_head0 = (row * i32(Hq) + head0) * i32(kv_splits)
        if h1 < i32(gqa):
            head1 = kvh * i32(gqa) + h1
            slot_head1 = (row * i32(Hq) + head1) * i32(kv_splits)
            mls0 = [
                bufs.ink_attn_ml.vload(
                    (slot_head0 + first + i32(k * stride)) * i32(2), 2
                )
                for k in range(count)
            ]
            pvs0 = [
                bufs.ink_attn_part.vload(
                    (slot_head0 + first + i32(k * stride)) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count)
            ]
            mls1 = [
                bufs.ink_attn_ml.vload(
                    (slot_head1 + first + i32(k * stride)) * i32(2), 2
                )
                for k in range(count)
            ]
            pvs1 = [
                bufs.ink_attn_part.vload(
                    (slot_head1 + first + i32(k * stride)) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count)
            ]
            if fx.const_expr(write_gated):
                sink0 = mem.load(
                    sink_base,
                    row * i32(Hq) + head0,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                g0 = fx.Vector(
                    mem.load(
                        gate_base,
                        (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                        fx.BFloat16,
                        2,
                        mem.CachePolicy.AGENT,
                    )
                )
                sink1 = mem.load(
                    sink_base,
                    row * i32(Hq) + head1,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                g1 = fx.Vector(
                    mem.load(
                        gate_base,
                        (row * i32(Hq) + head1) * i32(HEAD_DIM) + d0,
                        fx.BFloat16,
                        2,
                        mem.CachePolicy.AGENT,
                    )
                )
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count)
                _write_gated_head_loaded(
                    bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                )
                t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, count)
                _write_gated_head_loaded(
                    bufs, row, head1, d0, t1, dn1, o1_0, o1_1, sink1, g1, Hq
                )
            else:
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count)
                bufs.ink_attn_part.vstore(
                    (slot_head0 + first) * i32(HEAD_DIM) + d0,
                    fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                    2,
                )
                if lane == i32(0):
                    bufs.ink_attn_ml.vstore(
                        (slot_head0 + first) * i32(2),
                        fx.Vector.from_elements([t0, dn0], fx.Float32),
                        2,
                    )
                t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, count)
                bufs.ink_attn_part.vstore(
                    (slot_head1 + first) * i32(HEAD_DIM) + d0,
                    fx.Vector.from_elements([o1_0, o1_1], fx.Float32),
                    2,
                )
                if lane == i32(0):
                    bufs.ink_attn_ml.vstore(
                        (slot_head1 + first) * i32(2),
                        fx.Vector.from_elements([t1, dn1], fx.Float32),
                        2,
                    )
        else:
            mls0 = [
                bufs.ink_attn_ml.vload(
                    (slot_head0 + first + i32(k * stride)) * i32(2), 2
                )
                for k in range(count)
            ]
            pvs0 = [
                bufs.ink_attn_part.vload(
                    (slot_head0 + first + i32(k * stride)) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count)
            ]
            if fx.const_expr(write_gated):
                sink0 = mem.load(
                    sink_base,
                    row * i32(Hq) + head0,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                g0 = fx.Vector(
                    mem.load(
                        gate_base,
                        (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                        fx.BFloat16,
                        2,
                        mem.CachePolicy.AGENT,
                    )
                )
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count)
                _write_gated_head_loaded(
                    bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                )
            else:
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count)
                bufs.ink_attn_part.vstore(
                    (slot_head0 + first) * i32(HEAD_DIM) + d0,
                    fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                    2,
                )
                if lane == i32(0):
                    bufs.ink_attn_ml.vstore(
                        (slot_head0 + first) * i32(2),
                        fx.Vector.from_elements([t0, dn0], fx.Float32),
                        2,
                    )
    else:
        for h_it in fx.range_constexpr(n_iters):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                head = kvh * i32(gqa) + h_local
                slot_head = (row * i32(Hq) + head) * i32(kv_splits)
                if fx.const_expr(write_gated):
                    mls = [
                        bufs.ink_attn_ml.vload(
                            (slot_head + first + i32(k * stride)) * i32(2), 2
                        )
                        for k in range(count)
                    ]
                    pvs = [
                        bufs.ink_attn_part.vload(
                            (slot_head + first + i32(k * stride)) * i32(HEAD_DIM) + d0,
                            2,
                        )
                        for k in range(count)
                    ]
                    sink = mem.load(
                        sink_base,
                        row * i32(Hq) + head,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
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
                    fx.rocdl.sched_barrier(0)
                    top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, count)
                    _write_gated_head_loaded(
                        bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq
                    )
                else:
                    top, den, o0, o1 = _merge_splits_for_head(
                        bufs, slot_head, first, stride, count, d0
                    )
                    bufs.ink_attn_part.vstore(
                        (slot_head + first) * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0, o1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            (slot_head + first) * i32(2),
                            fx.Vector.from_elements([top, den], fx.Float32),
                            2,
                        )


@flyc.jit
def _merge_wid_range_for_head(bufs, start_wid, count, stride, h_local, gqa: int, d0):
    """Batched online-softmax merge over ``count`` (1..``MERGE_FAN``) slots starting at ``start_wid`` with ``stride``."""
    top = f32(NEG_LOG2)
    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    if count == i32(MERGE_FAN):
        mls = [
            bufs.ink_attn_ml.vload(
                ((start_wid + i32(k) * stride) * i32(gqa) + h_local) * i32(2), 2
            )
            for k in range(MERGE_FAN)
        ]
        pvs = [
            bufs.ink_attn_part.vload(
                ((start_wid + i32(k) * stride) * i32(gqa) + h_local) * i32(HEAD_DIM)
                + d0,
                2,
            )
            for k in range(MERGE_FAN)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, MERGE_FAN)
    else:
        n4 = (count // i32(4)) * i32(4)
        for kb in range(i32(0), n4, i32(4)):
            mls = [
                bufs.ink_attn_ml.vload(
                    ((start_wid + (kb + i32(j)) * stride) * i32(gqa) + h_local)
                    * i32(2),
                    2,
                )
                for j in range(4)
            ]
            pvs = [
                bufs.ink_attn_part.vload(
                    ((start_wid + (kb + i32(j)) * stride) * i32(gqa) + h_local)
                    * i32(HEAD_DIM)
                    + d0,
                    2,
                )
                for j in range(4)
            ]
            fx.rocdl.sched_barrier(0)
            m_new = top
            for j in fx.range_constexpr(4):
                has_j = mls[j][1] > f32(0.0)
                m_new = has_j.select(_fmax(m_new, mls[j][0]), m_new)
            has_acc = den > f32(0.0)
            alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
            den = den * alpha
            o0 = o0 * alpha
            o1 = o1 * alpha
            for j in fx.range_constexpr(4):
                has_j = mls[j][1] > f32(0.0)
                w = has_j.select(_exp2(mls[j][0] - m_new), f32(0.0))
                den = den + w * mls[j][1]
                o0 = has_j.select(fm.fma(w, pvs[j][0], o0), o0)
                o1 = has_j.select(fm.fma(w, pvs[j][1], o1), o1)
            top = m_new
        for k in range(n4, count):
            slot = (start_wid + k * stride) * i32(gqa) + h_local
            ml = bufs.ink_attn_ml.vload(slot * i32(2), 2)
            pv = bufs.ink_attn_part.vload(slot * i32(HEAD_DIM) + d0, 2)
            fx.rocdl.sched_barrier(0)
            has_k = ml[1] > f32(0.0)
            has_acc = den > f32(0.0)
            m_new = has_k.select(has_acc.select(_fmax(top, ml[0]), ml[0]), top)
            alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
            beta = has_k.select(_exp2(ml[0] - m_new), f32(0.0))
            den = has_k.select(den * alpha + beta * ml[1], den)
            o0 = has_k.select(fm.fma(beta, pv[0], o0 * alpha), o0)
            o1 = has_k.select(fm.fma(beta, pv[1], o1 * alpha), o1)
            top = m_new
    return top, den, o0, o1


@flyc.jit
def _merge_wid_range_all_heads(
    bufs,
    sink_base,
    gate_base,
    row,
    kvh,
    wave,
    lane,
    d0,
    start_wid,
    count,
    stride,
    dst_wid,
    Hq: int,
    gqa: int,
    write_gated: bool,
):
    """Merge ``count`` ragged-global slots across all ``gqa`` heads, overlapping 16-way / 4-way multi-head loads."""
    n_iters = -(-gqa // WAVES)
    if fx.const_expr(n_iters == 2 and gqa >= WAVES):
        h0 = wave
        h1 = wave + i32(WAVES)
        head0 = kvh * i32(gqa) + h0
        if count == i32(MERGE_FAN):
            if h1 < i32(gqa):
                head1 = kvh * i32(gqa) + h1
                mls0 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(2), 2
                    )
                    for k in range(MERGE_FAN)
                ]
                pvs0 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(MERGE_FAN)
                ]
                mls1 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h1) * i32(2), 2
                    )
                    for k in range(MERGE_FAN)
                ]
                pvs1 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h1) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(MERGE_FAN)
                ]
                if fx.const_expr(write_gated):
                    sink0 = mem.load(
                        sink_base,
                        row * i32(Hq) + head0,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g0 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    sink1 = mem.load(
                        sink_base,
                        row * i32(Hq) + head1,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g1 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head1) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, MERGE_FAN)
                    _write_gated_head_loaded(
                        bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                    )
                    t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, MERGE_FAN)
                    _write_gated_head_loaded(
                        bufs, row, head1, d0, t1, dn1, o1_0, o1_1, sink1, g1, Hq
                    )
                else:
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, MERGE_FAN)
                    l2_0 = dst_wid * i32(gqa) + h0
                    bufs.ink_attn_part.vstore(
                        l2_0 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_0 * i32(2),
                            fx.Vector.from_elements([t0, dn0], fx.Float32),
                            2,
                        )
                    t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, MERGE_FAN)
                    l2_1 = dst_wid * i32(gqa) + h1
                    bufs.ink_attn_part.vstore(
                        l2_1 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o1_0, o1_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_1 * i32(2),
                            fx.Vector.from_elements([t1, dn1], fx.Float32),
                            2,
                        )
            else:
                mls0 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(2), 2
                    )
                    for k in range(MERGE_FAN)
                ]
                pvs0 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(MERGE_FAN)
                ]
                if fx.const_expr(write_gated):
                    sink0 = mem.load(
                        sink_base,
                        row * i32(Hq) + head0,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g0 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, MERGE_FAN)
                    _write_gated_head_loaded(
                        bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                    )
                else:
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, MERGE_FAN)
                    l2_0 = dst_wid * i32(gqa) + h0
                    bufs.ink_attn_part.vstore(
                        l2_0 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_0 * i32(2),
                            fx.Vector.from_elements([t0, dn0], fx.Float32),
                            2,
                        )
        elif count == i32(4):
            if h1 < i32(gqa):
                head1 = kvh * i32(gqa) + h1
                mls0 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(2), 2
                    )
                    for k in range(4)
                ]
                pvs0 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(4)
                ]
                mls1 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h1) * i32(2), 2
                    )
                    for k in range(4)
                ]
                pvs1 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h1) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(4)
                ]
                if fx.const_expr(write_gated):
                    sink0 = mem.load(
                        sink_base,
                        row * i32(Hq) + head0,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g0 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    sink1 = mem.load(
                        sink_base,
                        row * i32(Hq) + head1,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g1 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head1) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, 4)
                    _write_gated_head_loaded(
                        bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                    )
                    t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, 4)
                    _write_gated_head_loaded(
                        bufs, row, head1, d0, t1, dn1, o1_0, o1_1, sink1, g1, Hq
                    )
                else:
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, 4)
                    l2_0 = dst_wid * i32(gqa) + h0
                    bufs.ink_attn_part.vstore(
                        l2_0 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_0 * i32(2),
                            fx.Vector.from_elements([t0, dn0], fx.Float32),
                            2,
                        )
                    t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, 4)
                    l2_1 = dst_wid * i32(gqa) + h1
                    bufs.ink_attn_part.vstore(
                        l2_1 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o1_0, o1_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_1 * i32(2),
                            fx.Vector.from_elements([t1, dn1], fx.Float32),
                            2,
                        )
            else:
                mls0 = [
                    bufs.ink_attn_ml.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(2), 2
                    )
                    for k in range(4)
                ]
                pvs0 = [
                    bufs.ink_attn_part.vload(
                        ((start_wid + i32(k) * stride) * i32(gqa) + h0) * i32(HEAD_DIM)
                        + d0,
                        2,
                    )
                    for k in range(4)
                ]
                if fx.const_expr(write_gated):
                    sink0 = mem.load(
                        sink_base,
                        row * i32(Hq) + head0,
                        fx.Float32,
                        1,
                        mem.CachePolicy.AGENT,
                    )
                    g0 = fx.Vector(
                        mem.load(
                            gate_base,
                            (row * i32(Hq) + head0) * i32(HEAD_DIM) + d0,
                            fx.BFloat16,
                            2,
                            mem.CachePolicy.AGENT,
                        )
                    )
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, 4)
                    _write_gated_head_loaded(
                        bufs, row, head0, d0, t0, dn0, o0_0, o0_1, sink0, g0, Hq
                    )
                else:
                    fx.rocdl.sched_barrier(0)
                    t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, 4)
                    l2_0 = dst_wid * i32(gqa) + h0
                    bufs.ink_attn_part.vstore(
                        l2_0 * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0_0, o0_1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_0 * i32(2),
                            fx.Vector.from_elements([t0, dn0], fx.Float32),
                            2,
                        )
        else:
            for h_it in fx.range_constexpr(n_iters):
                h_local = i32(h_it * WAVES) + wave
                if h_local < i32(gqa):
                    top, den, o0, o1 = _merge_wid_range_for_head(
                        bufs, start_wid, count, stride, h_local, gqa, d0
                    )
                    if fx.const_expr(write_gated):
                        head = kvh * i32(gqa) + h_local
                        _write_gated_head(
                            bufs,
                            sink_base,
                            gate_base,
                            row,
                            head,
                            d0,
                            top,
                            den,
                            o0,
                            o1,
                            Hq,
                        )
                    else:
                        l2_slot = dst_wid * i32(gqa) + h_local
                        bufs.ink_attn_part.vstore(
                            l2_slot * i32(HEAD_DIM) + d0,
                            fx.Vector.from_elements([o0, o1], fx.Float32),
                            2,
                        )
                        if lane == i32(0):
                            bufs.ink_attn_ml.vstore(
                                l2_slot * i32(2),
                                fx.Vector.from_elements([top, den], fx.Float32),
                                2,
                            )
    else:
        for h_it in fx.range_constexpr(n_iters):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                top, den, o0, o1 = _merge_wid_range_for_head(
                    bufs, start_wid, count, stride, h_local, gqa, d0
                )
                if fx.const_expr(write_gated):
                    head = kvh * i32(gqa) + h_local
                    _write_gated_head(
                        bufs, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                    )
                else:
                    l2_slot = dst_wid * i32(gqa) + h_local
                    bufs.ink_attn_part.vstore(
                        l2_slot * i32(HEAD_DIM) + d0,
                        fx.Vector.from_elements([o0, o1], fx.Float32),
                        2,
                    )
                    if lane == i32(0):
                        bufs.ink_attn_ml.vstore(
                            l2_slot * i32(2),
                            fx.Vector.from_elements([top, den], fx.Float32),
                            2,
                        )


@flyc.jit
def _lds_merge_head(attn_lds, h_local, d0, gqa: int):
    """Merge the 4 waves' intra-split partials in ``attn_lds`` for one local head."""
    lds_ml_base = WAVES * gqa * HEAD_DIM
    w_ms = [
        attn_lds[i32(lds_ml_base) + (i32(w * gqa) + h_local) * i32(2)]
        for w in range(WAVES)
    ]
    w_ls = [
        attn_lds[i32(lds_ml_base) + (i32(w * gqa) + h_local) * i32(2) + i32(1)]
        for w in range(WAVES)
    ]
    top = f32(NEG_LOG2)
    for w in fx.range_constexpr(WAVES):
        top = (w_ls[w] > f32(0.0)).select(_fmax(top, w_ms[w]), top)
    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    for w in fx.range_constexpr(WAVES):
        has_w = w_ls[w] > f32(0.0)
        fac = has_w.select(_exp2(w_ms[w] - top), f32(0.0))
        den = den + fac * w_ls[w]
        off = (i32(w * gqa) + h_local) * i32(HEAD_DIM) + d0
        o0 = has_w.select(fm.fma(fac, attn_lds[off], o0), o0)
        o1 = has_w.select(fm.fma(fac, attn_lds[off + i32(1)], o1), o1)
    return top, den, o0, o1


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


_ROW_DPP = (0xB1, 0x4E, 0x141, 0x140)
_ROW_KEEP = (0b0101, 0b0110, 0b1100, 0b1000)


def _dpp_f32(val: fx.Float32, ctrl: int) -> fx.Float32:
    """Poison-old DPP move so AMDGPU LLVM folds ``update_dpp`` directly into ``v_add_f32_dpp``."""
    poison = llvm.PoisonOp(T.i32).result
    bits = fx.Float32(val).bitcast(fx.Int32).ir_value()
    moved = fx.rocdl.update_dpp(T.i32, poison, bits, ctrl, 0xF, 0xF, False)
    return fx.Int32(moved).bitcast(fx.Float32)


def _dpp_swap_f32(level: int, x: fx.Float32, y: fx.Float32):
    swap = fx.rocdl.permlane16_swap if level == 4 else fx.rocdl.permlane32_swap
    pair = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        fx.Float32(x).bitcast(fx.Int32).ir_value(),
        fx.Float32(y).bitcast(fx.Int32).ir_value(),
        False,
        False,
    )
    return (
        fx.Int32(llvm.extractvalue(T.i32, pair, [0])).bitcast(fx.Float32),
        fx.Int32(llvm.extractvalue(T.i32, pair, [1])).bitcast(fx.Float32),
    )


def _lane_halving_masks(lane):
    """Precompute the 4 lane-parity masks shared across DPP halving reductions."""
    masks = []
    for k in range(4):
        parity = i32(0)
        for b in range(4):
            if (_ROW_KEEP[k] >> b) & 1:
                parity = parity ^ (lane >> i32(b))
        masks.append((parity & i32(1)) != i32(0))
    return masks


def _dpp_halve_sums(items: list[fx.Float32], high_masks, *, depth: int) -> fx.Float32:
    """Poison-old DPP halving reduction over ``2**depth`` lanes (16 or 64) for ``<= 2**depth`` items."""
    n = len(items)
    q = 1 << (n - 1).bit_length()
    levels = q.bit_length() - 1
    slots: list[fx.Float32 | None] = [None] * q
    for l in range(n):
        idx = sum(
            (((l & _ROW_KEEP[k]).bit_count() & 1) if k < 4 else ((l >> k) & 1))
            << (levels - 1 - k)
            for k in range(levels)
        )
        slots[idx] = fx.Float32(items[l])
    for k in range(depth):
        if k >= levels:
            if k < 4:
                slots = [
                    None if s is None else s + _dpp_f32(s, _ROW_DPP[k]) for s in slots
                ]
            else:
                nxt = []
                for s in slots:
                    if s is None:
                        nxt.append(None)
                    else:
                        x, y = _dpp_swap_f32(k, s, s)
                        nxt.append(x + y)
                slots = nxt
        else:
            half = len(slots) // 2
            nxt = []
            for a, b in zip(slots[:half], slots[half:]):
                if a is None and b is None:
                    nxt.append(None)
                elif a is None or b is None:
                    v = a if a is not None else b
                    if k < 4:
                        nxt.append(v + _dpp_f32(v, _ROW_DPP[k]))
                    else:
                        x, y = _dpp_swap_f32(k, v, v)
                        nxt.append(x + y)
                elif k >= 4:
                    x, y = _dpp_swap_f32(k, a, b)
                    nxt.append(x + y)
                else:
                    keep = high_masks[k].select(b, a)
                    send = high_masks[k].select(a, b)
                    nxt.append(keep + _dpp_f32(send, _ROW_DPP[k]))
            slots = nxt
    return slots[0]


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
):
    """Consume 4 loaded tokens ``(ks[0..3], vs[0..3])`` with batched DPP reductions and online softmax."""
    packed_qk = _qk_scores_4(q_pairs, ks, high_masks, gqa)
    packed_bias = (
        _relbias_scores_4(r_vals, rp_row, high_masks, gqa) if with_relbias else None
    )

    v0 = vs[0].to(fx.Float32)
    v1 = vs[1].to(fx.Float32)
    v2 = vs[2].to(fx.Float32)
    v3 = vs[3].to(fx.Float32)

    new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
    for h_local in fx.range_constexpr(gqa):
        qks = _read_qk_4(packed_qk, h_local, gqa)
        if with_relbias:
            biases = _read_relbias_4(packed_bias, h_local, gqa)
            s0 = fm.fma(biases[0], f32(act.LOG2E), qks[0] * f32(scale_log2))
            s1 = fm.fma(biases[1], f32(act.LOG2E), qks[1] * f32(scale_log2))
            s2 = fm.fma(biases[2], f32(act.LOG2E), qks[2] * f32(scale_log2))
            s3 = fm.fma(biases[3], f32(act.LOG2E), qks[3] * f32(scale_log2))
        else:
            s0 = qks[0] * f32(scale_log2)
            s1 = qks[1] * f32(scale_log2)
            s2 = qks[2] * f32(scale_log2)
            s3 = qks[3] * f32(scale_log2)
        m_old = ms[h_local]
        m_blk = _fmax(_fmax(s0, s1), _fmax(s2, s3))
        m_new = _fmax(m_old, m_blk)
        alpha = _exp2(m_old - m_new)
        p0 = _exp2(s0 - m_new)
        p1 = _exp2(s1 - m_new)
        p2 = _exp2(s2 - m_new)
        p3 = _exp2(s3 - m_new)
        new_ms.append(m_new)
        new_ls.append(ls[h_local] * alpha + (p0 + p1) + (p2 + p3))
        a0 = fm.fma(
            p3,
            v3[0],
            fm.fma(
                p2, v2[0], fm.fma(p1, v1[0], fm.fma(p0, v0[0], a0s[h_local] * alpha))
            ),
        )
        a1 = fm.fma(
            p3,
            v3[1],
            fm.fma(
                p2, v2[1], fm.fma(p1, v1[1], fm.fma(p0, v0[1], a1s[h_local] * alpha))
            ),
        )
        new_a0s.append(a0)
        new_a1s.append(a1)
    return new_ms, new_ls, new_a0s, new_a1s


def _attend_4_tokens_masked(
    q_pairs,
    r_vals,
    ks,
    vs,
    rp_row,
    high_masks,
    v1,
    v2,
    v3,
    ms,
    ls,
    a0s,
    a1s,
    gqa: int,
    scale_log2: float,
    with_relbias: bool,
):
    """Consume 1..4 loaded tokens ``(ks[0..3], vs[0..3])`` where token 0 is valid and ``v1..v3`` mask tokens 1..3."""
    packed_qk = _qk_scores_4(q_pairs, ks, high_masks, gqa)
    packed_bias = (
        _relbias_scores_4(r_vals, rp_row, high_masks, gqa) if with_relbias else None
    )
    fv0 = vs[0].to(fx.Float32)
    fv1 = vs[1].to(fx.Float32)
    fv2 = vs[2].to(fx.Float32)
    fv3 = vs[3].to(fx.Float32)

    new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
    for h_local in fx.range_constexpr(gqa):
        qks = _read_qk_4(packed_qk, h_local, gqa)
        if with_relbias:
            biases = _read_relbias_4(packed_bias, h_local, gqa)
            s0 = fm.fma(biases[0], f32(act.LOG2E), qks[0] * f32(scale_log2))
            s1 = fm.fma(biases[1], f32(act.LOG2E), qks[1] * f32(scale_log2))
            s2 = fm.fma(biases[2], f32(act.LOG2E), qks[2] * f32(scale_log2))
            s3 = fm.fma(biases[3], f32(act.LOG2E), qks[3] * f32(scale_log2))
        else:
            s0 = qks[0] * f32(scale_log2)
            s1 = qks[1] * f32(scale_log2)
            s2 = qks[2] * f32(scale_log2)
            s3 = qks[3] * f32(scale_log2)
        m_old = ms[h_local]
        m_blk = _fmax(
            _fmax(s0, v1.select(s1, f32(NEG_LOG2))),
            _fmax(v2.select(s2, f32(NEG_LOG2)), v3.select(s3, f32(NEG_LOG2))),
        )
        m_new = _fmax(m_old, m_blk)
        alpha = _exp2(m_old - m_new)
        p0 = _exp2(s0 - m_new)
        p1 = v1.select(_exp2(s1 - m_new), f32(0.0))
        p2 = v2.select(_exp2(s2 - m_new), f32(0.0))
        p3 = v3.select(_exp2(s3 - m_new), f32(0.0))
        new_ms.append(m_new)
        new_ls.append(ls[h_local] * alpha + (p0 + p1) + (p2 + p3))
        a0 = fm.fma(
            p3,
            fv3[0],
            fm.fma(
                p2, fv2[0], fm.fma(p1, fv1[0], fm.fma(p0, fv0[0], a0s[h_local] * alpha))
            ),
        )
        a1 = fm.fma(
            p3,
            fv3[1],
            fm.fma(
                p2, fv2[1], fm.fma(p1, fv1[1], fm.fma(p0, fv0[1], a1s[h_local] * alpha))
            ),
        )
        new_a0s.append(a0)
        new_a1s.append(a1)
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
        t1 = t0 + i32(WAVES)
        t2 = t0 + i32(2 * WAVES)
        t3 = t0 + i32(3 * WAVES)
        v1 = t1 < p_end
        v2 = t2 < p_end
        v3 = t3 < p_end
        s_t1 = v1.select(t1, t0)
        s_t2 = v2.select(t2, t0)
        s_t3 = v3.select(t3, t0)
        ks = [
            fx.Vector(
                mem.load(
                    k_pb,
                    t0 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    k_pb,
                    s_t1 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    k_pb,
                    s_t2 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    k_pb,
                    s_t3 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
        ]
        if fx.const_expr(with_relbias):
            t_row = t0 + row_id * i32(WAVES)
            s_t_row = (t_row < p_end).select(t_row, t0)
            dist_row = pos - (page_tok_base + s_t_row)
            rp_row = mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent) + dist_row)
        else:
            rp_row = f32(0.0)
        vs = [
            fx.Vector(
                mem.load(
                    v_pb,
                    t0 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    v_pb,
                    s_t1 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    v_pb,
                    s_t2 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
            fx.Vector(
                mem.load(
                    v_pb,
                    s_t3 * i32(tok_stride_elems) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.CACHED,
                )
            ),
        ]
        fx.rocdl.sched_barrier(0)
        ms, ls, a0s, a1s = _attend_4_tokens_masked(
            q_pairs,
            r_vals,
            ks,
            vs,
            rp_row,
            high_masks,
            v1,
            v2,
            v3,
            ms,
            ls,
            a0s,
            a1s,
            gqa,
            scale_log2,
            with_relbias,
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    pos,
    kvh_off_bytes,
    ms,
    ls,
    a0s,
    a1s,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    page_tokens: int,
    tok_stride_elems: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    with_relbias: bool,
):
    """Attend historical tokens ``[p_start, p_end)`` inside logical page ``lp`` with 1 page lookup and 4-wide bursts."""
    page_base_slot = _lookup_page_base_slot(
        row_base,
        row_width,
        f2s_base,
        lp,
        p_start,
        page_tokens=page_tokens,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
    )
    k_pb, v_pb = _kv_page_bases_from_slot(
        k_cache_base,
        v_cache_base,
        page_base_slot,
        kvh_off_bytes,
        Hkv,
        page_tokens,
        kv_nhd,
    )
    page_tok_base = lp * i32(page_tokens)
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
            tok_stride_elems,
            scale_log2,
            with_relbias,
        )
    return ms, ls, a0s, a1s


@flyc.jit
def _attend_hist_range_p1(
    span_start,
    span_end,
    wave,
    lane,
    row_id,
    d0,
    r_dim,
    q_pairs,
    r_vals,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    pos,
    ms,
    ls,
    a0s,
    a1s,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    with_relbias: bool,
):
    """Batched 16-token (4 waves x 4 tokens) historical loop for ``page_tokens == 1``."""
    high_masks = _lane_halving_masks(lane)
    n_toks = span_end - span_start
    full_end_16 = span_start + (n_toks // i32(16)) * i32(16)
    for base in range(span_start, full_end_16, i32(16)):
        t0 = base + wave * i32(4)
        raw_s = [
            _load_table_entry_raw(row_base, row_width, t0 + i32(j)) for j in range(4)
        ]
        fx.rocdl.sched_barrier(0)
        slots = _resolve_4_page_base_slots_from_raw(
            raw_s, f2s_base, page_tokens=1, kv_direct=kv_direct, use_swa_lut=use_swa_lut
        )
        k_addrs = [
            _u64(k_cache_base + _kv_slot_byte_offset(slots[j], kvh, Hkv, 1, kv_nhd))
            for j in range(4)
        ]
        v_addrs = [
            _u64(v_cache_base + _kv_slot_byte_offset(slots[j], kvh, Hkv, 1, kv_nhd))
            for j in range(4)
        ]
        ks = [
            fx.Vector(mem.load(k_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED))
            for j in range(4)
        ]
        if fx.const_expr(with_relbias):
            dist_row = pos - (t0 + row_id)
            rp_row = mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent) + dist_row)
        else:
            rp_row = f32(0.0)
        vs = [
            fx.Vector(mem.load(v_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED))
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
        )
    if full_end_16 < span_end:
        t0 = full_end_16 + wave
        if t0 < span_end:
            t1 = t0 + i32(WAVES)
            t2 = t0 + i32(2 * WAVES)
            t3 = t0 + i32(3 * WAVES)
            v1 = t1 < span_end
            v2 = t2 < span_end
            v3 = t3 < span_end
            s_t1 = v1.select(t1, t0)
            s_t2 = v2.select(t2, t0)
            s_t3 = v3.select(t3, t0)
            ts = [t0, s_t1, s_t2, s_t3]
            raw_s = [
                _load_table_entry_raw(row_base, row_width, ts[j]) for j in range(4)
            ]
            fx.rocdl.sched_barrier(0)
            slots = _resolve_4_page_base_slots_from_raw(
                raw_s,
                f2s_base,
                page_tokens=1,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
            )
            k_addrs = [
                _u64(k_cache_base + _kv_slot_byte_offset(slots[j], kvh, Hkv, 1, kv_nhd))
                for j in range(4)
            ]
            v_addrs = [
                _u64(v_cache_base + _kv_slot_byte_offset(slots[j], kvh, Hkv, 1, kv_nhd))
                for j in range(4)
            ]
            ks = [
                fx.Vector(
                    mem.load(k_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED)
                )
                for j in range(4)
            ]
            if fx.const_expr(with_relbias):
                t_row = t0 + row_id * i32(WAVES)
                s_t_row = (t_row < span_end).select(t_row, t0)
                dist_row = pos - s_t_row
                rp_row = mem.bf16_at(rel_proj_base, r_dim * i32(rel_extent) + dist_row)
            else:
                rp_row = f32(0.0)
            vs = [
                fx.Vector(
                    mem.load(v_addrs[j], d0, fx.BFloat16, 2, mem.CachePolicy.CACHED)
                )
                for j in range(4)
            ]
            fx.rocdl.sched_barrier(0)
            ms, ls, a0s, a1s = _attend_4_tokens_masked(
                q_pairs,
                r_vals,
                ks,
                vs,
                rp_row,
                high_masks,
                v1,
                v2,
                v3,
                ms,
                ls,
                a0s,
                a1s,
                gqa,
                scale_log2,
                with_relbias,
            )
    return ms, ls, a0s, a1s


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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    pos,
    kvh_off_bytes,
    ms,
    ls,
    a0s,
    a1s,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    page_tokens: int,
    tok_stride_elems: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    with_relbias: bool,
):
    """Page-by-page ``CACHED`` historical attention over ``[span_start, span_end)`` (all tokens ``< pos``)."""
    if span_start < span_end:
        if fx.const_expr(page_tokens == 1):
            ms, ls, a0s, a1s = _attend_hist_range_p1(
                span_start,
                span_end,
                wave,
                lane,
                row_id,
                d0,
                r_dim,
                q_pairs,
                r_vals,
                k_cache_base,
                v_cache_base,
                rel_proj_base,
                row_base,
                row_width,
                f2s_base,
                kvh,
                pos,
                ms,
                ls,
                a0s,
                a1s,
                Hkv,
                gqa,
                rel_extent,
                kv_nhd,
                kv_direct,
                use_swa_lut,
                scale_log2,
                with_relbias,
            )
        elif fx.const_expr(page_tokens > 16 and page_tokens % 16 == 0):
            # 1 page lookup per page (e.g. 128 tokens) with double-buffered 16-token subtiles inside each page.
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
                page_base_slot = _lookup_page_base_slot(
                    row_base,
                    row_width,
                    f2s_base,
                    lp,
                    p_start,
                    page_tokens=page_tokens,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
                )
                k_pb, v_pb = _kv_page_bases_from_slot(
                    k_cache_base,
                    v_cache_base,
                    page_base_slot,
                    kvh_off_bytes,
                    Hkv,
                    page_tokens,
                    kv_nhd,
                )
                n_sub = (p_end - p_start) // i32(16)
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

            # Handle 0, 1, or 2 boundary partial pages using a single inlined _attend_partial_page body.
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
                p_lp = use_lead.select(lead_lp, full_end_page)
                p_ps = use_lead.select(lead_ps, i32(0))
                p_pe = use_lead.select(lead_pe, trail_pe)
                ms, ls, a0s, a1s = _attend_partial_page(
                    p_lp,
                    p_ps,
                    p_pe,
                    wave,
                    lane,
                    row_id,
                    d0,
                    r_dim,
                    q_pairs,
                    r_vals,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    row_base,
                    row_width,
                    f2s_base,
                    pos,
                    kvh_off_bytes,
                    ms,
                    ls,
                    a0s,
                    a1s,
                    Hkv,
                    gqa,
                    rel_extent,
                    page_tokens,
                    tok_stride_elems,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    with_relbias,
                )

            # Full middle pages: double-buffered cross-page K/V prefetch when page_tokens == 16.
            if full_start_page < full_end_page:
                if fx.const_expr(page_tokens == 16):
                    high_masks = _lane_halving_masks(lane)
                    lp0 = full_start_page
                    has_p1 = lp0 + i32(1) < full_end_page
                    lp1_safe = has_p1.select(lp0 + i32(1), lp0)
                    raw_p0 = _load_table_entry_raw(
                        row_base, row_width, (lp0 * i32(16)) if kv_direct else lp0
                    )
                    raw_p1 = _load_table_entry_raw(
                        row_base,
                        row_width,
                        (lp1_safe * i32(16)) if kv_direct else lp1_safe,
                    )
                    fx.rocdl.sched_barrier(0)
                    base_cur = _resolve_page_base_slot_from_raw(
                        raw_p0,
                        i32(0),
                        f2s_base,
                        page_tokens=16,
                        kv_direct=kv_direct,
                        use_swa_lut=use_swa_lut,
                    )
                    base_nxt = _resolve_page_base_slot_from_raw(
                        raw_p1,
                        i32(0),
                        f2s_base,
                        page_tokens=16,
                        kv_direct=kv_direct,
                        use_swa_lut=use_swa_lut,
                    )
                    k_pb, v_pb = _kv_page_bases_from_slot(
                        k_cache_base,
                        v_cache_base,
                        base_cur,
                        kvh_off_bytes,
                        Hkv,
                        16,
                        kv_nhd,
                    )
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
                        lp2_safe = (lp2 < full_end_page).select(lp2, lp + i32(1))
                        raw_p2 = _load_table_entry_raw(
                            row_base,
                            row_width,
                            (lp2_safe * i32(16)) if kv_direct else lp2_safe,
                        )
                        k_pb_n, v_pb_n = _kv_page_bases_from_slot(
                            k_cache_base,
                            v_cache_base,
                            base_nxt,
                            kvh_off_bytes,
                            Hkv,
                            16,
                            kv_nhd,
                        )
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
                            high_masks,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            gqa,
                            scale_log2,
                            with_relbias,
                        )
                        base_nxt = _resolve_page_base_slot_from_raw(
                            raw_p2,
                            i32(0),
                            f2s_base,
                            page_tokens=16,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                        )
                        cur_ks, cur_vs, cur_rp = nxt_ks, nxt_vs, nxt_rp
                    fx.rocdl.sched_barrier(0)
                    ms, ls, a0s, a1s = _attend_4_tokens(
                        q_pairs,
                        r_vals,
                        cur_ks,
                        cur_vs,
                        cur_rp,
                        high_masks,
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
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            row_base,
                            row_width,
                            f2s_base,
                            pos,
                            kvh_off_bytes,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            tok_stride_elems,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    kv_table,
    r2t_base,
    f2s_base,
    attn_lds,
    row,
    req,
    kvh,
    pos,
    tok_start,
    tok_end,
    requests: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    has_far_context: bool = True,
):
    """Two-loop (zero-bias far-context + exact RelBias tail) page-pipelined attention over ``[tok_start, tok_end)``.

    Coherence contract:
    - Historical KV tokens (``tok < pos``), ``kv_table``, and read-only ``rel_proj`` use ``CachePolicy.CACHED``.
    - Current-step token (``tok == pos``), ``q_pairs``, and ``r_vals`` use ``CachePolicy.AGENT`` for XCD coherence.
    """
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

    q_pairs = []
    for h_local in fx.range_constexpr(gqa):
        head = kvh * i32(gqa) + i32(h_local)
        q_pairs.append(
            fx.Vector(
                mem.load(
                    q_base,
                    (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.AGENT,
                )
            )
        )
    r_vals = [f32(0.0) for _ in range(gqa)]
    if fx.const_expr(not has_far_context):
        # Overlap Q and R AGENT loads in one burst when every token is inside rel_extent (local SWA).
        r_vals = [
            mem.load(
                r_base,
                (row * i32(Hq) + kvh * i32(gqa) + i32(h_local)) * i32(D_REL) + r_dim,
                fx.Float32,
                1,
                mem.CachePolicy.AGENT,
            )
            for h_local in range(gqa)
        ]
    fx.rocdl.sched_barrier(0)

    ms = [f32(NEG_LOG2) for _ in range(gqa)]
    ls = [f32(0.0) for _ in range(gqa)]
    a0s = [f32(0.0) for _ in range(gqa)]
    a1s = [f32(0.0) for _ in range(gqa)]

    row_base, row_width, f2s_b = _kv_req_setup(
        kv_table,
        r2t_base,
        f2s_base,
        req,
        requests=requests,
        table_width=table_width,
        kv_direct=kv_direct,
    )
    kvh_off_bytes, tok_stride_elems = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)
    row_id = lane // i32(D_REL)
    w_tok_off = wave * i32(4 * tok_stride_elems) + d0

    # Loop 1: far-context historical tokens [tok_start, hist_mid), zero RelBias (omitted for local SWA).
    if fx.const_expr(has_far_context):
        dummy_r = [f32(0.0) for _ in range(gqa)]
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
            dummy_r,
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            gqa,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            False,
        )

    # Loop 2: near-context RelBias tokens [mid, tok_end) = historical [hist_mid, hist_end) + current tok == pos.
    if mid < tok_end:
        if fx.const_expr(has_far_context):
            r_near = [
                mem.load(
                    r_base,
                    (row * i32(Hq) + kvh * i32(gqa) + i32(h_local)) * i32(D_REL)
                    + r_dim,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                for h_local in range(gqa)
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
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            gqa,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            True,
        )

        # Single current-step token (tok == pos): AGENT-coherent K/V load on wave WAVES-1 (lightest wave on partial tail), dist == 0.
        if (tok_start <= pos) & (pos < tok_end) & (wave == i32(WAVES - 1)):
            slot_cur, _ = _lookup_token_slot_uniform(
                row_base, row_width, f2s_b, pos, page_tokens, kv_direct, use_swa_lut
            )
            tok_byte_off = _kv_slot_byte_offset(slot_cur, kvh, Hkv, page_tokens, kv_nhd)
            k_cur_base = _u64(k_cache_base + tok_byte_off)
            v_cur_base = _u64(v_cache_base + tok_byte_off)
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
            packed_qk1 = _qk_scores_1(q_pairs, k_pair, cur_masks, gqa)
            packed_b1 = _relbias_scores_4(r_near, rp_val, cur_masks, gqa)
            new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
            for h_local in fx.range_constexpr(gqa):
                qk = _read_qk_1(packed_qk1, h_local, gqa)
                bias = _read_relbias_1(packed_b1, h_local, gqa)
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

    # 4-wave intra-split merge staging in LDS: acc[wave, gqa, 128] then ml[wave, gqa, 2].
    lds_ml_base = WAVES * gqa * HEAD_DIM
    for h_local in fx.range_constexpr(gqa):
        acc_off = (wave * i32(gqa) + i32(h_local)) * i32(HEAD_DIM) + d0
        attn_lds[acc_off] = a0s[h_local]
        attn_lds[acc_off + i32(1)] = a1s[h_local]
        if lane == i32(0):
            ml_off = i32(lds_ml_base) + (wave * i32(gqa) + i32(h_local)) * i32(2)
            attn_lds[ml_off] = ms[h_local]
            attn_lds[ml_off + i32(1)] = ls[h_local]
    fx.barrier()


@flyc.jit
def _poll_iod_one(ctx, rt, ctrl_words, base: int, count: int, slot, tag):
    """Wave-0 poll until single strided slot ``IodFlags(rt.sync, base, count)[slot] == tag``."""
    wave0 = _rfl(ctx.tid) < i32(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == i32(0)):
        iod_f = IodFlags(rt.sync, base, count)
        start = rtm.realtime()
        timed_out = i32(0)
        ready = i32(0)
        while (ready == i32(0)) & (timed_out == i32(0)):
            seen = iod_f.load(slot)
            behind = fx.Int64(fx.rocdl.ballot(T.i64, (seen != tag).ir_value()))
            ready = (behind == fx.Int64(0)).select(i32(1), i32(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == i32(0)):
                timed_out = i32(1)
        if timed_out != i32(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = i32(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def _poll_gate_ready(ctx, rt, pages, head, Hq: int, gate_tag, *, single_head: bool):
    """Poll ``INK_IOD_HEAD_DONE_BASE`` right before ``_write_gated_head`` in overlapped Island-A."""
    if fx.const_expr(Hq <= 16):
        if fx.const_expr(single_head):
            _poll_iod_one(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_HEAD_DONE_BASE,
                Hq * 4,
                head * i32(4),
                gate_tag,
            )
        else:
            iod.poll_iod_range(
                ctx, rt, pages.control, iod.INK_IOD_HEAD_DONE_BASE, Hq, 4, gate_tag
            )
    else:
        iod.poll_iod_range(
            ctx, rt, pages.control, iod.INK_IOD_HEAD_DONE_BASE, 1, 4, gate_tag
        )


@flyc.jit
def _attend_hist_range_1h(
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    pos,
    kvh_off_bytes,
    ms,
    ls,
    a0s,
    a1s,
    Hkv: int,
    rel_extent: int,
    page_tokens: int,
    tok_stride_elems: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    with_relbias: bool,
):
    """Single-head historical range with fast loops for ``page_tokens == 1``, ``16``, and ``> 16`` multiples of 16."""
    if span_start < span_end:
        if fx.const_expr(page_tokens == 1):
            ms, ls, a0s, a1s = _attend_hist_range_p1(
                span_start,
                span_end,
                wave,
                lane,
                row_id,
                d0,
                r_dim,
                q_pairs,
                r_vals,
                k_cache_base,
                v_cache_base,
                rel_proj_base,
                row_base,
                row_width,
                f2s_base,
                kvh,
                pos,
                ms,
                ls,
                a0s,
                a1s,
                Hkv,
                1,
                rel_extent,
                kv_nhd,
                kv_direct,
                use_swa_lut,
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
                page_base_slot = _lookup_page_base_slot(
                    row_base,
                    row_width,
                    f2s_base,
                    lp,
                    p_start,
                    page_tokens=page_tokens,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
                )
                k_pb, v_pb = _kv_page_bases_from_slot(
                    k_cache_base,
                    v_cache_base,
                    page_base_slot,
                    kvh_off_bytes,
                    Hkv,
                    page_tokens,
                    kv_nhd,
                )
                n_sub = (p_end - p_start) // i32(16)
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
                        q_ks, q_vs, q_rp = burst[q]
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            q_ks,
                            q_vs,
                            q_rp,
                            high_masks_sub,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            1,
                            scale_log2,
                            with_relbias,
                        )
                if quad_subs < n_sub:
                    rem_s = n_sub - quad_subs
                    t0_0 = p_start + quad_subs * i32(16)
                    t0_1 = (rem_s > i32(1)).select(t0_0 + i32(16), t0_0)
                    t0_2 = (rem_s > i32(2)).select(t0_0 + i32(32), t0_0)
                    ks0, vs0, rp0 = _issue_subtile_16(
                        k_pb,
                        v_pb,
                        rel_proj_base,
                        page_tok_base + t0_0,
                        t0_0,
                        w_tok_off,
                        wave,
                        row_id,
                        r_dim,
                        pos,
                        rel_extent,
                        tok_stride_elems,
                        with_relbias,
                    )
                    ks1, vs1, rp1 = _issue_subtile_16(
                        k_pb,
                        v_pb,
                        rel_proj_base,
                        page_tok_base + t0_1,
                        t0_1,
                        w_tok_off,
                        wave,
                        row_id,
                        r_dim,
                        pos,
                        rel_extent,
                        tok_stride_elems,
                        with_relbias,
                    )
                    ks2, vs2, rp2 = _issue_subtile_16(
                        k_pb,
                        v_pb,
                        rel_proj_base,
                        page_tok_base + t0_2,
                        t0_2,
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
                        ks0,
                        vs0,
                        rp0,
                        high_masks_sub,
                        ms,
                        ls,
                        a0s,
                        a1s,
                        1,
                        scale_log2,
                        with_relbias,
                    )
                    if rem_s > i32(1):
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            ks1,
                            vs1,
                            rp1,
                            high_masks_sub,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            1,
                            scale_log2,
                            with_relbias,
                        )
                    if rem_s > i32(2):
                        ms, ls, a0s, a1s = _attend_4_tokens(
                            q_pairs,
                            r_vals,
                            ks2,
                            vs2,
                            rp2,
                            high_masks_sub,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            1,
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
                        1,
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
                p_lp = use_lead.select(lead_lp, full_end_page)
                p_ps = use_lead.select(lead_ps, i32(0))
                p_pe = use_lead.select(lead_pe, trail_pe)
                ms, ls, a0s, a1s = _attend_partial_page(
                    p_lp,
                    p_ps,
                    p_pe,
                    wave,
                    lane,
                    row_id,
                    d0,
                    r_dim,
                    q_pairs,
                    r_vals,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    row_base,
                    row_width,
                    f2s_base,
                    pos,
                    kvh_off_bytes,
                    ms,
                    ls,
                    a0s,
                    a1s,
                    Hkv,
                    1,
                    rel_extent,
                    page_tokens,
                    tok_stride_elems,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    with_relbias,
                )

            if full_start_page < full_end_page:
                if fx.const_expr(page_tokens == 16):
                    high_masks = _lane_halving_masks(lane)
                    n_full = full_end_page - full_start_page
                    quad_end = full_start_page + (n_full // i32(4)) * i32(4)
                    for lp in range(full_start_page, quad_end, i32(4)):
                        raw_ps = [
                            _load_table_entry_raw(
                                row_base,
                                row_width,
                                ((lp + i32(q)) * i32(16))
                                if kv_direct
                                else (lp + i32(q)),
                            )
                            for q in range(4)
                        ]
                        fx.rocdl.sched_barrier(0)
                        base_ps = _resolve_4_page_base_slots_from_raw(
                            raw_ps,
                            f2s_base,
                            page_tokens=16,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                        )
                        burst = []
                        for q in fx.range_constexpr(4):
                            k_pb, v_pb = _kv_page_bases_from_slot(
                                k_cache_base,
                                v_cache_base,
                                base_ps[q],
                                kvh_off_bytes,
                                Hkv,
                                16,
                                kv_nhd,
                            )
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
                            q_ks, q_vs, q_rp = burst[q]
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                q_ks,
                                q_vs,
                                q_rp,
                                high_masks,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                1,
                                scale_log2,
                                with_relbias,
                            )
                    if quad_end < full_end_page:
                        # Tail 1..3 full pages: issue all remaining pages in one burst.
                        rem = full_end_page - quad_end
                        lp0 = quad_end
                        lp1 = (rem > i32(1)).select(quad_end + i32(1), lp0)
                        lp2 = (rem > i32(2)).select(quad_end + i32(2), lp0)
                        r0 = _load_table_entry_raw(
                            row_base, row_width, (lp0 * i32(16)) if kv_direct else lp0
                        )
                        r1 = _load_table_entry_raw(
                            row_base, row_width, (lp1 * i32(16)) if kv_direct else lp1
                        )
                        r2 = _load_table_entry_raw(
                            row_base, row_width, (lp2 * i32(16)) if kv_direct else lp2
                        )
                        fx.rocdl.sched_barrier(0)
                        b0, b1, b2, _ = _resolve_4_page_base_slots_from_raw(
                            [r0, r1, r2, r0],
                            f2s_base,
                            page_tokens=16,
                            kv_direct=kv_direct,
                            use_swa_lut=use_swa_lut,
                        )
                        k0, v0 = _kv_page_bases_from_slot(
                            k_cache_base,
                            v_cache_base,
                            b0,
                            kvh_off_bytes,
                            Hkv,
                            16,
                            kv_nhd,
                        )
                        k1, v1 = _kv_page_bases_from_slot(
                            k_cache_base,
                            v_cache_base,
                            b1,
                            kvh_off_bytes,
                            Hkv,
                            16,
                            kv_nhd,
                        )
                        k2, v2 = _kv_page_bases_from_slot(
                            k_cache_base,
                            v_cache_base,
                            b2,
                            kvh_off_bytes,
                            Hkv,
                            16,
                            kv_nhd,
                        )
                        ks0, vs0, rp0 = _issue_subtile_16(
                            k0,
                            v0,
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
                        ks1, vs1, rp1 = _issue_subtile_16(
                            k1,
                            v1,
                            rel_proj_base,
                            lp1 * i32(16),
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
                        ks2, vs2, rp2 = _issue_subtile_16(
                            k2,
                            v2,
                            rel_proj_base,
                            lp2 * i32(16),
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
                            ks0,
                            vs0,
                            rp0,
                            high_masks,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            1,
                            scale_log2,
                            with_relbias,
                        )
                        if rem > i32(1):
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                ks1,
                                vs1,
                                rp1,
                                high_masks,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                1,
                                scale_log2,
                                with_relbias,
                            )
                        if rem > i32(2):
                            ms, ls, a0s, a1s = _attend_4_tokens(
                                q_pairs,
                                r_vals,
                                ks2,
                                vs2,
                                rp2,
                                high_masks,
                                ms,
                                ls,
                                a0s,
                                a1s,
                                1,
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
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            row_base,
                            row_width,
                            f2s_base,
                            pos,
                            kvh_off_bytes,
                            ms,
                            ls,
                            a0s,
                            a1s,
                            Hkv,
                            1,
                            rel_extent,
                            page_tokens,
                            tok_stride_elems,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            with_relbias,
                        )
    return ms, ls, a0s, a1s


@flyc.jit
def _attend_span_1h(
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    kv_table,
    r2t_base,
    f2s_base,
    attn_lds,
    row,
    req,
    head,
    kvh,
    pos,
    tok_start,
    tok_end,
    requests: int,
    Hq: int,
    Hkv: int,
    rel_extent: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    has_far_context: bool,
):
    """Single-head-per-CTA page-pipelined attention over ``[tok_start, tok_end)`` (zero global partials/atomics)."""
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

    q_pairs = [
        fx.Vector(
            mem.load(
                q_base,
                (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
                fx.BFloat16,
                2,
                mem.CachePolicy.AGENT,
            )
        )
    ]
    r_vals = [
        mem.load(
            r_base,
            (row * i32(Hq) + head) * i32(D_REL) + r_dim,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
        )
    ]
    fx.rocdl.sched_barrier(0)

    ms = [f32(NEG_LOG2)]
    ls = [f32(0.0)]
    a0s = [f32(0.0)]
    a1s = [f32(0.0)]

    row_base, row_width, f2s_b = _kv_req_setup(
        kv_table,
        r2t_base,
        f2s_base,
        req,
        requests=requests,
        table_width=table_width,
        kv_direct=kv_direct,
    )
    kvh_off_bytes, tok_stride_elems = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)
    row_id = lane // i32(D_REL)
    w_tok_off = wave * i32(4 * tok_stride_elems) + d0

    if fx.const_expr(has_far_context):
        ms, ls, a0s, a1s = _attend_hist_range_1h(
            tok_start,
            hist_mid,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            [f32(0.0)],
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            False,
        )

    if mid < tok_end:
        ms, ls, a0s, a1s = _attend_hist_range_1h(
            hist_mid,
            hist_end,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            r_vals,
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            True,
        )

        if (tok_start <= pos) & (pos < tok_end) & (wave == i32(WAVES - 1)):
            slot_cur, _ = _lookup_token_slot_uniform(
                row_base, row_width, f2s_b, pos, page_tokens, kv_direct, use_swa_lut
            )
            tok_byte_off = _kv_slot_byte_offset(slot_cur, kvh, Hkv, page_tokens, kv_nhd)
            k_cur_base = _u64(k_cache_base + tok_byte_off)
            v_cur_base = _u64(v_cache_base + tok_byte_off)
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
            qk = _read_qk_1(_qk_scores_1(q_pairs, k_pair, cur_masks, 1), 0, 1)
            bias = _read_relbias_1(
                _relbias_scores_4(r_vals, rp_val, cur_masks, 1), 0, 1
            )
            s_log2 = fm.fma(bias, f32(act.LOG2E), qk * f32(scale_log2))
            m_old = ms[0]
            m_new = _fmax(m_old, s_log2)
            alpha = _exp2(m_old - m_new)
            p = _exp2(s_log2 - m_new)
            ms = [m_new]
            ls = [ls[0] * alpha + p]
            a0s = [fm.fma(p, v_vec[0], a0s[0] * alpha)]
            a1s = [fm.fma(p, v_vec[1], a1s[0] * alpha)]

    lds_ml_base = WAVES * HEAD_DIM
    acc_off = wave * i32(HEAD_DIM) + d0
    attn_lds[acc_off] = a0s[0]
    attn_lds[acc_off + i32(1)] = a1s[0]
    if lane == i32(0):
        ml_off = i32(lds_ml_base) + wave * i32(2)
        attn_lds[ml_off] = ms[0]
        attn_lds[ml_off + i32(1)] = ls[0]
    fx.barrier()


@flyc.jit
def _load_kv_tile_verify_pol(
    tile_j0,
    span_start,
    span_end,
    n,
    g,
    k_cache_base,
    v_cache_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    kvh_off_bytes,
    Hkv: int,
    page_tokens: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    policy: mem.CachePolicy,
):
    """Load one 16-token KV tile ``[tile_j0 .. tile_j0 + 15]`` with a compile-time ``CachePolicy``."""
    j_tok = tile_j0 + n
    j_valid = (j_tok >= span_start) & (j_tok < span_end)
    fallback_j = (tile_j0 < span_start).select(span_start, tile_j0)
    j_safe = j_valid.select(j_tok, fallback_j)

    if fx.const_expr(page_tokens % 16 == 0):
        # tile_j0 is a multiple of 16, so [tile_j0 .. tile_j0 + 15] sits inside one physical page.
        # Query tok_rep = fallback_j (>= span_start) so evicted leading tokens on hybrid-SWA boundary pages
        # are never queried.
        lp = tile_j0 // i32(page_tokens)
        in_page_tile = tile_j0 % i32(page_tokens)
        in_page_rep = fallback_j - lp * i32(page_tokens)
        sbuf_ptr = _make_table_sbuf_ptr(row_base, row_width)
        t_idx = _rfl((lp * i32(page_tokens) + in_page_rep) if kv_direct else lp)
        raw_entry = _load_table_entry_scalar(sbuf_ptr, row_width, t_idx)
        page_base_slot = _resolve_page_base_slot_from_raw(
            raw_entry,
            in_page_rep,
            f2s_base,
            page_tokens=page_tokens,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
        )
        k_pb, v_pb = _kv_page_bases_from_slot(
            k_cache_base,
            v_cache_base,
            page_base_slot,
            kvh_off_bytes,
            Hkv,
            page_tokens,
            kv_nhd,
        )
        tok_stride_elems = (Hkv * HEAD_DIM) if kv_nhd else HEAD_DIM
        tok_in_page = in_page_tile + (j_safe - tile_j0)
        row_off = tok_in_page * i32(tok_stride_elems) + g * i32(8)
        ks = [
            fx.Vector(mem.load(k_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
            for k in range(4)
        ]
        vs = [
            fx.Vector(mem.load(v_pb, row_off + i32(k * 32), fx.BFloat16, 8, policy))
            for k in range(4)
        ]
    else:
        slot_n = _lookup_token_slot_lane(
            row_base, row_width, f2s_base, j_safe, page_tokens, kv_direct, use_swa_lut
        )
        tok_byte_off = _kv_slot_byte_offset(slot_n, kvh, Hkv, page_tokens, kv_nhd)
        col_off = fx.Int64(g * i32(16))
        k_lane_base = k_cache_base + tok_byte_off + col_off
        v_lane_base = v_cache_base + tok_byte_off + col_off
        ks = [_gather_bf16_8(k_lane_base + fx.Int64(k * 64), policy) for k in range(4)]
        vs = [_gather_bf16_8(v_lane_base + fx.Int64(k * 64), policy) for k in range(4)]
    return ks, vs, j_valid


@flyc.jit
def _load_kv_tile_verify(
    tile_j0,
    span_start,
    span_end,
    min_pos,
    n,
    g,
    k_cache_base,
    v_cache_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    kvh_off_bytes,
    Hkv: int,
    page_tokens: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    dynamic_agent: bool,
):
    """Load one 16-token KV tile using ``CACHED`` for historical pages and ``AGENT`` on draft-containing pages."""
    if fx.const_expr(not dynamic_agent):
        return _load_kv_tile_verify_pol(
            tile_j0,
            span_start,
            span_end,
            n,
            g,
            k_cache_base,
            v_cache_base,
            row_base,
            row_width,
            f2s_base,
            kvh,
            kvh_off_bytes,
            Hkv,
            page_tokens,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            mem.CachePolicy.CACHED,
        )
    ks = [tiled.zeros8() for _ in range(4)]
    vs = [tiled.zeros8() for _ in range(4)]
    j_valid = i32(0) != i32(0)
    if (tile_j0 + i32(15)) >= min_pos:
        ks, vs, j_valid = _load_kv_tile_verify_pol(
            tile_j0,
            span_start,
            span_end,
            n,
            g,
            k_cache_base,
            v_cache_base,
            row_base,
            row_width,
            f2s_base,
            kvh,
            kvh_off_bytes,
            Hkv,
            page_tokens,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            mem.CachePolicy.AGENT,
        )
    else:
        ks, vs, j_valid = _load_kv_tile_verify_pol(
            tile_j0,
            span_start,
            span_end,
            n,
            g,
            k_cache_base,
            v_cache_base,
            row_base,
            row_width,
            f2s_base,
            kvh,
            kvh_off_bytes,
            Hkv,
            page_tokens,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            mem.CachePolicy.CACHED,
        )
    return ks, vs, j_valid


@flyc.jit
def _poll_attn_done_iod(ctx, rt, ctrl_words, base: int, count: int, slot, done_tag):
    """Wave-0 thread-0 IOD-local poll on ``IodFlags(rt.sync, base, count)[slot] == done_tag``."""
    if (ctx.tid == i32(0)) & (ctrl_words[rtm.WorkerWord.ABORTED] == i32(0)):
        flags = IodFlags(rt.sync, base, count)
        start = rtm.realtime()
        timed_out = i32(0)
        ready = i32(0)
        while (ready == i32(0)) & (timed_out == i32(0)):
            seen = flags.load(slot)
            ready = (seen == done_tag).select(i32(1), i32(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == i32(0)):
                timed_out = i32(1)
        if timed_out != i32(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = i32(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def _merge_wid_range_for_head_8way(bufs, start_wid, count, stride, m_idx, M_Q: int, d0):
    """8-way batched online-softmax merge over ``count`` ragged-global splits (strided by ``stride``) for query ``m_idx``."""
    top = f32(NEG_LOG2)
    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    n8 = (count // i32(8)) * i32(8)
    for kb in range(i32(0), n8, i32(8)):
        mls = [
            bufs.ink_attn_ml.vload(
                ((start_wid + (kb + i32(j)) * stride) * i32(M_Q) + m_idx) * i32(2), 2
            )
            for j in range(8)
        ]
        pvs = [
            bufs.ink_attn_part.vload(
                ((start_wid + (kb + i32(j)) * stride) * i32(M_Q) + m_idx)
                * i32(HEAD_DIM)
                + d0,
                2,
            )
            for j in range(8)
        ]
        fx.rocdl.sched_barrier(0)
        m_new = top
        for j in fx.range_constexpr(8):
            has_j = mls[j][1] > f32(0.0)
            m_new = has_j.select(_fmax(m_new, mls[j][0]), m_new)
        has_acc = den > f32(0.0)
        alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
        den = den * alpha
        o0 = o0 * alpha
        o1 = o1 * alpha
        for j in fx.range_constexpr(8):
            has_j = mls[j][1] > f32(0.0)
            w = has_j.select(_exp2(mls[j][0] - m_new), f32(0.0))
            den = den + w * mls[j][1]
            o0 = has_j.select(fm.fma(w, pvs[j][0], o0), o0)
            o1 = has_j.select(fm.fma(w, pvs[j][1], o1), o1)
        top = m_new
    for k in range(n8, count):
        slot = (start_wid + k * stride) * i32(M_Q) + m_idx
        ml = bufs.ink_attn_ml.vload(slot * i32(2), 2)
        pv = bufs.ink_attn_part.vload(slot * i32(HEAD_DIM) + d0, 2)
        fx.rocdl.sched_barrier(0)
        has_k = ml[1] > f32(0.0)
        has_acc = den > f32(0.0)
        m_new = has_k.select(has_acc.select(_fmax(top, ml[0]), ml[0]), top)
        alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
        beta = has_k.select(_exp2(ml[0] - m_new), f32(0.0))
        den = has_k.select(den * alpha + beta * ml[1], den)
        o0 = has_k.select(fm.fma(beta, pv[0], o0 * alpha), o0)
        o1 = has_k.select(fm.fma(beta, pv[1], o1 * alpha), o1)
        top = m_new
    return top, den, o0, o1


@flyc.jit
def _merge_static_splits_8way(bufs, slot_head, kv_splits: int, d0):
    """8-way batched online-softmax merge over ``kv_splits`` contiguous static splits."""
    top = f32(NEG_LOG2)
    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    for kb in fx.range_constexpr(0, kv_splits, 8):
        chunk = min(8, kv_splits - kb)
        mls = [
            bufs.ink_attn_ml.vload((slot_head + i32(kb + j)) * i32(2), 2)
            for j in range(chunk)
        ]
        pvs = [
            bufs.ink_attn_part.vload((slot_head + i32(kb + j)) * i32(HEAD_DIM) + d0, 2)
            for j in range(chunk)
        ]
        fx.rocdl.sched_barrier(0)
        m_new = top
        for j in fx.range_constexpr(chunk):
            has_j = mls[j][1] > f32(0.0)
            m_new = has_j.select(_fmax(m_new, mls[j][0]), m_new)
        has_acc = den > f32(0.0)
        alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
        den = den * alpha
        o0 = o0 * alpha
        o1 = o1 * alpha
        for j in fx.range_constexpr(chunk):
            has_j = mls[j][1] > f32(0.0)
            w = has_j.select(_exp2(mls[j][0] - m_new), f32(0.0))
            den = den + w * mls[j][1]
            o0 = has_j.select(fm.fma(w, pvs[j][0], o0), o0)
            o1 = has_j.select(fm.fma(w, pvs[j][1], o1), o1)
        top = m_new
    return top, den, o0, o1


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
        if fx.const_expr(write_gated):
            qi = m_idx // i32(gqa)
            h_local = m_idx % i32(gqa)
            row = req * i32(q_width) + qi
            head = kvh * i32(gqa) + h_local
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
            top, den, o0, o1 = _merge_wid_range_for_head_8way(
                bufs, start_wid, count, stride, m_idx, M_Q, d0
            )
            _write_gated_head_loaded(
                bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq
            )
        else:
            top, den, o0, o1 = _merge_wid_range_for_head_8way(
                bufs, start_wid, count, stride, m_idx, M_Q, d0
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
        fx.rocdl.ds_bpermute(fx.Int32.ir_type, src_lane * i32(4), val.bitcast(fx.Int32))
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
):
    """MFMA RelBias (with scalar fallback when ``gqa > TILE``) + online softmax + P@V MFMAs for one 16-token KV tile."""
    rp_wave_base = i32(rp_lds_bf16_base) + wave * i32(32 * VERIFY_RP_STRIDE)
    dist_lo = min_pos - (tile_j0 + i32(15))
    if fx.const_expr(with_relbias):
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
        has_prev = l_old > f32(0.0)
        m_new = has_prev.select(_fmax(m_old, m_blk), m_blk)
        alpha = has_prev.select(_exp2(m_old - m_new), f32(0.0))
        probs = [valids[e].select(_exp2(scs[e] - m_new), f32(0.0)) for e in range(4)]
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
    return new_ms, new_ls, new_o_acc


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
    pos_qis,
    min_pos,
    span_ok,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    kvh_off_bytes,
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
    Hkv: int,
    rel_extent: int,
    page_tokens: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    is_global: bool,
    with_relbias: bool,
    dynamic_agent: bool,
):
    """Guarded-prefetch, non-overlapping-KV, MFMA-RelBias 4-wave loop over ``[span_start, span_end)``."""
    if span_start < span_end:
        base_j0 = (span_start // i32(16)) * i32(16)
        w_first = base_j0 + wave * i32(16)
        if w_first < span_end:
            n_w_tiles = (span_end - w_first + i32(63)) // i32(64)
            cur_k, cur_v, cur_valid = _load_kv_tile_verify(
                w_first,
                span_start,
                span_end,
                min_pos,
                n,
                g,
                k_cache_base,
                v_cache_base,
                row_base,
                row_width,
                f2s_base,
                kvh,
                kvh_off_bytes,
                Hkv,
                page_tokens,
                kv_nhd,
                kv_direct,
                use_swa_lut,
                dynamic_agent,
            )
            for step_i in range(i32(0), n_w_tiles):
                cur_j0 = w_first + step_i * i32(64)
                has_nxt = (step_i + i32(1)) < n_w_tiles

                # Stage 1: V -> LDS + K @ Q^T MFMAs (frees cur_k & cur_v before issuing nxt).
                scores = [tiled.zeros4() for _ in range(n_q_tiles)]
                for k in fx.range_constexpr(4):
                    v_clean = cur_valid.select(cur_v[k], tiled.zeros8())
                    v_at = fx.get_scalar(
                        fx.crd2idx((wave, i32(4 * k) + g, n, i32(0)), v_layout)
                    )
                    for e in fx.range_constexpr(8):
                        attn_lds_bf16[v_at + i32(e)] = v_clean[e]
                    k_clean = cur_valid.select(cur_k[k], tiled.zeros8())
                    for qt in fx.range_constexpr(n_q_tiles):
                        scores[qt] = tiled.mma(k_clean, qs[qt][k], scores[qt])

                # Guarded prefetch for next tile only when has_nxt (saves 32+ VGPRs and skips tail reloads).
                if has_nxt:
                    cur_k, cur_v, cur_valid = _load_kv_tile_verify(
                        cur_j0 + i32(64),
                        span_start,
                        span_end,
                        min_pos,
                        n,
                        g,
                        k_cache_base,
                        v_cache_base,
                        row_base,
                        row_width,
                        f2s_base,
                        kvh,
                        kvh_off_bytes,
                        Hkv,
                        page_tokens,
                        kv_nhd,
                        kv_direct,
                        use_swa_lut,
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
                )
    return ms, ls, o_acc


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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
    req,
    kvh,
    tok_start,
    tok_end,
    wid,
    split,
    direct_store,
    *,
    requests: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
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
    qs, pos_ms, lo_ms = [], [], []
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
        qs.append(q_slices)
        pos_ms.append(p_m)
        lo_ms.append(lo_m)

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

    ms = [f32(NEG_LOG2) for _ in range(n_q_tiles)]
    ls = [f32(0.0) for _ in range(n_q_tiles)]
    o_acc = [[tiled.zeros4() for _ in range(8)] for _ in range(n_q_tiles)]

    if any_live & (tok_start < tok_end):
        row_base, row_width, f2s_b = _kv_req_setup(
            bufs.ink_kv_table,
            r2t_base,
            f2s_base,
            req,
            requests=requests,
            table_width=table_width,
            kv_direct=kv_direct,
        )
        kvh_off_bytes, _ = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)

        # Partition [tok_start, tok_end) at a 16-token boundary into:
        # 1. Far historical [tok_start, far_end): CACHED, zero RelBias (global / window > rel_extent only)
        # 2. Near + draft [far_end, tok_end): CACHED (< min_pos) / AGENT (>= min_pos), exact RelBias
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
                pos_qis,
                min_pos,
                span_ok,
                k_cache_base,
                v_cache_base,
                rel_proj_base,
                row_base,
                row_width,
                f2s_b,
                kvh,
                kvh_off_bytes,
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
                Hkv=Hkv,
                rel_extent=rel_extent,
                page_tokens=page_tokens,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                is_global=is_global,
                with_relbias=False,
                dynamic_agent=False,
            )
        else:
            far_end = tok_start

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
            pos_qis,
            min_pos,
            span_ok,
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            kvh_off_bytes,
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
            Hkv=Hkv,
            rel_extent=rel_extent,
            page_tokens=page_tokens,
            kv_nhd=kv_nhd,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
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
    ragged_global: bool,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    wait_gate_tag=None,
):
    """Shared-KV split-KV RelBias verify attention (``q_width > 1``) with parallel head-sliced split-KV merge.

    Zero-rearmed atomic arrival counters stay in ``ink_attn_cnt`` (all reset to ``0`` by the last
    arriver before phase exit), while monotonic CUDAGraph-safe completion tags live in dedicated
    disjoint ``IodFlags`` regions that never overlap Island B/C (``ROUTE_READY`` / ``EXP_DONE``) or
    concurrent ``gate_attn`` (``HEAD_DONE``):
    - Pair ``done_tag`` (``sub_id=4``): ``INK_IOD_VERIFY_PAIR_BASE`` (32 slots, indexed by ``rk``)
    - L1 group ``done_tag_l1`` (``sub_id=5``): ``INK_IOD_VERIFY_L1_BASE`` (256 strided odd slots, ``g_wid * 2``)
    """
    requests = rows // q_width
    M_Q = q_width * gqa
    max_merge_ctas = min(-(-M_Q // WAVES), MERGE_FAN)
    pair_done_cap = iod.INK_IOD_VERIFY_PAIR_CAP
    l1_done_stride = iod.INK_IOD_VERIFY_L1_STRIDE
    l1_done_span = MAX_GLOBAL_WORK * l1_done_stride
    use_iod_par = bool(rtm.IOD_SYNC) and (requests * Hkv <= pair_done_cap)

    if fx.const_expr(is_global and ragged_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        if work0_splits >= i32(0):
            use_worklist = work0_splits > i32(0)
            total_u = use_worklist.select(i32(MAX_GLOBAL_WORK), i32(requests * Hkv))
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
                    w_off = u * i32(GLOBAL_WORK_STRIDE)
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
                        k_cache_base,
                        v_cache_base,
                        rel_proj_base,
                        r2t_base,
                        f2s_base,
                        req,
                        kvh,
                        tok_start,
                        tok_end,
                        u,
                        i32(0),
                        direct_store,
                        requests=requests,
                        q_width=q_width,
                        Hq=Hq,
                        Hkv=Hkv,
                        gqa=gqa,
                        rel_extent=rel_extent,
                        window=window,
                        kv_splits=kv_splits,
                        page_tokens=page_tokens,
                        table_width=table_width,
                        kv_nhd=kv_nhd,
                        kv_direct=kv_direct,
                        use_swa_lut=use_swa_lut,
                        scale_log2=scale_log2,
                        is_global=True,
                        ragged_store=True,
                        wait_gate_tag=wait_gate_tag,
                    )
                    if ~direct_store:
                        rk = req * i32(Hkv) + kvh
                        pair_cnt_idx = i32(MAX_GLOBAL_WORK) + rk
                        if row_splits <= i32(32):
                            seen = tiled.arrive(
                                ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                            )
                            is_last = seen == (row_splits - i32(1))
                            if is_last:
                                if ctx.tid == i32(0):
                                    bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                                rtm.wait_stores()
                                if fx.const_expr(use_iod_par):  # noqa: SIM102
                                    if ctx.tid == i32(0):
                                        IodFlags(
                                            rt.sync,
                                            iod.INK_IOD_VERIFY_PAIR_BASE,
                                            pair_done_cap,
                                        ).store(rk, done_tag)
                            if fx.const_expr(use_iod_par):
                                n_merge = (row_splits < i32(max_merge_ctas)).select(
                                    row_splits, i32(max_merge_ctas)
                                )
                                if split_idx < n_merge:
                                    if ~is_last:
                                        _poll_attn_done_iod(
                                            ctx,
                                            rt,
                                            pages.control,
                                            iod.INK_IOD_VERIFY_PAIR_BASE,
                                            pair_done_cap,
                                            rk,
                                            done_tag,
                                        )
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
                                if is_last:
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
                                        i32(0),
                                        i32(1),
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

                            if fx.const_expr(use_iod_par):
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
                                        if ctx.tid == i32(0):
                                            IodFlags(
                                                rt.sync,
                                                iod.INK_IOD_VERIFY_L1_BASE,
                                                l1_done_span,
                                            ).store(
                                                g_wid * i32(l1_done_stride), done_tag_l1
                                            )
                                    n_l1 = (grp_len < i32(max_merge_ctas)).select(
                                        grp_len, i32(max_merge_ctas)
                                    )
                                    if in_grp < n_l1:
                                        if ~is_last_g:
                                            _poll_attn_done_iod(
                                                ctx,
                                                rt,
                                                pages.control,
                                                iod.INK_IOD_VERIFY_L1_BASE,
                                                l1_done_span,
                                                g_wid * i32(l1_done_stride),
                                                done_tag_l1,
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
                                        ctx,
                                        pages.arg_idx,
                                        bufs.ink_attn_cnt,
                                        pair_cnt_idx,
                                    )
                                    is_last_l2 = seen_l2 == (total_l1_arrivals - i32(1))
                                    if is_last_l2:
                                        if ctx.tid == i32(0):
                                            bufs.ink_attn_cnt.store(
                                                pair_cnt_idx, i32(0)
                                            )
                                        rtm.wait_stores()
                                        if ctx.tid == i32(0):
                                            IodFlags(
                                                rt.sync,
                                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                                pair_done_cap,
                                            ).store(rk, done_tag)
                                    if split_idx < i32(max_merge_ctas):
                                        if ~is_last_l2:
                                            _poll_attn_done_iod(
                                                ctx,
                                                rt,
                                                pages.control,
                                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                                pair_done_cap,
                                                rk,
                                                done_tag,
                                            )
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
                            else:
                                if tiled.arrive(
                                    ctx, pages.arg_idx, bufs.ink_attn_cnt, g_wid
                                ) == grp_len - i32(1):
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_cnt.store(g_wid, i32(0))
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
                                        i32(0),
                                        i32(1),
                                        q_width,
                                        Hq,
                                        gqa,
                                        False,
                                    )
                                    if tiled.arrive(
                                        ctx,
                                        pages.arg_idx,
                                        bufs.ink_attn_cnt,
                                        pair_cnt_idx,
                                    ) == num_groups - i32(1):
                                        if ctx.tid == i32(0):
                                            bufs.ink_attn_cnt.store(
                                                pair_cnt_idx, i32(0)
                                            )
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
                                            i32(0),
                                            i32(1),
                                            q_width,
                                            Hq,
                                            gqa,
                                            True,
                                        )
                    fx.barrier()
    else:
        total_units = requests * Hkv * kv_splits
        n_merge_const = min(kv_splits, max_merge_ctas)
        do_par = (
            (ctx.workers >= i32(total_units)) if use_iod_par else (i32(0) != i32(0))
        )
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

            if fx.const_expr(is_global):
                lo_0 = i32(0)
            else:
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
                k_cache_base,
                v_cache_base,
                rel_proj_base,
                r2t_base,
                f2s_base,
                req,
                kvh,
                tok_start,
                tok_end,
                wid,
                split,
                i32(kv_splits) == i32(1),
                requests=requests,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                page_tokens=page_tokens,
                table_width=table_width,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                is_global=is_global,
                ragged_store=False,
                wait_gate_tag=wait_gate_tag,
            )
            fx.barrier()
            if fx.const_expr(kv_splits > 1):
                cnt_idx = rk
                seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_attn_cnt, cnt_idx)
                is_last = seen == i32(kv_splits - 1)
                if is_last:
                    if ctx.tid == i32(0):
                        bufs.ink_attn_cnt.store(cnt_idx, i32(0))
                    rtm.wait_stores()
                    if fx.const_expr(use_iod_par):  # noqa: SIM102
                        if ctx.tid == i32(0):
                            IodFlags(
                                rt.sync, iod.INK_IOD_VERIFY_PAIR_BASE, pair_done_cap
                            ).store(rk, done_tag)
                do_merge = do_par.select(split < i32(n_merge_const), is_last)
                if do_merge:
                    if fx.const_expr(use_iod_par):  # noqa: SIM102
                        if do_par & (~is_last):
                            _poll_attn_done_iod(
                                ctx,
                                rt,
                                pages.control,
                                iod.INK_IOD_VERIFY_PAIR_BASE,
                                pair_done_cap,
                                rk,
                                done_tag,
                            )
                    if fx.const_expr(wait_gate_tag is not None):
                        _poll_gate_ready(
                            ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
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
                        if fx.const_expr(kv_splits <= MERGE_FAN):
                            mls = [
                                bufs.ink_attn_ml.vload((slot_head + i32(k)) * i32(2), 2)
                                for k in range(kv_splits)
                            ]
                            pvs = [
                                bufs.ink_attn_part.vload(
                                    (slot_head + i32(k)) * i32(HEAD_DIM) + d0, 2
                                )
                                for k in range(kv_splits)
                            ]
                            fx.rocdl.sched_barrier(0)
                            top, den, o0, o1 = _reduce_loaded_partials(
                                mls, pvs, kv_splits
                            )
                        else:
                            top, den, o0, o1 = _merge_static_splits_8way(
                                bufs, slot_head, kv_splits, d0
                            )
                        _write_gated_head_loaded(
                            bufs, row_q, head, d0, top, den, o0, o1, sink, g_raw, Hq
                        )


def _make_table_sbuf_ptr(row_base: fx.Int64, row_width: fx.Int32):
    """Wave-uniform SMEM buffer descriptor for ``req_to_token`` / ``kv_table`` row."""
    gptr = fx.inttoptr(
        fx.PointerType.get(
            fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
        ),
        row_base,
    )
    return fx.rocdl.make_buffer_ptr(
        gptr, num_records_bytes=fx.Int64(row_width) * fx.Int64(4)
    )


def _load_table_entry_scalar(sbuf_ptr, row_width: fx.Int32, idx: fx.Int32) -> fx.Int32:
    """Issue a wave-uniform SMEM load (``s_buffer_load_dword``, independent of ``vmcnt``)."""
    safe = (idx < i32(0)).select(i32(0), idx)
    safe = (safe >= row_width).select(row_width - i32(1), safe)
    return fx.rocdl.s_buffer_load(sbuf_ptr, safe, count=1, cache_modifier=0)


def _lds_write_bf16_8(v_lds_ptr, elem_off, vec8: fx.Vector):
    """128-bit vectorized LDS store of 8 aligned BF16 elements (``ds_write_b128``)."""
    ptr_i32 = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), v_lds_ptr
    )
    view = fx.make_view(ptr_i32 + (elem_off >> i32(1)), fx.make_layout((4,), (1,)))
    frag = fx.make_rmem_tensor(4, fx.Int32)
    frag.store(vec8.bitcast(fx.Int32))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), frag, view)


FAR_KV_POLICY = mem.CachePolicy.NT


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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    kvh_off_bytes,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    rp_lds_ptr,
    rp_layout,
    m_acc,
    l_acc,
    o_acc,
    *,
    Hkv: int,
    rel_extent: int,
    page_tokens: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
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
                w_first,
                span_start,
                span_end,
                pos,
                n,
                g,
                k_cache_base,
                v_cache_base,
                row_base,
                row_width,
                f2s_base,
                kvh,
                kvh_off_bytes,
                Hkv,
                page_tokens,
                kv_nhd,
                kv_direct,
                use_swa_lut,
                dynamic_agent,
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
                        k_cache_base,
                        v_cache_base,
                        row_base,
                        row_width,
                        f2s_base,
                        kvh,
                        kvh_off_bytes,
                        Hkv,
                        page_tokens,
                        kv_nhd,
                        kv_direct,
                        use_swa_lut,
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    row_base,
    row_width,
    f2s_base,
    kvh,
    kvh_off_bytes,
    attn_lds_bf16,
    v_lds_ptr,
    v_layout,
    rp_lds_ptr,
    rp_layout,
    m_acc,
    l_acc,
    o_acc,
    *,
    Hkv: int,
    rel_extent: int,
    page_tokens: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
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
                sbuf_ptr = _make_table_sbuf_ptr(row_base, row_width)
                tok_stride_elems = (Hkv * HEAD_DIM) if kv_nhd else HEAD_DIM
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
                    if fx.const_expr(kv_direct)
                    else (full_start // i32(page_tokens))
                )
                raw0 = _load_table_entry_scalar(sbuf_ptr, row_width, blk0_tidx)
                pb0 = _resolve_page_base_slot_from_raw(
                    raw0,
                    blk0_in_page,
                    f2s_base,
                    page_tokens=page_tokens,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
                )
                k_pb, v_pb = _kv_page_bases_from_slot(
                    k_cache_base,
                    v_cache_base,
                    pb0,
                    kvh_off_bytes,
                    Hkv,
                    page_tokens,
                    kv_nhd,
                )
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
                        if fx.const_expr(kv_direct)
                        else (nxt_j0 // i32(page_tokens))
                    )
                    # Issue SMEM lookup for next 128-tok page + Half 1 KV loads on current page.
                    nxt_raw = _load_table_entry_scalar(sbuf_ptr, row_width, nxt_tidx)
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

                    nxt_pb = _resolve_page_base_slot_from_raw(
                        nxt_raw,
                        nxt_in_page,
                        f2s_base,
                        page_tokens=page_tokens,
                        kv_direct=kv_direct,
                        use_swa_lut=use_swa_lut,
                    )
                    nxt_k_pb, nxt_v_pb = _kv_page_bases_from_slot(
                        k_cache_base,
                        v_cache_base,
                        nxt_pb,
                        kvh_off_bytes,
                        Hkv,
                        page_tokens,
                        kv_nhd,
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
            seg0_lo = span_start
            seg0_hi = has_full.select(full_start, span_end)
            seg1_lo = has_full.select(full_end, span_end)
            seg1_hi = span_end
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
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    row_base,
                    row_width,
                    f2s_base,
                    kvh,
                    kvh_off_bytes,
                    attn_lds_bf16,
                    v_lds_ptr,
                    v_layout,
                    rp_lds_ptr,
                    rp_layout,
                    m_acc,
                    l_acc,
                    o_acc,
                    Hkv=Hkv,
                    rel_extent=rel_extent,
                    page_tokens=page_tokens,
                    kv_nhd=kv_nhd,
                    kv_direct=kv_direct,
                    use_swa_lut=use_swa_lut,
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
        k_cache_base,
        v_cache_base,
        rel_proj_base,
        row_base,
        row_width,
        f2s_base,
        kvh,
        kvh_off_bytes,
        attn_lds_bf16,
        v_lds_ptr,
        v_layout,
        rp_lds_ptr,
        rp_layout,
        m_acc,
        l_acc,
        o_acc,
        Hkv=Hkv,
        rel_extent=rel_extent,
        page_tokens=page_tokens,
        kv_nhd=kv_nhd,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
        scale_log2=scale_log2,
        with_relbias=with_relbias,
        dynamic_agent=dynamic_agent,
    )


@flyc.jit
def _attend_span_q1_mfma(
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    kv_table,
    r2t_base,
    f2s_base,
    attn_lds,
    row,
    req,
    kvh,
    pos,
    tok_start,
    tok_end,
    requests: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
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
    """Drop-in replacement for ``_attend_span`` using ONE 16-row MFMA tile for ``gqa=6`` heads (``rows >= 4`` ``q=1``).

    When ``kv_tag is not None``, preserves narrow per-group IOD waiting: polls only own ``Q | R``
    before loading ``Q``/``R`` and defers own ``K/V`` polling to the single fresh split containing
    ``tok == pos`` (after the far-context loop when far tokens exist).
    """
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
        _poll_iod_mask(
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
    r_f32 = fx.Vector(mem.load(r_base, r_off, fx.Float32, 4, mem.CachePolicy.AGENT))
    r_bf16 = r_f32.to(fx.BFloat16).bitcast(fx.Int16)
    fx.rocdl.sched_barrier(0)

    m_acc = f32(NEG_LOG2)
    l_acc = f32(0.0)
    o_acc = [tiled.zeros4() for _ in range(8)]

    if tok_start < tok_end:
        row_base, row_width, f2s_b = _kv_req_setup(
            kv_table,
            r2t_base,
            f2s_base,
            req,
            requests=requests,
            table_width=table_width,
            kv_direct=kv_direct,
        )
        kvh_off_bytes, _ = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)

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
                k_cache_base,
                v_cache_base,
                rel_proj_base,
                row_base,
                row_width,
                f2s_b,
                kvh,
                kvh_off_bytes,
                attn_lds_bf16,
                v_lds_ptr,
                v_layout,
                rp_lds_ptr,
                rp_layout,
                m_acc,
                l_acc,
                o_acc,
                Hkv=Hkv,
                rel_extent=rel_extent,
                page_tokens=page_tokens,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                with_relbias=False,
                dynamic_agent=False,
            )
            if fx.const_expr(kv_tag is not None):  # noqa: SIM102
                if defer_kv:
                    _poll_iod_mask(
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
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            kvh_off_bytes,
            attn_lds_bf16,
            v_lds_ptr,
            v_layout,
            rp_lds_ptr,
            rp_layout,
            m_acc,
            l_acc,
            o_acc,
            Hkv=Hkv,
            rel_extent=rel_extent,
            page_tokens=page_tokens,
            kv_nhd=kv_nhd,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    ragged_global: bool,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    done_tag=None,
    done_tag_l1=None,
    wait_gate_tag=None,
):
    """Standard split-KV RelBias decode attention (ragged global or static local/global)."""
    requests = rows // q_width
    if fx.const_expr(q_width > 1):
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
            k_cache_base=k_cache_base,
            v_cache_base=v_cache_base,
            rel_proj_base=rel_proj_base,
            r2t_base=r2t_base,
            f2s_base=f2s_base,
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
            ragged_global=ragged_global,
            page_tokens=page_tokens,
            table_width=table_width,
            kv_nhd=kv_nhd,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
            scale_log2=scale_log2,
            wait_gate_tag=wait_gate_tag,
        )
        return
    q1_mfma = use_q1_mfma(rows, q_width, gqa, page_tokens, kv_nhd)
    if fx.const_expr(is_global and ragged_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        if work0_splits > i32(0):
            if wid < i32(MAX_GLOBAL_WORK):
                w_off = wid * i32(GLOBAL_WORK_STRIDE)
                w0 = bufs.ink_global_work.vload(w_off, 4)
                w1 = bufs.ink_global_work.vload(w_off + i32(4), 4)
                row = _rfl(w0[0])
                kvh = _rfl(w0[1])
                tok_start = _rfl(w0[2])
                tok_end = _rfl(w0[3])
                split_idx = _rfl(w1[0])
                row_splits = _rfl(w1[1])
                pair_base = _rfl(w1[2])
                valid = _rfl(w1[3])

                if valid != i32(0):
                    req = _rfl(row // i32(q_width))
                    pos = _rfl(bufs.ink_positions.load(row))
                    if fx.const_expr(q1_mfma):
                        _attend_span_q1_mfma(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            tok_start,
                            tok_end,
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                        )
                    else:
                        _attend_span(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            tok_start,
                            tok_end,
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                        )

                    if row_splits == i32(1):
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
                        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                            h_local = i32(h_it * WAVES) + wave
                            if h_local < i32(gqa):
                                head = kvh * i32(gqa) + h_local
                                top, den, o0, o1 = _lds_merge_head(
                                    pages.ink_attn_lds, h_local, d0, gqa
                                )
                                _write_gated_head(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    head,
                                    d0,
                                    top,
                                    den,
                                    o0,
                                    o1,
                                    Hq,
                                )
                    else:
                        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                            h_local = i32(h_it * WAVES) + wave
                            if h_local < i32(gqa):
                                top, den, o0, o1 = _lds_merge_head(
                                    pages.ink_attn_lds, h_local, d0, gqa
                                )
                                slot = wid * i32(gqa) + h_local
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
                                _merge_wid_range_all_heads(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    kvh,
                                    wave,
                                    lane,
                                    d0,
                                    pair_base,
                                    row_splits,
                                    i32(1),
                                    i32(0),
                                    Hq,
                                    gqa,
                                    True,
                                )
                        else:
                            grp = split_idx // i32(MERGE_FAN)
                            g_wid = pair_base + grp * i32(MERGE_FAN)
                            rem = row_splits - grp * i32(MERGE_FAN)
                            grp_len = (rem < i32(MERGE_FAN)).select(rem, i32(MERGE_FAN))
                            num_groups = (row_splits + i32(MERGE_FAN - 1)) // i32(
                                MERGE_FAN
                            )
                            if tiled.arrive(
                                ctx, pages.arg_idx, bufs.ink_attn_cnt, g_wid
                            ) == grp_len - i32(1):
                                if ctx.tid == i32(0):
                                    bufs.ink_attn_cnt.store(g_wid, i32(0))
                                _merge_wid_range_all_heads(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    kvh,
                                    wave,
                                    lane,
                                    d0,
                                    g_wid,
                                    grp_len,
                                    i32(1),
                                    i32(MAX_GLOBAL_WORK) + g_wid,
                                    Hq,
                                    gqa,
                                    False,
                                )
                                if tiled.arrive(
                                    ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                                ) == num_groups - i32(1):
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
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
                                    _merge_wid_range_all_heads(
                                        bufs,
                                        sink_base,
                                        gate_base,
                                        row,
                                        kvh,
                                        wave,
                                        lane,
                                        d0,
                                        i32(MAX_GLOBAL_WORK) + pair_base,
                                        num_groups,
                                        i32(MERGE_FAN),
                                        i32(0),
                                        Hq,
                                        gqa,
                                        True,
                                    )
        elif work0_splits == i32(0):
            # Fallback 1-split-per-pair striding when live_pairs > workers or worklist is uninitialized.
            total_pairs = rows * Hkv
            for rk in range(wid, i32(total_pairs), ctx.workers):
                row = _rfl(rk // i32(Hkv))
                kvh = _rfl(rk % i32(Hkv))
                req = _rfl(row // i32(q_width))
                pos = _rfl(bufs.ink_positions.load(row))
                if pos >= i32(0):
                    if fx.const_expr(q1_mfma):
                        _attend_span_q1_mfma(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            i32(0),
                            pos + i32(1),
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                        )
                    else:
                        _attend_span(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            i32(0),
                            pos + i32(1),
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                        )
                    if fx.const_expr(wait_gate_tag is not None):
                        _poll_gate_ready(
                            ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
                        )
                    for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                        h_local = i32(h_it * WAVES) + wave
                        if h_local < i32(gqa):
                            head = kvh * i32(gqa) + h_local
                            top, den, o0, o1 = _lds_merge_head(
                                pages.ink_attn_lds, h_local, d0, gqa
                            )
                            _write_gated_head(
                                bufs,
                                sink_base,
                                gate_base,
                                row,
                                head,
                                d0,
                                top,
                                den,
                                o0,
                                o1,
                                Hq,
                            )
                    fx.barrier()
    else:
        total_units = rows * Hkv * kv_splits
        for unit in range(wid, i32(total_units), ctx.workers):
            split = _rfl(unit % i32(kv_splits))
            rk = _rfl(unit // i32(kv_splits))
            row = _rfl(rk // i32(Hkv))
            kvh = _rfl(rk % i32(Hkv))
            req = _rfl(row // i32(q_width))

            pos = _rfl(bufs.ink_positions.load(row))
            live_row = pos >= i32(0)

            if fx.const_expr(is_global):
                lo = i32(0)
            else:
                cand = pos - i32(window - 1)
                lo = (cand > i32(0)).select(cand, i32(0))
            total_toks = live_row.select(pos - lo + i32(1), i32(0))
            per = (total_toks + i32(kv_splits - 1)) // i32(kv_splits)
            limit = live_row.select(pos + i32(1), lo)
            tok_start = lo + split * per
            tok_start = (tok_start > limit).select(limit, tok_start)
            tok_end = tok_start + per
            tok_end = (tok_end > limit).select(limit, tok_end)

            if fx.const_expr(q1_mfma):
                _attend_span_q1_mfma(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    requests,
                    Hq,
                    Hkv,
                    gqa,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    bool(is_global or window > rel_extent),
                )
            else:
                _attend_span(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    requests,
                    Hq,
                    Hkv,
                    gqa,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    bool(is_global or window > rel_extent),
                )

            if fx.const_expr(kv_splits == 1):
                if fx.const_expr(wait_gate_tag is not None):
                    _poll_gate_ready(
                        ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
                    )
                for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                    h_local = i32(h_it * WAVES) + wave
                    if h_local < i32(gqa):
                        head = kvh * i32(gqa) + h_local
                        top, den, o0, o1 = _lds_merge_head(
                            pages.ink_attn_lds, h_local, d0, gqa
                        )
                        _write_gated_head(
                            bufs,
                            sink_base,
                            gate_base,
                            row,
                            head,
                            d0,
                            top,
                            den,
                            o0,
                            o1,
                            Hq,
                        )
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
                    if fx.const_expr(
                        kv_splits <= MERGE_FAN and wait_gate_tag is not None
                    ):
                        _poll_gate_ready(
                            ctx, rt, pages, i32(0), Hq, wait_gate_tag, single_head=False
                        )
                    _merge_splits_all_heads(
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
                        Hq,
                        gqa,
                        kv_splits,
                        kv_splits <= MERGE_FAN,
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
                            _merge_splits_all_heads(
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
                                Hq,
                                gqa,
                                kv_splits,
                                True,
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
    if count == i32(4):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + i32(k)) * i32(2), 2) for k in range(4)
        ]
        pvs = [
            bufs.ink_attn_part.vload((base_slot + i32(k)) * i32(HEAD_DIM) + d0, 2)
            for k in range(4)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, 4)
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)
    elif count == i32(2):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + i32(k)) * i32(2), 2) for k in range(2)
        ]
        pvs = [
            bufs.ink_attn_part.vload((base_slot + i32(k)) * i32(HEAD_DIM) + d0, 2)
            for k in range(2)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, 2)
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)
    elif count == i32(6):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + i32(k)) * i32(2), 2) for k in range(6)
        ]
        pvs = [
            bufs.ink_attn_part.vload((base_slot + i32(k)) * i32(HEAD_DIM) + d0, 2)
            for k in range(6)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, 6)
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)
    elif count == i32(8):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + i32(k)) * i32(2), 2) for k in range(8)
        ]
        pvs = [
            bufs.ink_attn_part.vload((base_slot + i32(k)) * i32(HEAD_DIM) + d0, 2)
            for k in range(8)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, 8)
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)
    elif count == i32(MERGE_FAN):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + i32(k)) * i32(2), 2)
            for k in range(MERGE_FAN)
        ]
        pvs = [
            bufs.ink_attn_part.vload((base_slot + i32(k)) * i32(HEAD_DIM) + d0, 2)
            for k in range(MERGE_FAN)
        ]
        fx.rocdl.sched_barrier(0)
        top, den, o0, o1 = _reduce_loaded_partials(mls, pvs, MERGE_FAN)
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)
    else:
        top, den, o0, o1 = _merge_wid_range_for_head(
            bufs, base_slot, count, i32(1), i32(0), 1, d0
        )
        _write_gated_head_loaded(bufs, row, head, d0, top, den, o0, o1, sink, g_raw, Hq)


def _choose_gate_tiled_splits(Hq: int, H: int, proj_splits: int) -> int:
    """Largest divisor ``s <= proj_splits`` of ``H // 128`` keeping ``gate_attn`` resident (preferring ``Hq * s <= 64``)."""
    chunks = H // CHUNK
    best = 0
    for s in range(1, min(proj_splits, chunks) + 1):
        if (
            chunks % s == 0
            and Hq * s <= 64
            and (chunks // s) * 2 <= RESIDENT_MAX_CHUNKS
        ):
            best = s
    if best > 0:
        return best
    for s in range(1, min(proj_splits, chunks) + 1):
        if chunks % s == 0 and (chunks // s) * 2 <= RESIDENT_MAX_CHUNKS:
            best = s
    return best if best > 0 else 1


def _hp_max_splits(
    rows: int,
    Hq: int,
    gqa: int,
    kv_splits: int,
    is_global: bool,
    ragged_global: bool,
    *,
    gate_units: int | None = None,
) -> int:
    """Maximum per-head split count fitting within existing buffers and leaving CUs for ``gate_attn``."""
    g_u = (
        (Hq * (HEAD_DIM // GATE_GEMV_ROWS_PER_CTA))
        if gate_units is None
        else gate_units
    )
    coexec_cap = max(1, (MAX_GLOBAL_WORK - g_u) // max(1, rows * Hq))
    if is_global and ragged_global:
        return min(MERGE_FAN, coexec_cap) if rows * Hq <= MAX_GLOBAL_WORK else 1
    if kv_splits <= 1 or gqa > MERGE_FAN + 1:
        return 1
    return min(kv_splits, MERGE_FAN, coexec_cap)


def _hp_choose_splits(max_toks, max_sh: int):
    """Dynamic per-head split count ``S_h`` targeting 64 tokens (4 pages) per CTA, clamped to ``[1, max_sh]``."""
    raw = (max_toks + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(MIN_TOKS_PER_SPLIT)
    s = (raw > i32(1)).select(raw, i32(1))
    return (s < i32(max_sh)).select(s, i32(max_sh))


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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
    sh,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    ragged_global: bool,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    wait_gate_tag=None,
):
    """Head-parallel attention (``S_h = 1`` zero-partial/zero-atomic, ``S_h = 2..16`` 1-head split-KV)."""
    requests = rows // q_width
    total_hp = i32(rows * Hq) * sh
    if wid < total_hp:
        sp = _rfl(wid % sh)
        rh = _rfl(wid // sh)
        row = _rfl(rh // i32(Hq))
        head = _rfl(rh % i32(Hq))
        kvh = _rfl(head // i32(gqa))
        h_local = _rfl(head % i32(gqa))
        req = _rfl(row // i32(q_width))
        pos = _rfl(bufs.ink_positions.load(row))
        if pos >= i32(0):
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
                _attend_span_1h(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    head,
                    kvh,
                    pos,
                    lo,
                    limit,
                    requests,
                    Hq,
                    Hkv,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far_short,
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

                _attend_span_1h(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    head,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    requests,
                    Hq,
                    Hkv,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far_short,
                )

                if fx.const_expr(is_global and ragged_global):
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
):
    """Core RelBias decode attention with head-parallel short/medium-ctx fast path and deferred gate poll."""
    rows = rt.ink_attn_rows
    q_width = rt.ink_attn_q
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    gqa = rt.ink_attn_gqa
    rel_extent = rt.ink_attn_rel_extent
    window = rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    ragged_global = rt.ink_attn_ragged_global
    page_tokens = rt.ink_attn_kv_page_tokens
    table_width = rt.ink_attn_kv_table_width
    kv_nhd = bool(getattr(rt, "ink_attn_kv_nhd", False))
    kv_direct = bool(getattr(rt, "ink_attn_kv_direct", False))
    kv_hybrid_swa = bool(getattr(rt, "ink_attn_kv_hybrid_swa", False))
    use_swa_lut = bool(kv_hybrid_swa and (not is_global))
    scale_log2 = rt.ink_attn_scale * act.LOG2E

    layer_idx = site.position
    k_cache_base = _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx))
    v_cache_base = _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx))
    rel_proj_base = _u64(eng.weight(rt, WeightKind.REL_BIAS_PROJ, layer_idx))
    r2t_base = (
        _u64(eng.state(rt, StateKind.KV_REQ_TO_TOKEN, 0)) if kv_direct else fx.Int64(0)
    )
    f2s_base = (
        _u64(eng.state(rt, StateKind.KV_FULL_TO_SWA, 0)) if use_swa_lut else fx.Int64(0)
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
    d0 = lane * i32(2)
    r_dim = lane % i32(D_REL)

    enable_short = (
        (q_width == 1) and (rows <= GEMV_MAX_BATCH) and (SHORT_CTX_MAX_TOKS > 0)
    )
    if fx.const_expr(enable_short):
        max_sh = _hp_max_splits(rows, Hq, gqa, kv_splits, is_global, ragged_global)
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
            use_short = use_short_override
            sh = hp_sh_override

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
                k_cache_base=k_cache_base,
                v_cache_base=v_cache_base,
                rel_proj_base=rel_proj_base,
                r2t_base=r2t_base,
                f2s_base=f2s_base,
                sh=sh,
                rows=rows,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                ragged_global=ragged_global,
                page_tokens=page_tokens,
                table_width=table_width,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                wait_gate_tag=wait_gate_tag,
            )
        else:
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
                k_cache_base=k_cache_base,
                v_cache_base=v_cache_base,
                rel_proj_base=rel_proj_base,
                r2t_base=r2t_base,
                f2s_base=f2s_base,
                rows=rows,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                ragged_global=ragged_global,
                page_tokens=page_tokens,
                table_width=table_width,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                wait_gate_tag=wait_gate_tag,
            )
    else:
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
            k_cache_base=k_cache_base,
            v_cache_base=v_cache_base,
            rel_proj_base=rel_proj_base,
            r2t_base=r2t_base,
            f2s_base=f2s_base,
            rows=rows,
            q_width=q_width,
            Hq=Hq,
            Hkv=Hkv,
            gqa=gqa,
            rel_extent=rel_extent,
            window=window,
            kv_splits=kv_splits,
            ragged_global=ragged_global,
            page_tokens=page_tokens,
            table_width=table_width,
            kv_nhd=kv_nhd,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
            scale_log2=scale_log2,
            done_tag=done_tag,
            done_tag_l1=done_tag_l1,
            wait_gate_tag=wait_gate_tag,
        )


@flyc.jit
def _poll_iod_mask(
    ctx, rt, ctrl_words, base: int, count: int, stride: int, mask_u32, tag
):
    """Wave-0 parallel poll until every slot ``idx < count`` with bit ``idx`` set in ``mask_u32`` equals ``tag``."""
    wave0 = _rfl(ctx.tid) < i32(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == i32(0)):
        iod_f = IodFlags(rt.sync, base, count * stride)
        lane = i32(ctx.tid) % i32(LANES)
        in_range = lane < i32(count)
        bit_set = ((mask_u32 >> lane) & i32(1)) != i32(0)
        valid = in_range & bit_set
        safe_off = valid.select(lane * i32(stride), i32(0))
        start = rtm.realtime()
        timed_out = i32(0)
        ready = i32(0)
        while (ready == i32(0)) & (timed_out == i32(0)):
            seen = iod_f.load(safe_off)
            behind = fx.Int64(
                fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
            )
            ready = (behind == fx.Int64(0)).select(i32(1), i32(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == i32(0)):
                timed_out = i32(1)
        if timed_out != i32(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = i32(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


def _kvh_masks(kvh, Hq: int, Hkv: int, gqa: int):
    """Bitmasks into ``INK_IOD_KV_READY_BASE`` (groups ``0..qkvrs_groups-1``) for one ``kvh``."""
    q_bits = (i32((1 << gqa) - 1)) << (i32(2 * Hkv) + kvh * i32(gqa))
    h_lo = kvh * i32(gqa)
    h_hi = h_lo + i32(gqa - 1)
    rg_lo = h_lo // i32(R_HEADS_PER_GROUP)
    rg_hi = h_hi // i32(R_HEADS_PER_GROUP)
    r_cnt = rg_hi - rg_lo + i32(1)
    r_bits = ((i32(1) << r_cnt) - i32(1)) << (i32(2 * Hkv + Hq) + rg_lo)
    kv_bits = (i32(1) << kvh) | (i32(1) << (i32(Hkv) + kvh))
    return q_bits, r_bits, kv_bits


@flyc.jit
def _attend_span_narrow(
    ctx,
    rt,
    pages,
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    kv_table,
    r2t_base,
    f2s_base,
    attn_lds,
    row,
    req,
    kvh,
    pos,
    tok_start,
    tok_end,
    kv_tag,
    q_mask,
    r_mask,
    kv_mask,
    requests: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    qkvrs_groups: int,
    rel_extent: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    has_far_context: bool = True,
):
    """Narrow per-group dependency variant of ``_attend_span`` for ``B <= 4`` GEMV:
    polls only own ``Q`` (and ``R`` for near context), and defers own ``K/V`` poll to the fresh token split."""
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

    has_far_toks = tok_start < hist_mid
    has_fresh = (tok_start <= pos) & (pos < tok_end)

    if fx.const_expr(has_far_context):
        init_mask = has_far_toks.select(q_mask, q_mask | r_mask)
        _poll_iod_mask(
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
        _poll_iod_mask(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_KV_READY_BASE,
            qkvrs_groups,
            4,
            init_mask,
            kv_tag,
        )
        polled_r = i32(1)

    q_pairs = []
    for h_local in fx.range_constexpr(gqa):
        head = kvh * i32(gqa) + i32(h_local)
        q_pairs.append(
            fx.Vector(
                mem.load(
                    q_base,
                    (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
                    fx.BFloat16,
                    2,
                    mem.CachePolicy.AGENT,
                )
            )
        )
    r_vals = [f32(0.0) for _ in range(gqa)]
    if fx.const_expr(not has_far_context):
        r_vals = [
            mem.load(
                r_base,
                (row * i32(Hq) + kvh * i32(gqa) + i32(h_local)) * i32(D_REL) + r_dim,
                fx.Float32,
                1,
                mem.CachePolicy.AGENT,
            )
            for h_local in range(gqa)
        ]
    fx.rocdl.sched_barrier(0)

    ms = [f32(NEG_LOG2) for _ in range(gqa)]
    ls = [f32(0.0) for _ in range(gqa)]
    a0s = [f32(0.0) for _ in range(gqa)]
    a1s = [f32(0.0) for _ in range(gqa)]

    row_base, row_width, f2s_b = _kv_req_setup(
        kv_table,
        r2t_base,
        f2s_base,
        req,
        requests=requests,
        table_width=table_width,
        kv_direct=kv_direct,
    )
    kvh_off_bytes, tok_stride_elems = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)
    row_id = lane // i32(D_REL)
    w_tok_off = wave * i32(4 * tok_stride_elems) + d0

    if fx.const_expr(has_far_context):
        dummy_r = [f32(0.0) for _ in range(gqa)]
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
            dummy_r,
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            gqa,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            False,
        )

    if mid < tok_end:
        if fx.const_expr(has_far_context):
            if polled_r == i32(0):
                _poll_iod_mask(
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
                    (row * i32(Hq) + kvh * i32(gqa) + i32(h_local)) * i32(D_REL)
                    + r_dim,
                    fx.Float32,
                    1,
                    mem.CachePolicy.AGENT,
                )
                for h_local in range(gqa)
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
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            gqa,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            True,
        )

        if has_fresh:
            if fx.const_expr(has_far_context):
                _poll_iod_mask(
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
                    _poll_iod_mask(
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
                slot_cur, _ = _lookup_token_slot_uniform(
                    row_base, row_width, f2s_b, pos, page_tokens, kv_direct, use_swa_lut
                )
                tok_byte_off = _kv_slot_byte_offset(
                    slot_cur, kvh, Hkv, page_tokens, kv_nhd
                )
                k_cur_base = _u64(k_cache_base + tok_byte_off)
                v_cur_base = _u64(v_cache_base + tok_byte_off)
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
                packed_qk1 = _qk_scores_1(q_pairs, k_pair, cur_masks, gqa)
                packed_b1 = _relbias_scores_4(r_near, rp_val, cur_masks, gqa)
                new_ms, new_ls, new_a0s, new_a1s = [], [], [], []
                for h_local in fx.range_constexpr(gqa):
                    qk = _read_qk_1(packed_qk1, h_local, gqa)
                    bias = _read_relbias_1(packed_b1, h_local, gqa)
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

    lds_ml_base = WAVES * gqa * HEAD_DIM
    for h_local in fx.range_constexpr(gqa):
        acc_off = (wave * i32(gqa) + i32(h_local)) * i32(HEAD_DIM) + d0
        attn_lds[acc_off] = a0s[h_local]
        attn_lds[acc_off + i32(1)] = a1s[h_local]
        if lane == i32(0):
            ml_off = i32(lds_ml_base) + (wave * i32(gqa) + i32(h_local)) * i32(2)
            attn_lds[ml_off] = ms[h_local]
            attn_lds[ml_off + i32(1)] = ls[h_local]
    fx.barrier()
    return polled_r


@flyc.jit
def _attend_span_1h_narrow(
    ctx,
    rt,
    pages,
    wave,
    lane,
    d0,
    r_dim,
    q_base,
    r_base,
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    kv_table,
    r2t_base,
    f2s_base,
    attn_lds,
    row,
    req,
    head,
    kvh,
    pos,
    tok_start,
    tok_end,
    kv_tag,
    q_mask,
    r_mask,
    kv_mask,
    requests: int,
    Hq: int,
    Hkv: int,
    qkvrs_groups: int,
    rel_extent: int,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    has_far_context: bool,
):
    """Narrow per-group dependency variant of ``_attend_span_1h`` (polls own Q & R, then K/V on fresh split)."""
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

    has_fresh = (tok_start <= pos) & (pos < tok_end)
    fresh_only = has_fresh & (tok_start == pos)
    init_mask = fresh_only.select(q_mask | r_mask | kv_mask, q_mask | r_mask)
    _poll_iod_mask(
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
                (row * i32(Hq) + head) * i32(HEAD_DIM) + d0,
                fx.BFloat16,
                2,
                mem.CachePolicy.AGENT,
            )
        )
    ]
    r_vals = [
        mem.load(
            r_base,
            (row * i32(Hq) + head) * i32(D_REL) + r_dim,
            fx.Float32,
            1,
            mem.CachePolicy.AGENT,
        )
    ]
    fx.rocdl.sched_barrier(0)

    ms = [f32(NEG_LOG2)]
    ls = [f32(0.0)]
    a0s = [f32(0.0)]
    a1s = [f32(0.0)]

    row_base, row_width, f2s_b = _kv_req_setup(
        kv_table,
        r2t_base,
        f2s_base,
        req,
        requests=requests,
        table_width=table_width,
        kv_direct=kv_direct,
    )
    kvh_off_bytes, tok_stride_elems = _kv_layout_params(kvh, Hkv, page_tokens, kv_nhd)
    row_id = lane // i32(D_REL)
    w_tok_off = wave * i32(4 * tok_stride_elems) + d0

    if fx.const_expr(has_far_context):
        ms, ls, a0s, a1s = _attend_hist_range_1h(
            tok_start,
            hist_mid,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            [f32(0.0)],
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            False,
        )

    if mid < tok_end:
        ms, ls, a0s, a1s = _attend_hist_range_1h(
            hist_mid,
            hist_end,
            wave,
            lane,
            row_id,
            d0,
            r_dim,
            w_tok_off,
            q_pairs,
            r_vals,
            k_cache_base,
            v_cache_base,
            rel_proj_base,
            row_base,
            row_width,
            f2s_b,
            kvh,
            pos,
            kvh_off_bytes,
            ms,
            ls,
            a0s,
            a1s,
            Hkv,
            rel_extent,
            page_tokens,
            tok_stride_elems,
            kv_nhd,
            kv_direct,
            use_swa_lut,
            scale_log2,
            True,
        )

        if has_fresh:
            if tok_start < pos:
                _poll_iod_mask(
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
                slot_cur, _ = _lookup_token_slot_uniform(
                    row_base, row_width, f2s_b, pos, page_tokens, kv_direct, use_swa_lut
                )
                tok_byte_off = _kv_slot_byte_offset(
                    slot_cur, kvh, Hkv, page_tokens, kv_nhd
                )
                k_cur_base = _u64(k_cache_base + tok_byte_off)
                v_cur_base = _u64(v_cache_base + tok_byte_off)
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
                qk = _read_qk_1(_qk_scores_1(q_pairs, k_pair, cur_masks, 1), 0, 1)
                bias = _read_relbias_1(
                    _relbias_scores_4(r_vals, rp_val, cur_masks, 1), 0, 1
                )
                s_log2 = fm.fma(bias, f32(act.LOG2E), qk * f32(scale_log2))
                m_old = ms[0]
                m_new = _fmax(m_old, s_log2)
                alpha = _exp2(m_old - m_new)
                p = _exp2(s_log2 - m_new)
                ms = [m_new]
                ls = [ls[0] * alpha + p]
                a0s = [fm.fma(p, v_vec[0], a0s[0] * alpha)]
                a1s = [fm.fma(p, v_vec[1], a1s[0] * alpha)]

    lds_ml_base = WAVES * HEAD_DIM
    acc_off = wave * i32(HEAD_DIM) + d0
    attn_lds[acc_off] = a0s[0]
    attn_lds[acc_off + i32(1)] = a1s[0]
    if lane == i32(0):
        ml_off = i32(lds_ml_base) + wave * i32(2)
        attn_lds[ml_off] = ms[0]
        attn_lds[ml_off + i32(1)] = ls[0]
    fx.barrier()


@flyc.jit
def _attend_head_parallel_narrow(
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
    sh,
    kv_tag,
    qkvrs_groups: int,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    ragged_global: bool,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    wait_gate_tag=None,
):
    requests = rows // q_width
    total_hp = i32(rows * Hq) * sh
    if wid < total_hp:
        sp = _rfl(wid % sh)
        rh = _rfl(wid // sh)
        row = _rfl(rh // i32(Hq))
        head = _rfl(rh % i32(Hq))
        kvh = _rfl(head // i32(gqa))
        h_local = _rfl(head % i32(gqa))
        req = _rfl(row // i32(q_width))
        pos = _rfl(bufs.ink_positions.load(row))
        if pos >= i32(0):
            q_mask = i32(1) << (i32(2 * Hkv) + head)
            r_mask = i32(1) << (i32(2 * Hkv + Hq) + head // i32(R_HEADS_PER_GROUP))
            kv_mask = (i32(1) << kvh) | (i32(1) << (i32(Hkv) + kvh))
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
                _attend_span_1h_narrow(
                    ctx,
                    rt,
                    pages,
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    head,
                    kvh,
                    pos,
                    lo,
                    limit,
                    kv_tag,
                    q_mask,
                    r_mask,
                    kv_mask,
                    requests,
                    Hq,
                    Hkv,
                    qkvrs_groups,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far_short,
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

                _attend_span_1h_narrow(
                    ctx,
                    rt,
                    pages,
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    head,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    kv_tag,
                    q_mask,
                    r_mask,
                    kv_mask,
                    requests,
                    Hq,
                    Hkv,
                    qkvrs_groups,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far_short,
                )

                if fx.const_expr(is_global and ragged_global):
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
def _attend_relbias_splitkv_narrow(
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
    k_cache_base,
    v_cache_base,
    rel_proj_base,
    r2t_base,
    f2s_base,
    kv_tag,
    qkvrs_groups: int,
    rows: int,
    q_width: int,
    Hq: int,
    Hkv: int,
    gqa: int,
    rel_extent: int,
    window: int,
    kv_splits: int,
    ragged_global: bool,
    page_tokens: int,
    table_width: int,
    kv_nhd: bool,
    kv_direct: bool,
    use_swa_lut: bool,
    scale_log2: float,
    wait_gate_tag=None,
):
    requests = rows // q_width
    q1_mfma = use_q1_mfma(rows, q_width, gqa, page_tokens, kv_nhd)
    if fx.const_expr(is_global and ragged_global):
        work0_splits = _rfl(bufs.ink_global_work.load(i32(5)))
        if work0_splits > i32(0):
            if wid < i32(MAX_GLOBAL_WORK):
                w_off = wid * i32(GLOBAL_WORK_STRIDE)
                w0 = bufs.ink_global_work.vload(w_off, 4)
                w1 = bufs.ink_global_work.vload(w_off + i32(4), 4)
                row = _rfl(w0[0])
                kvh = _rfl(w0[1])
                tok_start = _rfl(w0[2])
                tok_end = _rfl(w0[3])
                split_idx = _rfl(w1[0])
                row_splits = _rfl(w1[1])
                pair_base = _rfl(w1[2])
                valid = _rfl(w1[3])

                if valid != i32(0):
                    req = _rfl(row // i32(q_width))
                    pos = _rfl(bufs.ink_positions.load(row))
                    q_mask, r_mask, kv_mask = _kvh_masks(kvh, Hq, Hkv, gqa)
                    if fx.const_expr(q1_mfma):
                        _attend_span_q1_mfma(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            tok_start,
                            tok_end,
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                            ctx=ctx,
                            rt=rt,
                            pages=pages,
                            kv_tag=kv_tag,
                            q_mask=q_mask,
                            r_mask=r_mask,
                            kv_mask=kv_mask,
                            qkvrs_groups=qkvrs_groups,
                        )
                        polled_r = i32(1)
                    else:
                        polled_r = _attend_span_narrow(
                            ctx,
                            rt,
                            pages,
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            tok_start,
                            tok_end,
                            kv_tag,
                            q_mask,
                            r_mask,
                            kv_mask,
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            qkvrs_groups,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                        )

                    if row_splits == i32(1):
                        if polled_r == i32(0):
                            _poll_iod_mask(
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
                                ctx,
                                rt,
                                pages,
                                i32(0),
                                Hq,
                                wait_gate_tag,
                                single_head=False,
                            )
                        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                            h_local = i32(h_it * WAVES) + wave
                            if h_local < i32(gqa):
                                head = kvh * i32(gqa) + h_local
                                top, den, o0, o1 = _lds_merge_head(
                                    pages.ink_attn_lds, h_local, d0, gqa
                                )
                                _write_gated_head(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    head,
                                    d0,
                                    top,
                                    den,
                                    o0,
                                    o1,
                                    Hq,
                                )
                    else:
                        for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                            h_local = i32(h_it * WAVES) + wave
                            if h_local < i32(gqa):
                                top, den, o0, o1 = _lds_merge_head(
                                    pages.ink_attn_lds, h_local, d0, gqa
                                )
                                slot = wid * i32(gqa) + h_local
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
                                if polled_r == i32(0):
                                    _poll_iod_mask(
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
                                        ctx,
                                        rt,
                                        pages,
                                        i32(0),
                                        Hq,
                                        wait_gate_tag,
                                        single_head=False,
                                    )
                                _merge_wid_range_all_heads(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    kvh,
                                    wave,
                                    lane,
                                    d0,
                                    pair_base,
                                    row_splits,
                                    i32(1),
                                    i32(0),
                                    Hq,
                                    gqa,
                                    True,
                                )
                        else:
                            grp = split_idx // i32(MERGE_FAN)
                            g_wid = pair_base + grp * i32(MERGE_FAN)
                            rem = row_splits - grp * i32(MERGE_FAN)
                            grp_len = (rem < i32(MERGE_FAN)).select(rem, i32(MERGE_FAN))
                            num_groups = (row_splits + i32(MERGE_FAN - 1)) // i32(
                                MERGE_FAN
                            )
                            if tiled.arrive(
                                ctx, pages.arg_idx, bufs.ink_attn_cnt, g_wid
                            ) == grp_len - i32(1):
                                if ctx.tid == i32(0):
                                    bufs.ink_attn_cnt.store(g_wid, i32(0))
                                _merge_wid_range_all_heads(
                                    bufs,
                                    sink_base,
                                    gate_base,
                                    row,
                                    kvh,
                                    wave,
                                    lane,
                                    d0,
                                    g_wid,
                                    grp_len,
                                    i32(1),
                                    i32(MAX_GLOBAL_WORK) + g_wid,
                                    Hq,
                                    gqa,
                                    False,
                                )
                                if tiled.arrive(
                                    ctx, pages.arg_idx, bufs.ink_attn_cnt, pair_cnt_idx
                                ) == num_groups - i32(1):
                                    if ctx.tid == i32(0):
                                        bufs.ink_attn_cnt.store(pair_cnt_idx, i32(0))
                                    if polled_r == i32(0):
                                        _poll_iod_mask(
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
                                            ctx,
                                            rt,
                                            pages,
                                            i32(0),
                                            Hq,
                                            wait_gate_tag,
                                            single_head=False,
                                        )
                                    _merge_wid_range_all_heads(
                                        bufs,
                                        sink_base,
                                        gate_base,
                                        row,
                                        kvh,
                                        wave,
                                        lane,
                                        d0,
                                        i32(MAX_GLOBAL_WORK) + pair_base,
                                        num_groups,
                                        i32(MERGE_FAN),
                                        i32(0),
                                        Hq,
                                        gqa,
                                        True,
                                    )
        elif work0_splits == i32(0):
            total_pairs = rows * Hkv
            for rk in range(wid, i32(total_pairs), ctx.workers):
                row = _rfl(rk // i32(Hkv))
                kvh = _rfl(rk % i32(Hkv))
                req = _rfl(row // i32(q_width))
                pos = _rfl(bufs.ink_positions.load(row))
                if pos >= i32(0):
                    q_mask, r_mask, kv_mask = _kvh_masks(kvh, Hq, Hkv, gqa)
                    if fx.const_expr(q1_mfma):
                        _attend_span_q1_mfma(
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            i32(0),
                            pos + i32(1),
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                            ctx=ctx,
                            rt=rt,
                            pages=pages,
                            kv_tag=kv_tag,
                            q_mask=q_mask,
                            r_mask=r_mask,
                            kv_mask=kv_mask,
                            qkvrs_groups=qkvrs_groups,
                        )
                        polled_r = i32(1)
                    else:
                        polled_r = _attend_span_narrow(
                            ctx,
                            rt,
                            pages,
                            wave,
                            lane,
                            d0,
                            r_dim,
                            q_base,
                            r_base,
                            k_cache_base,
                            v_cache_base,
                            rel_proj_base,
                            bufs.ink_kv_table,
                            r2t_base,
                            f2s_base,
                            pages.ink_attn_lds,
                            row,
                            req,
                            kvh,
                            pos,
                            i32(0),
                            pos + i32(1),
                            kv_tag,
                            q_mask,
                            r_mask,
                            kv_mask,
                            requests,
                            Hq,
                            Hkv,
                            gqa,
                            qkvrs_groups,
                            rel_extent,
                            page_tokens,
                            table_width,
                            kv_nhd,
                            kv_direct,
                            use_swa_lut,
                            scale_log2,
                            True,
                        )
                    if polled_r == i32(0):
                        _poll_iod_mask(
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
                    for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                        h_local = i32(h_it * WAVES) + wave
                        if h_local < i32(gqa):
                            head = kvh * i32(gqa) + h_local
                            top, den, o0, o1 = _lds_merge_head(
                                pages.ink_attn_lds, h_local, d0, gqa
                            )
                            _write_gated_head(
                                bufs,
                                sink_base,
                                gate_base,
                                row,
                                head,
                                d0,
                                top,
                                den,
                                o0,
                                o1,
                                Hq,
                            )
                    fx.barrier()
    else:
        total_units = rows * Hkv * kv_splits
        for unit in range(wid, i32(total_units), ctx.workers):
            split = _rfl(unit % i32(kv_splits))
            rk = _rfl(unit // i32(kv_splits))
            row = _rfl(rk // i32(Hkv))
            kvh = _rfl(rk % i32(Hkv))
            req = _rfl(row // i32(q_width))

            pos = _rfl(bufs.ink_positions.load(row))
            live_row = pos >= i32(0)

            if fx.const_expr(is_global):
                lo = i32(0)
            else:
                cand = pos - i32(window - 1)
                lo = (cand > i32(0)).select(cand, i32(0))
            total_toks = live_row.select(pos - lo + i32(1), i32(0))
            per = (total_toks + i32(kv_splits - 1)) // i32(kv_splits)
            limit = live_row.select(pos + i32(1), lo)
            tok_start = lo + split * per
            tok_start = (tok_start > limit).select(limit, tok_start)
            tok_end = tok_start + per
            tok_end = (tok_end > limit).select(limit, tok_end)

            q_mask, r_mask, kv_mask = _kvh_masks(kvh, Hq, Hkv, gqa)
            has_far = bool(is_global or window > rel_extent)
            if fx.const_expr(q1_mfma):
                _attend_span_q1_mfma(
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    requests,
                    Hq,
                    Hkv,
                    gqa,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far,
                    ctx=ctx,
                    rt=rt,
                    pages=pages,
                    kv_tag=kv_tag,
                    q_mask=q_mask,
                    r_mask=r_mask,
                    kv_mask=kv_mask,
                    qkvrs_groups=qkvrs_groups,
                )
                polled_r = i32(1)
            else:
                polled_r = _attend_span_narrow(
                    ctx,
                    rt,
                    pages,
                    wave,
                    lane,
                    d0,
                    r_dim,
                    q_base,
                    r_base,
                    k_cache_base,
                    v_cache_base,
                    rel_proj_base,
                    bufs.ink_kv_table,
                    r2t_base,
                    f2s_base,
                    pages.ink_attn_lds,
                    row,
                    req,
                    kvh,
                    pos,
                    tok_start,
                    tok_end,
                    kv_tag,
                    q_mask,
                    r_mask,
                    kv_mask,
                    requests,
                    Hq,
                    Hkv,
                    gqa,
                    qkvrs_groups,
                    rel_extent,
                    page_tokens,
                    table_width,
                    kv_nhd,
                    kv_direct,
                    use_swa_lut,
                    scale_log2,
                    has_far,
                )

            if fx.const_expr(kv_splits == 1):
                if polled_r == i32(0):
                    _poll_iod_mask(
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
                for h_it in fx.range_constexpr(-(-gqa // WAVES)):
                    h_local = i32(h_it * WAVES) + wave
                    if h_local < i32(gqa):
                        head = kvh * i32(gqa) + h_local
                        top, den, o0, o1 = _lds_merge_head(
                            pages.ink_attn_lds, h_local, d0, gqa
                        )
                        _write_gated_head(
                            bufs,
                            sink_base,
                            gate_base,
                            row,
                            head,
                            d0,
                            top,
                            den,
                            o0,
                            o1,
                            Hq,
                        )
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
                        if polled_r == i32(0):
                            _poll_iod_mask(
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
                                ctx,
                                rt,
                                pages,
                                i32(0),
                                Hq,
                                wait_gate_tag,
                                single_head=False,
                            )
                    _merge_splits_all_heads(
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
                        Hq,
                        gqa,
                        kv_splits,
                        kv_splits <= MERGE_FAN,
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
                            if polled_r == i32(0):
                                _poll_iod_mask(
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
                                    ctx,
                                    rt,
                                    pages,
                                    i32(0),
                                    Hq,
                                    wait_gate_tag,
                                    single_head=False,
                                )
                            _merge_splits_all_heads(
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
                                Hq,
                                gqa,
                                kv_splits,
                                True,
                            )


@flyc.jit
def _attend_relbias_core_narrow(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_global: bool,
    wid,
    kv_tag,
    qkvrs_groups: int,
    wait_gate_tag=None,
    use_short_override=None,
    hp_sh_override=None,
    enable_short: bool = True,
):
    """Narrow per-group dependency variant of ``_attend_relbias_core`` for ``B <= 4`` GEMV."""
    rows = rt.ink_attn_rows
    q_width = rt.ink_attn_q
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    gqa = rt.ink_attn_gqa
    rel_extent = rt.ink_attn_rel_extent
    window = rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    ragged_global = rt.ink_attn_ragged_global
    page_tokens = rt.ink_attn_kv_page_tokens
    table_width = rt.ink_attn_kv_table_width
    kv_nhd = bool(getattr(rt, "ink_attn_kv_nhd", False))
    kv_direct = bool(getattr(rt, "ink_attn_kv_direct", False))
    kv_hybrid_swa = bool(getattr(rt, "ink_attn_kv_hybrid_swa", False))
    use_swa_lut = bool(kv_hybrid_swa and (not is_global))
    scale_log2 = rt.ink_attn_scale * act.LOG2E

    layer_idx = site.position
    k_cache_base = _u64(eng.state(rt, StateKind.KV_K_CACHE, layer_idx))
    v_cache_base = _u64(eng.state(rt, StateKind.KV_V_CACHE, layer_idx))
    rel_proj_base = _u64(eng.weight(rt, WeightKind.REL_BIAS_PROJ, layer_idx))
    r2t_base = (
        _u64(eng.state(rt, StateKind.KV_REQ_TO_TOKEN, 0)) if kv_direct else fx.Int64(0)
    )
    f2s_base = (
        _u64(eng.state(rt, StateKind.KV_FULL_TO_SWA, 0)) if use_swa_lut else fx.Int64(0)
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
    d0 = lane * i32(2)
    r_dim = lane % i32(D_REL)

    use_hp = (
        enable_short
        and (q_width == 1)
        and (rows <= GEMV_MAX_BATCH)
        and (SHORT_CTX_MAX_TOKS > 0)
    )
    if fx.const_expr(use_hp):
        if use_short_override:
            _attend_head_parallel_narrow(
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
                k_cache_base=k_cache_base,
                v_cache_base=v_cache_base,
                rel_proj_base=rel_proj_base,
                r2t_base=r2t_base,
                f2s_base=f2s_base,
                sh=hp_sh_override,
                kv_tag=kv_tag,
                qkvrs_groups=qkvrs_groups,
                rows=rows,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                ragged_global=ragged_global,
                page_tokens=page_tokens,
                table_width=table_width,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                wait_gate_tag=wait_gate_tag,
            )
        else:
            _attend_relbias_splitkv_narrow(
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
                k_cache_base=k_cache_base,
                v_cache_base=v_cache_base,
                rel_proj_base=rel_proj_base,
                r2t_base=r2t_base,
                f2s_base=f2s_base,
                kv_tag=kv_tag,
                qkvrs_groups=qkvrs_groups,
                rows=rows,
                q_width=q_width,
                Hq=Hq,
                Hkv=Hkv,
                gqa=gqa,
                rel_extent=rel_extent,
                window=window,
                kv_splits=kv_splits,
                ragged_global=ragged_global,
                page_tokens=page_tokens,
                table_width=table_width,
                kv_nhd=kv_nhd,
                kv_direct=kv_direct,
                use_swa_lut=use_swa_lut,
                scale_log2=scale_log2,
                wait_gate_tag=wait_gate_tag,
            )
    else:
        _attend_relbias_splitkv_narrow(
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
            k_cache_base=k_cache_base,
            v_cache_base=v_cache_base,
            rel_proj_base=rel_proj_base,
            r2t_base=r2t_base,
            f2s_base=f2s_base,
            kv_tag=kv_tag,
            qkvrs_groups=qkvrs_groups,
            rows=rows,
            q_width=q_width,
            Hq=Hq,
            Hkv=Hkv,
            gqa=gqa,
            rel_extent=rel_extent,
            window=window,
            kv_splits=kv_splits,
            ragged_global=ragged_global,
            page_tokens=page_tokens,
            table_width=table_width,
            kv_nhd=kv_nhd,
            kv_direct=kv_direct,
            use_swa_lut=use_swa_lut,
            scale_log2=scale_log2,
            wait_gate_tag=wait_gate_tag,
        )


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


# ---------------------------------------------------------------------------
# Fused Island-A overlapped GEMV: Stage 1 (Q/K/V/R/sink) -> Stage 2 (attend || gate_attn)
# ---------------------------------------------------------------------------


def _qkvrs_gemv_layout(
    Hq: int, Hkv: int, is_global: bool, rows_per_cta: int = QKVRS_GEMV_ROWS_PER_CTA
):
    """Compile-time CTA unit boundaries for Stage-1 Q/K/V/R/sink GEMV (supports ``rows_per_cta`` in 4, 8, 16)."""
    if rows_per_cta not in (4, 8, 16):
        raise ValueError(f"rows_per_cta must be 4, 8, or 16, got {rows_per_cta}")
    ctas_per_128 = HEAD_DIM // rows_per_cta
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    k_ctas = ctas_per_128 + (1 if is_global else 0)
    v_ctas = ctas_per_128 + (1 if is_global else 0)
    q_ctas = ctas_per_128
    r_last_rows = Hq * D_REL - (r_groups - 1) * HEAD_DIM
    if r_last_rows % rows_per_cta != 0:
        raise ValueError(
            f"r_last_rows ({r_last_rows}) must be divisible by rows_per_cta ({rows_per_cta})"
        )
    r_last_ctas = r_last_rows // rows_per_cta
    if rows_per_cta in (8, 16):
        full_sink_ctas = 1
        last_sink_ctas = 1
    else:
        full_sink_ctas = R_HEADS_PER_GROUP // WAVES  # 2
        r_last_heads = Hq - (r_groups - 1) * R_HEADS_PER_GROUP
        last_sink_ctas = -(-r_last_heads // WAVES)
    r_full_ctas = (r_groups - 1) * (ctas_per_128 + full_sink_ctas)
    u_k_end = Hkv * k_ctas
    u_v_end = u_k_end + Hkv * v_ctas
    u_q_end = u_v_end + Hq * q_ctas
    u_r_end = u_q_end + r_full_ctas + (r_last_ctas + last_sink_ctas)
    return (
        ctas_per_128,
        r_groups,
        qkvrs_groups,
        total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        r_last_ctas,
        full_sink_ctas,
        last_sink_ctas,
        r_full_ctas,
        u_k_end,
        u_v_end,
        u_q_end,
        u_r_end,
    )


def _qkvrs_gemv_rpc(Hq: int, Hkv: int, is_global: bool) -> int:
    """Select rows/CTA (8 or 16) for Stage-1 QKVRS GEMV: promote to 16 when rpc=8 exceeds 256 CTAs (e.g. TP4)."""
    u8 = _qkvrs_gemv_layout(Hq, Hkv, is_global, QKVRS_GEMV_ROWS_PER_CTA)[-1]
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
    return _qkvrs_gemv_layout(Hq, Hkv, is_global, _qkvrs_gemv_rpc(Hq, Hkv, is_global))[
        -1
    ]


def qkvrs_gemv_preload_rows(Hq: int, Hkv: int, is_global: bool, rows: int) -> int:
    """Number of BF16 weight rows per wave issued by ``preload_attn_proj_qkvrs_first_row``."""
    rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    if rpc == 16 and rows >= 4:
        return 2
    return rpc // WAVES


def _qkvrs_gemv_decode(
    unit, wave, H: int, Hq: int, Hkv: int, is_global: bool, bases, rows_per_cta: int
):
    """Decode one Stage-1 Q/K/V/R/sink unit into wave-uniform row addresses (1, 2, or 4 rows/wave)."""
    (
        ctas_per_128,
        r_groups,
        _qkvrs_groups,
        _total_groups,
        k_ctas,
        v_ctas,
        q_ctas,
        r_last_ctas,
        full_sink_ctas,
        last_sink_ctas,
        r_full_ctas,
        u_k_end,
        u_v_end,
        u_q_end,
        _u_r_end,
    ) = _qkvrs_gemv_layout(Hq, Hkv, is_global, rows_per_cta)
    (
        wk_base,
        wv_base,
        wq_base,
        wr_base,
        _wgate_base,
        wsink_base,
        k_dyn_base,
        v_dyn_base,
    ) = bases

    rows_per_wave = rows_per_cta // WAVES
    u = _rfl(unit)
    k_end = Hkv
    v_end = 2 * Hkv
    q_end = v_end + Hq

    is_k = u < i32(u_k_end)
    is_v = (u >= i32(u_k_end)) & (u < i32(u_v_end))
    is_q = (u >= i32(u_v_end)) & (u < i32(u_q_end))
    is_r = u >= i32(u_q_end)

    k_h = u // i32(k_ctas)
    k_sub = u % i32(k_ctas)
    uv = u - i32(u_k_end)
    v_h = uv // i32(v_ctas)
    v_sub = uv % i32(v_ctas)
    uq = u - i32(u_v_end)
    q_h = uq // i32(q_ctas)
    q_sub = uq % i32(q_ctas)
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
        rg = i32(0)
        r_sub = ur
        is_sink = is_r & (r_sub >= i32(r_last_ctas))
        sink_sub = r_sub - i32(r_last_ctas)
        r_arr = i32(r_last_ctas + last_sink_ctas)

    group = is_k.select(
        k_h,
        is_v.select(i32(k_end) + v_h, is_q.select(i32(v_end) + q_h, i32(q_end) + rg)),
    )
    sub = is_k.select(k_sub, is_v.select(v_sub, is_q.select(q_sub, r_sub)))
    arrivals = is_k.select(
        i32(k_ctas),
        is_v.select(i32(v_ctas), is_q.select(i32(q_ctas), r_arr)),
    )

    head_idx = is_k.select(k_h, is_v.select(v_h, is_q.select(q_h, rg)))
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
    if rows_per_wave == 1:
        sink_rs = [sink_r0]
    elif rows_per_wave == 2:
        sink_rs = [sink_r0, sink_r1]
    else:
        sink_rs = [sink_r0, sink_r1, sink_r0, sink_r1]

    if is_global:
        is_k_dyn = is_k & (k_sub == i32(ctas_per_128))
        is_v_dyn = is_v & (v_sub == i32(ctas_per_128))
        is_dyn = is_k_dyn | is_v_dyn
        dyn_r = is_k_dyn.select(k_h, v_h) * i32(4) + wave
        x_kind = is_k.select(i32(1), is_v.select(i32(2), i32(0)))
        w_base = is_k_dyn.select(
            k_dyn_base,
            is_v_dyn.select(
                v_dyn_base,
                is_k.select(
                    wk_base,
                    is_v.select(
                        wv_base,
                        is_q.select(wq_base, is_sink.select(wsink_base, wr_base)),
                    ),
                ),
            ),
        )
        rs = [
            is_dyn.select(dyn_r, is_sink.select(sink_rs[k], norm_rs[k]))
            for k in range(rows_per_wave)
        ]
    else:
        is_dyn = i32(0) != i32(0)
        x_kind = i32(0)
        w_base = is_k.select(
            wk_base,
            is_v.select(
                wv_base, is_q.select(wq_base, is_sink.select(wsink_base, wr_base))
            ),
        )
        rs = [is_sink.select(sink_rs[k], norm_rs[k]) for k in range(rows_per_wave)]

    w_base = _u64(w_base)
    row_bytes = H * 2
    row_bases = [_u64(w_base + fx.Int64(r_k) * fx.Int64(row_bytes)) for r_k in rs]
    return group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases, sh0, sh1


def _preload_qkvrs_unit(
    ctx, rt, *, site, is_global: bool, unit, rows_per_cta: int, staged_2x2: bool = False
) -> gemv.Pending:
    """Issue Stage-1 Q/K/V/R/sink weight loads for an explicit ``unit in [0, total_units)``."""
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, row_bases, _, _ = _qkvrs_gemv_decode(
        unit, wave, H, Hq, Hkv, is_global, bases, rows_per_cta
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    issue_bases = row_bases[:2] if (staged_2x2 and rows_per_cta == 16) else row_bases
    return gemv.issue(lane, [gemv.Row(rb, None, codec) for rb in issue_bases], H)


def preload_attn_proj_qkvrs_first_row(
    ctx, rt, *, site, is_global: bool
) -> gemv.Pending:
    """Issue this CTA's first Stage-1 ``Q/K/V/R/sink`` GEMV unit weight loads for ``run_attn_proj_and_attend_gemv``."""
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    rows = rt.ink_attn_rows
    rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    staged_2x2 = (rpc == 16) and (rows >= 4)
    total_units = _qkvrs_gemv_layout(Hq, Hkv, is_global, rpc)[-1]
    wid = (
        _rfl(ctx.worker)
        if PROJ_GEMV_LOCAL_XCD
        else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    )
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    live = wid < i32(total_units)
    safe_u = live.select(wid, i32(0))
    safe_lane = live.select(lane, i32(0))
    bases = _proj_gemv_bases(rt, site.position, is_global)
    _, _, _, _, _, _, row_bases, _, _ = _qkvrs_gemv_decode(
        safe_u, wave, H, Hq, Hkv, is_global, bases, rpc
    )
    codec = _NTBF16Codec() if PROJ_GEMV_USE_NT else gemv.Codec(formats.BF16)
    issue_bases = row_bases[:2] if staged_2x2 else row_bases
    return gemv.issue(safe_lane, [gemv.Row(rb, None, codec) for rb in issue_bases], H)


@flyc.jit
def _retire_qkvrs_gemv_unit(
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
    is_sink,
    is_dyn,
    sh0,
    sh1,
    iod_tag,
    stage_f32,
    *,
    is_global: bool,
    rows: int,
    H: int,
    Hq: int,
    qkvrs_groups: int,
    total_groups: int,
    rows_per_cta: int,
    x_pairs=None,
    acc_override=None,
):
    """Finish one Stage-1 ``Q/K/V/R/sink`` GEMV unit (1, 2, or 4 rows/wave), run inline prep epilogue, signal IOD."""
    if fx.const_expr(acc_override is not None):
        acc = acc_override
    elif fx.const_expr(x_pairs is not None):
        acc = _finish_pending_split_regx(pending, x_pairs)
    else:
        x_offsets = [i32(b * H) for b in range(rows)]
        acc = _finish_pending_split_lds(pending, pages.ink_attn_stage, x_offsets)
    side_part_off = rows * total_groups * HEAD_DIM
    rows_per_wave = rows_per_cta // WAVES
    local_r0 = sub * i32(rows_per_cta) + wave * i32(rows_per_wave)

    if lane == i32(0):
        if is_sink:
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

    if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_idx) == arrivals - i32(
        1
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
            from_part_single=True,
        )
        iod.signal_iod(
            rt.sync,
            iod.INK_IOD_KV_READY_BASE,
            qkvrs_groups * 4,
            group * i32(4),
            iod_tag,
            ctx.tid,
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
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    rpc = rows_per_cta
    (_, _, qkvrs_groups, total_groups, *_, _total_units) = _qkvrs_gemv_layout(
        Hq, Hkv, is_global, rpc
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

    group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases, sh0, sh1 = (
        _qkvrs_gemv_decode(q_wid, wave, H, Hq, Hkv, is_global, bases, rpc)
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
        x_raw = _load_reg_x_proj(lane, x_base, H)
        x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
        if fx.const_expr(staged_2x2 and rpc == 16):
            a01 = _finish_pending_split_regx(preloaded, x_pairs)
            p23 = gemv.issue(
                lane, [gemv.Row(rb, None, codec) for rb in row_bases[2:]], H
            )
            a23 = _finish_pending_split_regx(p23, x_pairs)
            _retire_qkvrs_gemv_unit(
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
                is_sink,
                is_dyn,
                sh0,
                sh1,
                iod_tag,
                stage_f32,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                qkvrs_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
                acc_override=a01 + a23,
            )
        else:
            _retire_qkvrs_gemv_unit(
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
                is_sink,
                is_dyn,
                sh0,
                sh1,
                iod_tag,
                stage_f32,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                qkvrs_groups=qkvrs_groups,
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
            p23 = gemv.issue(
                lane, [gemv.Row(rb, None, codec) for rb in row_bases[2:]], H
            )
            a23 = _finish_pending_split_lds(p23, pages.ink_attn_stage, x_offsets)
            _retire_qkvrs_gemv_unit(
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
                is_sink,
                is_dyn,
                sh0,
                sh1,
                iod_tag,
                stage_f32,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                qkvrs_groups=qkvrs_groups,
                total_groups=total_groups,
                rows_per_cta=rpc,
                acc_override=a01 + a23,
            )
        else:
            _retire_qkvrs_gemv_unit(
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
                is_sink,
                is_dyn,
                sh0,
                sh1,
                iod_tag,
                stage_f32,
                is_global=is_global,
                rows=rows,
                H=H,
                Hq=Hq,
                qkvrs_groups=qkvrs_groups,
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
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global) if rows_per_cta is None else rows_per_cta
    (_, _, qkvrs_groups, total_groups, *_, total_units) = _qkvrs_gemv_layout(
        Hq, Hkv, is_global, rpc
    )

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

    def _issue_rows(r_bases):
        return gemv.issue(lane, [gemv.Row(rb, None, codec) for rb in r_bases], H)

    if fx.const_expr(preloaded is None):
        if fx.const_expr(use_regx):
            for unit in range(wid, i32(total_units), ctx.workers):
                group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases, sh0, sh1 = (
                    _qkvrs_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases, rpc)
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
                x_raw = _load_reg_x_proj(lane, x_base, H)
                if fx.const_expr(staged_2x2 and rpc == 16):
                    p01 = _issue_rows(row_bases[:2])
                    x_pairs = [_bf16_raw_to_pairs(r) for r in x_raw]
                    a01 = _finish_pending_split_regx(p01, x_pairs)
                    p23 = _issue_rows(row_bases[2:])
                    a23 = _finish_pending_split_regx(p23, x_pairs)
                    _retire_qkvrs_gemv_unit(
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
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        acc_override=a01 + a23,
                    )
                else:
                    pending = _issue_rows(row_bases)
                    _retire_qkvrs_gemv_unit(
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
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        x_pairs=[_bf16_raw_to_pairs(r) for r in x_raw],
                    )
        else:
            staged_kind = i32(-1)
            for unit in range(wid, i32(total_units), ctx.workers):
                group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases, sh0, sh1 = (
                    _qkvrs_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases, rpc)
                )
                if x_kind != staged_kind:
                    if staged_kind >= i32(0):
                        fx.barrier()
                    x_base = (
                        _u64(
                            (x_kind == i32(1)).select(
                                xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                            )
                        )
                        if is_global
                        else xq_base
                    )
                    x_loads = _stage_x_load(ctx.tid, x_base, stage_count)
                    if fx.const_expr(staged_2x2 and rpc == 16):
                        p01 = _issue_rows(row_bases[:2])
                        gemv.stage_write(
                            ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                        )
                        fx.barrier()
                        staged_kind = x_kind
                        x_offsets = [i32(b * H) for b in range(rows)]
                        a01 = _finish_pending_split_lds(
                            p01, pages.ink_attn_stage, x_offsets
                        )
                        p23 = _issue_rows(row_bases[2:])
                        a23 = _finish_pending_split_lds(
                            p23, pages.ink_attn_stage, x_offsets
                        )
                        _retire_qkvrs_gemv_unit(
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
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
                            acc_override=a01 + a23,
                        )
                    else:
                        pending = _issue_rows(row_bases)
                        gemv.stage_write(
                            ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                        )
                        fx.barrier()
                        staged_kind = x_kind
                        _retire_qkvrs_gemv_unit(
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
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
                        )
                else:
                    if fx.const_expr(staged_2x2 and rpc == 16):
                        x_offsets = [i32(b * H) for b in range(rows)]
                        p01 = _issue_rows(row_bases[:2])
                        a01 = _finish_pending_split_lds(
                            p01, pages.ink_attn_stage, x_offsets
                        )
                        p23 = _issue_rows(row_bases[2:])
                        a23 = _finish_pending_split_lds(
                            p23, pages.ink_attn_stage, x_offsets
                        )
                        _retire_qkvrs_gemv_unit(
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
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
                            acc_override=a01 + a23,
                        )
                    else:
                        pending = _issue_rows(row_bases)
                        _retire_qkvrs_gemv_unit(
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
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
                        )
        return

    start = (
        wid + ctx.workers
    )  # ahead of the first unit: avoids MLIR irreducible-loop merging
    if wid < i32(total_units):
        group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases, sh0, sh1 = (
            _qkvrs_gemv_decode(wid, wave, H, Hq, Hkv, is_global, bases, rpc)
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
            x_raw = _load_reg_x_proj(lane, x_base, H)
            x_pairs0 = [_bf16_raw_to_pairs(r) for r in x_raw]
            if fx.const_expr(staged_2x2 and rpc == 16):
                if fx.const_expr(preloaded_from <= 0):
                    a01 = _finish_pending_split_regx(preloaded, x_pairs0)
                else:
                    if wid >= i32(preloaded_from):
                        a01 = _finish_pending_split_regx(preloaded, x_pairs0)
                    else:
                        a01 = _finish_pending_split_regx(
                            _issue_rows(row_bases[:2]), x_pairs0
                        )
                a23 = _finish_pending_split_regx(_issue_rows(row_bases[2:]), x_pairs0)
                _retire_qkvrs_gemv_unit(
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
                    is_sink,
                    is_dyn,
                    sh0,
                    sh1,
                    iod_tag,
                    stage_f32,
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    total_groups=total_groups,
                    rows_per_cta=rpc,
                    acc_override=a01 + a23,
                )
            elif fx.const_expr(preloaded_from <= 0):
                _retire_qkvrs_gemv_unit(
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
                    is_sink,
                    is_dyn,
                    sh0,
                    sh1,
                    iod_tag,
                    stage_f32,
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    total_groups=total_groups,
                    rows_per_cta=rpc,
                    x_pairs=x_pairs0,
                )
            else:
                if wid >= i32(preloaded_from):
                    _retire_qkvrs_gemv_unit(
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
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        x_pairs=x_pairs0,
                    )
                else:
                    _retire_qkvrs_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        _issue_rows(row_bases),
                        group,
                        sub,
                        arrivals,
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        x_pairs=x_pairs0,
                    )

            for unit in range(start, i32(total_units), ctx.workers):
                (
                    group,
                    sub,
                    arrivals,
                    is_sink,
                    is_dyn,
                    x_kind_u,
                    row_bases_u,
                    sh0,
                    sh1,
                ) = _qkvrs_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases, rpc)
                if fx.const_expr(is_global):
                    x_base_u = _u64(
                        (x_kind_u == i32(1)).select(
                            xk_base, (x_kind_u == i32(2)).select(xv_base, xq_base)
                        )
                    )
                    xp_u = [
                        _bf16_raw_to_pairs(r)
                        for r in _load_reg_x_proj(lane, x_base_u, H)
                    ]
                else:
                    xp_u = x_pairs0
                if fx.const_expr(staged_2x2 and rpc == 16):
                    a01_u = _finish_pending_split_regx(
                        _issue_rows(row_bases_u[:2]), xp_u
                    )
                    a23_u = _finish_pending_split_regx(
                        _issue_rows(row_bases_u[2:]), xp_u
                    )
                    _retire_qkvrs_gemv_unit(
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
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        acc_override=a01_u + a23_u,
                    )
                else:
                    _retire_qkvrs_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        _issue_rows(row_bases_u),
                        group,
                        sub,
                        arrivals,
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                        x_pairs=xp_u,
                    )
        else:
            x_loads = _stage_x_load(ctx.tid, x_base, stage_count)
            x_offsets = [i32(b * H) for b in range(rows)]
            if fx.const_expr(staged_2x2 and rpc == 16):
                if fx.const_expr(preloaded_from <= 0):
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    a01 = _finish_pending_split_lds(
                        preloaded, pages.ink_attn_stage, x_offsets
                    )
                else:
                    if wid >= i32(preloaded_from):
                        gemv.stage_write(
                            ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                        )
                        fx.barrier()
                        a01 = _finish_pending_split_lds(
                            preloaded, pages.ink_attn_stage, x_offsets
                        )
                    else:
                        p01 = _issue_rows(row_bases[:2])
                        gemv.stage_write(
                            ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                        )
                        fx.barrier()
                        a01 = _finish_pending_split_lds(
                            p01, pages.ink_attn_stage, x_offsets
                        )
                a23 = _finish_pending_split_lds(
                    _issue_rows(row_bases[2:]), pages.ink_attn_stage, x_offsets
                )
                _retire_qkvrs_gemv_unit(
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
                    is_sink,
                    is_dyn,
                    sh0,
                    sh1,
                    iod_tag,
                    stage_f32,
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    total_groups=total_groups,
                    rows_per_cta=rpc,
                    acc_override=a01 + a23,
                )
            elif fx.const_expr(preloaded_from <= 0):
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                _retire_qkvrs_gemv_unit(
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
                    is_sink,
                    is_dyn,
                    sh0,
                    sh1,
                    iod_tag,
                    stage_f32,
                    is_global=is_global,
                    rows=rows,
                    H=H,
                    Hq=Hq,
                    qkvrs_groups=qkvrs_groups,
                    total_groups=total_groups,
                    rows_per_cta=rpc,
                )
            else:
                if wid >= i32(preloaded_from):
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _retire_qkvrs_gemv_unit(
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
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                    )
                else:
                    pending_lds = _issue_rows(row_bases)
                    gemv.stage_write(
                        ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _retire_qkvrs_gemv_unit(
                        ctx,
                        rt,
                        pages,
                        bufs,
                        site,
                        wave,
                        lane,
                        pending_lds,
                        group,
                        sub,
                        arrivals,
                        is_sink,
                        is_dyn,
                        sh0,
                        sh1,
                        iod_tag,
                        stage_f32,
                        is_global=is_global,
                        rows=rows,
                        H=H,
                        Hq=Hq,
                        qkvrs_groups=qkvrs_groups,
                        total_groups=total_groups,
                        rows_per_cta=rpc,
                    )

            staged_kind_pre = x_kind
            for unit in range(start, i32(total_units), ctx.workers):
                group, sub, arrivals, is_sink, is_dyn, x_kind, row_bases_u, sh0, sh1 = (
                    _qkvrs_gemv_decode(unit, wave, H, Hq, Hkv, is_global, bases, rpc)
                )
                if fx.const_expr(is_global):
                    if x_kind != staged_kind_pre:
                        fx.barrier()
                        x_base_u = _u64(
                            (x_kind == i32(1)).select(
                                xk_base, (x_kind == i32(2)).select(xv_base, xq_base)
                            )
                        )
                        x_loads_u = _stage_x_load(ctx.tid, x_base_u, stage_count)
                        if fx.const_expr(staged_2x2 and rpc == 16):
                            p01_u = _issue_rows(row_bases_u[:2])
                            gemv.stage_write(
                                ctx.tid,
                                pages.ink_attn_stage,
                                i32(0),
                                x_loads_u,
                                stage_count,
                            )
                            fx.barrier()
                            staged_kind_pre = x_kind
                            a01_u = _finish_pending_split_lds(
                                p01_u, pages.ink_attn_stage, x_offsets
                            )
                            a23_u = _finish_pending_split_lds(
                                _issue_rows(row_bases_u[2:]),
                                pages.ink_attn_stage,
                                x_offsets,
                            )
                            _retire_qkvrs_gemv_unit(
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
                                is_sink,
                                is_dyn,
                                sh0,
                                sh1,
                                iod_tag,
                                stage_f32,
                                is_global=is_global,
                                rows=rows,
                                H=H,
                                Hq=Hq,
                                qkvrs_groups=qkvrs_groups,
                                total_groups=total_groups,
                                rows_per_cta=rpc,
                                acc_override=a01_u + a23_u,
                            )
                        else:
                            pending_u = _issue_rows(row_bases_u)
                            gemv.stage_write(
                                ctx.tid,
                                pages.ink_attn_stage,
                                i32(0),
                                x_loads_u,
                                stage_count,
                            )
                            fx.barrier()
                            staged_kind_pre = x_kind
                            _retire_qkvrs_gemv_unit(
                                ctx,
                                rt,
                                pages,
                                bufs,
                                site,
                                wave,
                                lane,
                                pending_u,
                                group,
                                sub,
                                arrivals,
                                is_sink,
                                is_dyn,
                                sh0,
                                sh1,
                                iod_tag,
                                stage_f32,
                                is_global=is_global,
                                rows=rows,
                                H=H,
                                Hq=Hq,
                                qkvrs_groups=qkvrs_groups,
                                total_groups=total_groups,
                                rows_per_cta=rpc,
                            )
                    else:
                        if fx.const_expr(staged_2x2 and rpc == 16):
                            a01_u = _finish_pending_split_lds(
                                _issue_rows(row_bases_u[:2]),
                                pages.ink_attn_stage,
                                x_offsets,
                            )
                            a23_u = _finish_pending_split_lds(
                                _issue_rows(row_bases_u[2:]),
                                pages.ink_attn_stage,
                                x_offsets,
                            )
                            _retire_qkvrs_gemv_unit(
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
                                is_sink,
                                is_dyn,
                                sh0,
                                sh1,
                                iod_tag,
                                stage_f32,
                                is_global=is_global,
                                rows=rows,
                                H=H,
                                Hq=Hq,
                                qkvrs_groups=qkvrs_groups,
                                total_groups=total_groups,
                                rows_per_cta=rpc,
                                acc_override=a01_u + a23_u,
                            )
                        else:
                            pending_u = _issue_rows(row_bases_u)
                            _retire_qkvrs_gemv_unit(
                                ctx,
                                rt,
                                pages,
                                bufs,
                                site,
                                wave,
                                lane,
                                pending_u,
                                group,
                                sub,
                                arrivals,
                                is_sink,
                                is_dyn,
                                sh0,
                                sh1,
                                iod_tag,
                                stage_f32,
                                is_global=is_global,
                                rows=rows,
                                H=H,
                                Hq=Hq,
                                qkvrs_groups=qkvrs_groups,
                                total_groups=total_groups,
                                rows_per_cta=rpc,
                            )
                else:
                    if fx.const_expr(staged_2x2 and rpc == 16):
                        a01_u = _finish_pending_split_lds(
                            _issue_rows(row_bases_u[:2]),
                            pages.ink_attn_stage,
                            x_offsets,
                        )
                        a23_u = _finish_pending_split_lds(
                            _issue_rows(row_bases_u[2:]),
                            pages.ink_attn_stage,
                            x_offsets,
                        )
                        _retire_qkvrs_gemv_unit(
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
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
                            acc_override=a01_u + a23_u,
                        )
                    else:
                        pending_u = _issue_rows(row_bases_u)
                        _retire_qkvrs_gemv_unit(
                            ctx,
                            rt,
                            pages,
                            bufs,
                            site,
                            wave,
                            lane,
                            pending_u,
                            group,
                            sub,
                            arrivals,
                            is_sink,
                            is_dyn,
                            sh0,
                            sh1,
                            iod_tag,
                            stage_f32,
                            is_global=is_global,
                            rows=rows,
                            H=H,
                            Hq=Hq,
                            qkvrs_groups=qkvrs_groups,
                            total_groups=total_groups,
                            rows_per_cta=rpc,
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
        if gate_wid < i32(gate_units):
            x_loads = _stage_x_load(ctx.tid, xq_base, stage_count)
            g_h0, g_sub0, rb0 = _gate_bases(gate_wid)
            if fx.const_expr(staged_2x2 and rows_per_cta == 16):
                p01 = _issue_rows(rb0[:2])
                gemv.stage_write(
                    ctx.tid, pages.ink_attn_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                x_offsets = [i32(b * H) for b in range(rows)]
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
    ragged_global = rt.ink_attn_ragged_global
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    qkvrs_rpc = _qkvrs_gemv_rpc(Hq, Hkv, is_global)
    gate_rpc = _gate_gemv_rpc(Hq)
    qkvrs_units = _qkvrs_gemv_layout(Hq, Hkv, is_global, qkvrs_rpc)[-1]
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
            rows, Hq, gqa, kv_splits, is_global, ragged_global, gate_units=gate_units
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

    if fx.const_expr(is_global and ragged_global):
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
            _attend_relbias_core_narrow(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                wid=wid_att,
                kv_tag=kv_tag,
                qkvrs_groups=qkvrs_groups,
                wait_gate_tag=gate_tag,
                use_short_override=use_short,
                hp_sh_override=hp_sh,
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


# ---------------------------------------------------------------------------
# Fused Island-A overlapped tiled Split-K (4 < rows <= HP_MAX_BATCH):
#   Stage 1: Q/K/V/R/sink (9*splits CTAs) -> Stage 2: attend_relbias || gate_attn
# ---------------------------------------------------------------------------


@flyc.jit
def _run_qkvrs_tiled(ctx, rt, pages, bufs, *, site, step, is_global: bool):
    """Tiled Split-K projection for ONLY ``Q/K/V/R/sink`` (``qkvrs_groups``, no ``gate_attn``)."""
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    total_groups = qkvrs_groups + Hq
    splits = rt.ink_attn_proj_splits
    chunks = H // CHUNK
    per = chunks // splits
    resident = per * 2 <= RESIDENT_MAX_CHUNKS
    total_units = qkvrs_groups * splits

    k_end = Hkv
    v_end = 2 * Hkv
    q_end = v_end + Hq
    side_part_off = splits * rows * total_groups * HEAD_DIM

    layer_idx = site.position
    wq_base = _u64(eng.weight(rt, WeightKind.ATTN_Q, layer_idx))
    wk_base = _u64(eng.weight(rt, WeightKind.ATTN_K, layer_idx))
    wv_base = _u64(eng.weight(rt, WeightKind.ATTN_V, layer_idx))
    wr_base = _u64(eng.weight(rt, WeightKind.ATTN_R, layer_idx))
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
    gemm = tiled.Gemm(pages.ink_attn_stage, rows, ctx.tid, mtiles=2, resident=resident)
    stage_f32_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
        pages.ink_attn_stage.view.ptr,
    )
    stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * HEAD_DIM,), (1,)))

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    iod_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    wid = _rfl(getattr(ctx, "xcd_worker", ctx.worker))

    for unit in range(wid, i32(total_units), ctx.workers):
        group = _rfl(unit % i32(qkvrs_groups))
        split = _rfl(unit // i32(qkvrs_groups))

        is_k = group < i32(k_end)
        is_v = (group >= i32(k_end)) & (group < i32(v_end))
        is_q = (group >= i32(v_end)) & (group < i32(q_end))
        is_r = group >= i32(q_end)

        w_base = _u64(
            is_k.select(wk_base, is_v.select(wv_base, is_q.select(wq_base, wr_base)))
        )
        local_group = is_k.select(
            group,
            is_v.select(
                group - i32(k_end), is_q.select(group - i32(v_end), group - i32(q_end))
            ),
        )
        w_rows = is_k.select(
            i32(Hkv * HEAD_DIM),
            is_v.select(
                i32(Hkv * HEAD_DIM), is_q.select(i32(Hq * HEAD_DIM), i32(Hq * D_REL))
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
        acc = gemm.run(_src, weights, w_base, row_tiles, split * i32(per), per)

        # When splits > 1 and X is resident in ink_attn_stage, store main `acc` FIRST to free
        # acc VGPRs while keeping resident X untouched for `_side_proj_slice_mfma_4w`.
        if fx.const_expr(splits > 1 and resident):
            row_stride = total_groups * HEAD_DIM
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

        first_chunk = split * i32(per)
        k_lo = first_chunk * i32(CHUNK)
        k_hi = (first_chunk + i32(per)) * i32(CHUNK)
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
            has_side = is_r
            side_w = wsink_base
            side_cnt = r_cnt
            side_r0 = rg_idx * i32(R_HEADS_PER_GROUP)

        if has_side:
            if fx.const_expr(resident):
                _side_proj_slice_mfma_4w(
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
                )
            else:
                _side_proj_slice(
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
                )

        if fx.const_expr(splits > 1):
            if fx.const_expr(not resident):
                row_stride = total_groups * HEAD_DIM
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
            if seen == i32(splits - 1):
                if ctx.tid == i32(0):
                    bufs.ink_gemm_cnt.store(group, i32(0))
                _prep_group_epilogue(
                    ctx, rt, pages, bufs, site, group, stage_f32, is_global=is_global
                )
                if fx.const_expr(rt.ink_attn_signal_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_KV_READY_BASE,
                        qkvrs_groups * 4,
                        group * i32(4),
                        iod_tag,
                        ctx.tid,
                    )
        else:
            if fx.const_expr(resident):
                fx.barrier()
            for mt in fx.range_constexpr(2):
                local_r = (i32(mt * WAVES) + wave) * i32(TILE) + (
                    lane // i32(TILE)
                ) * i32(4)
                for t in fx.range_constexpr(gemm.tiles):
                    tok = i32(t * TILE) + lane % i32(TILE)
                    if tok < i32(rows):
                        for e in fx.range_constexpr(4):
                            stage_f32[tok * i32(HEAD_DIM) + local_r + i32(e)] = acc[mt][
                                t
                            ][e]
            fx.barrier()
            _prep_group_epilogue(
                ctx, rt, pages, bufs, site, group, stage_f32, is_global=is_global
            )
            fx.barrier()
            if fx.const_expr(rt.ink_attn_signal_iod):
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_KV_READY_BASE,
                    qkvrs_groups * 4,
                    group * i32(4),
                    iod_tag,
                    ctx.tid,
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
    resident = per * 2 <= RESIDENT_MAX_CHUNKS
    gate_units = Hq * gate_splits

    wgate_base = _u64(eng.weight(rt, WeightKind.ATTN_GATE, site.position))
    xq_base = _u64(bufs.ink_x_q.address(i32(0)))
    weights = tiled.Weights(wgate_base, Hq * HEAD_DIM, H)
    gemm = tiled.Gemm(pages.ink_attn_stage, rows, ctx.tid, mtiles=2, resident=resident)
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    d0 = lane * i32(2)

    def _src(row, k):
        return fx.Vector(
            mem.load(xq_base, row * i32(H) + k, fx.BFloat16, 8, mem.CachePolicy.AGENT)
        )

    row_stride = total_groups * HEAD_DIM
    for unit in range(gate_wid, i32(gate_units), gate_workers):
        g_h = _rfl(unit % i32(Hq))
        split = _rfl(unit // i32(Hq))
        group = i32(qkvrs_groups) + g_h
        row_tiles = [
            g_h * i32(HEAD_DIM)
            + (i32(mt * WAVES) + wave) * i32(TILE)
            + lane % i32(TILE)
            for mt in range(2)
        ]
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
                    cnt_all = i32(total_groups)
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
                cnt_all = i32(total_groups)
                if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, cnt_all) == i32(
                    Hq - 1
                ):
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
    for ``GEMV_MAX_BATCH < rows <= HP_MAX_BATCH`` (e.g. ``B = 8, 16, 32`` or ``q = 8`` verify)."""
    rows = rt.ink_attn_rows
    requests = rt.ink_attn_requests
    q_width = rt.ink_attn_q
    H = rt.ink_attn_hidden
    Hq = rt.ink_attn_hq
    Hkv = rt.ink_attn_hkv
    window = rt.ink_attn_window
    kv_splits = rt.ink_attn_kv_splits
    ragged_global = rt.ink_attn_ragged_global
    r_groups = -(-(Hq * D_REL) // HEAD_DIM)
    qkvrs_groups = 2 * Hkv + Hq + r_groups
    qkvrs_units = qkvrs_groups * rt.ink_attn_proj_splits
    gate_splits = _choose_gate_tiled_splits(Hq, H, rt.ink_attn_proj_splits)
    gate_units = Hq * gate_splits

    max_toks = i32(0)
    total_capped = i32(0)
    if fx.const_expr(q_width > 1):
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
    if fx.const_expr(is_global and ragged_global):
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

    wid_xcd = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    kv_tag = iod.iod_step_pos_tag(step, site, sub_id=0)
    gate_tag = iod.iod_step_pos_tag(step, site, sub_id=1)
    gate_in_stage1 = (~fits_stage2) & fits_stage1

    # Stage 1: Q/K/V/R/sink (+ concurrent gate_attn on idle CUs when Stage 2 needs all 256 CUs).
    if gate_in_stage1 & (wid_xcd >= i32(qkvrs_units)):
        if wid_xcd < i32(qkvrs_units + gate_units):
            _run_gate_tiled(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=wid_xcd - i32(qkvrs_units),
                gate_workers=i32(gate_units),
                gate_tag=gate_tag,
                gate_splits=gate_splits,
            )
    else:
        _run_qkvrs_tiled(
            ctx, rt, pages, bufs, site=site, step=step, is_global=is_global
        )
    fx.barrier()

    # Stage 2: disjoint gate_attn (when fits_stage2) + head-parallel / split-KV attend_relbias.
    if ~gate_in_stage1:
        s2_start = fits_stage2.select(attend_ctas, i32(0))
        s2_workers = fits_stage2.select(
            i32(gate_units),
            (ctx.workers < i32(gate_units)).select(ctx.workers, i32(gate_units)),
        )
        if (wid_xcd >= s2_start) & (wid_xcd < s2_start + s2_workers):
            _run_gate_tiled(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                gate_wid=wid_xcd - s2_start,
                gate_workers=s2_workers,
                gate_tag=gate_tag,
                gate_splits=gate_splits,
            )
            if ~fits_stage2:
                fx.barrier()

    wid_att = fits_stage2.select(wid_xcd, _rfl(ctx.worker))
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


# ---------------------------------------------------------------------------
# Phase 3: attn_wo
# ---------------------------------------------------------------------------


def _wo_gemv_per_unit(Dq: int) -> int:
    """Pick ``RowGroups.per_unit`` (1, 2, or 4) so ``LANES / per_unit * 8`` divides ``Dq`` with zero masked lanes."""
    if Dq % (LANES * 8) == 0:
        return 1
    if Dq % ((LANES // 2) * 8) == 0:
        return 2
    return 4


@flyc.jit
def _store_wo_rg_burst(out, u_ids, accs, rows: int, H: int, per_unit: int, lane):
    """Store a burst of ``RowGroups`` units from lane 0 in one branch."""
    if lane == i32(0):
        for idx in fx.range_constexpr(len(accs)):
            row0 = u_ids[idx] * i32(per_unit)
            for b in fx.range_constexpr(rows):
                if fx.const_expr(per_unit == 1):
                    out.store(i32(b * H) + row0, accs[idx][0][b])
                else:
                    out.vstore(
                        i32(b * H) + row0,
                        fx.Vector.from_elements(
                            [accs[idx][r][b] for r in range(per_unit)], fx.Float32
                        ),
                        per_unit,
                    )


def _wo_burst_size(Dq: int, per_unit: int, n_units: int) -> int:
    """Number of ``RowGroups`` units to keep in flight per wave (<= 16 16B loads = 64 VGPRs)."""
    lanes_per_row = LANES // per_unit
    loads_per_unit = Dq // (lanes_per_row * 8)
    return max(1, min(n_units, 16 // max(1, loads_per_unit)))


def _wo_regx_load(lane, x_base, rows: int, Dq: int, per_unit: int):
    """Load this lane's ``rows * chunks`` 16B vectors of ``attn_o`` directly into VGPRs (``AGENT`` coherent)."""
    lanes_per_row = LANES // per_unit
    chunks = Dq // (lanes_per_row * 8)
    l_in_row = lane % i32(lanes_per_row)
    raw = [
        [
            mem.load(
                x_base,
                i32(b * Dq + c * lanes_per_row * 8) + l_in_row * i32(8),
                fx.BFloat16,
                8,
                mem.CachePolicy.AGENT,
            )
            for c in range(chunks)
        ]
        for b in range(rows)
    ]
    fx.rocdl.sched_barrier(0)
    return raw


def _wo_regx_unpack(x_raw):
    return [[_bf16_raw_to_pairs(v) for v in row_raw] for row_raw in x_raw]


def _wo_regx_finish(rg: gemv.RowGroups, pending: gemv.Pending, x_pairs_by_b, rows: int):
    """Finish one ``RowGroups`` unit against register-resident ``x_pairs_by_b[b][chunk]`` (zero LDS)."""
    reader = pending.readers[0]
    own = [f32(0.0) for _ in range(rows)]
    for c in range(len(reader.ks)):
        w = reader.pairs(c)
        for b in range(rows):
            xs = x_pairs_by_b[b][c]
            part = f32(0.0)
            for e in range(4):
                part = _dot2_bf16(w[e], xs[e], part)
            own[b] = own[b] + part
    sums = [mem.group_reduce(a, lambda x, y: x + y, min(rg.lanes, 16)) for a in own]
    acc = []
    for r in range(rg.per_unit):
        row = []
        for b in range(rows):
            total = mem.readlane(sums[b], r * rg.lanes)
            for h in range(1, rg.lanes // 16):
                total = total + mem.readlane(sums[b], r * rg.lanes + 16 * h)
            row.append(total)
        acc.append(row)
    return acc


def _run_wo_rg_bursts(
    rg,
    page,
    out,
    u_sub0,
    wave,
    lane,
    *,
    n_units: int,
    burst: int,
    rows: int,
    H: int,
    per_unit: int,
    first_pendings=None,
    x_pairs_by_b=None,
):
    """Execute ``n_units`` wave-owned ``RowGroups`` units in software-pipelined bursts and store to ``out``."""
    u_ids = [u_sub0 + i32(p * WAVES) + wave for p in range(n_units)]
    cur = (
        first_pendings
        if first_pendings is not None
        else [rg.issue(lane, u_ids[p]) for p in range(min(burst, n_units))]
    )
    for start in range(0, n_units, burst):
        end = min(start + burst, n_units)
        nxt_end = min(end + burst, n_units)
        nxt = (
            [rg.issue(lane, u_ids[p]) for p in range(end, nxt_end)]
            if end < n_units
            else None
        )
        if x_pairs_by_b is not None:
            accs = [
                _wo_regx_finish(rg, cur[idx], x_pairs_by_b, rows)
                for idx in range(end - start)
            ]
        else:
            accs = [
                rg.finish(u_ids[p], cur[idx], page, rows)
                for idx, p in enumerate(range(start, end))
            ]
        _store_wo_rg_burst(out, u_ids[start:end], accs, rows, H, per_unit, lane)
        cur = nxt


def _run_wo_rg_collect(
    rg,
    page,
    u_sub0,
    wave,
    lane,
    *,
    n_units: int,
    burst: int,
    rows: int,
    first_pendings=None,
    x_pairs_by_b=None,
):
    """Execute ``n_units`` wave-owned ``RowGroups`` units and return all ``acc`` lists in registers."""
    u_ids = [u_sub0 + i32(p * WAVES) + wave for p in range(n_units)]
    cur = (
        first_pendings
        if first_pendings is not None
        else [rg.issue(lane, u_ids[p]) for p in range(min(burst, n_units))]
    )
    accs = []
    for start in range(0, n_units, burst):
        end = min(start + burst, n_units)
        nxt_end = min(end + burst, n_units)
        nxt = (
            [rg.issue(lane, u_ids[p]) for p in range(end, nxt_end)]
            if end < n_units
            else None
        )
        for idx, p in enumerate(range(start, end)):
            if x_pairs_by_b is not None:
                accs.append(_wo_regx_finish(rg, cur[idx], x_pairs_by_b, rows))
            else:
                accs.append(rg.finish(u_ids[p], cur[idx], page, rows))
        cur = nxt
    return accs


@flyc.jit
def _wo_gemv_256_regx_body(
    ctx,
    bufs,
    rg,
    wid,
    wave,
    lane,
    x_base,
    *,
    rows: int,
    H: int,
    Dq: int,
    per_unit: int,
    prefetched_p=None,
):
    """Wave-balanced 256-CU (1024-wave) direct-register-``x`` ``attn_wo`` (zero LDS, zero barrier, zero atomics)."""
    total_rg = H // per_unit
    gw = wid * i32(WAVES) + wave
    n_waves = ctx.workers * i32(WAVES)
    x_raw = _wo_regx_load(lane, x_base, rows, Dq, per_unit)

    if fx.const_expr(1024 <= total_rg <= 4096):
        q_full = total_rg // 1024
        rem = total_rg % 1024
        if n_waves == i32(1024):
            u_base = [gw + i32(k * 1024) for k in range(q_full)]
            if fx.const_expr(prefetched_p is not None):
                p_base = prefetched_p
            else:
                p_base = [rg.issue(lane, u) for u in u_base]
            if fx.const_expr(rem > 0):
                if gw < i32(rem):
                    u_extra = gw + i32(q_full * 1024)
                    p_extra = rg.issue(lane, u_extra)
                    x_pairs = _wo_regx_unpack(x_raw)
                    accs = [
                        _wo_regx_finish(rg, p, x_pairs, rows)
                        for p in (*p_base, p_extra)
                    ]
                    _store_wo_rg_burst(
                        bufs.ink_wo_out,
                        (*u_base, u_extra),
                        accs,
                        rows,
                        H,
                        per_unit,
                        lane,
                    )
                else:
                    x_pairs = _wo_regx_unpack(x_raw)
                    accs = [_wo_regx_finish(rg, p, x_pairs, rows) for p in p_base]
                    _store_wo_rg_burst(
                        bufs.ink_wo_out, u_base, accs, rows, H, per_unit, lane
                    )
            else:
                x_pairs = _wo_regx_unpack(x_raw)
                accs = [_wo_regx_finish(rg, p, x_pairs, rows) for p in p_base]
                _store_wo_rg_burst(
                    bufs.ink_wo_out, u_base, accs, rows, H, per_unit, lane
                )
        else:
            x_pairs = _wo_regx_unpack(x_raw)
            if fx.const_expr(prefetched_p is not None):
                start_u = gw + n_waves
                if gw < i32(total_rg):
                    acc0 = _wo_regx_finish(rg, prefetched_p[0], x_pairs, rows)
                    _store_wo_rg_burst(
                        bufs.ink_wo_out, (gw,), (acc0,), rows, H, per_unit, lane
                    )
                    for u in range(start_u, i32(total_rg), n_waves):
                        p = rg.issue(lane, u)
                        acc = _wo_regx_finish(rg, p, x_pairs, rows)
                        _store_wo_rg_burst(
                            bufs.ink_wo_out, (u,), (acc,), rows, H, per_unit, lane
                        )
            else:
                for u in range(gw, i32(total_rg), n_waves):
                    p = rg.issue(lane, u)
                    acc = _wo_regx_finish(rg, p, x_pairs, rows)
                    _store_wo_rg_burst(
                        bufs.ink_wo_out, (u,), (acc,), rows, H, per_unit, lane
                    )
    else:
        x_pairs = _wo_regx_unpack(x_raw)
        if fx.const_expr(prefetched_p is not None):
            start_u = gw + n_waves
            if gw < i32(total_rg):
                acc0 = _wo_regx_finish(rg, prefetched_p[0], x_pairs, rows)
                _store_wo_rg_burst(
                    bufs.ink_wo_out, (gw,), (acc0,), rows, H, per_unit, lane
                )
                for u in range(start_u, i32(total_rg), n_waves):
                    p = rg.issue(lane, u)
                    acc = _wo_regx_finish(rg, p, x_pairs, rows)
                    _store_wo_rg_burst(
                        bufs.ink_wo_out, (u,), (acc,), rows, H, per_unit, lane
                    )
        else:
            for u in range(gw, i32(total_rg), n_waves):
                p = rg.issue(lane, u)
                acc = _wo_regx_finish(rg, p, x_pairs, rows)
                _store_wo_rg_burst(
                    bufs.ink_wo_out, (u,), (acc,), rows, H, per_unit, lane
                )


@flyc.jit
def _wo_peer_push_from_lds(
    stage_f32, peer, codec, unit, wave, lane, rows: int, per_group: int
):
    for block in range(wave, i32(per_group), i32(WAVES)):
        token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
        in_capture = token < i32(rows)
        safe_tok = in_capture.select(token, i32(0))
        col8 = (lane % i32(8)) * i32(8)
        values = [
            in_capture.select(stage_f32[safe_tok * i32(ROWS) + col8 + i32(e)], f32(0.0))
            for e in range(8)
        ]
        exchange.push_line(
            peer, codec, unit * i32(per_group) + block, lane, values, in_capture
        )


@flyc.jit
def _wo_gemv_s1_body(
    ctx,
    rt,
    pages,
    bufs,
    rg,
    wid,
    wave,
    lane,
    x_base,
    *,
    peer,
    codec,
    signal_iod: bool,
    use_regx: bool,
    rows: int,
    H: int,
    Dq: int,
    wo_groups: int,
    per_unit: int,
    n_big: int,
    burst_big: int,
    stage_count: int,
    per_group: int,
    stage_f32,
    wo_tag,
):
    start = (
        wid + ctx.workers
    )  # ahead of the first unit: avoids MLIR irreducible-loop merging
    if wid < i32(wo_groups):
        u_sub0 = wid * i32(ROWS // per_unit)
        if fx.const_expr(use_regx):
            x_raw = _wo_regx_load(lane, x_base, rows, Dq, per_unit)
            first_p = [
                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave) for p in range(burst_big)
            ]
            x_pairs = _wo_regx_unpack(x_raw)
            if fx.const_expr(peer is not None):
                accs = _run_wo_rg_collect(
                    rg,
                    pages.ink_wo_stage,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    first_pendings=first_p,
                    x_pairs_by_b=x_pairs,
                )
                if lane == i32(0):
                    for p in fx.range_constexpr(n_big):
                        loc0 = (i32(p * WAVES) + wave) * i32(per_unit)
                        for r in fx.range_constexpr(per_unit):
                            for b in fx.range_constexpr(rows):
                                stage_f32[i32(b * ROWS) + loc0 + i32(r)] = accs[p][r][b]
                fx.barrier()
                _wo_peer_push_from_lds(
                    stage_f32, peer, codec, wid, wave, lane, rows, per_group
                )
                fx.barrier()
            else:
                _run_wo_rg_bursts(
                    rg,
                    pages.ink_wo_stage,
                    bufs.ink_wo_out,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    H=H,
                    per_unit=per_unit,
                    first_pendings=first_p,
                    x_pairs_by_b=x_pairs,
                )
                if fx.const_expr(signal_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_EXP_DONE_BASE,
                        wo_groups,
                        wid,
                        wo_tag,
                        ctx.tid,
                    )

            x_pairs_loop = _wo_regx_unpack(x_raw)
            for unit in range(start, i32(wo_groups), ctx.workers):
                u_sub = unit * i32(ROWS // per_unit)
                if fx.const_expr(peer is not None):
                    accs = _run_wo_rg_collect(
                        rg,
                        pages.ink_wo_stage,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        x_pairs_by_b=x_pairs_loop,
                    )
                    if lane == i32(0):
                        for p in fx.range_constexpr(n_big):
                            loc0 = (i32(p * WAVES) + wave) * i32(per_unit)
                            for r in fx.range_constexpr(per_unit):
                                for b in fx.range_constexpr(rows):
                                    stage_f32[i32(b * ROWS) + loc0 + i32(r)] = accs[p][
                                        r
                                    ][b]
                    fx.barrier()
                    _wo_peer_push_from_lds(
                        stage_f32, peer, codec, unit, wave, lane, rows, per_group
                    )
                    fx.barrier()
                else:
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        bufs.ink_wo_out,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        x_pairs_by_b=x_pairs_loop,
                    )
                    if fx.const_expr(signal_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_EXP_DONE_BASE,
                            wo_groups,
                            unit,
                            wo_tag,
                            ctx.tid,
                        )
        else:
            x_loads = gemv.stage_load(ctx.tid, bufs.ink_attn_o, i32(0), stage_count)
            fx.rocdl.sched_barrier(0)
            first_p = [
                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave) for p in range(burst_big)
            ]
            gemv.stage_write(ctx.tid, pages.ink_wo_stage, i32(0), x_loads, stage_count)
            fx.barrier()

            if fx.const_expr(peer is not None):
                accs = _run_wo_rg_collect(
                    rg,
                    pages.ink_wo_stage,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    first_pendings=first_p,
                )
                fx.barrier()
                if lane == i32(0):
                    for p in fx.range_constexpr(n_big):
                        loc0 = (i32(p * WAVES) + wave) * i32(per_unit)
                        for r in fx.range_constexpr(per_unit):
                            for b in fx.range_constexpr(rows):
                                stage_f32[i32(b * ROWS) + loc0 + i32(r)] = accs[p][r][b]
                fx.barrier()
                _wo_peer_push_from_lds(
                    stage_f32, peer, codec, wid, wave, lane, rows, per_group
                )
                fx.barrier()
            else:
                _run_wo_rg_bursts(
                    rg,
                    pages.ink_wo_stage,
                    bufs.ink_wo_out,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    H=H,
                    per_unit=per_unit,
                    first_pendings=first_p,
                )
                if fx.const_expr(signal_iod):
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_EXP_DONE_BASE,
                        wo_groups,
                        wid,
                        wo_tag,
                        ctx.tid,
                    )

            for unit in range(start, i32(wo_groups), ctx.workers):
                u_sub = unit * i32(ROWS // per_unit)
                if fx.const_expr(peer is not None):
                    x_loads_u = gemv.stage_load(
                        ctx.tid, bufs.ink_attn_o, i32(0), stage_count
                    )
                    fx.rocdl.sched_barrier(0)
                    first_pu = [
                        rg.issue(lane, u_sub + i32(p * WAVES) + wave)
                        for p in range(burst_big)
                    ]
                    gemv.stage_write(
                        ctx.tid, pages.ink_wo_stage, i32(0), x_loads_u, stage_count
                    )
                    fx.barrier()
                    accs = _run_wo_rg_collect(
                        rg,
                        pages.ink_wo_stage,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        first_pendings=first_pu,
                    )
                    fx.barrier()
                    if lane == i32(0):
                        for p in fx.range_constexpr(n_big):
                            loc0 = (i32(p * WAVES) + wave) * i32(per_unit)
                            for r in fx.range_constexpr(per_unit):
                                for b in fx.range_constexpr(rows):
                                    stage_f32[i32(b * ROWS) + loc0 + i32(r)] = accs[p][
                                        r
                                    ][b]
                    fx.barrier()
                    _wo_peer_push_from_lds(
                        stage_f32, peer, codec, unit, wave, lane, rows, per_group
                    )
                    fx.barrier()
                else:
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        bufs.ink_wo_out,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                    )
                    if fx.const_expr(signal_iod):
                        iod.signal_iod(
                            rt.sync,
                            iod.INK_IOD_EXP_DONE_BASE,
                            wo_groups,
                            unit,
                            wo_tag,
                            ctx.tid,
                        )


@flyc.jit
def _wo_finish_sub_group(
    ctx,
    rt,
    pages,
    bufs,
    wave,
    lane,
    group,
    *,
    peer,
    codec,
    signal_iod: bool,
    eff_s: int,
    rows: int,
    H: int,
    wo_groups: int,
    per_group: int,
    wo_tag,
):
    if fx.const_expr(peer is not None):
        seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group)
        if seen == i32(eff_s - 1):
            if ctx.tid == i32(0):
                bufs.ink_gemm_cnt.store(group, i32(0))
            for block in range(wave, i32(per_group), i32(WAVES)):
                token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                in_capture = token < i32(rows)
                safe_tok = in_capture.select(token, i32(0))
                col = group * i32(exchange.EXCH_COLS) + (lane % i32(8)) * i32(8)
                lo = bufs.ink_gemm_part.vload(safe_tok * i32(H) + col, 4)
                hi = bufs.ink_gemm_part.vload(safe_tok * i32(H) + col + i32(4), 4)
                values = [in_capture.select(lo[e], f32(0.0)) for e in range(4)] + [
                    in_capture.select(hi[e], f32(0.0)) for e in range(4)
                ]
                exchange.push_line(
                    peer,
                    codec,
                    group * i32(per_group) + block,
                    lane,
                    values,
                    in_capture,
                )
    elif fx.const_expr(signal_iod):
        seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group)
        if seen == i32(eff_s - 1):
            if ctx.tid == i32(0):
                bufs.ink_gemm_cnt.store(group, i32(0))
            iod.signal_iod(
                rt.sync, iod.INK_IOD_EXP_DONE_BASE, wo_groups, group, wo_tag, ctx.tid
            )


@flyc.jit
def _wo_gemv_multi_body(
    ctx,
    rt,
    pages,
    bufs,
    rg,
    out_buf,
    wid,
    wave,
    lane,
    x_base,
    *,
    peer,
    codec,
    signal_iod: bool,
    use_regx: bool,
    eff_s: int,
    rows: int,
    H: int,
    Dq: int,
    wo_groups: int,
    total_units: int,
    per_unit: int,
    n_big: int,
    n_small: int,
    sub_unit_stride: int,
    burst_big: int,
    burst_small: int,
    stage_count: int,
    per_group: int,
    wo_tag,
    prefetched_p=None,
):
    n_pre = len(prefetched_p) if prefetched_p is not None else 0
    start = (
        wid + ctx.workers
    )  # ahead of the first unit: avoids MLIR irreducible-loop merging
    if wid < i32(total_units):
        group0 = _rfl(wid % i32(wo_groups))
        sub0 = _rfl(wid // i32(wo_groups))
        u_sub0 = group0 * i32(ROWS // per_unit) + sub0 * i32(sub_unit_stride)
        if fx.const_expr(use_regx):
            x_raw = _wo_regx_load(lane, x_base, rows, Dq, per_unit)
            if fx.const_expr(eff_s == 3):
                if sub0 == i32(2):
                    if fx.const_expr(n_pre > 0):
                        first_p = [
                            *prefetched_p[:burst_small],
                            *(
                                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                                for p in range(n_pre, burst_small)
                            ),
                        ]
                    else:
                        first_p = [
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(burst_small)
                        ]
                    x_pairs = _wo_regx_unpack(x_raw)
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub0,
                        wave,
                        lane,
                        n_units=n_small,
                        burst=burst_small,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        first_pendings=first_p,
                        x_pairs_by_b=x_pairs,
                    )
                else:
                    if fx.const_expr(n_pre > 0):
                        first_p = [
                            *prefetched_p[:burst_big],
                            *(
                                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                                for p in range(n_pre, burst_big)
                            ),
                        ]
                    else:
                        first_p = [
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(burst_big)
                        ]
                    x_pairs = _wo_regx_unpack(x_raw)
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub0,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        first_pendings=first_p,
                        x_pairs_by_b=x_pairs,
                    )
            else:
                if fx.const_expr(n_pre > 0):
                    first_p = [
                        *prefetched_p[:burst_big],
                        *(
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(n_pre, burst_big)
                        ),
                    ]
                else:
                    first_p = [
                        rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                        for p in range(burst_big)
                    ]
                x_pairs = _wo_regx_unpack(x_raw)
                _run_wo_rg_bursts(
                    rg,
                    pages.ink_wo_stage,
                    out_buf,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    H=H,
                    per_unit=per_unit,
                    first_pendings=first_p,
                    x_pairs_by_b=x_pairs,
                )
            _wo_finish_sub_group(
                ctx,
                rt,
                pages,
                bufs,
                wave,
                lane,
                group0,
                peer=peer,
                codec=codec,
                signal_iod=signal_iod,
                eff_s=eff_s,
                rows=rows,
                H=H,
                wo_groups=wo_groups,
                per_group=per_group,
                wo_tag=wo_tag,
            )

            x_pairs_loop = _wo_regx_unpack(x_raw)
            for unit in range(start, i32(total_units), ctx.workers):
                group = _rfl(unit % i32(wo_groups))
                sub = _rfl(unit // i32(wo_groups))
                u_sub = group * i32(ROWS // per_unit) + sub * i32(sub_unit_stride)
                if fx.const_expr(eff_s == 3):
                    if sub == i32(2):
                        _run_wo_rg_bursts(
                            rg,
                            pages.ink_wo_stage,
                            out_buf,
                            u_sub,
                            wave,
                            lane,
                            n_units=n_small,
                            burst=burst_small,
                            rows=rows,
                            H=H,
                            per_unit=per_unit,
                            x_pairs_by_b=x_pairs_loop,
                        )
                    else:
                        _run_wo_rg_bursts(
                            rg,
                            pages.ink_wo_stage,
                            out_buf,
                            u_sub,
                            wave,
                            lane,
                            n_units=n_big,
                            burst=burst_big,
                            rows=rows,
                            H=H,
                            per_unit=per_unit,
                            x_pairs_by_b=x_pairs_loop,
                        )
                else:
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        x_pairs_by_b=x_pairs_loop,
                    )
                _wo_finish_sub_group(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    group,
                    peer=peer,
                    codec=codec,
                    signal_iod=signal_iod,
                    eff_s=eff_s,
                    rows=rows,
                    H=H,
                    wo_groups=wo_groups,
                    per_group=per_group,
                    wo_tag=wo_tag,
                )
        else:
            x_loads = gemv.stage_load(ctx.tid, bufs.ink_attn_o, i32(0), stage_count)
            fx.rocdl.sched_barrier(0)
            if fx.const_expr(eff_s == 3):
                if sub0 == i32(2):
                    if fx.const_expr(n_pre > 0):
                        first_p_s = [
                            *prefetched_p[:burst_small],
                            *(
                                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                                for p in range(n_pre, burst_small)
                            ),
                        ]
                    else:
                        first_p_s = [
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(burst_small)
                        ]
                    gemv.stage_write(
                        ctx.tid, pages.ink_wo_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub0,
                        wave,
                        lane,
                        n_units=n_small,
                        burst=burst_small,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        first_pendings=first_p_s,
                    )
                else:
                    if fx.const_expr(n_pre > 0):
                        first_p_b = [
                            *prefetched_p[:burst_big],
                            *(
                                rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                                for p in range(n_pre, burst_big)
                            ),
                        ]
                    else:
                        first_p_b = [
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(burst_big)
                        ]
                    gemv.stage_write(
                        ctx.tid, pages.ink_wo_stage, i32(0), x_loads, stage_count
                    )
                    fx.barrier()
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub0,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                        first_pendings=first_p_b,
                    )
            else:
                if fx.const_expr(n_pre > 0):
                    first_p_m = [
                        *prefetched_p[:burst_big],
                        *(
                            rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                            for p in range(n_pre, burst_big)
                        ),
                    ]
                else:
                    first_p_m = [
                        rg.issue(lane, u_sub0 + i32(p * WAVES) + wave)
                        for p in range(burst_big)
                    ]
                gemv.stage_write(
                    ctx.tid, pages.ink_wo_stage, i32(0), x_loads, stage_count
                )
                fx.barrier()
                _run_wo_rg_bursts(
                    rg,
                    pages.ink_wo_stage,
                    out_buf,
                    u_sub0,
                    wave,
                    lane,
                    n_units=n_big,
                    burst=burst_big,
                    rows=rows,
                    H=H,
                    per_unit=per_unit,
                    first_pendings=first_p_m,
                )
            _wo_finish_sub_group(
                ctx,
                rt,
                pages,
                bufs,
                wave,
                lane,
                group0,
                peer=peer,
                codec=codec,
                signal_iod=signal_iod,
                eff_s=eff_s,
                rows=rows,
                H=H,
                wo_groups=wo_groups,
                per_group=per_group,
                wo_tag=wo_tag,
            )

            for unit in range(start, i32(total_units), ctx.workers):
                group = _rfl(unit % i32(wo_groups))
                sub = _rfl(unit // i32(wo_groups))
                u_sub = group * i32(ROWS // per_unit) + sub * i32(sub_unit_stride)
                if fx.const_expr(eff_s == 3):
                    if sub == i32(2):
                        _run_wo_rg_bursts(
                            rg,
                            pages.ink_wo_stage,
                            out_buf,
                            u_sub,
                            wave,
                            lane,
                            n_units=n_small,
                            burst=burst_small,
                            rows=rows,
                            H=H,
                            per_unit=per_unit,
                        )
                    else:
                        _run_wo_rg_bursts(
                            rg,
                            pages.ink_wo_stage,
                            out_buf,
                            u_sub,
                            wave,
                            lane,
                            n_units=n_big,
                            burst=burst_big,
                            rows=rows,
                            H=H,
                            per_unit=per_unit,
                        )
                else:
                    _run_wo_rg_bursts(
                        rg,
                        pages.ink_wo_stage,
                        out_buf,
                        u_sub,
                        wave,
                        lane,
                        n_units=n_big,
                        burst=burst_big,
                        rows=rows,
                        H=H,
                        per_unit=per_unit,
                    )
                _wo_finish_sub_group(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    wave,
                    lane,
                    group,
                    peer=peer,
                    codec=codec,
                    signal_iod=signal_iod,
                    eff_s=eff_s,
                    rows=rows,
                    H=H,
                    wo_groups=wo_groups,
                    per_group=per_group,
                    wo_tag=wo_tag,
                )


def preload_attn_wo_first_row(ctx, rt, *, site, step):
    """Pre-``Sync.GRID #1`` seam prefetch hook issuing the first BF16 weight loads of ``attn_wo``.

    Matches ``Program(..., prefetch={...})`` signature ``hook(ctx, rt, *, site, step)`` and
    returns a tagged prefetch payload consumed by ``run_attn_wo(..., prefetched=...)`` for both
    ``rows <= GEMV_MAX_BATCH`` (GEMV) and ``rows > GEMV_MAX_BATCH`` (tiled Split-K, weights only).
    """
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Dq = rt.ink_attn_hq * HEAD_DIM
    if rows > GEMV_MAX_BATCH:
        wo_splits = rt.ink_attn_wo_splits
        plan = tiled.SplitK(H, Dq, wo_splits, mtiles=1)
        resident = plan.per <= RESIDENT_MAX_CHUNKS
        wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
        weights = tiled.Weights(wo_base, H, Dq)
        wid_wo = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
        return (
            "tiled",
            tiled.unit_preload(
                ctx, weights, wo_base, plan, resident=resident, slot=wid_wo
            ),
        )
    wo_groups = H // ROWS
    per_unit = _wo_gemv_per_unit(Dq)
    lanes_per_row = LANES // per_unit
    chunks_per_row = Dq // (lanes_per_row * 8)
    use_regx = (rows == 1) and (chunks_per_row <= 6)

    wid = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
    wo_stack = (
        _NTBF16Stack(wo_base, H, Dq)
        if WO_GEMV_USE_NT
        else gemv.Stack(wo_base, H, Dq, formats.BF16)
    )
    rg = gemv.RowGroups(wo_stack, i32(0), H, per_unit)

    use_multi = (
        (getattr(rt, "ink_tp", 1) > 1)
        or bool(getattr(rt, "ink_use_iod", False))
        or (not use_regx)
    )
    if not use_multi:
        total_rg = H // per_unit
        gw = wid * i32(WAVES) + wave
        if 1024 <= total_rg <= 4096:
            q_full = total_rg // 1024
            pendings = []
            for k in range(q_full):
                u_k = gw + i32(k * 1024)
                ok = u_k < i32(total_rg)
                pendings.append(
                    rg.issue(ok.select(lane, i32(0)), ok.select(u_k, i32(total_rg - 1)))
                )
            return ("256", pendings)
        ok = gw < i32(total_rg)
        return (
            "256",
            [rg.issue(ok.select(lane, i32(0)), ok.select(gw, i32(total_rg - 1)))],
        )

    eff_s = WO_GEMV_CTAS_PER_64
    if eff_s == 3 and per_unit == 4:
        eff_s = 2
    if eff_s == 1:
        n_big = ROWS // (WAVES * per_unit)
        n_pre = _wo_burst_size(Dq, per_unit, n_big)
        live = wid < i32(wo_groups)
        safe_wid = live.select(wid, i32(wo_groups - 1))
        safe_lane = live.select(lane, i32(0))
        u_sub0 = safe_wid * i32(ROWS // per_unit)
        return (
            "s1",
            1,
            [rg.issue(safe_lane, u_sub0 + i32(p * WAVES) + wave) for p in range(n_pre)],
        )

    if eff_s == 2:
        n_big = (ROWS // 2) // (WAVES * per_unit)
        n_small = n_big
        sub_unit_stride = (ROWS // 2) // per_unit
    else:
        n_big = 24 // (WAVES * per_unit)
        n_small = 16 // (WAVES * per_unit)
        sub_unit_stride = 24 // per_unit
    n_pre = min(
        _wo_burst_size(Dq, per_unit, n_big), _wo_burst_size(Dq, per_unit, n_small)
    )
    total_units = wo_groups * eff_s
    live = wid < i32(total_units)
    safe_wid = live.select(wid, i32(total_units - 1))
    safe_lane = live.select(lane, i32(0))
    group0 = _rfl(safe_wid % i32(wo_groups))
    sub0 = _rfl(safe_wid // i32(wo_groups))
    u_sub0 = group0 * i32(ROWS // per_unit) + sub0 * i32(sub_unit_stride)
    return (
        "multi",
        eff_s,
        [rg.issue(safe_lane, u_sub0 + i32(p * WAVES) + wave) for p in range(n_pre)],
    )


def _run_attn_wo_gemv(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    signal_iod: bool = False,
    ctas_per_group: int | None = None,
    prefetched=None,
):
    """Wave-owned contiguous-row BF16 GEMV for ``attn_wo`` at ``rows <= GEMV_MAX_BATCH``.

    Uses ``gemv.RowGroups`` with zero masked lanes (``L = 32`` half-wave 512 B coalesced loads at
    TP8 ``Dq = 768``), direct-register ``attn_o`` (zero LDS staging, zero workgroup barrier when
    ``rows * chunks <= 12``), 256-CU wave-balanced direct stores when ``peer is None`` and
    ``not signal_iod``, and XCD-striped 64-row groups with zero Split-K partials for ``PeerLines``/IOD.
    """
    rows = rt.ink_attn_rows
    H = rt.ink_attn_hidden
    Dq = rt.ink_attn_hq * HEAD_DIM
    wo_groups = H // ROWS
    per_unit = _wo_gemv_per_unit(Dq)
    lanes_per_row = LANES // per_unit
    chunks_per_row = Dq // (lanes_per_row * 8)
    use_regx = (rows == 1) and (chunks_per_row <= 6)

    wid = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
    x_base = _u64(bufs.ink_attn_o.address(i32(0)))
    wo_stack = (
        _NTBF16Stack(wo_base, H, Dq)
        if WO_GEMV_USE_NT
        else gemv.Stack(wo_base, H, Dq, formats.BF16)
    )
    rg = gemv.RowGroups(wo_stack, i32(0), H, per_unit)

    pre_mode = prefetched[0] if prefetched is not None else None
    if (
        peer is None
        and not signal_iod
        and use_regx
        and ctas_per_group is None
        and pre_mode in (None, "256")
    ):
        _wo_gemv_256_regx_body(
            ctx,
            bufs,
            rg,
            wid,
            wave,
            lane,
            x_base,
            rows=rows,
            H=H,
            Dq=Dq,
            per_unit=per_unit,
            prefetched_p=prefetched[1] if pre_mode == "256" else None,
        )
        return

    eff_s = WO_GEMV_CTAS_PER_64 if ctas_per_group is None else ctas_per_group
    if eff_s == 3 and per_unit == 4:
        eff_s = 2
    if eff_s not in (1, 2, 3):
        raise ValueError(f"ctas_per_group must be 1, 2, or 3, got {eff_s}")

    stage_count = rows * Dq
    per_group = exchange.exchange_lines_per_group(rows)
    wo_tag = iod.iod_step_pos_tag(step, site, sub_id=3)

    if eff_s == 1:
        n_big = ROWS // (WAVES * per_unit)
        burst_big = _wo_burst_size(Dq, per_unit, n_big)
        stage_f32_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
            pages.ink_wo_stage.view.ptr,
        )
        stage_f32 = fx.make_view(stage_f32_ptr, fx.make_layout((rows * ROWS,), (1,)))
        _wo_gemv_s1_body(
            ctx,
            rt,
            pages,
            bufs,
            rg,
            wid,
            wave,
            lane,
            x_base,
            peer=peer,
            codec=codec,
            signal_iod=signal_iod,
            use_regx=use_regx,
            rows=rows,
            H=H,
            Dq=Dq,
            wo_groups=wo_groups,
            per_unit=per_unit,
            n_big=n_big,
            burst_big=burst_big,
            stage_count=stage_count,
            per_group=per_group,
            stage_f32=stage_f32,
            wo_tag=wo_tag,
        )
        return

    out_buf = bufs.ink_gemm_part if peer is not None else bufs.ink_wo_out
    if eff_s == 2:
        n_big = (ROWS // 2) // (WAVES * per_unit)
        n_small = n_big
        sub_unit_stride = (ROWS // 2) // per_unit
    else:
        n_big = 24 // (WAVES * per_unit)
        n_small = 16 // (WAVES * per_unit)
        sub_unit_stride = 24 // per_unit
    pre_multi = (
        prefetched[2] if (pre_mode == "multi" and prefetched[1] == eff_s) else None
    )
    _wo_gemv_multi_body(
        ctx,
        rt,
        pages,
        bufs,
        rg,
        out_buf,
        wid,
        wave,
        lane,
        x_base,
        peer=peer,
        codec=codec,
        signal_iod=signal_iod,
        use_regx=use_regx,
        eff_s=eff_s,
        rows=rows,
        H=H,
        Dq=Dq,
        wo_groups=wo_groups,
        total_units=wo_groups * eff_s,
        per_unit=per_unit,
        n_big=n_big,
        n_small=n_small,
        sub_unit_stride=sub_unit_stride,
        burst_big=_wo_burst_size(Dq, per_unit, n_big),
        burst_small=_wo_burst_size(Dq, per_unit, n_small),
        stage_count=stage_count,
        per_group=per_group,
        wo_tag=wo_tag,
        prefetched_p=pre_multi,
    )


@flyc.jit
def _wo_tiled_finish_unit(
    ctx,
    gemm,
    source,
    weights,
    wo_base,
    plan,
    gemm_part,
    gemm_cnt,
    arg_idx,
    peer,
    codec,
    rows: int,
    per_group: int,
    wo_splits: int,
    wave,
    lane,
    j,
    epilogue,
    unit,
    p_in,
):
    group = _rfl(unit % i32(plan.groups))
    split = _rfl(unit // i32(plan.groups))
    first_row = group * i32(ROWS) + wave * i32(TILE)
    acc = gemm.run(
        source, weights, wo_base, [first_row + j], split * i32(plan.per), plan.per, p_in
    )
    epilogue(group, split, first_row, lane, acc[0])
    if tiled.arrive(ctx, arg_idx, gemm_cnt, group) == i32(wo_splits - 1):
        if ctx.tid == i32(0):
            gemm_cnt.store(group, i32(0))
        for block in range(wave, i32(per_group), i32(WAVES)):
            token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
            in_capture = token < i32(rows)
            safe_tok = in_capture.select(token, i32(0))
            col = group * i32(exchange.EXCH_COLS) + (lane % i32(8)) * i32(8)
            sums = tiled.sum_partials_wide(gemm_part, plan, rows, safe_tok, col, 8)
            values = [in_capture.select(sums[e], f32(0.0)) for e in range(8)]
            exchange.push_line(
                peer, codec, group * i32(per_group) + block, lane, values, in_capture
            )


@flyc.jit
def _wo_tiled_peer_splitk(
    ctx,
    gemm,
    source,
    weights,
    wo_base,
    plan,
    bufs,
    pages,
    peer,
    codec,
    rows: int,
    per_group: int,
    wo_splits: int,
    pending=None,
):
    gemm_part = bufs.ink_gemm_part
    gemm_cnt = bufs.ink_gemm_cnt
    arg_idx = pages.arg_idx
    wid_wo = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    j = lane % i32(TILE)
    epilogue = tiled.partial_epilogue(gemm, plan, gemm_part)
    if fx.const_expr(pending is not None):
        start = (
            wid_wo + ctx.workers
        )  # ahead of first unit: avoids MLIR irreducible-loop merging
        if wid_wo < i32(plan.units):
            _wo_tiled_finish_unit(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                gemm_part,
                gemm_cnt,
                arg_idx,
                peer,
                codec,
                rows,
                per_group,
                wo_splits,
                wave,
                lane,
                j,
                epilogue,
                wid_wo,
                pending,
            )
        for unit in range(start, i32(plan.units), ctx.workers):
            _wo_tiled_finish_unit(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                gemm_part,
                gemm_cnt,
                arg_idx,
                peer,
                codec,
                rows,
                per_group,
                wo_splits,
                wave,
                lane,
                j,
                epilogue,
                unit,
                None,
            )
    else:
        for unit in range(wid_wo, i32(plan.units), ctx.workers):
            _wo_tiled_finish_unit(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                gemm_part,
                gemm_cnt,
                arg_idx,
                peer,
                codec,
                rows,
                per_group,
                wo_splits,
                wave,
                lane,
                j,
                epilogue,
                unit,
                None,
            )


def run_attn_wo(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    peer=None,
    codec: exchange.LineCodec = exchange.LineCodec.BF16,
    signal_iod: bool = False,
    prefetched=None,
):
    """BF16 output projection ``wo [H, local_q_heads * head_dim]`` (wave-owned GEMV for ``rows <= 4``,
    tiled Split-K above), with optional ``PeerLines`` push (TP>1), IOD completion signal (TP1),
    or pre-``Sync.GRID #1`` seam prefetch (``preload_attn_wo_first_row``)."""
    rows = rt.ink_attn_rows
    if fx.const_expr(rows <= GEMV_MAX_BATCH):
        _run_attn_wo_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            peer=peer,
            codec=codec,
            signal_iod=signal_iod,
            prefetched=prefetched,
        )
        return

    H = rt.ink_attn_hidden
    Dq = rt.ink_attn_hq * HEAD_DIM
    wo_splits = rt.ink_attn_wo_splits

    plan = tiled.SplitK(H, Dq, wo_splits, mtiles=1)
    resident = plan.per <= RESIDENT_MAX_CHUNKS
    gemm = tiled.Gemm(pages.ink_wo_stage, rows, ctx.tid, mtiles=1, resident=resident)
    wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
    weights = tiled.Weights(wo_base, H, Dq)
    tiled_pending = (
        prefetched[1] if (prefetched is not None and prefetched[0] == "tiled") else None
    )
    wid_wo = _rfl(getattr(ctx, "xcd_worker", ctx.worker))

    def source(row, k):
        return bufs.ink_attn_o.vload(row * i32(Dq) + k, 8, widen=False)

    if peer is not None:
        per_group = exchange.exchange_lines_per_group(rows)
        if wo_splits == 1:
            stage_f32_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
                pages.ink_wo_stage.view.ptr,
            )
            stage_f32 = fx.make_view(
                stage_f32_ptr, fx.make_layout((rows * ROWS,), (1,))
            )

            @flyc.jit
            def push_epilogue(unit, split, first_row, lane, acc):
                fx.barrier()
                wave = ctx.tid // i32(LANES)
                quad = lane // i32(TILE)
                col_in_grp = wave * i32(TILE) + quad * i32(4)
                for t in fx.range_constexpr(gemm.tiles):
                    token = i32(t * TILE) + lane % i32(TILE)
                    if token < i32(rows):
                        for e in fx.range_constexpr(4):
                            stage_f32[token * i32(ROWS) + col_in_grp + i32(e)] = acc[t][
                                e
                            ]
                fx.barrier()
                for block in range(wave, i32(per_group), i32(WAVES)):
                    token = block * i32(exchange.EXCH_TOKENS) + lane // i32(8)
                    in_capture = token < i32(rows)
                    safe_tok = in_capture.select(token, i32(0))
                    col8 = (lane % i32(8)) * i32(8)
                    values = [
                        in_capture.select(
                            stage_f32[safe_tok * i32(ROWS) + col8 + i32(e)], f32(0.0)
                        )
                        for e in range(8)
                    ]
                    exchange.push_line(
                        peer,
                        codec,
                        unit * i32(per_group) + block,
                        lane,
                        values,
                        in_capture,
                    )
                fx.barrier()

            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                push_epilogue,
                pending=tiled_pending,
                slot=wid_wo,
            )
        else:
            _wo_tiled_peer_splitk(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                bufs,
                pages,
                peer,
                codec,
                rows,
                per_group,
                wo_splits,
                pending=tiled_pending,
            )
        return

    finish = tiled.store_epilogue(gemm, H, bufs.ink_wo_out)
    if signal_iod:
        wo_groups = H // ROWS
        wo_tag = iod.iod_step_pos_tag(step, site, sub_id=3)
        sync_buf = rt.sync
        if wo_splits == 1:

            @flyc.jit
            def sig_after(group, split):
                iod.signal_iod(
                    sync_buf,
                    iod.INK_IOD_EXP_DONE_BASE,
                    wo_groups,
                    group,
                    wo_tag,
                    ctx.tid,
                )

            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                finish,
                sig_after,
                pending=tiled_pending,
                slot=wid_wo,
            )
        else:

            @flyc.jit
            def finish_and_sig(group, split, first_row, lane, acc):
                finish(group, split, first_row, lane, acc)
                iod.signal_iod(
                    sync_buf,
                    iod.INK_IOD_EXP_DONE_BASE,
                    wo_groups,
                    group,
                    wo_tag,
                    ctx.tid,
                )

            epilogue, after = tiled.fold(
                ctx,
                gemm,
                plan,
                bufs.ink_gemm_part,
                bufs.ink_gemm_cnt,
                pages.arg_idx,
                finish_and_sig,
            )
            tiled.gemm_units(
                ctx,
                gemm,
                source,
                weights,
                wo_base,
                plan,
                epilogue,
                after,
                pending=tiled_pending,
                slot=wid_wo,
            )
        return

    if wo_splits == 1:
        tiled.gemm_units(
            ctx,
            gemm,
            source,
            weights,
            wo_base,
            plan,
            finish,
            pending=tiled_pending,
            slot=wid_wo,
        )
    else:
        epilogue, after = tiled.fold(
            ctx,
            gemm,
            plan,
            bufs.ink_gemm_part,
            bufs.ink_gemm_cnt,
            pages.arg_idx,
            finish,
        )
        tiled.gemm_units(
            ctx,
            gemm,
            source,
            weights,
            wo_base,
            plan,
            epilogue,
            after,
            pending=tiled_pending,
            slot=wid_wo,
        )


@flyc.jit
def attn_wo(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    """BF16 output projection ``wo [H, local_q_heads * head_dim]`` with inline K-split fold."""
    run_attn_wo(ctx, rt, pages, bufs, site=site, step=step, prefetched=prefetched)
