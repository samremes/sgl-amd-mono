# SPDX-License-Identifier: Apache-2.0
"""Shared config, buffer specs, math primitives, and split-KV merge helpers for Inkling-2-Small attention."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm
from flydsl.expr.typing import T

from ... import formats
from ...blocks import act, gemv, kv, mem, tiled
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...blocks.tiled import CHUNK, ROWS, TILE
from ...spec import Buffer, DType, Page, Scope
from . import iod
from .engine import Inkling2Engine

HEAD_DIM = 128
D_REL = 16
VERIFY_R_STRIDE = 20  # 20 bf16 = 40 B (8B-aligned, bank-conflict-free ds_read_b64)
VERIFY_RP_STRIDE = 20  # 20 bf16 = 40 B (8B-aligned, bank-conflict-free ds_read_b64)
R_HEADS_PER_GROUP = HEAD_DIM // D_REL  # 8
SIDE_MAX = 8
MERGE_FAN = 16
MAX_KV_SPLITS = MERGE_FAN * MERGE_FAN  # 256
MAX_GLOBAL_WORK = kv.MAX_GLOBAL_WORK
MIN_TOKS_PER_SPLIT = kv.MIN_TOKS_PER_SPLIT
GLOBAL_WORK_STRIDE = kv.GLOBAL_WORK_STRIDE
PLAN_GLOBAL_LDS = kv.PLAN_GLOBAL_LDS
run_plan_global_splits = kv.run_plan_global_splits
RESIDENT_MAX_CHUNKS = 14
NEG_LOG2 = -1e30

GEMV_MAX_BATCH = 4
"""Maximum decode batch (``rows = requests * q``) routed to wave-owned contiguous-row BF16 GEMV."""
TILED_RESIDENT_MAX_BATCH = 32
"""Maximum batch keeping whole-slice resident LDS staging in tiled ``attn_proj`` / ``attn_wo``."""
TILED_M_BLOCK = 32
"""M-chunk height (2 token tiles = 32 rows) for streamed tiled ``attn_proj`` / ``attn_wo`` above 32 rows."""
HP_MAX_BATCH = 256
"""Maximum decode batch routed to spatial ``gate_attn || attend`` and tiled attention paths."""
PROJ_GEMV_ROWS_PER_WAVE = 2
PROJ_GEMV_ROWS_PER_CTA = WAVES * PROJ_GEMV_ROWS_PER_WAVE  # 8
PROJ_GEMV_CTAS_PER_128 = HEAD_DIM // PROJ_GEMV_ROWS_PER_CTA  # 16
QKVRS_GEMV_ROWS_PER_CTA = 8
GATE_GEMV_ROWS_PER_CTA = 8
SHORT_CTX_MAX_TOKS = 1024
WO_GEMV_CTAS_PER_64 = 3
PROJ_GEMV_USE_NT = True
PROJ_GEMV_LOCAL_XCD = False
WO_GEMV_USE_NT = False

_rfl = kv.rfl
_u64 = kv.u64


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


def _choose_wide_proj_splits(
    groups: int, m_blocks: int, k: int, *, max_units: int = 256
) -> int:
    """Largest divisor ``s`` of ``k // CHUNK`` keeping ``groups * m_blocks * s <= max_units`` (fallback 1)."""
    chunks = -(-k // CHUNK)
    grp_blks = groups * m_blocks
    best = 1
    for s in range(1, chunks + 1):
        if chunks % s == 0 and grp_blks * s <= max_units:
            best = s
    return best


def _choose_kv_splits(
    rows: int, hkv: int, is_global: bool, *, target_cus: int = 256
) -> int:
    """Power-of-2 split-KV count filling ``target_cus`` down to ``B=1`` (local SWA capped to 1-level merge)."""
    cap = 128 if is_global else MERGE_FAN
    raw = max(1, min(cap, target_cus // max(1, rows * hkv)))
    return 1 << (raw.bit_length() - 1)


def _choose_gate_tiled_splits(Hq: int, H: int, proj_splits: int, rows: int = 0) -> int:
    """Largest divisor ``s <= proj_splits`` of ``H // 128`` keeping ``gate_attn`` resident (or ``proj_splits`` above 32 rows)."""
    if rows > TILED_RESIDENT_MAX_BATCH:
        return proj_splits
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
    if is_global:
        return min(MERGE_FAN, coexec_cap) if rows * Hq <= MAX_GLOBAL_WORK else 1
    if kv_splits <= 1 or gqa > MERGE_FAN + 1:
        return 1
    return min(kv_splits, MERGE_FAN, coexec_cap)


def _hp_choose_splits(max_toks, max_sh: int):
    """Dynamic per-head split count ``S_h`` targeting 64 tokens (4 pages) per CTA, clamped to ``[1, max_sh]``."""
    raw = (max_toks + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(MIN_TOKS_PER_SPLIT)
    s = (raw > i32(1)).select(raw, i32(1))
    return (s < i32(max_sh)).select(s, i32(max_sh))


def _kvh_masks(kvh, Hq: int, Hkv: int, gqa: int):
    """Bitmasks into ``INK_IOD_KV_READY_BASE`` (groups ``0..qkvrs_groups-1``) for one ``kvh``."""
    q_bits = (i32((1 << gqa) - 1)) << (i32(2 * Hkv) + kvh * i32(gqa))
    h_lo = kvh * i32(gqa)
    h_hi = h_lo + i32(gqa - 1)
    rg_lo, rg_hi = h_lo // i32(R_HEADS_PER_GROUP), h_hi // i32(R_HEADS_PER_GROUP)
    r_bits = ((i32(1) << (rg_hi - rg_lo + i32(1))) - i32(1)) << (
        i32(2 * Hkv + Hq) + rg_lo
    )
    kv_bits = (i32(1) << kvh) | (i32(1) << (i32(Hkv) + kvh))
    return q_bits, r_bits, kv_bits


@dataclass(frozen=True)
class AttnConfig:
    """Trace-time geometry and tuning knobs for Inkling-2-Small attention phases."""

    engine: Inkling2Engine
    is_global: bool = False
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
        if self.rows > TILED_RESIDENT_MAX_BATCH:
            m_blk = proj_m_block(self.rows, self.engine.q)
            m_blocks = -(-self.rows // m_blk)
            return _choose_wide_proj_splits(
                self.total_proj_groups, m_blocks, self.c.hidden_size
            )
        return _choose_splits(self.total_proj_groups, self.c.hidden_size, mtiles=2)

    @property
    def eff_wo_splits(self) -> int:
        if self.wo_splits is not None:
            return self.wo_splits
        if self.rows > TILED_RESIDENT_MAX_BATCH:
            return 1
        wo_groups = -(-self.c.hidden_size // ROWS)
        return _choose_splits(wo_groups, self.c.local_q_heads * HEAD_DIM, mtiles=1)

    @property
    def eff_kv_splits(self) -> int:
        if self.kv_splits is not None:
            return self.kv_splits
        seqs = self.engine.requests if self.engine.q > 1 else self.rows
        return _choose_kv_splits(seqs, self.c.local_kv_heads, self.is_global)

    @property
    def eff_signal_iod(self) -> bool:
        if self.signal_iod_kv_ready is not None:
            if self.signal_iod_kv_ready and self.total_proj_groups > 32:
                raise ValueError(
                    f"IOD KV-ready region holds at most 32 groups, got {self.total_proj_groups}"
                )
            return self.signal_iod_kv_ready
        return bool(self.total_proj_groups <= 32)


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
    if rows > TILED_RESIDENT_MAX_BATCH:
        m_blk = proj_m_block(rows, cfg.engine.q)
        m_blocks = -(-rows // m_blk)
        proj_cnt = total_groups * (m_blocks + 1) + 2
    else:
        proj_cnt = total_groups + 1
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
            "ink_gemm_cnt", DType.I32, Scope.DEVICE, max(proj_cnt, wo_groups)
        ),
    }
    if cfg.engine.sconv_track_enabled:
        res["sconv_track_slot"] = Buffer(
            "ink_sconv_track_slot", DType.I32, Scope.DEVICE, cfg.engine.requests
        )
    if cfg.is_global:
        res["x_k"] = Buffer("ink_x_k", DType.BF16, Scope.DEVICE, rows * H)
        res["x_v"] = Buffer("ink_x_v", DType.BF16, Scope.DEVICE, rows * H)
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


def proj_m_block(rows: int, q_width: int = 1) -> int | None:
    """M-chunk height for streamed tiled ``attn_proj`` above 32 rows, aligned to whole requests for ``q_width > 1``."""
    if rows <= TILED_RESIDENT_MAX_BATCH:
        return None
    if q_width <= 1 or q_width > TILED_M_BLOCK:
        return TILED_M_BLOCK
    if q_width == 6:
        return 24
    return (TILED_M_BLOCK // q_width) * q_width


def wo_m_block(rows: int) -> int | None:
    """M-chunk height for spatial ``attn_wo`` above 32 rows (32 for ``rows <= 64``, 64 above)."""
    if rows <= TILED_RESIDENT_MAX_BATCH:
        return None
    return TILED_M_BLOCK if rows <= 64 else 64


def _proj_resident(cfg: AttnConfig) -> tuple[bool, int]:
    if cfg.rows <= GEMV_MAX_BATCH:
        return True, cfg.c.hidden_size // CHUNK
    if cfg.rows > TILED_RESIDENT_MAX_BATCH:
        return False, 0
    chunks = cfg.c.hidden_size // CHUNK
    per = chunks // cfg.eff_proj_splits
    gate_splits = _choose_gate_tiled_splits(
        cfg.c.local_q_heads, cfg.c.hidden_size, cfg.eff_proj_splits
    )
    gate_per = chunks // gate_splits
    per_res = per if per * 2 <= RESIDENT_MAX_CHUNKS else 0
    gate_res = gate_per if gate_per * 2 <= RESIDENT_MAX_CHUNKS else 0
    need_per = max(per_res, gate_res)
    return need_per > 0, need_per


def _wo_resident(cfg: AttnConfig) -> tuple[bool, int]:
    if cfg.rows <= GEMV_MAX_BATCH:
        return True, (cfg.c.local_q_heads * HEAD_DIM) // CHUNK
    if cfg.rows > TILED_RESIDENT_MAX_BATCH:
        return False, 0
    per = ((cfg.c.local_q_heads * HEAD_DIM) // CHUNK) // cfg.eff_wo_splits
    res = per <= RESIDENT_MAX_CHUNKS
    return res, per if res else 0


def proj_stage_page(cfg: AttnConfig) -> Page:
    """LDS stage page for ``attn_proj_prep`` / ``gate_attn`` (O(1) <= 18 KiB for ``rows > 32``)."""
    m_block = proj_m_block(cfg.rows, cfg.engine.q)
    stage_rows = min(cfg.rows, m_block) if m_block is not None else cfg.rows
    _, proj_stage_chunks = _proj_resident(cfg)
    page = tiled.stage_page(
        "ink_attn_stage", cfg.rows, proj_stage_chunks, m_block=m_block
    )
    min_f32_stage_bf16 = stage_rows * HEAD_DIM * 2
    if page.count < min_f32_stage_bf16:
        page = Page("ink_attn_stage", DType.BF16, min_f32_stage_bf16)
    return page


def wo_stage_page(cfg: AttnConfig) -> Page:
    """LDS stage page for ``attn_wo`` (<= 36 KiB for ``rows > 32``)."""
    m_block = wo_m_block(cfg.rows)
    stage_rows = min(cfg.rows, m_block) if m_block is not None else cfg.rows
    _, wo_stage_chunks = _wo_resident(cfg)
    page = tiled.stage_page("ink_wo_stage", cfg.rows, wo_stage_chunks, m_block=m_block)
    min_wo_f32_bf16 = stage_rows * (ROWS + 4) * 2
    if page.count < min_wo_f32_bf16:
        page = Page("ink_wo_stage", DType.BF16, min_wo_f32_bf16)
    return page


def side_lds_page(cfg: AttnConfig) -> Page:
    """LDS page for ``attn_proj_prep`` side projection (O(1) <= 1 KiB for ``rows > 32``)."""
    side_rows = (
        min(cfg.rows, TILED_M_BLOCK)
        if cfg.rows > TILED_RESIDENT_MAX_BATCH
        else cfg.rows
    )
    return Page("ink_side_lds", DType.F32, side_rows * SIDE_MAX)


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


@flyc.jit
def _poll_gate_ready(ctx, rt, pages, head, Hq: int, gate_tag, *, single_head: bool):
    """Poll ``INK_IOD_HEAD_DONE_BASE`` right before ``_write_gated_head`` in overlapped Island-A."""
    if fx.const_expr(Hq <= 16):
        if fx.const_expr(single_head):
            iod.poll_iod_one(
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
def _merge_slot_range_loop(bufs, base_slot, count, slot_step, d0, chunk_size: int):
    top = f32(NEG_LOG2)
    den = f32(0.0)
    o0, o1 = f32(0.0), f32(0.0)
    n_blk = (count // i32(chunk_size)) * i32(chunk_size)
    for kb in range(i32(0), n_blk, i32(chunk_size)):
        mls = [
            bufs.ink_attn_ml.vload((base_slot + (kb + i32(j)) * slot_step) * i32(2), 2)
            for j in range(chunk_size)
        ]
        pvs = [
            bufs.ink_attn_part.vload(
                (base_slot + (kb + i32(j)) * slot_step) * i32(HEAD_DIM) + d0, 2
            )
            for j in range(chunk_size)
        ]
        fx.rocdl.sched_barrier(0)
        m_new = top
        for j in fx.range_constexpr(chunk_size):
            has_j = mls[j][1] > f32(0.0)
            m_new = has_j.select(_fmax(m_new, mls[j][0]), m_new)
        has_acc = den > f32(0.0)
        alpha = has_acc.select(_exp2(top - m_new), f32(0.0))
        den = den * alpha
        o0 = o0 * alpha
        o1 = o1 * alpha
        for j in fx.range_constexpr(chunk_size):
            has_j = mls[j][1] > f32(0.0)
            w = has_j.select(_exp2(mls[j][0] - m_new), f32(0.0))
            den = den + w * mls[j][1]
            o0 = has_j.select(fm.fma(w, pvs[j][0], o0), o0)
            o1 = has_j.select(fm.fma(w, pvs[j][1], o1), o1)
        top = m_new
    for k in range(n_blk, count):
        slot = base_slot + k * slot_step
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
def _merge_slot_range_for_head(
    bufs,
    base_slot,
    count,
    slot_step,
    d0,
    *,
    chunk_size: int = 4,
    static_count: int | None = None,
):
    """Online-softmax merge over ``count`` partials at ``base_slot + k * slot_step``."""
    if fx.const_expr(static_count is not None):
        if fx.const_expr(static_count <= MERGE_FAN and chunk_size == 4):
            mls = [
                bufs.ink_attn_ml.vload((base_slot + i32(k) * slot_step) * i32(2), 2)
                for k in range(static_count)
            ]
            pvs = [
                bufs.ink_attn_part.vload(
                    (base_slot + i32(k) * slot_step) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(static_count)
            ]
            fx.rocdl.sched_barrier(0)
            return _reduce_loaded_partials(mls, pvs, static_count)
        top = f32(NEG_LOG2)
        den = f32(0.0)
        o0, o1 = f32(0.0), f32(0.0)
        for kb in fx.range_constexpr(0, static_count, chunk_size):
            chunk = min(chunk_size, static_count - kb)
            mls = [
                bufs.ink_attn_ml.vload(
                    (base_slot + i32(kb + j) * slot_step) * i32(2), 2
                )
                for j in range(chunk)
            ]
            pvs = [
                bufs.ink_attn_part.vload(
                    (base_slot + i32(kb + j) * slot_step) * i32(HEAD_DIM) + d0, 2
                )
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

    if fx.const_expr(chunk_size == 4):
        top, den, o0, o1 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
        if count == i32(MERGE_FAN):
            mls_fan = [
                bufs.ink_attn_ml.vload((base_slot + i32(k) * slot_step) * i32(2), 2)
                for k in range(MERGE_FAN)
            ]
            pvs_fan = [
                bufs.ink_attn_part.vload(
                    (base_slot + i32(k) * slot_step) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(MERGE_FAN)
            ]
            fx.rocdl.sched_barrier(0)
            top, den, o0, o1 = _reduce_loaded_partials(mls_fan, pvs_fan, MERGE_FAN)
        else:
            top, den, o0, o1 = _merge_slot_range_loop(
                bufs, base_slot, count, slot_step, d0, chunk_size
            )
        return top, den, o0, o1
    return _merge_slot_range_loop(bufs, base_slot, count, slot_step, d0, chunk_size)


@flyc.jit
def _merge_heads_range(
    bufs,
    sink_base,
    gate_base,
    row,
    kvh,
    wave,
    lane,
    d0,
    start_or_first,
    stride,
    count,
    dst_wid,
    Hq: int,
    gqa: int,
    kv_splits: int,
    *,
    is_ragged: bool,
    write_gated: bool,
):
    """Merge ``count`` static or ragged split-KV partials across all ``gqa`` heads, overlapping multi-head loads."""

    def _base_step(h_local):
        if is_ragged:
            return (
                start_or_first * i32(gqa) + h_local,
                stride * i32(gqa),
                dst_wid * i32(gqa) + h_local,
            )
        b = (row * i32(Hq) + kvh * i32(gqa) + h_local) * i32(kv_splits) + start_or_first
        return b, i32(stride), b

    def _finish_head(bufs_arg, head, dst_slot, top, den, o0, o1, sink=None, g_raw=None):
        if fx.const_expr(write_gated):
            if sink is not None:
                _write_gated_head_loaded(
                    bufs_arg, row, head, d0, top, den, o0, o1, sink, g_raw, Hq
                )
            else:
                _write_gated_head(
                    bufs_arg, sink_base, gate_base, row, head, d0, top, den, o0, o1, Hq
                )
        else:
            bufs_arg.ink_attn_part.vstore(
                dst_slot * i32(HEAD_DIM) + d0,
                fx.Vector.from_elements([o0, o1], fx.Float32),
                2,
            )
            if lane == i32(0):
                bufs_arg.ink_attn_ml.vstore(
                    dst_slot * i32(2),
                    fx.Vector.from_elements([top, den], fx.Float32),
                    2,
                )

    def _overlap_2_heads(bufs_arg, count_c: int):
        h0, h1 = wave, wave + i32(WAVES)
        head0 = kvh * i32(gqa) + h0
        b0, st0, d_slot0 = _base_step(h0)
        if h1 < i32(gqa):
            head1 = kvh * i32(gqa) + h1
            b1, st1, d_slot1 = _base_step(h1)
            mls0 = [
                bufs_arg.ink_attn_ml.vload((b0 + i32(k) * st0) * i32(2), 2)
                for k in range(count_c)
            ]
            pvs0 = [
                bufs_arg.ink_attn_part.vload(
                    (b0 + i32(k) * st0) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count_c)
            ]
            mls1 = [
                bufs_arg.ink_attn_ml.vload((b1 + i32(k) * st1) * i32(2), 2)
                for k in range(count_c)
            ]
            pvs1 = [
                bufs_arg.ink_attn_part.vload(
                    (b1 + i32(k) * st1) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count_c)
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
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count_c)
                _finish_head(bufs_arg, head0, d_slot0, t0, dn0, o0_0, o0_1, sink0, g0)
                t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, count_c)
                _finish_head(bufs_arg, head1, d_slot1, t1, dn1, o1_0, o1_1, sink1, g1)
            else:
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count_c)
                _finish_head(bufs_arg, head0, d_slot0, t0, dn0, o0_0, o0_1)
                t1, dn1, o1_0, o1_1 = _reduce_loaded_partials(mls1, pvs1, count_c)
                _finish_head(bufs_arg, head1, d_slot1, t1, dn1, o1_0, o1_1)
        else:
            mls0 = [
                bufs_arg.ink_attn_ml.vload((b0 + i32(k) * st0) * i32(2), 2)
                for k in range(count_c)
            ]
            pvs0 = [
                bufs_arg.ink_attn_part.vload(
                    (b0 + i32(k) * st0) * i32(HEAD_DIM) + d0, 2
                )
                for k in range(count_c)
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
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count_c)
                _finish_head(bufs_arg, head0, d_slot0, t0, dn0, o0_0, o0_1, sink0, g0)
            else:
                fx.rocdl.sched_barrier(0)
                t0, dn0, o0_0, o0_1 = _reduce_loaded_partials(mls0, pvs0, count_c)
                _finish_head(bufs_arg, head0, d_slot0, t0, dn0, o0_0, o0_1)

    n_iters = -(-gqa // WAVES)
    if fx.const_expr(n_iters == 2 and gqa >= WAVES and (not is_ragged)):
        _overlap_2_heads(bufs, count)
    elif fx.const_expr(n_iters == 2 and gqa >= WAVES and is_ragged):
        if count == i32(MERGE_FAN):
            _overlap_2_heads(bufs, MERGE_FAN)
        elif count == i32(4):
            _overlap_2_heads(bufs, 4)
        else:
            for h_it in fx.range_constexpr(n_iters):
                h_local = i32(h_it * WAVES) + wave
                if h_local < i32(gqa):
                    b_slot, step_s, d_slot = _base_step(h_local)
                    top, den, o0, o1 = _merge_slot_range_for_head(
                        bufs, b_slot, count, step_s, d0
                    )
                    _finish_head(
                        bufs, kvh * i32(gqa) + h_local, d_slot, top, den, o0, o1
                    )
    else:
        for h_it in fx.range_constexpr(n_iters):
            h_local = i32(h_it * WAVES) + wave
            if h_local < i32(gqa):
                head = kvh * i32(gqa) + h_local
                b_slot, step_s, d_slot = _base_step(h_local)
                if fx.const_expr((not is_ragged) and write_gated):
                    mls = [
                        bufs.ink_attn_ml.vload((b_slot + i32(k) * step_s) * i32(2), 2)
                        for k in range(count)
                    ]
                    pvs = [
                        bufs.ink_attn_part.vload(
                            (b_slot + i32(k) * step_s) * i32(HEAD_DIM) + d0, 2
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
                    _finish_head(bufs, head, d_slot, top, den, o0, o1, sink, g_raw)
                else:
                    top, den, o0, o1 = _merge_slot_range_for_head(
                        bufs,
                        b_slot,
                        count,
                        step_s,
                        d0,
                        static_count=None if is_ragged else count,
                    )
                    _finish_head(bufs, head, d_slot, top, den, o0, o1)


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
