# SPDX-License-Identifier: Apache-2.0
"""Zero-copy pointer-table ABI (`wtab`/`stab`) and trace-time engine contract for Inkling-2-Small.

All weights and runtime state caches are owned by the calling inference engine
(SGLang or vLLM) or by standalone test fixtures. This module binds raw device
addresses without copying, loading, or requantizing tensors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, auto

import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from ... import runtime_core as rtm
from ...blocks import mem
from ...spec import DType
from .config import Inkling2Config

MAX_INDEX = 64
"""Columns of ``wtab`` and ``stab``: covers all 48 decoder positions ``0..47``."""


class WeightKind(IntEnum):
    """Rows of ``wtab``, indexed by 0-based decoder ``site.position`` (0 for global weights)."""

    # Prologue & epilogue
    EMBED = 0
    EMBED_NORM = auto()
    FINAL_AR_QUERY = auto()
    FINAL_NORM = auto()
    LM_HEAD = auto()

    # Block AttnRes & layer input norms (per layer)
    # Local layers: AR_PRE_QUERY [H], INPUT_NORM [H].
    # Global layers: AR_PRE_QUERY [3, H] (Q, K, V), INPUT_NORM [3, H] pre-stacked (Q, K, V).
    AR_PRE_QUERY = auto()
    AR_POST_QUERY = auto()
    INPUT_NORM = auto()
    POST_ATTN_NORM = auto()

    # Attention projections (BF16; zero-copy slices whether packed or separate in engine)
    ATTN_Q = auto()  # [local_q_heads * head_dim, H]
    ATTN_K = auto()  # [local_kv_heads * head_dim, H]
    ATTN_V = auto()  # [local_kv_heads * head_dim, H]
    ATTN_R = auto()  # [local_q_heads * d_rel, H]
    ATTN_GATE = auto()  # [local_q_heads * head_dim, H]
    ATTN_SINK = auto()  # [local_q_heads, H]
    ATTN_O = auto()  # [H, local_q_heads * head_dim]

    # Attention L2Clip scales & relative-position bias bank
    Q_CLIP_SCALE = auto()  # [local_q_heads, head_dim]
    R_CLIP_SCALE = auto()  # [local_q_heads, d_rel]
    REL_BIAS_PROJ = auto()  # [d_rel, rel_extent]

    # ShortConv (W=4) weights
    # Local K/V static: [local_kv_heads * head_dim, 4] (taps [t-3, t-2, t-1, t])
    # Global K/V dynamic: static [4, local_kv_heads * head_dim] (lag 0..3) + dyn_proj [local_kv_heads * 4, H]
    K_SCONV_W = auto()
    V_SCONV_W = auto()
    K_SCONV_DYN_PROJ = auto()
    V_SCONV_DYN_PROJ = auto()
    ATTN_SCONV_W = auto()  # [H, 4] (taps [t-3, t-2, t-1, t])
    MLP_SCONV_W = auto()  # [H, 4] (taps [t-3, t-2, t-1, t])

    # MoE (EP-sharded, 0 shared experts; AITER (16, 16) + e8m0_shuffle layout for GrandMoE/SGLang co-design)
    MOE_GATE = auto()  # [num_experts, H] BF16 (or FP32)
    MOE_BIAS = auto()  # [num_experts] FP32
    MOE_W13 = (
        auto()
    )  # [local_experts, 2 * local_inter_dim, H / (2 if fp4 else 1)] shuffled 16x16
    MOE_W13_SCALE = (
        auto()
    )  # [local_experts, 2 * local_inter_dim, scale_groups(H)] e8m0_shuffle
    MOE_W2 = (
        auto()
    )  # [local_experts, H, local_inter_dim / (2 if fp4 else 1)] shuffled 16x16
    MOE_W2_SCALE = (
        auto()
    )  # [local_experts, H, scale_groups(local_inter_dim)] e8m0_shuffle


class StateKind(IntEnum):
    """Rows of ``stab``, indexed by 0-based decoder ``site.position``."""

    KV_K_CACHE = 0  # Paged BF16 K cache base
    KV_V_CACHE = auto()  # Paged BF16 V cache base
    K_SCONV_STATE = (
        auto()
    )  # [max_slots, local_kv_heads * head_dim, 3] or [max_slots, 3, C] BF16/FP32
    V_SCONV_STATE = (
        auto()
    )  # [max_slots, local_kv_heads * head_dim, 3] or [max_slots, 3, C] BF16/FP32
    ATTN_SCONV_STATE = auto()  # [max_slots, H, 3] or [max_slots, 3, H] BF16/FP32
    MLP_SCONV_STATE = auto()  # [max_slots, H, 3] or [max_slots, 3, H] BF16/FP32
    # TARGET_VERIFY (q > 1) per-draft-token rollback conv windows (BF16/FP32, time-first).
    # Deduplicated layout (SGLang): physical [max_reqs, q + 2, C] viewed as [max_reqs, q, 3, C]
    # with stride_q == stride_tap == C; dense layout: [max_reqs, q, 3, C].
    K_SCONV_WINDOW = auto()
    V_SCONV_WINDOW = auto()
    ATTN_SCONV_WINDOW = auto()
    MLP_SCONV_WINDOW = auto()
    # Zero-copy SGLang KV indirection (index 0):
    # - KV_REQ_TO_TOKEN: ReqToTokenPool.req_to_token int32[max_reqs + 1, row_width]
    # - KV_FULL_TO_SWA:  SWAKVPool.full_to_swa_index_mapping int64[full_slots + page_size + 1]
    KV_REQ_TO_TOKEN = auto()
    KV_FULL_TO_SWA = auto()


@dataclass(frozen=True)
class PointerTables:
    wtab: torch.Tensor
    stab: torch.Tensor
    keepalive: tuple[torch.Tensor, ...]


def build_tables(
    weights: Mapping[tuple[WeightKind, int], torch.Tensor | int],
    states: Mapping[tuple[StateKind, int], torch.Tensor | int],
    *,
    device=None,
) -> PointerTables:
    """Build i64 ``[len(kind), MAX_INDEX]`` device byte-address tables without copying weights."""
    keepalive: list[torch.Tensor] = []
    rows = []
    for mapping, kinds in ((weights, WeightKind), (states, StateKind)):
        table = torch.zeros((len(kinds), MAX_INDEX), dtype=torch.int64)
        for key, value in mapping.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("pointer-table keys must be (kind, index) pairs")
            kind, index = key
            if not isinstance(kind, kinds):
                raise TypeError(f"expected {kinds.__name__}, got {kind!r}")
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("pointer-table index must be an integer")
            if not 0 <= index < MAX_INDEX:
                raise ValueError(
                    f"pointer-table index {index} is outside [0, {MAX_INDEX})"
                )
            if isinstance(value, torch.Tensor):
                if value.numel() == 0:
                    raise ValueError("a bound tensor must not be empty")
                address = value.data_ptr()
                keepalive.append(value)
            elif isinstance(value, int) and not isinstance(value, bool):
                address = value
            else:
                raise TypeError(
                    "pointer-table values must be tensors or integer byte addresses"
                )
            if not 0 <= address < 2**64:
                raise ValueError(
                    "pointer-table address must be an unsigned 64-bit integer"
                )
            table[int(kind), index] = address if address < 2**63 else address - 2**64
        rows.append(table)
    if device is None:
        device = next((t.device for t in keepalive if t.device.type != "cpu"), "cpu")
    return PointerTables(*(table.to(device=device) for table in rows), tuple(keepalive))


@dataclass(frozen=True)
class Inkling2Engine:
    """Trace-time geometry of one Inkling-2-Small step-mode deployment width."""

    config: Inkling2Config
    requests: int = 1
    q: int = 1
    rank: int = 0
    kv_page_tokens: int = 16
    kv_table_width: int = 64
    kv_layout_nhd: bool = False
    """``False``: HND ``[P, Hkv, page_tokens, D]``; ``True``: SGLang native NHD ``[P * page_tokens, Hkv, D]``."""
    kv_direct_req_to_token: bool = False
    """``True``: read ``StateKind.KV_REQ_TO_TOKEN`` directly via ``ink_kv_table`` (``[requests + 1]`` = ``[req_pool_idx[0..requests-1], row_width]``) with zero full-row table copy."""
    kv_hybrid_swa: bool = False
    """``True``: local SWA layers translate full token slots via ``StateKind.KV_FULL_TO_SWA`` (int64 LUT; requires ``kv_direct_req_to_token=True``)."""
    sconv_slots: int = 16
    sconv_state_dtype: DType = DType.F32
    """Element dtype of the ShortConv state pool (``DType.F32`` or ``DType.BF16``)."""
    sconv_weight_dtype: DType = DType.F32
    """Element dtype of the ShortConv weights (``DType.F32`` or ``DType.BF16``)."""
    sconv_time_first: bool = False
    """``False``: channel-first ``[slots, C, 3]``; ``True``: SGLang native time-first ``[slots, 3, C]``."""
    sconv_track_enabled: bool = False
    """When ``True``, copies the shifted 3-tap ShortConv window into ``ink_sconv_track_slot[row]`` (>= 0)."""
    sconv_window_dedup: bool = True
    """For ``q > 1`` verify windows: ``True`` = SGLang deduplicated ``[reqs, q + 2, C]``, ``False`` = dense ``[reqs, q, 3, C]``."""
    sconv_window_reqs: int = 0
    """Physical request capacity of ``*_SCONV_WINDOW`` buffers (``0`` defaults to ``requests``)."""
    sconv_slot_zero_guard: bool = False
    """When ``True``, treats ``sconv_slot == 0`` as uncached padding (SGLang MambaPool slot 0)."""
    fp4_gate_up_interleave: bool = False
    """Whether MXFP4 ``w13`` uses 16-row gate/up interleaving (``shuffle_weight_a16w4``)."""
    fp8_gate_up_interleave: bool = False
    """Whether MXFP8 ``w13`` uses 16-row gate/up interleaving (SGLang PR #55901 ``shuffle_weight_a16w4``)."""
    use_iod_flags: bool = True
    moe_a8w4: bool = True
    """Use MXFP8 activations x MXFP4 weights on L0..39 (False = A4W4; L40..47 always A8W8)."""
    head_mode: str = "none"
    """``'none'`` (export final hidden), ``'logits'``, ``'sample'``, or ``'verify'``."""
    aux_taps: tuple[int, ...] = ()
    """Optional DSpark target tap layers (0-based pre-layer visits, plus ``num_layers`` for final)."""
    aux_tap_packed: bool = False
    """``False``: ``[len(aux_taps), rows, H]``; ``True``: SGLang ``AuxHiddenStatePacker`` ``[rows, len(aux_taps) * H]``."""
    aux_tap_final_normed: bool = False
    """When ``True``, tap ``num_layers`` records post-``FINAL_NORM`` hidden state (SGLang DSpark contract)."""

    def __post_init__(self) -> None:
        if not isinstance(self.config, Inkling2Config):
            raise TypeError("config must be an Inkling2Config")
        if type(self.requests) is not int or self.requests < 1:
            raise ValueError("requests must be a positive integer")
        if type(self.q) is not int or not 1 <= self.q <= 8:
            raise ValueError("q must be in [1, 8]")
        if type(self.rank) is not int or not 0 <= self.rank < self.config.tp:
            raise ValueError(f"rank ({self.rank}) must be in [0, {self.config.tp})")
        if (
            self.kv_page_tokens <= 0
            or self.kv_table_width <= 0
            or self.sconv_slots <= 0
        ):
            raise ValueError(
                "kv_page_tokens, kv_table_width, and sconv_slots must be positive"
            )
        if self.kv_hybrid_swa and not self.kv_direct_req_to_token:
            raise ValueError("kv_hybrid_swa=True requires kv_direct_req_to_token=True")
        if self.sconv_window_reqs < 0:
            raise ValueError("sconv_window_reqs must be non-negative")
        if self.sconv_state_dtype not in (DType.F32, DType.BF16):
            raise ValueError(
                f"sconv_state_dtype must be F32 or BF16, got {self.sconv_state_dtype!r}"
            )
        if self.sconv_weight_dtype not in (DType.F32, DType.BF16):
            raise ValueError(
                f"sconv_weight_dtype must be F32 or BF16, got {self.sconv_weight_dtype!r}"
            )
        sc_elem_bytes = 4 if self.sconv_state_dtype is DType.F32 else 2
        sc_bytes = self.sconv_slots * self.config.hidden_size * 3 * sc_elem_bytes
        if sc_bytes >= 2**31:
            raise ValueError(
                f"ShortConv state buffer extent ({sc_bytes} bytes) exceeds signed 32-bit voffset limit (< 2**31) "
                f"for sconv_slots={self.sconv_slots}, hidden_size={self.config.hidden_size}, "
                f"sconv_state_dtype={self.sconv_state_dtype}"
            )
        if self.head_mode not in ("none", "logits", "sample", "verify"):
            raise ValueError(f"unknown head_mode {self.head_mode!r}")
        if self.head_mode == "verify" and self.q < 2:
            raise ValueError("head_mode='verify' requires q >= 2")
        if any(not 1 <= t <= self.config.num_layers for t in self.aux_taps):
            raise ValueError(f"aux_taps must be in [1, {self.config.num_layers}]")

    @property
    def rows(self) -> int:
        return self.requests * self.q

    @property
    def effective_sconv_window_reqs(self) -> int:
        return max(self.requests, self.sconv_window_reqs)

    @property
    def ep_rank(self) -> int:
        return self.rank // self.config.moe_tp

    @property
    def moe_tp_rank(self) -> int:
        return self.rank % self.config.moe_tp

    @property
    def local_expert_start(self) -> int:
        return self.ep_rank * self.config.local_experts

    @property
    def local_expert_end(self) -> int:
        return self.local_expert_start + self.config.local_experts


class EngineRt(rtm.TraceInvariant):
    """Runtime pointer tables passed into ``rt.ink_tables``."""

    def __init__(self, spec: Inkling2Engine, *, wtab, stab):
        self.spec = spec
        self.wtab = wtab
        self.stab = stab


def _entry(table, row: int, index) -> fx.Int64:
    column = mem.readfirstlane(fx.Int32(index))
    address = mem.base_i64(table) + fx.Int64(
        column + fx.Int32(row * MAX_INDEX)
    ) * fx.Int64(8)
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr<4>"), address.ir_value())
    return fx.Int64(llvm.LoadOp(T.i64, pointer, alignment=8, invariant=True).result)


def weight(rt, kind: WeightKind, index=0) -> fx.Int64:
    """Scalar 64-bit load of ``wtab[kind, index]`` into an SGPR pair."""
    return _entry(rt.ink_tables.wtab, int(kind), index)


def state(rt, kind: StateKind, index=0) -> fx.Int64:
    """Scalar 64-bit load of ``stab[kind, index]`` into an SGPR pair."""
    return _entry(rt.ink_tables.stab, int(kind), index)
