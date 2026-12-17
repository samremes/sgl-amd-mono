# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Small attention facade re-exporting modular submodules.

Organized into five focused submodules:
* ``attn_common``: ``AttnConfig``, constants, buffer specs, math helpers, split-KV merge
* ``attn_mfma``: shared-KV MFMA attention (``q = 1`` MFMA6 + ``q = 8`` verify)
* ``attn_dpp``: ``q = 1`` DPP attention, head-parallel short-context, and split-KV dispatch
* ``attn_proj``: Phase-1 projections, KV/ShortConv prep epilogue, and Island-A fused bodies
* ``attn_wo``: Phase-3 ``attn_wo`` (GEMV + tiled Split-K)
"""

from __future__ import annotations

from ...blocks import kv
from ...spec import Buffer, DType, Scope
from . import attn_common, attn_dpp, attn_mfma, attn_proj
from . import attn_wo as _attn_wo
from .attn_common import (
    D_REL,
    GEMV_MAX_BATCH,
    GLOBAL_WORK_STRIDE,
    HEAD_DIM,
    HP_MAX_BATCH,
    MAX_GLOBAL_WORK,
    MAX_KV_SPLITS,
    MERGE_FAN,
    MIN_TOKS_PER_SPLIT,
    PLAN_GLOBAL_LDS,
    PROJ_GEMV_LOCAL_XCD,
    RESIDENT_MAX_CHUNKS,
    SHORT_CTX_MAX_TOKS,
    SIDE_MAX,
    TILED_M_BLOCK,
    TILED_RESIDENT_MAX_BATCH,
    AttnConfig,
    _proj_resident,
    _wo_resident,
    attn_lds_count,
    attn_lds_page,
    constants,
    plan_global_splits,
    proj_stage_page,
    run_plan_global_splits,
    side_lds_page,
    use_q1_mfma,
    wo_stage_page,
)
from .attn_dpp import attend_relbias_global, attend_relbias_local
from .attn_mfma import (
    verify_attn_cnt_count,
    verify_attn_flags_count,
    verify_flag_offsets,
)
from .attn_proj import (
    _gate_gemv_rpc,
    _qkvrs_gemv_rpc,
    attn_proj_prep_global,
    attn_proj_prep_local,
    preload_attn_proj_first_row,
    preload_attn_proj_qkvrs_first_row,
    qkvrs_gemv_preload_rows,
    qkvrs_gemv_units,
    run_attn_proj_and_attend_gemv,
    run_attn_proj_and_attend_tiled,
)
from .attn_wo import attn_wo, preload_attn_wo_first_row, run_attn_wo


def buffers(cfg: AttnConfig) -> dict[str, Buffer]:
    """``attn_common.buffers(cfg)`` with ``ink_global_work`` (wide) and verify ``ink_attn_cnt`` / ``ink_attn_flags``."""
    res = attn_common.buffers(cfg)
    seqs = cfg.engine.requests if cfg.engine.q > 1 else cfg.rows
    max_pairs = seqs * cfg.c.local_kv_heads
    if cfg.is_global and max_pairs >= MAX_GLOBAL_WORK:
        res["global_work"] = Buffer(
            "ink_global_work",
            DType.I32,
            Scope.DEVICE,
            (1 + MAX_GLOBAL_WORK + max_pairs) * GLOBAL_WORK_STRIDE,
        )
    if cfg.engine.q > 1 and (cfg.is_global or cfg.eff_kv_splits > 1):
        cnt_n = verify_attn_cnt_count(
            cfg.rows,
            cfg.engine.requests,
            cfg.c.local_kv_heads,
            is_global=cfg.is_global,
            kv_splits=cfg.eff_kv_splits,
        )
        if cnt_n > res["attn_cnt"].count:
            res["attn_cnt"] = Buffer("ink_attn_cnt", DType.I32, Scope.DEVICE, cnt_n)
        flags_n = verify_attn_flags_count(
            cfg.engine.requests,
            cfg.c.local_kv_heads,
            is_global=cfg.is_global,
        )
        res["attn_flags"] = Buffer(
            "ink_attn_flags", DType.I32, Scope.DEVICE, max(1, flags_n)
        )
    return res


ATTN_SOURCES = (attn_common, attn_mfma, attn_dpp, attn_proj, _attn_wo, kv)

__all__ = [
    "ATTN_SOURCES",
    "D_REL",
    "GEMV_MAX_BATCH",
    "GLOBAL_WORK_STRIDE",
    "HEAD_DIM",
    "HP_MAX_BATCH",
    "MAX_GLOBAL_WORK",
    "MAX_KV_SPLITS",
    "MERGE_FAN",
    "MIN_TOKS_PER_SPLIT",
    "PLAN_GLOBAL_LDS",
    "PROJ_GEMV_LOCAL_XCD",
    "RESIDENT_MAX_CHUNKS",
    "SHORT_CTX_MAX_TOKS",
    "SIDE_MAX",
    "TILED_M_BLOCK",
    "TILED_RESIDENT_MAX_BATCH",
    "AttnConfig",
    "_gate_gemv_rpc",
    "_proj_resident",
    "_qkvrs_gemv_rpc",
    "_wo_resident",
    "attend_relbias_global",
    "attend_relbias_local",
    "attn_lds_count",
    "attn_lds_page",
    "attn_proj_prep_global",
    "attn_proj_prep_local",
    "attn_wo",
    "buffers",
    "constants",
    "plan_global_splits",
    "preload_attn_proj_first_row",
    "preload_attn_proj_qkvrs_first_row",
    "preload_attn_wo_first_row",
    "proj_stage_page",
    "qkvrs_gemv_preload_rows",
    "qkvrs_gemv_units",
    "run_attn_proj_and_attend_gemv",
    "run_attn_proj_and_attend_tiled",
    "run_attn_wo",
    "run_plan_global_splits",
    "side_lds_page",
    "use_q1_mfma",
    "verify_attn_cnt_count",
    "verify_attn_flags_count",
    "verify_flag_offsets",
    "wo_stage_page",
]
