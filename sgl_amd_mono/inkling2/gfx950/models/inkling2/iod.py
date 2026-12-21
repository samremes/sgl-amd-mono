# SPDX-License-Identifier: Apache-2.0
"""IOD-local flag slot map and CUDAGraph-safe monotonic handoff helpers for Inkling-2-Small.

All flag offsets live inside ``runtime.IOD_FLAG_WORDS`` (2048 i32 words per IOD)
so Island A (AR+mlp_sconv+AttnRes -> attn_proj+kv_prep -> attend_relbias) and
Island B (wo_push -> AR+attn_sconv+AttnRes -> moe_router_ep -> moe_up) synchronize
with zero internal ``Sync.GRID`` barriers and zero edits to ``gfx950/runtime_core.py``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx

from ... import runtime_core as rtm
from ...blocks import mem
from ...blocks.iod import (
    iod_step_pos_tag,
    poll_iod_mask,
    poll_iod_one,
    poll_iod_range,
    signal_iod,
)

LANES = 64

# Disjoint regions inside rtm.IOD_FLAG_WORDS (2048 i32 words total).
# IodFlags writes both IOD copies and reads the worker's local IOD copy.
INK_MAX_AR_CTAS = 72
"""Supports up to 72 column-sliced AttnRes+ShortConv CTAs (H=4608 / 64 = 72, or / 128 = 36)."""

# AttnRes internal lockstep join flags (per-CTA part/msq ready, 8-word stride)
INK_IOD_AR_PART_BASE = 0  # 72 * 8 = 576 words (0..575)
INK_IOD_AR_MSQ_BASE = 576  # 72 * 8 = 576 words (576..1151)

# Producer -> consumer cross-body handoff flags (4-word stride)
INK_IOD_X_READY_BASE = (
    1152  # 72 * 4 = 288 words (1152..1439): AttnRes -> attn_proj / moe_router
)
INK_IOD_KV_READY_BASE = (
    1440  # 32 * 4 = 128 words (1440..1567): attn_proj+kv_prep -> attend_relbias
)
INK_IOD_ROUTE_READY_BASE = (
    1568  # 32 * 4 = 128 words (1568..1695): moe_router_ep -> moe_up
)
INK_IOD_HEAD_DONE_BASE = (
    1696  # 16 * 4 =  64 words (1696..1759): gate_attn -> attend_relbias (stride 4)
)
INK_IOD_EXP_DONE_BASE = (
    1760  # 64 * 4 = 256 words (1760..2015): moe_up -> moe_down / wo_push
)

# Verify split-KV parallel-merge flags: spatially & temporally disjoint from Island B/C
# (ROUTE_READY / EXP_DONE) and from concurrent gate_attn (HEAD_DONE).
INK_IOD_VERIFY_PAIR_BASE = (
    2016  # 32 * 1 =  32 words (2016..2047): (req, kvh) pair merge done (<= 32 pairs)
)
INK_IOD_VERIFY_PAIR_CAP = 32
# Odd words inside 576..1151 (577, 579, ..., 1087): spatially disjoint from INK_IOD_AR_MSQ_BASE
# (which writes only even words 576 + 8*k / 16*k) and temporally disjoint (ar_pre finished before attend; ar_post behind Sync.GRID).
INK_IOD_VERIFY_L1_BASE = INK_IOD_AR_MSQ_BASE + 1
INK_IOD_VERIFY_L1_STRIDE = 2
INK_IOD_VERIFY_L1_CAP = 256

assert INK_IOD_EXP_DONE_BASE + 64 * 4 <= INK_IOD_VERIFY_PAIR_BASE
assert INK_IOD_VERIFY_PAIR_BASE + INK_IOD_VERIFY_PAIR_CAP <= rtm.IOD_FLAG_WORDS
assert (
    INK_IOD_VERIFY_L1_BASE + INK_IOD_VERIFY_L1_CAP * INK_IOD_VERIFY_L1_STRIDE
    <= INK_IOD_X_READY_BASE
)
assert (INK_IOD_VERIFY_L1_BASE - INK_IOD_AR_MSQ_BASE) % 2 == 1


@flyc.jit
def poll_hbm_one(ctx, rt, ctrl_words, buf, slot, tag):
    """Single-thread (tid == 0) poll until HBM ``Scope.DEVICE`` i32 slot ``buf[slot] == tag`` (timeout-guarded)."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:  # noqa: SIM102
        if fx.Int32(ctx.tid) == fx.Int32(0):
            seen = buf.load(slot)
            if seen != tag:
                start = rtm.realtime()
                timed_out = fx.Int32(0)
                while (seen != tag) & (timed_out == fx.Int32(0)):
                    seen = buf.load(slot)
                    if (rtm.realtime() - start > rt.timeout_ticks) & (seen != tag):
                        timed_out = fx.Int32(1)
                if timed_out != fx.Int32(0):
                    rtm.handle_timeout(
                        rt.sync,
                        rt.mailbox,
                        ctrl_words,
                        rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                        stop_on_timeout=stop_on_timeout,
                    )
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


__all__ = [
    "INK_IOD_AR_MSQ_BASE",
    "INK_IOD_AR_PART_BASE",
    "INK_IOD_EXP_DONE_BASE",
    "INK_IOD_HEAD_DONE_BASE",
    "INK_IOD_KV_READY_BASE",
    "INK_IOD_ROUTE_READY_BASE",
    "INK_IOD_VERIFY_L1_BASE",
    "INK_IOD_VERIFY_L1_CAP",
    "INK_IOD_VERIFY_L1_STRIDE",
    "INK_IOD_VERIFY_PAIR_BASE",
    "INK_IOD_VERIFY_PAIR_CAP",
    "INK_IOD_X_READY_BASE",
    "INK_MAX_AR_CTAS",
    "LANES",
    "iod_step_pos_tag",
    "poll_hbm_one",
    "poll_iod_mask",
    "poll_iod_one",
    "poll_iod_range",
    "signal_iod",
]
