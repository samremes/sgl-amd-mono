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
from flydsl.expr.typing import T

from ... import runtime_core as rtm
from ...blocks import mem
from ...runtime_iod import IodFlags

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
# (which writes only 576 + 8*k) and temporally disjoint (ar_pre finished before attend; ar_post behind Sync.GRID).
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


def iod_step_pos_tag(step, site, sub_id: int = 0) -> fx.Int32:
    """Non-zero high-bit-tagged i32 epoch unique across steps, layer positions, and sub-stages.

    Matches ``kimi_k31/post_front.py`` so CUDAGraph replays advance cleanly without
    host flag resets or departure atomics.
    """
    pos = mem.readfirstlane(fx.Int32(site.position))
    st = mem.readfirstlane(fx.Int32(step)) & fx.Int32(0x7FFFF)
    return fx.Int32(0x40000000) | (
        st * fx.Int32(1024) + pos * fx.Int32(8) + fx.Int32(sub_id)
    )


@flyc.jit
def signal_iod(sync, base: int, count: int, slot, tag, tid):
    """Release-order store of ``tag`` into ``IodFlags(sync, base, count)[slot]``."""
    rtm.wait_stores()
    fx.barrier()
    if tid == fx.Int32(0):
        IodFlags(sync, base, count).store(slot, tag)


@flyc.jit
def poll_iod_range(ctx, rt, ctrl_words, base: int, count: int, stride: int, tag):
    """Wave-0 parallel poll until all ``count`` strided slots in ``IodFlags`` equal ``tag``."""
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    if wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)):
        iod = IodFlags(rt.sync, base, count * stride)
        lane = fx.Int32(ctx.tid) % fx.Int32(LANES)
        start = rtm.realtime()
        timed_out = fx.Int32(0)
        for chunk in range(0, count, LANES):
            idx = fx.Int32(chunk) + lane
            valid = idx < fx.Int32(count)
            safe_off = valid.select(idx * fx.Int32(stride), fx.Int32(0))
            ready = fx.Int32(0)
            while (ready == fx.Int32(0)) & (timed_out == fx.Int32(0)):
                seen = iod.load(safe_off)
                behind = fx.Int64(
                    fx.rocdl.ballot(T.i64, (valid & (seen != tag)).ir_value())
                )
                ready = (behind == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                if (rtm.realtime() - start > rt.timeout_ticks) & (ready == fx.Int32(0)):
                    timed_out = fx.Int32(1)
        if timed_out != fx.Int32(0):
            ctrl_words[rtm.WorkerWord.ABORTED] = fx.Int32(1)
            rtm.record_error(rt.sync, rt.mailbox, rtm.ExitStatus.GRID_SYNC_TIMEOUT)
    fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
