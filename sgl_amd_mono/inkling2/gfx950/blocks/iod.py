# SPDX-License-Identifier: Apache-2.0
"""IOD-local monotonic flag signaling and wave-0 parallel polling primitives."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T

from .. import runtime_core as rtm
from ..runtime_iod import IodFlags
from . import mem
from .primitives import LANES


def iod_step_pos_tag(step, site, sub_id: int = 0) -> fx.Int32:
    """Non-zero high-bit-tagged i32 epoch unique across steps, layer positions, and sub-stages."""
    pos = mem.readfirstlane(fx.Int32(site.position))
    st = mem.readfirstlane(fx.Int32(step)) & fx.Int32(0x7FFFF)
    return fx.Int32(0x40000000) | (
        st * fx.Int32(1024) + pos * fx.Int32(8) + fx.Int32(sub_id)
    )


@flyc.jit
def signal_iod(
    sync, base: int, count: int, slot, tag, tid, *, single_wave: bool = False
):
    """Release-order store of ``tag`` into ``IodFlags(sync, base, count)[slot]``."""
    if fx.const_expr(single_wave):
        if mem.readfirstlane(fx.Int32(tid)) < fx.Int32(LANES):
            rtm.wait_stores()
            if tid == fx.Int32(0):
                IodFlags(sync, base, count).store(slot, tag)
    else:
        rtm.wait_stores()
        fx.barrier()
        if tid == fx.Int32(0):
            IodFlags(sync, base, count).store(slot, tag)


@flyc.jit
def poll_iod_range(
    ctx,
    rt,
    ctrl_words,
    base: int,
    count: int,
    stride: int,
    tag,
    *,
    barrier_after: bool = True,
):
    """Wave-0 parallel poll until all ``count`` strided slots in ``IodFlags`` equal ``tag``."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:
        iod = IodFlags(rt.sync, base, count * stride)
        lane = fx.Int32(ctx.tid) % fx.Int32(LANES)
        start = rtm.realtime()
        timed_out = fx.Int32(0)
        if fx.const_expr(LANES < count <= 2 * LANES):
            # Issue both 64-lane flag chunks concurrently in one poll loop (matches kimi_k31/latent.py).
            off0 = lane * fx.Int32(stride)
            v1 = lane < fx.Int32(count - LANES)
            off1 = v1.select((fx.Int32(LANES) + lane) * fx.Int32(stride), fx.Int32(0))
            ready = fx.Int32(0)
            while (ready == fx.Int32(0)) & (timed_out == fx.Int32(0)):
                miss = (iod.load(off0) != tag) | (v1 & (iod.load(off1) != tag))
                behind = fx.Int64(fx.rocdl.ballot(T.i64, miss.ir_value()))
                ready = (behind == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                if (rtm.realtime() - start > rt.timeout_ticks) & (ready == fx.Int32(0)):
                    timed_out = fx.Int32(1)
        else:
            for chunk in fx.range_constexpr(0, count, LANES):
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
                    if (rtm.realtime() - start > rt.timeout_ticks) & (
                        ready == fx.Int32(0)
                    ):
                        timed_out = fx.Int32(1)
        if timed_out != fx.Int32(0):
            rtm.handle_timeout(
                rt.sync,
                rt.mailbox,
                ctrl_words,
                rtm.ExitStatus.GRID_SYNC_TIMEOUT,
                stop_on_timeout=stop_on_timeout,
            )
    if fx.const_expr(barrier_after):
        fx.barrier()
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


@flyc.jit
def poll_iod_strided(
    ctx,
    rt,
    ctrl_words,
    base_word: int,
    total_words: int,
    start_idx,
    count,
    stride: int,
    tag,
):
    """Wave-0 parallel poll across runtime ``count`` strided slots starting at ``start_idx``."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:
        iod = IodFlags(rt.sync, base_word, total_words)
        lane = fx.Int32(ctx.tid) % fx.Int32(LANES)
        start = rtm.realtime()
        timed_out = fx.Int32(0)
        for off in range(fx.Int32(0), fx.Int32(count), fx.Int32(LANES)):
            idx = off + lane
            valid = idx < fx.Int32(count)
            safe_off = valid.select(
                (fx.Int32(start_idx) + idx) * fx.Int32(stride), fx.Int32(0)
            )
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
def poll_iod_mask(
    ctx, rt, ctrl_words, base: int, count: int, stride: int, mask_u32, tag
):
    """Wave-0 parallel poll until every slot ``idx < count`` with bit ``idx`` set in ``mask_u32`` equals ``tag``."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:
        iod = IodFlags(rt.sync, base, count * stride)
        lane = fx.Int32(ctx.tid) % fx.Int32(LANES)
        in_range = lane < fx.Int32(count)
        bit_set = ((fx.Int32(mask_u32) >> lane) & fx.Int32(1)) != fx.Int32(0)
        valid = in_range & bit_set
        safe_off = valid.select(lane * fx.Int32(stride), fx.Int32(0))
        start = rtm.realtime()
        timed_out = fx.Int32(0)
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
def poll_iod_one(ctx, rt, ctrl_words, base: int, count: int, slot, tag):
    """Wave-0 poll until single slot ``IodFlags(rt.sync, base, count)[slot] == tag``."""
    stop_on_timeout = bool(getattr(rt, "stop_on_timeout", False))
    wave0 = mem.readfirstlane(fx.Int32(ctx.tid)) < fx.Int32(LANES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (ctrl_words[rtm.WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:
        iod = IodFlags(rt.sync, base, count)
        start = rtm.realtime()
        timed_out = fx.Int32(0)
        ready = fx.Int32(0)
        while (ready == fx.Int32(0)) & (timed_out == fx.Int32(0)):
            seen = iod.load(slot)
            behind = fx.Int64(fx.rocdl.ballot(T.i64, (seen != tag).ir_value()))
            ready = (behind == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
            if (rtm.realtime() - start > rt.timeout_ticks) & (ready == fx.Int32(0)):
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
