# SPDX-License-Identifier: Apache-2.0
"""Phase-3 attention output projection (``attn_wo``) for Inkling-2-Small (GEMV and tiled Split-K)."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx

from ... import formats
from ... import runtime_core as rtm
from ...blocks import exchange, gemv, mem, tiled
from ...blocks.primitives import LANES, WAVES, f32, i32
from ...blocks.tiled import ROWS, TILE
from . import engine as eng
from . import iod
from .attn_common import (
    GEMV_MAX_BATCH,
    HEAD_DIM,
    RESIDENT_MAX_CHUNKS,
    TILED_RESIDENT_MAX_BATCH,
    WO_GEMV_CTAS_PER_64,
    WO_GEMV_USE_NT,
    _bf16_raw_to_pairs,
    _dot2_bf16,
    _NTBF16Stack,
    _rfl,
    _u64,
    wo_m_block,
)
from .engine import WeightKind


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


def _wo_split_shape(eff_s: int, per_unit: int) -> tuple[int, int, int]:
    if eff_s == 1:
        n_big = ROWS // (WAVES * per_unit)
        return n_big, n_big, 0
    if eff_s == 2:
        n_big = (ROWS // 2) // (WAVES * per_unit)
        return n_big, n_big, (ROWS // 2) // per_unit
    return 24 // (WAVES * per_unit), 16 // (WAVES * per_unit), 24 // per_unit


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
        if fx.const_expr(eff_s == 1):
            fx.barrier()
            do_push = i32(1) == i32(1)
        else:
            seen = tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group)
            do_push = seen == i32(eff_s - 1)
            if do_push & (ctx.tid == i32(0)):
                bufs.ink_gemm_cnt.store(group, i32(0))
        if do_push:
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
        if fx.const_expr(eff_s == 1):
            iod.signal_iod(
                rt.sync, iod.INK_IOD_EXP_DONE_BASE, wo_groups, group, wo_tag, ctx.tid
            )
        else:
            if tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group) == i32(
                eff_s - 1
            ):
                if ctx.tid == i32(0):
                    bufs.ink_gemm_cnt.store(group, i32(0))
                iod.signal_iod(
                    rt.sync,
                    iod.INK_IOD_EXP_DONE_BASE,
                    wo_groups,
                    group,
                    wo_tag,
                    ctx.tid,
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

        def _first_p(u_s, br):
            if fx.const_expr(n_pre > 0):
                return [
                    *prefetched_p[:br],
                    *(
                        rg.issue(lane, u_s + i32(p * WAVES) + wave)
                        for p in range(n_pre, br)
                    ),
                ]
            return [rg.issue(lane, u_s + i32(p * WAVES) + wave) for p in range(br)]

        if fx.const_expr(use_regx):
            x_pairs = _wo_regx_unpack(_wo_regx_load(lane, x_base, rows, Dq, per_unit))
            if fx.const_expr(eff_s == 3):
                if sub0 == i32(2):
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
                        first_pendings=_first_p(u_sub0, burst_small),
                        x_pairs_by_b=x_pairs,
                    )
                else:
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
                        first_pendings=_first_p(u_sub0, burst_big),
                        x_pairs_by_b=x_pairs,
                    )
            else:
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
                    first_pendings=_first_p(u_sub0, burst_big),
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
            for unit in range(start, i32(total_units), ctx.workers):
                group, sub = _rfl(unit % i32(wo_groups)), _rfl(unit // i32(wo_groups))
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
                            x_pairs_by_b=x_pairs,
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
                            x_pairs_by_b=x_pairs,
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
                        x_pairs_by_b=x_pairs,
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
                    fp_s = _first_p(u_sub0, burst_small)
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
                        first_pendings=fp_s,
                    )
                else:
                    fp_b = _first_p(u_sub0, burst_big)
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
                        first_pendings=fp_b,
                    )
            else:
                fp_m = _first_p(u_sub0, burst_big)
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
                    first_pendings=fp_m,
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
                group, sub = _rfl(unit % i32(wo_groups)), _rfl(unit // i32(wo_groups))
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
    """Pre-``Sync.GRID #1`` seam prefetch hook issuing the first BF16 weight loads of ``attn_wo``."""
    rows, H, Dq = rt.ink_attn_rows, rt.ink_attn_hidden, rt.ink_attn_hq * HEAD_DIM
    if rows > GEMV_MAX_BATCH:
        wo_splits = rt.ink_attn_wo_splits
        plan = tiled.SplitK(H, Dq, wo_splits, mtiles=1)
        wide = rows > TILED_RESIDENT_MAX_BATCH
        resident = (not wide) and (plan.per <= RESIDENT_MAX_CHUNKS)
        wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
        weights = tiled.Weights(wo_base, H, Dq)
        if wide and wo_splits == 1:
            wid_wo = _rfl(ctx.worker)
            m_block = wo_m_block(rows)
            wo_m_blocks = -(-rows // m_block)
            total_units = plan.groups * wo_m_blocks
            live = wid_wo < i32(total_units)
            group0 = live.select(wid_wo, i32(0)) // i32(wo_m_blocks)
            wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
            row = group0 * i32(ROWS) + wave * i32(TILE) + lane % i32(TILE)
            return (
                "tiled",
                tiled.preload(
                    weights,
                    wo_base,
                    [row],
                    i32(0),
                    plan.per,
                    lane // i32(TILE),
                    resident=False,
                    mask=live,
                ),
            )
        wid_wo = (
            _rfl(ctx.worker) if wide else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
        )
        return (
            "tiled",
            tiled.unit_preload(
                ctx, weights, wo_base, plan, resident=resident, slot=wid_wo
            ),
        )
    wo_groups = H // ROWS
    per_unit = _wo_gemv_per_unit(Dq)
    wid = _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
    wo_stack = (
        _NTBF16Stack(wo_base, H, Dq)
        if WO_GEMV_USE_NT
        else gemv.Stack(wo_base, H, Dq, formats.BF16)
    )
    rg = gemv.RowGroups(wo_stack, i32(0), H, per_unit)

    eff_s = 2 if (WO_GEMV_CTAS_PER_64 == 3 and per_unit == 4) else WO_GEMV_CTAS_PER_64
    n_big, n_small, sub_unit_stride = _wo_split_shape(eff_s, per_unit)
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
    """Wave-owned contiguous-row BF16 GEMV for ``attn_wo`` at ``rows <= GEMV_MAX_BATCH``."""
    rows, H, Dq = rt.ink_attn_rows, rt.ink_attn_hidden, rt.ink_attn_hq * HEAD_DIM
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

    eff_s = WO_GEMV_CTAS_PER_64 if ctas_per_group is None else ctas_per_group
    if eff_s == 3 and per_unit == 4:
        eff_s = 2
    if eff_s not in (1, 2, 3):
        raise ValueError(f"ctas_per_group must be 1, 2, or 3, got {eff_s}")

    n_big, n_small, sub_unit_stride = _wo_split_shape(eff_s, per_unit)
    out_buf = bufs.ink_gemm_part if peer is not None else bufs.ink_wo_out
    pre_mode = prefetched[0] if prefetched is not None else None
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
        stage_count=rows * Dq,
        per_group=exchange.exchange_lines_per_group(rows),
        wo_tag=iod.iod_step_pos_tag(step, site, sub_id=3),
        prefetched_p=pre_multi,
    )


@flyc.jit
def _wo_push_line(
    peer,
    codec,
    line,
    rows: int,
    lane,
    values,
    in_capture,
    line_live=None,
    two_shot_gpr: int = 0,
):
    if fx.const_expr(two_shot_gpr > 0):
        exchange.push_line_rs(
            peer,
            codec,
            line,
            rows,
            lane,
            values,
            in_capture,
            line_live,
            groups_per_rank=two_shot_gpr,
        )
    else:
        exchange.push_line(peer, codec, line, lane, values, in_capture, line_live)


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
    two_shot_gpr: int = 0,
):
    group = _rfl(unit % i32(plan.groups))
    split = _rfl(unit // i32(plan.groups))
    first_row = group * i32(ROWS) + wave * i32(TILE)
    if fx.const_expr(gemm.m_block >= rows):
        acc = gemm.run(
            source,
            weights,
            wo_base,
            [first_row + j],
            split * i32(plan.per),
            plan.per,
            p_in,
        )
        epilogue(group, split, first_row, lane, acc[0])
    else:
        m_start = i32(0)
        if fx.const_expr(p_in is not None):
            m_start = i32(gemm.m_block)
            acc0 = gemm.run(
                source,
                weights,
                wo_base,
                [first_row + j],
                split * i32(plan.per),
                plan.per,
                p_in,
                row0=i32(0),
            )
            epilogue(group, split, first_row, lane, acc0[0], row0=i32(0))
        for m0 in range(m_start, i32(rows), i32(gemm.m_block)):
            acc = gemm.run(
                source,
                weights,
                wo_base,
                [first_row + j],
                split * i32(plan.per),
                plan.per,
                None,
                row0=m0,
            )
            epilogue(group, split, first_row, lane, acc[0], row0=m0)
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
            _wo_push_line(
                peer,
                codec,
                group * i32(per_group) + block,
                rows,
                lane,
                values,
                in_capture,
                None,
                two_shot_gpr,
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
    two_shot_gpr: int = 0,
    slot=None,
):
    gemm_part = bufs.ink_gemm_part
    gemm_cnt = bufs.ink_gemm_cnt
    arg_idx = pages.arg_idx
    wid_wo = (
        _rfl(getattr(ctx, "xcd_worker", ctx.worker)) if slot is None else _rfl(slot)
    )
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
                two_shot_gpr,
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
                two_shot_gpr,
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
                two_shot_gpr,
            )


@flyc.jit
def _run_wide_wo_units(ctx, wid_wo, total_units: int, pending, run_fn):
    if fx.const_expr(pending is not None):
        start = (
            wid_wo + ctx.workers
        )  # ahead of first unit: avoids MLIR irreducible-loop merging
        if wid_wo < i32(total_units):
            run_fn(wid_wo, pending)
        for unit in range(start, i32(total_units), ctx.workers):
            run_fn(unit, None)
    else:
        for unit in range(wid_wo, i32(total_units), ctx.workers):
            run_fn(unit, None)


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
    two_shot_gpr: int = 0,
):
    """BF16 output projection ``wo [H, local_q_heads * head_dim]`` (wave-owned GEMV for ``rows <= 4``,
    tiled Split-K / spatial ``(group, m_blk)`` above), with optional ``PeerLines`` push (TP>1),
    IOD completion signal (TP1), or pre-``Sync.GRID #1`` seam prefetch (``preload_attn_wo_first_row``)."""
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
    wide = rows > TILED_RESIDENT_MAX_BATCH
    resident = (not wide) and (plan.per <= RESIDENT_MAX_CHUNKS)
    m_block = wo_m_block(rows) if wide else None
    gemm = tiled.Gemm(
        pages.ink_wo_stage, rows, ctx.tid, mtiles=1, resident=resident, m_block=m_block
    )
    wo_base = _u64(eng.weight(rt, WeightKind.ATTN_O, site.position))
    weights = tiled.Weights(wo_base, H, Dq)
    tiled_pending = (
        prefetched[1] if (prefetched is not None and prefetched[0] == "tiled") else None
    )
    wid_wo = _rfl(ctx.worker) if wide else _rfl(getattr(ctx, "xcd_worker", ctx.worker))
    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)

    def source(row, k):
        return bufs.ink_attn_o.vload(row * i32(Dq) + k, 8, widen=False)

    if peer is not None:
        per_group = exchange.exchange_lines_per_group(rows)
        if wo_splits == 1:
            stage_rows = min(rows, m_block) if wide else rows
            stage_f32_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16),
                pages.ink_wo_stage.view.ptr,
            )
            stage_2d = fx.make_view(
                stage_f32_ptr, fx.make_layout((stage_rows, ROWS), (ROWS + 4, 1))
            )

            @flyc.jit
            def _push_stage_block(
                group, lane_in, acc, row0, m_block_lines: int, *, check_line_live: bool
            ):
                fx.barrier()
                wave_in = ctx.tid // i32(LANES)
                quad = lane_in // i32(TILE)
                col_in_grp = wave_in * i32(TILE) + quad * i32(4)
                for t in fx.range_constexpr(gemm.tiles):
                    local_tok = i32(t * TILE) + lane_in % i32(TILE)
                    if row0 + local_tok < i32(rows):
                        for e in fx.range_constexpr(4):
                            stage_2d[local_tok, col_in_grp + i32(e)] = acc[t][e]
                fx.barrier()
                block0 = row0 // i32(exchange.EXCH_TOKENS)
                if fx.const_expr(two_shot_gpr > 0):
                    for b_it in fx.range_constexpr(-(-m_block_lines // WAVES)):
                        b_local = i32(b_it * WAVES) + wave_in
                        if b_local < i32(m_block_lines):
                            line_block = block0 + b_local
                            line_live = (
                                (line_block < i32(per_group))
                                if fx.const_expr(check_line_live)
                                else None
                            )
                            safe_line = (
                                line_live.select(line_block, i32(0))
                                if fx.const_expr(check_line_live)
                                else line_block
                            )
                            local_tok = b_local * i32(
                                exchange.EXCH_TOKENS
                            ) + lane_in // i32(8)
                            token = row0 + local_tok
                            in_capture = token < i32(rows)
                            safe_local = in_capture.select(local_tok, i32(0))
                            col8 = (lane_in % i32(8)) * i32(8)
                            values = [
                                in_capture.select(
                                    stage_2d[safe_local, col8 + i32(e)], f32(0.0)
                                )
                                for e in range(8)
                            ]
                            exchange.push_line_rs(
                                peer,
                                codec,
                                group * i32(per_group) + safe_line,
                                rows,
                                lane_in,
                                values,
                                in_capture,
                                line_live,
                                groups_per_rank=two_shot_gpr,
                                publish=False,
                            )
                    rtm.wait_stores()
                    for b_it in fx.range_constexpr(-(-m_block_lines // WAVES)):
                        b_local = i32(b_it * WAVES) + wave_in
                        if b_local < i32(m_block_lines):
                            line_block = block0 + b_local
                            line_live = (
                                (line_block < i32(per_group))
                                if fx.const_expr(check_line_live)
                                else None
                            )
                            safe_line = (
                                line_live.select(line_block, i32(0))
                                if fx.const_expr(check_line_live)
                                else line_block
                            )
                            exchange.publish_line_rs(
                                peer,
                                rows,
                                group * i32(per_group) + safe_line,
                                lane_in,
                                line_live,
                                groups_per_rank=two_shot_gpr,
                                drained=True,
                            )
                else:
                    for b_local in range(wave_in, i32(m_block_lines), i32(WAVES)):
                        line_block = block0 + b_local
                        line_live = (
                            (line_block < i32(per_group))
                            if fx.const_expr(check_line_live)
                            else None
                        )
                        safe_line = (
                            line_live.select(line_block, i32(0))
                            if fx.const_expr(check_line_live)
                            else line_block
                        )
                        local_tok = b_local * i32(
                            exchange.EXCH_TOKENS
                        ) + lane_in // i32(8)
                        token = row0 + local_tok
                        in_capture = token < i32(rows)
                        safe_local = in_capture.select(local_tok, i32(0))
                        col8 = (lane_in % i32(8)) * i32(8)
                        values = [
                            in_capture.select(
                                stage_2d[safe_local, col8 + i32(e)], f32(0.0)
                            )
                            for e in range(8)
                        ]
                        exchange.push_line(
                            peer,
                            codec,
                            group * i32(per_group) + safe_line,
                            lane_in,
                            values,
                            in_capture,
                            line_live,
                        )
                fx.barrier()

            if not wide:

                @flyc.jit
                def push_epilogue(unit, split, first_row, lane_in, acc):
                    _push_stage_block(
                        unit, lane_in, acc, i32(0), per_group, check_line_live=False
                    )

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
                wo_m_blocks = -(-rows // m_block)
                total_units = plan.groups * wo_m_blocks
                m_block_lines = m_block // exchange.EXCH_TOKENS

                @flyc.jit
                def _run_wide_peer_unit(unit, p_in):
                    group = _rfl(unit // i32(wo_m_blocks))
                    m_blk = _rfl(unit % i32(wo_m_blocks))
                    m0 = m_blk * i32(m_block)
                    row = group * i32(ROWS) + wave * i32(TILE) + lane % i32(TILE)
                    acc = gemm.run(
                        source, weights, wo_base, [row], i32(0), plan.per, p_in, row0=m0
                    )
                    _push_stage_block(
                        group, lane, acc[0], m0, m_block_lines, check_line_live=True
                    )

                _run_wide_wo_units(
                    ctx, wid_wo, total_units, tiled_pending, _run_wide_peer_unit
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
                two_shot_gpr=two_shot_gpr,
                slot=wid_wo,
            )
        return

    finish = tiled.store_epilogue(gemm, H, bufs.ink_wo_out)
    if wide and wo_splits == 1:
        wo_groups = H // ROWS
        wo_m_blocks = -(-rows // m_block)
        total_units = wo_groups * wo_m_blocks
        wo_tag = iod.iod_step_pos_tag(step, site, sub_id=3) if signal_iod else None

        @flyc.jit
        def _run_wide_direct_unit(unit, p_in):
            group = _rfl(unit // i32(wo_m_blocks))
            m_blk = _rfl(unit % i32(wo_m_blocks))
            m0 = m_blk * i32(m_block)
            first_row = group * i32(ROWS) + wave * i32(TILE)
            row = first_row + lane % i32(TILE)
            acc = gemm.run(
                source, weights, wo_base, [row], i32(0), plan.per, p_in, row0=m0
            )
            finish(group, i32(0), first_row, lane, acc[0], row0=m0)
            if fx.const_expr(signal_iod):
                if wo_m_blocks == 1:
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_EXP_DONE_BASE,
                        wo_groups,
                        group,
                        wo_tag,
                        ctx.tid,
                    )
                elif tiled.arrive(ctx, pages.arg_idx, bufs.ink_gemm_cnt, group) == i32(
                    wo_m_blocks - 1
                ):
                    if ctx.tid == i32(0):
                        bufs.ink_gemm_cnt.store(group, i32(0))
                    iod.signal_iod(
                        rt.sync,
                        iod.INK_IOD_EXP_DONE_BASE,
                        wo_groups,
                        group,
                        wo_tag,
                        ctx.tid,
                    )

        _run_wide_wo_units(
            ctx, wid_wo, total_units, tiled_pending, _run_wide_direct_unit
        )
        return

    if signal_iod:
        wo_groups = H // ROWS
        wo_tag = iod.iod_step_pos_tag(step, site, sub_id=3)
        sync_buf = rt.sync

        @flyc.jit
        def sig_after(group, split):
            iod.signal_iod(
                sync_buf, iod.INK_IOD_EXP_DONE_BASE, wo_groups, group, wo_tag, ctx.tid
            )

        if wo_splits == 1:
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
            epilogue, after = tiled.fold(
                ctx,
                gemm,
                plan,
                bufs.ink_gemm_part,
                bufs.ink_gemm_cnt,
                pages.arg_idx,
                finish,
                done=sig_after,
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
