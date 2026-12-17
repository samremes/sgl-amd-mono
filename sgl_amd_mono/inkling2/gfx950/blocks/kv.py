# SPDX-License-Identifier: Apache-2.0
"""Paged-KV 64-bit addressing, SWA LUT indirection, and minimax ragged split-KV planner.

Provides wave-uniform and per-lane paged-KV address helpers for both HND
(``[pages, Hkv, page_tokens, head_dim]``) and NHD (``[tokens, Hkv, head_dim]``)
layouts, optional full-to-SWA physical token LUT translation, scalar SMEM
table loads, and the parallel minimax worklist builder ``run_plan_global_splits``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T

from .. import runtime_core as rtm
from ..spec import DType, Page
from . import mem
from .primitives import LANES, i32

MAX_GLOBAL_WORK = 256
MIN_TOKS_PER_SPLIT = 64
GLOBAL_WORK_STRIDE = (
    8  # [seq_or_row, kvh, tok_start, tok_end, split_idx, row_splits, pair_base, valid]
)
WS_PART_CAP = (
    MAX_GLOBAL_WORK - 1
)  # reserve slot MAX_GLOBAL_WORK - 1 for work-stealing cursor


def plan_global_lds_page(name: str = "ink_plan_lds") -> Page:
    """Create the LDS scratch ``Page`` used by ``run_plan_global_splits``."""
    return Page(name, DType.I32, MAX_GLOBAL_WORK * 4)


PLAN_GLOBAL_LDS = plan_global_lds_page()


# ---------------------------------------------------------------------------
# Scalar & 64-bit wave-uniform utilities
# ---------------------------------------------------------------------------


def rfl(x) -> fx.Int32:
    """Read lane 0's 32-bit value into a wave-uniform SGPR."""
    return mem.readfirstlane(fx.Int32(x))


def u64(addr: fx.Int64) -> fx.Int64:
    """Read lane 0's 64-bit value into a wave-uniform SGPR pair."""
    lo = rfl(addr & fx.Int64(0xFFFFFFFF))
    hi = rfl((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def readlane_u64(addr: fx.Int64, lane_idx: int) -> fx.Int64:
    """Broadcast lane ``lane_idx``'s 64-bit value to a wave-uniform SGPR pair."""
    lo = mem.readlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)), lane_idx)
    hi = mem.readlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)), lane_idx)
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


# ---------------------------------------------------------------------------
# Paged-KV 64-bit addressing & SWA LUT indirection
# ---------------------------------------------------------------------------


def kv_layout_params(
    kvh, Hkv: int, page_tokens: int, kv_nhd: bool, *, head_dim: int = 128
):
    """Return ``(kvh_off_bytes_i64, tok_stride_elems_int)`` for HND or NHD layout."""
    if kv_nhd:
        return fx.Int64(rfl(kvh) * i32(head_dim * 2)), Hkv * head_dim
    return fx.Int64(rfl(kvh) * i32(page_tokens * head_dim * 2)), head_dim


def kv_slot_byte_offset(
    slot: fx.Int32,
    kvh: fx.Int32,
    Hkv: int,
    page_tokens: int,
    kv_nhd: bool,
    *,
    head_dim: int = 128,
) -> fx.Int64:
    """64-bit byte offset of physical token ``slot``, head ``kvh``, dim ``0`` from ``kv_base``."""
    if kv_nhd or page_tokens == 1:
        return (fx.Int64(slot) * fx.Int64(Hkv) + fx.Int64(kvh)) * fx.Int64(head_dim * 2)
    phys_page = slot // i32(page_tokens)
    page_off = slot % i32(page_tokens)
    return fx.Int64(phys_page) * fx.Int64(Hkv * page_tokens * head_dim * 2) + fx.Int64(
        (kvh * i32(page_tokens) + page_off) * i32(head_dim * 2)
    )


def kv_page_bases_from_slot(
    k_cache_base: fx.Int64,
    v_cache_base: fx.Int64,
    page_base_slot: fx.Int32,
    kvh_off_bytes: fx.Int64,
    Hkv: int,
    page_tokens: int,
    kv_nhd: bool,
    *,
    head_dim: int = 128,
):
    """Wave-uniform 64-bit K and V byte bases for ``[phys_page, kvh, 0, 0]`` (HND) or ``[page_base_slot, kvh, 0]`` (NHD)."""
    if kv_nhd:
        off = fx.Int64(page_base_slot) * fx.Int64(Hkv * head_dim * 2) + kvh_off_bytes
    else:
        phys_page = page_base_slot // i32(page_tokens)
        off = (
            fx.Int64(phys_page) * fx.Int64(Hkv * page_tokens * head_dim * 2)
            + kvh_off_bytes
        )
    return u64(k_cache_base + off), u64(v_cache_base + off)


def kv_req_setup(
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
        req_pool_idx = rfl(kv_table.load(req))
        req_pool_idx = (req_pool_idx < i32(0)).select(i32(0), req_pool_idx)
        row_width = rfl(kv_table.load(i32(requests)))
        row_width = (row_width < i32(1)).select(i32(1), row_width)
        row_base = u64(
            r2t_base + fx.Int64(req_pool_idx) * fx.Int64(row_width) * fx.Int64(4)
        )
        return row_base, row_width, f2s_base
    kv_table_base = u64(kv_table.address(i32(0)))
    row_base = u64(
        kv_table_base + fx.Int64(rfl(req)) * fx.Int64(table_width) * fx.Int64(4)
    )
    return row_base, i32(table_width), f2s_base


@flyc.jit
def translate_swa_slot(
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
        return rfl(slot)
    return slot


@flyc.jit
def translate_4_swa_slots(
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
        s0 = rfl((ok0 & (r0 >= fx.Int64(0))).select(r0.to(fx.Int32), i32(0)))
        s1 = rfl((ok1 & (r1 >= fx.Int64(0))).select(r1.to(fx.Int32), i32(0)))
        s2 = rfl((ok2 & (r2 >= fx.Int64(0))).select(r2.to(fx.Int32), i32(0)))
        s3 = rfl((ok3 & (r3 >= fx.Int64(0))).select(r3.to(fx.Int32), i32(0)))
    return s0, s1, s2, s3


def load_table_entry_raw(
    row_base: fx.Int64, row_width: fx.Int32, idx: fx.Int32
) -> fx.Int32:
    """Issue a ``CACHED`` load of ``row_base[clamp(idx, 0, row_width - 1)]`` without draining ``vmcnt``."""
    safe = (idx < i32(0)).select(i32(0), idx)
    safe = (safe >= row_width).select(row_width - i32(1), safe)
    return mem.load(row_base, safe, fx.Int32, 1, mem.CachePolicy.CACHED)


def resolve_page_base_slot_from_raw(
    raw_entry: fx.Int32,
    p_start: fx.Int32,
    f2s_base: fx.Int64,
    *,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
) -> fx.Int32:
    """Resolve raw table entry into wave-uniform ``page_base_slot = phys_page * page_tokens >= 0``."""
    val = rfl(raw_entry)
    if kv_direct:
        if use_swa_lut:
            slot_rep = translate_swa_slot(f2s_base, val, True)
        else:
            slot_rep = (val >= i32(0)).select(val, i32(0))
        base = slot_rep - rfl(p_start)
        return (base < i32(0)).select(i32(0), base)
    phys_ok = val >= i32(0)
    phys = phys_ok.select(val, i32(0))
    if use_swa_lut:
        full_rep = phys_ok.select(phys * i32(page_tokens) + rfl(p_start), i32(-1))
        slot_rep = translate_swa_slot(f2s_base, full_rep, True)
        base = slot_rep - rfl(p_start)
        return (base < i32(0)).select(i32(0), base)
    return phys * i32(page_tokens)


def resolve_4_page_base_slots_from_raw(
    raw_entries,
    f2s_base: fx.Int64,
    *,
    page_tokens: int,
    kv_direct: bool,
    use_swa_lut: bool,
):
    """Resolve 4 wave-uniform raw table entries (``p_start = 0``) into 4 ``page_base_slot``s."""
    v0, v1, v2, v3 = (
        rfl(raw_entries[0]),
        rfl(raw_entries[1]),
        rfl(raw_entries[2]),
        rfl(raw_entries[3]),
    )
    if kv_direct:
        if use_swa_lut:
            return list(translate_4_swa_slots(f2s_base, v0, v1, v2, v3))
        return [(v >= i32(0)).select(v, i32(0)) for v in (v0, v1, v2, v3)]
    if use_swa_lut:
        fs = [
            (v >= i32(0)).select(v * i32(page_tokens), i32(-1))
            for v in (v0, v1, v2, v3)
        ]
        return list(translate_4_swa_slots(f2s_base, fs[0], fs[1], fs[2], fs[3]))
    return [
        (v >= i32(0)).select(v, i32(0)) * i32(page_tokens) for v in (v0, v1, v2, v3)
    ]


def lookup_page_base_slot(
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
    raw = load_table_entry_raw(row_base, row_width, idx)
    return resolve_page_base_slot_from_raw(
        raw,
        p_start,
        f2s_base,
        page_tokens=page_tokens,
        kv_direct=kv_direct,
        use_swa_lut=use_swa_lut,
    )


def lookup_token_slot_uniform(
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
        full_slot = rfl(load_table_entry_raw(row_base, row_width, t_clamped))
        if use_swa_lut:
            swa_slot = translate_swa_slot(f2s_base, full_slot, True)
            return swa_slot, swa_slot > i32(0)
        valid = full_slot >= i32(0)
        return valid.select(full_slot, i32(0)), valid
    lp = t_clamped // i32(page_tokens)
    phys_page = rfl(load_table_entry_raw(row_base, row_width, lp))
    valid = phys_page >= i32(0)
    phys_safe = valid.select(phys_page, i32(0))
    page_off = rfl(t_clamped % i32(page_tokens))
    full_slot = phys_safe * i32(page_tokens) + page_off
    if use_swa_lut:
        swa_slot = translate_swa_slot(f2s_base, valid.select(full_slot, i32(-1)), True)
        return swa_slot, swa_slot > i32(0)
    return full_slot, valid


def lookup_token_slot_lane(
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
        full_slot = load_table_entry_raw(row_base, row_width, t_clamped)
        if use_swa_lut:
            return translate_swa_slot(f2s_base, full_slot, False)
        return (full_slot >= i32(0)).select(full_slot, i32(0))
    lp = t_clamped // i32(page_tokens)
    phys_page = load_table_entry_raw(row_base, row_width, lp)
    valid = phys_page >= i32(0)
    phys_safe = valid.select(phys_page, i32(0))
    page_off = t_clamped % i32(page_tokens)
    full_slot = phys_safe * i32(page_tokens) + page_off
    if use_swa_lut:
        return translate_swa_slot(f2s_base, valid.select(full_slot, i32(-1)), False)
    return full_slot


def kv_token_addr_lane(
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
    head_dim: int = 128,
):
    """Per-lane 64-bit KV token byte address + write validity for paged KV writes."""
    t_clamped = (pos < i32(0)).select(i32(0), pos)
    if kv_direct:
        req_pool_idx = kv_table.load(req)
        req_pool_idx = (req_pool_idx < i32(0)).select(i32(0), req_pool_idx)
        row_width = rfl(kv_table.load(i32(requests)))
        row_width = (row_width < i32(1)).select(i32(1), row_width)
        t_safe = (t_clamped >= row_width).select(row_width - i32(1), t_clamped)
        r2t_addr = r2t_base + (
            fx.Int64(req_pool_idx) * fx.Int64(row_width) + fx.Int64(t_safe)
        ) * fx.Int64(4)
        full_slot = mem.gather(r2t_addr, fx.Int32, 1)
        if use_swa_lut:
            slot = translate_swa_slot(f2s_base, full_slot, False)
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
            slot = translate_swa_slot(f2s_base, valid.select(full_slot, i32(-1)), False)
            write_ok = slot > i32(0)
        else:
            slot = full_slot
            write_ok = valid
    tok_addr = kv_base + kv_slot_byte_offset(
        slot, kvh, Hkv, page_tokens, kv_nhd, head_dim=head_dim
    )
    return tok_addr, write_ok


def gather_bf16_8(addr: fx.Int64, policy: mem.CachePolicy) -> fx.Vector:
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


def make_table_sbuf_ptr(row_base: fx.Int64, row_width: fx.Int32):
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


def load_table_entry_scalar(sbuf_ptr, row_width: fx.Int32, idx: fx.Int32) -> fx.Int32:
    """Issue a wave-uniform SMEM load (``s_buffer_load_dword``, independent of ``vmcnt``)."""
    safe = (idx < i32(0)).select(i32(0), idx)
    safe = (safe >= row_width).select(row_width - i32(1), safe)
    return fx.rocdl.s_buffer_load(sbuf_ptr, safe, count=1, cache_modifier=0)


# ---------------------------------------------------------------------------
# Parallel minimax ragged split-KV planner
# ---------------------------------------------------------------------------


@flyc.jit
def _wave_all_sum(plan_lds, scratch_base: int, val, wave, lane):
    """Exact 256-thread sum across 4 waves using 4 words at ``plan_lds[scratch_base : scratch_base + 4]``."""
    w_sum = rfl(mem.wave_reduce(val, lambda a, b: a + b))
    if lane == i32(0):
        plan_lds[i32(scratch_base) + wave] = w_sum
    fx.barrier()
    total = rfl(
        plan_lds[i32(scratch_base)]
        + plan_lds[i32(scratch_base + 1)]
        + plan_lds[i32(scratch_base + 2)]
        + plan_lds[i32(scratch_base + 3)]
    )
    fx.barrier()
    return total


@flyc.jit
def _exclusive_scan_256(plan_lds, scratch_base: int, val, wave, lane):
    """256-thread exclusive prefix sum returning ``(excl_prefix, total_sum)``."""
    inc = val
    for d in fx.range_constexpr(6):
        shift = 1 << d
        src_l = (lane >= i32(shift)).select(lane - i32(shift), i32(0))
        nbr = fx.Int32(
            fx.rocdl.ds_bpermute(T.i32, (src_l * i32(4)).ir_value(), inc.ir_value())
        )
        inc = inc + (lane >= i32(shift)).select(nbr, i32(0))
    if lane == i32(LANES - 1):
        plan_lds[i32(scratch_base) + wave] = inc
    fx.barrier()
    w_off = i32(0)
    for w in fx.range_constexpr(3):
        w_off = w_off + (wave > i32(w)).select(plan_lds[i32(scratch_base + w)], i32(0))
    total = rfl(
        plan_lds[i32(scratch_base)]
        + plan_lds[i32(scratch_base + 1)]
        + plan_lds[i32(scratch_base + 2)]
        + plan_lds[i32(scratch_base + 3)]
    )
    fx.barrier()
    return inc + w_off - val, total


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

    Writes 8-word entries into ``global_work``:
    ``[seq, kvh, tok_start, tok_end, split_idx, row_splits, pair_base, valid]``
    where ``seq`` is ``row`` for ``q_width == 1`` and ``req`` (sharing KV across
    all ``q_width`` draft tokens) for ``q_width > 1``.
    - ``live_pairs == 0``: ``row_splits = -1, valid = 0`` for ``[0 .. MAX_GLOBAL_WORK-1]``.
    - ``0 < live_pairs < active_workers``: minimax split-KV over ``active_workers`` slots
      at ``global_work[0 .. used_workers-1]`` (``valid = 1``), trailing entries marked ``-1``.
    - ``live_pairs >= active_workers``: split-first oversubscribed worklist for CTA
      work-stealing; entry ``0`` stores ``[total_work, split_work, 0, 0, 0, 0, 0, 2]``,
      entries ``1 .. split_work`` hold all ``s_i > 1`` split chunks (sum ``<= WS_PART_CAP``),
      and ``split_work + 1 .. total_work`` hold all ``s_i == 1`` direct-store pairs.
    """
    if ctx.worker == i32(0):
        tid = ctx.tid
        wave = rfl(tid // i32(LANES))
        lane = tid % i32(LANES)
        active_workers = rfl(
            (ctx.workers < i32(MAX_GLOBAL_WORK)).select(
                ctx.workers, i32(MAX_GLOBAL_WORK)
            )
        )
        seqs = rows // q_width
        max_pairs = seqs * hkv

        zeros4 = fx.Vector.from_elements(
            [i32(0), i32(0), i32(0), i32(0)], dtype=fx.Int32
        )
        empty_hi = fx.Vector.from_elements(
            [i32(0), i32(-1), i32(0), i32(0)], dtype=fx.Int32
        )
        if fx.const_expr(rows > MAX_GLOBAL_WORK):
            off = tid * i32(GLOBAL_WORK_STRIDE)
            global_work.vstore(off, zeros4, 4)
            global_work.vstore(off + i32(4), zeros4, 4)
            return

        # Parallel position preload into plan_lds[3*MAX_GLOBAL_WORK .. 3*MAX_GLOBAL_WORK + rows - 1].
        if tid < i32(rows):
            plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = positions.load(tid)
        fx.barrier()

        in_seqs = tid < i32(seqs)
        if fx.const_expr(q_width == 1):
            my_pos = in_seqs.select(plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid], i32(-1))
        else:
            my_pos = i32(-1)
            if in_seqs:
                for qi in fx.range_constexpr(q_width):
                    p_q = plan_lds[
                        i32(3 * MAX_GLOBAL_WORK) + tid * i32(q_width) + i32(qi)
                    ]
                    my_pos = (p_q > my_pos).select(p_q, my_pos)
        is_live_seq = in_seqs & (my_pos >= i32(0))
        my_tok_s = is_live_seq.select(my_pos + i32(1), i32(0))
        pmax_raw = (my_tok_s + i32(MIN_TOKS_PER_SPLIT - 1)) // i32(MIN_TOKS_PER_SPLIT)
        my_pmax_s = is_live_seq.select(
            (pmax_raw > i32(1)).select(pmax_raw, i32(1)), i32(0)
        )

        seq_rank, live_seqs = _exclusive_scan_256(
            plan_lds, 0, is_live_seq.select(i32(1), i32(0)), wave, lane
        )
        w_max = rfl(mem.wave_reduce(my_tok_s, lambda a, b: fx.max(a, b)))
        if lane == i32(0):
            plan_lds[i32(4) + wave] = w_max
        fx.barrier()
        max_tok_len = rfl(
            fx.max(
                fx.max(plan_lds[i32(4)], plan_lds[i32(5)]),
                fx.max(plan_lds[i32(6)], plan_lds[i32(7)]),
            )
        )
        fx.barrier()

        total_toks = _wave_all_sum(plan_lds, 0, my_tok_s, wave, lane) * i32(hkv)
        total_capped = _wave_all_sum(plan_lds, 0, my_pmax_s, wave, lane) * i32(hkv)
        live_pairs = live_seqs * i32(hkv)

        off = tid * i32(GLOBAL_WORK_STRIDE)
        if live_pairs == i32(0):
            global_work.vstore(off, zeros4, 4)
            global_work.vstore(off + i32(4), empty_hi, 4)
        elif live_pairs >= active_workers:
            # Oversubscribed split-first worklist for 1-word atomic CTA work-stealing.
            if is_live_seq:
                plan_lds[seq_rank] = tid
                plan_lds[i32(MAX_GLOBAL_WORK) + seq_rank] = my_tok_s
            fx.barrier()

            ws_cap_i = (
                i32(WS_PART_CAP)
                if fx.const_expr(max_pairs >= MAX_GLOBAL_WORK)
                else (
                    (i32(MAX_GLOBAL_WORK - 1) > live_pairs).select(
                        i32(MAX_GLOBAL_WORK - 1) - live_pairs, i32(0)
                    )
                )
            )
            in_live_s = tid < live_seqs
            tok_s = in_live_s.select(plan_lds[i32(MAX_GLOBAL_WORK) + tid], i32(0))
            avg_lo = (total_toks + active_workers - i32(1)) // active_workers
            lo = (avg_lo > i32(MIN_TOKS_PER_SPLIT)).select(
                avg_lo, i32(MIN_TOKS_PER_SPLIT)
            )
            hi = (max_tok_len > lo).select(max_tok_len, lo)

            need0 = (in_live_s & (tok_s > lo)).select(
                (tok_s + lo - i32(1)) // lo, i32(0)
            ) * i32(hkv)
            if _wave_all_sum(plan_lds, 512, need0, wave, lane) <= ws_cap_i:
                hi = lo
            while lo < hi:
                mid = (lo + hi) >> i32(1)
                need = (in_live_s & (tok_s > mid)).select(
                    (tok_s + mid - i32(1)) // mid, i32(0)
                ) * i32(hkv)
                if _wave_all_sum(plan_lds, 512, need, wave, lane) <= ws_cap_i:
                    hi = mid
                else:
                    lo = mid + i32(1)
            opt_cap = lo
            s_seq = in_live_s.select(
                (tok_s > opt_cap).select((tok_s + opt_cap - i32(1)) // opt_cap, i32(1)),
                i32(0),
            )
            if in_live_s:
                plan_lds[i32(2 * MAX_GLOBAL_WORK) + tid] = s_seq

            is_split = in_live_s & (s_seq > i32(1))
            split_cnt_p = is_split.select(s_seq * i32(hkv), i32(0))
            direct_cnt_p = (in_live_s & (s_seq == i32(1))).select(i32(hkv), i32(0))
            part_base_seq, split_work = _exclusive_scan_256(
                plan_lds, 768, split_cnt_p, wave, lane
            )
            direct_off_seq, direct_work = _exclusive_scan_256(
                plan_lds, 768, direct_cnt_p, wave, lane
            )
            if in_live_s:
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = part_base_seq
            fx.barrier()

            total_work = split_work + direct_work
            if tid == i32(0):
                hdr0 = fx.Vector.from_elements(
                    [total_work, split_work, i32(0), i32(0)], dtype=fx.Int32
                )
                hdr1 = fx.Vector.from_elements(
                    [i32(0), i32(0), i32(0), i32(2)], dtype=fx.Int32
                )
                global_work.vstore(i32(0), hdr0, 4)
                global_work.vstore(i32(4), hdr1, 4)

            # Emit split chunks at [1 .. split_work] in parallel across tid < split_work.
            if tid < split_work:
                lo_s = i32(0)
                hi_s = live_seqs - i32(1)
                while lo_s < hi_s:
                    mid_s = (lo_s + hi_s + i32(1)) >> i32(1)
                    if plan_lds[i32(3 * MAX_GLOBAL_WORK) + mid_s] <= tid:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s - i32(1)
                s_idx = lo_s
                p_base_s = plan_lds[i32(3 * MAX_GLOBAL_WORK) + s_idx]
                seq_i = plan_lds[s_idx]
                t_len = plan_lds[i32(MAX_GLOBAL_WORK) + s_idx]
                s_i = plan_lds[i32(2 * MAX_GLOBAL_WORK) + s_idx]
                rem_s = tid - p_base_s
                kvh = rem_s // s_i
                sp = rem_s - kvh * s_i
                pair_base = p_base_s + kvh * s_i
                total_pages = (t_len + i32(15)) // i32(16)
                base_pages = total_pages // s_i
                extra_pages = total_pages - base_pages * s_i
                is_extra = sp < extra_pages
                p_start = is_extra.select(
                    sp * (base_pages + i32(1)), extra_pages + sp * base_pages
                )
                p_cnt = is_extra.select(base_pages + i32(1), base_pages)
                t_start = p_start * i32(16)
                t_start = (t_start > t_len).select(t_len, t_start)
                t_end = (p_start + p_cnt) * i32(16)
                t_end = (t_end > t_len).select(t_len, t_end)
                out_off = (i32(1) + tid) * i32(GLOBAL_WORK_STRIDE)
                global_work.vstore(
                    out_off,
                    fx.Vector.from_elements(
                        [seq_i, kvh, t_start, t_end], dtype=fx.Int32
                    ),
                    4,
                )
                global_work.vstore(
                    out_off + i32(4),
                    fx.Vector.from_elements(
                        [sp, s_i, pair_base, i32(1)], dtype=fx.Int32
                    ),
                    4,
                )

            # Emit s_i == 1 direct-store pairs at [split_work + 1 .. total_work].
            if in_live_s & (s_seq == i32(1)):
                seq_i = plan_lds[tid]
                for kvh_i in fx.range_constexpr(hkv):
                    d_off = (i32(1) + split_work + direct_off_seq + i32(kvh_i)) * i32(
                        GLOBAL_WORK_STRIDE
                    )
                    global_work.vstore(
                        d_off,
                        fx.Vector.from_elements(
                            [seq_i, i32(kvh_i), i32(0), tok_s], dtype=fx.Int32
                        ),
                        4,
                    )
                    global_work.vstore(
                        d_off + i32(4),
                        fx.Vector.from_elements(
                            [i32(0), i32(1), i32(0), i32(1)], dtype=fx.Int32
                        ),
                        4,
                    )
        else:
            if is_live_seq:
                for kvh in range(i32(0), i32(hkv)):
                    p_idx = seq_rank * i32(hkv) + kvh
                    plan_lds[p_idx] = tid
                    plan_lds[i32(MAX_GLOBAL_WORK) + p_idx] = kvh
                    plan_lds[i32(2 * MAX_GLOBAL_WORK) + p_idx] = my_tok_s
            fx.barrier()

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
            s_val = i32(0)
            if total_capped <= active_workers:
                s_val = my_max_s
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
                        need0_raw = (my_tok + lo - i32(1)) // lo
                        need0 = (need0_raw > i32(1)).select(need0_raw, i32(1))
                        need0 = (need0 < my_max_s).select(need0, my_max_s)
                        need0 = is_live.select(need0, i32(0))
                        if (
                            rfl(mem.wave_reduce(need0, lambda a, b: a + b))
                            <= active_workers
                        ):
                            hi = lo
                        while lo < hi:
                            mid = (lo + hi) >> i32(1)
                            need_raw = (my_tok + mid - i32(1)) // mid
                            need = (need_raw > i32(1)).select(need_raw, i32(1))
                            need = (need < my_max_s).select(need, my_max_s)
                            need = is_live.select(need, i32(0))
                            if (
                                rfl(mem.wave_reduce(need, lambda a, b: a + b))
                                <= active_workers
                            ):
                                hi = mid
                            else:
                                lo = mid + i32(1)
                        opt_cap = lo
                        s_raw = (my_tok + opt_cap - i32(1)) // opt_cap
                        s_i = (s_raw > i32(1)).select(s_raw, i32(1))
                        s_i = (s_i < my_max_s).select(s_i, my_max_s)
                        s_i = is_live.select(s_i, i32(0))
                        sum_s = rfl(mem.wave_reduce(s_i, lambda a, b: a + b))
                        if is_live:
                            plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = s_i
                        if lane == i32(0):
                            plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES)] = opt_cap
                            plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES + 1)] = sum_s
                    fx.barrier()
                    opt_cap = rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES)])
                    sum_s = rfl(plan_lds[i32(3 * MAX_GLOBAL_WORK + LANES + 1)])
                    fx.barrier()
                else:
                    lo = lo_init
                    hi = hi_init
                    need0_raw = (my_tok + lo - i32(1)) // lo
                    need0 = (need0_raw > i32(1)).select(need0_raw, i32(1))
                    need0 = (need0 < my_max_s).select(need0, my_max_s)
                    need0 = is_live.select(need0, i32(0))
                    if (
                        _wave_all_sum(plan_lds, 3 * MAX_GLOBAL_WORK, need0, wave, lane)
                        <= active_workers
                    ):
                        hi = lo
                    while lo < hi:
                        mid = (lo + hi) >> i32(1)
                        need_raw = (my_tok + mid - i32(1)) // mid
                        need = (need_raw > i32(1)).select(need_raw, i32(1))
                        need = (need < my_max_s).select(need, my_max_s)
                        need = is_live.select(need, i32(0))
                        if (
                            _wave_all_sum(
                                plan_lds, 3 * MAX_GLOBAL_WORK, need, wave, lane
                            )
                            <= active_workers
                        ):
                            hi = mid
                        else:
                            lo = mid + i32(1)
                    opt_cap = lo
                    s_raw = (my_tok + opt_cap - i32(1)) // opt_cap
                    s_i = (s_raw > i32(1)).select(s_raw, i32(1))
                    s_i = (s_i < my_max_s).select(s_i, my_max_s)
                    s_i = is_live.select(s_i, i32(0))
                    sum_s = _wave_all_sum(
                        plan_lds, 3 * MAX_GLOBAL_WORK, s_i, wave, lane
                    )
                    if is_live:
                        plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = s_i
                    fx.barrier()

                if (active_workers - sum_s) > i32(0):
                    if tid == i32(0):
                        rem = active_workers - sum_s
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
                s_val = is_live.select(plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid], i32(0))
                fx.barrier()

            pair_base_t, _ = _exclusive_scan_256(
                plan_lds, 3 * MAX_GLOBAL_WORK, s_val, wave, lane
            )
            if is_live:
                plan_lds[i32(3 * MAX_GLOBAL_WORK) + tid] = pair_base_t
            fx.barrier()

            # All 256 threads write global_work[tid] in parallel.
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


class KvReqView(rtm.TraceInvariant):
    """Per-request, per-KV-head paged-KV address resolver (zero runtime overhead)."""

    def __init__(
        self,
        paged: PagedKv,
        row_base: fx.Int64,
        row_width: fx.Int32,
        f2s_base: fx.Int64,
        kvh: fx.Int32,
        kvh_off_bytes: fx.Int64,
        tok_stride_elems: int,
    ):
        self.paged = paged
        self.row_base = row_base
        self.row_width = row_width
        self.f2s_base = f2s_base
        self.kvh = kvh
        self.kvh_off_bytes = kvh_off_bytes
        self.tok_stride_elems = tok_stride_elems

    @property
    def k_cache_base(self) -> fx.Int64:
        return self.paged.k_cache_base

    @property
    def v_cache_base(self) -> fx.Int64:
        return self.paged.v_cache_base

    @property
    def Hkv(self) -> int:
        return self.paged.Hkv

    @property
    def page_tokens(self) -> int:
        return self.paged.page_tokens

    @property
    def kv_nhd(self) -> bool:
        return self.paged.kv_nhd

    @property
    def kv_direct(self) -> bool:
        return self.paged.kv_direct

    @property
    def use_swa_lut(self) -> bool:
        return self.paged.use_swa_lut

    @property
    def head_dim(self) -> int:
        return self.paged.head_dim

    def table_idx(self, lp: fx.Int32, in_page: fx.Int32 | None = None) -> fx.Int32:
        if self.kv_direct:
            base = lp * i32(self.page_tokens)
            return base if in_page is None else (base + in_page)
        return lp

    def page_bases(self, page_base_slot: fx.Int32):
        return kv_page_bases_from_slot(
            self.k_cache_base,
            self.v_cache_base,
            page_base_slot,
            self.kvh_off_bytes,
            self.Hkv,
            self.page_tokens,
            self.kv_nhd,
            head_dim=self.head_dim,
        )

    def token_byte_offset(self, slot: fx.Int32) -> fx.Int64:
        return kv_slot_byte_offset(
            slot,
            self.kvh,
            self.Hkv,
            self.page_tokens,
            self.kv_nhd,
            head_dim=self.head_dim,
        )

    def token_bases(self, slot: fx.Int32):
        off = self.token_byte_offset(slot)
        return u64(self.k_cache_base + off), u64(self.v_cache_base + off)

    def load_raw(self, idx: fx.Int32) -> fx.Int32:
        return load_table_entry_raw(self.row_base, self.row_width, idx)

    def resolve_raw(self, raw_entry: fx.Int32, p_start: fx.Int32) -> fx.Int32:
        return resolve_page_base_slot_from_raw(
            raw_entry,
            p_start,
            self.f2s_base,
            page_tokens=self.page_tokens,
            kv_direct=self.kv_direct,
            use_swa_lut=self.use_swa_lut,
        )

    def resolve_4_raw(self, raw_entries):
        return resolve_4_page_base_slots_from_raw(
            raw_entries,
            self.f2s_base,
            page_tokens=self.page_tokens,
            kv_direct=self.kv_direct,
            use_swa_lut=self.use_swa_lut,
        )

    def lookup_page_base_slot(self, lp: fx.Int32, p_start: fx.Int32) -> fx.Int32:
        return lookup_page_base_slot(
            self.row_base,
            self.row_width,
            self.f2s_base,
            lp,
            p_start,
            page_tokens=self.page_tokens,
            kv_direct=self.kv_direct,
            use_swa_lut=self.use_swa_lut,
        )

    def lookup_token_slot_uniform(self, tok_idx: fx.Int32):
        return lookup_token_slot_uniform(
            self.row_base,
            self.row_width,
            self.f2s_base,
            tok_idx,
            self.page_tokens,
            self.kv_direct,
            self.use_swa_lut,
        )

    def lookup_token_slot_lane(self, tok_idx: fx.Int32) -> fx.Int32:
        return lookup_token_slot_lane(
            self.row_base,
            self.row_width,
            self.f2s_base,
            tok_idx,
            self.page_tokens,
            self.kv_direct,
            self.use_swa_lut,
        )

    def make_sbuf_ptr(self):
        return make_table_sbuf_ptr(self.row_base, self.row_width)

    def load_scalar(self, sbuf_ptr, idx: fx.Int32) -> fx.Int32:
        return load_table_entry_scalar(sbuf_ptr, self.row_width, idx)


class PagedKv(rtm.TraceInvariant):
    """Trace-time KV layout & page-table abstraction (HND/NHD, direct ``req_to_token`` or block tables, SWA LUT)."""

    def __init__(
        self,
        k_cache_base: fx.Int64,
        v_cache_base: fx.Int64,
        kv_table,
        r2t_base: fx.Int64,
        f2s_base: fx.Int64,
        *,
        requests: int,
        Hkv: int,
        page_tokens: int,
        table_width: int,
        kv_nhd: bool,
        kv_direct: bool,
        use_swa_lut: bool,
        head_dim: int = 128,
    ):
        self.k_cache_base = k_cache_base
        self.v_cache_base = v_cache_base
        self.kv_table = kv_table
        self.r2t_base = r2t_base
        self.f2s_base = f2s_base
        self.requests = requests
        self.Hkv = Hkv
        self.page_tokens = page_tokens
        self.table_width = table_width
        self.kv_nhd = kv_nhd
        self.kv_direct = kv_direct
        self.use_swa_lut = use_swa_lut
        self.head_dim = head_dim

    def req_view(self, req: fx.Int32, kvh: fx.Int32) -> KvReqView:
        row_base, row_width, f2s_b = kv_req_setup(
            self.kv_table,
            self.r2t_base,
            self.f2s_base,
            req,
            requests=self.requests,
            table_width=self.table_width,
            kv_direct=self.kv_direct,
        )
        kvh_off_bytes, tok_stride_elems = kv_layout_params(
            kvh, self.Hkv, self.page_tokens, self.kv_nhd, head_dim=self.head_dim
        )
        return KvReqView(
            self, row_base, row_width, f2s_b, kvh, kvh_off_bytes, tok_stride_elems
        )

    def token_addr_lane(
        self, cache_base: fx.Int64, req: fx.Int32, kvh: fx.Int32, pos: fx.Int32
    ):
        return kv_token_addr_lane(
            cache_base,
            self.kv_table,
            self.r2t_base,
            self.f2s_base,
            req,
            kvh,
            pos,
            requests=self.requests,
            Hkv=self.Hkv,
            page_tokens=self.page_tokens,
            table_width=self.table_width,
            kv_nhd=self.kv_nhd,
            kv_direct=self.kv_direct,
            use_swa_lut=self.use_swa_lut,
            head_dim=self.head_dim,
        )


__all__ = [
    "GLOBAL_WORK_STRIDE",
    "MAX_GLOBAL_WORK",
    "MIN_TOKS_PER_SPLIT",
    "PLAN_GLOBAL_LDS",
    "WS_PART_CAP",
    "KvReqView",
    "PagedKv",
    "gather_bf16_8",
    "kv_layout_params",
    "kv_page_bases_from_slot",
    "kv_req_setup",
    "kv_slot_byte_offset",
    "kv_token_addr_lane",
    "load_table_entry_raw",
    "load_table_entry_scalar",
    "lookup_page_base_slot",
    "lookup_token_slot_lane",
    "lookup_token_slot_uniform",
    "make_table_sbuf_ptr",
    "plan_global_lds_page",
    "readlane_u64",
    "resolve_4_page_base_slots_from_raw",
    "resolve_page_base_slot_from_raw",
    "rfl",
    "run_plan_global_splits",
    "translate_4_swa_slots",
    "translate_swa_slot",
    "u64",
]
