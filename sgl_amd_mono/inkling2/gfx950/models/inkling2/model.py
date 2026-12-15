# SPDX-License-Identifier: Apache-2.0
"""Whole-step Inkling-2-Small model tape (`embed -> L layers -> ar_final [-> lm_head]`).

Zero checkpoint/HF/safetensors loaders live here — all weights and KV/ShortConv
state buffers are passed through ``wtab``/``stab`` (``PointerTables``) by the
host runtime or test fixture.

Step-mode execution uses ``TableView`` buffer indirection for low SGPR pressure,
RLE-compressed layer scheduling across ``local_l0`` / ``local`` / ``global`` ×
``fp4`` / ``fp8``, and a 3-Island IOD-flag pipeline (default ``use_iod_flags=True``)
reducing 48-layer TP8/EP8 grid barriers from ~434 to **97** (2 per layer + 1 on L0).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import math as fm

from ... import runtime_core as rtm
from ...blocks import gemv, mem, tiled
from ...blocks.exchange import (
    EXCH_COLS,
    EXCH_TOKENS,
    LINE_DWORDS,
    LineCodec,
    exchange_count,
    exchange_lines_per_group,
    push_line,
)
from ...blocks.pages import CONTROL, wave_scratch_pages
from ...blocks.primitives import LANES, THREADS, WAVES, f32, i32
from ...runtime_core import FX_DTYPES as _FX_DTYPES
from ...runtime_peer import PeerBinding
from ...spec import (
    Buffer,
    DType,
    KernelEnvelope,
    LayerSpec,
    Page,
    Phase,
    Schedule,
    Scope,
    Sync,
    TapeSpec,
)
from ...table import TableView
from . import attnres, bodies_attn, bodies_moe, iod
from . import engine as ink_engine
from .config import Inkling2Config
from .engine import (
    MAX_INDEX,
    EngineRt,
    Inkling2Engine,
    PointerTables,
    StateKind,
    WeightKind,
)

from sgl_amd_mono.common.plan import kernel_sources

SOURCES = kernel_sources(__name__)

if TYPE_CHECKING:
    from ...peer import PeerGroup

STEP_INPUT_NAMES = (
    "input_ids",
    "ink_positions",
    "ink_kv_table",
    "ink_sconv_slot",
)

_EMBED_LDS = Page("ink_embed_lds", DType.F32, WAVES)


def _u64(addr: fx.Int64) -> fx.Int64:
    lo = mem.readfirstlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)))
    hi = mem.readfirstlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _ubase(accessor, offset_elems: int = 0) -> fx.Int64:
    return _u64(accessor.address(i32(offset_elems)))


@flyc.jit
def _seed(ctx, rt, pages):
    pass


# ---------------------------------------------------------------------------
# Schedule builder (RLE across local_l0 / local / global x fp4 / fp8)
# ---------------------------------------------------------------------------


def _layer_type_name(config: Inkling2Config, layer: int) -> str:
    kind = "global" if config.is_global(layer) else "local"
    prec = "fp8" if config.is_mxfp8_layer(layer) else "fp4"
    return f"{kind}_l0_{prec}" if layer == 0 else f"{kind}_{prec}"


def make_schedule(config: Inkling2Config) -> Schedule:
    """Build a compact RLE ``Schedule`` covering every layer ``0..num_layers-1``."""
    names = tuple(_layer_type_name(config, i) for i in range(config.num_layers))
    n = len(names)
    period = config.global_layer_period
    segments: list[tuple[tuple[str, ...], int]] = []
    i = 0
    while i < n:
        if (
            period > 1
            and i + 2 * period <= n
            and names[i : i + period] == names[i + period : i + 2 * period]
        ):
            pat = names[i : i + period]
            rep = 2
            while (
                i + (rep + 1) * period <= n
                and names[i + rep * period : i + (rep + 1) * period] == pat
            ):
                rep += 1
            segments.append((pat, rep))
            i += rep * period
        elif i + 1 < n and names[i] == names[i + 1]:
            item = names[i]
            rep = 2
            while i + rep < n and names[i + rep] == item:
                rep += 1
            segments.append(((item,), rep))
            i += rep
        else:
            segments.append(((names[i],), 1))
            i += 1
    return tuple(segments)


# ---------------------------------------------------------------------------
# Prologue phases: embed + EMBED_NORM (TP1) / embed_push (TP>1) + plan_global_splits
# ---------------------------------------------------------------------------


@flyc.jit
def _prologue_tp1(ctx, rt, pages, bufs, *, site, step):
    """TP1 prologue: ``plan_global_splits`` + ``EMBED`` lookup + ``EMBED_NORM`` -> ``ar_partial``."""
    rows = rt.ink_rows
    H = rt.ink_hidden
    hkv = rt.ink_attn_hkv
    eps = rt.ink_eps
    vocab_local = rt.ink_embed_vocab_local
    vocab_off = rt.ink_embed_vocab_offset

    if fx.const_expr(rt.ink_has_global):
        bodies_attn.run_plan_global_splits(
            ctx,
            bufs.ink_positions,
            bufs.ink_global_work,
            pages.ink_plan_lds,
            rows,
            hkv,
            q_width=rt.ink_attn_q,
        )
        fx.barrier()

    embed_base = _u64(ink_engine.weight(rt, WeightKind.EMBED, 0))
    norm_base = _u64(ink_engine.weight(rt, WeightKind.EMBED_NORM, 0))
    vecs = H // 8
    tid = ctx.tid
    wave, lane = tid // i32(LANES), tid % i32(LANES)
    zero8_bf16 = fx.Vector.from_elements([f32(0.0)] * 8, fx.Float32).to(fx.BFloat16)

    for row in range(ctx.worker, i32(rows), ctx.workers):
        pos = mem.readfirstlane(bufs.ink_positions.load(row))
        tok = mem.readfirstlane(bufs.input_ids.load(row))
        in_vocab = (
            (pos >= i32(0))
            & (tok >= i32(vocab_off))
            & (tok < i32(vocab_off + vocab_local))
        )
        local_tok = in_vocab.select(tok - i32(vocab_off), i32(0))
        row_addr = _u64(embed_base + fx.Int64(local_tok) * fx.Int64(H * 2))

        sq = f32(0.0)
        for v in range(tid, i32(vecs), i32(THREADS)):
            col = v * i32(8)
            x = mem.load(
                row_addr, col, fx.BFloat16, 8, extent=in_vocab.select(i32(H), i32(0))
            ).to(fx.Float32)
            for e in fx.range_constexpr(8):
                xe = in_vocab.select(x[e], f32(0.0))
                sq = fm.fma(xe, xe, sq)
        wsq = mem.wave_sum(sq)
        if lane == i32(0):
            pages.ink_embed_lds[wave] = wsq
        fx.barrier()
        tot_sq = pages.ink_embed_lds[i32(0)]
        for w in fx.range_constexpr(1, WAVES):
            tot_sq = tot_sq + pages.ink_embed_lds[i32(w)]
        rrms = fm.rsqrt(tot_sq / f32(H) + f32(eps), fastmath="afn")

        for v in range(tid, i32(vecs), i32(THREADS)):
            col = v * i32(8)
            x = mem.load(
                row_addr, col, fx.BFloat16, 8, extent=in_vocab.select(i32(H), i32(0))
            ).to(fx.Float32)
            nw = mem.load(norm_base, col, fx.BFloat16, 8, extent=H).to(fx.Float32)
            out_v = (x * rrms * nw).to(fx.BFloat16)
            bufs.ar_partial.vstore(
                row * i32(H) + col, in_vocab.select(out_v, zero8_bf16), 8
            )
        fx.barrier()


@flyc.jit
def _prologue_tp_push(ctx, rt, pages, bufs, *, site, step):
    """TP>1 prologue: ``plan_global_splits`` + sharded/replicated ``EMBED`` push to ``moe_peer``."""
    rows = rt.ink_rows
    H = rt.ink_hidden
    hkv = rt.ink_attn_hkv
    vocab_local = rt.ink_embed_vocab_local
    vocab_off = rt.ink_embed_vocab_offset
    sharded = rt.ink_embed_sharded
    codec = LineCodec(rt.ink_codec)

    if fx.const_expr(rt.ink_has_global):
        bodies_attn.run_plan_global_splits(
            ctx,
            bufs.ink_positions,
            bufs.ink_global_work,
            pages.ink_plan_lds,
            rows,
            hkv,
            q_width=rt.ink_attn_q,
        )
        fx.barrier()

    peer = bufs.moe_peer
    lpg = exchange_lines_per_group(rows)
    words = peer.line_dwords
    total_lines = peer.count // words
    embed_base = _u64(ink_engine.weight(rt, WeightKind.EMBED, 0))
    if fx.const_expr(vocab_off >= 0):
        lo_id = i32(vocab_off)
        rank_active = (i32(0) == i32(0)) if sharded else (rt.rank == i32(0))
    elif fx.const_expr(sharded):
        lo_id = rt.rank * i32(vocab_local)
        rank_active = i32(0) == i32(0)
    else:
        lo_id = i32(0)
        rank_active = rt.rank == i32(0)
    hi_id = lo_id + i32(vocab_local)

    wave, lane = ctx.tid // i32(LANES), ctx.tid % i32(LANES)
    for base in range(
        ctx.xcd_worker * i32(WAVES), i32(total_lines), ctx.workers * i32(WAVES)
    ):
        line = base + wave
        in_range = line < i32(total_lines)
        safe_line = in_range.select(line, i32(0))
        token = (safe_line % i32(lpg)) * i32(EXCH_TOKENS) + lane // i32(8)
        in_capture = in_range & (token < i32(rows))
        safe_tok = in_capture.select(token, i32(0))
        pos = bufs.ink_positions.load(safe_tok)
        tok_id = bufs.input_ids.load(safe_tok)
        in_shard = (
            in_capture
            & rank_active
            & (pos >= i32(0))
            & (tok_id >= lo_id)
            & (tok_id < hi_id)
        )
        local_id = in_shard.select(tok_id - lo_id, i32(0))
        col = (safe_line // i32(lpg)) * i32(EXCH_COLS) + (lane % i32(8)) * i32(8)
        row_addr = embed_base + fx.Int64(local_id) * fx.Int64(H * 2)
        loaded = mem.load(
            row_addr, col, fx.BFloat16, 8, extent=in_shard.select(i32(H), i32(0))
        ).to(fx.Float32)
        values = [in_shard.select(loaded[e], f32(0.0)) for e in range(8)]
        push_line(peer, codec, line, lane, values, in_capture, in_range)


# ---------------------------------------------------------------------------
# Internal AttnRes dispatch helpers (shared by Island and non-IOD phases)
# ---------------------------------------------------------------------------


def _tap_args(rt, bufs, site):
    taps = rt.ink_aux_tap_layers
    if not taps:
        return None, None, None, 0
    pos = mem.readfirstlane(fx.Int32(site.position))
    tap_write = i32(0) != i32(0)
    tap_slot = i32(0)
    for idx, tap_layer in enumerate(taps):
        hit = pos == i32(tap_layer)
        tap_write = tap_write | hit
        tap_slot = hit.select(i32(idx), tap_slot)
    return (
        _ubase(bufs.ink_aux_taps),
        tap_write,
        tap_slot,
        len(taps) * rt.ink_rows * rt.ink_hidden,
    )


def _allow_ar_pre_xcd_gram(rows: int, hidden: int, *, use_iod: bool) -> bool:
    """Disable ``xcd4x9`` on ``ar_pre`` when ``_island_a_impl`` co-executes ``ar_pre`` on ``wid < na``
    concurrently with ``qkvrs`` or weight preloading on ``wid >= na`` (``rows <= bodies_attn.GEMV_MAX_BATCH``)."""
    return not (
        use_iod
        and (rows <= bodies_attn.GEMV_MAX_BATCH)
        and (hidden // attnres.COLS < 256)
    )


def _allow_ar_post_xcd_gram(rows: int, hidden: int, *, use_iod: bool) -> bool:
    """Disable ``xcd9_gram`` on ``ar_post`` if ``_island_b_impl`` co-executes ``ar_post`` on ``wid < na``
    with GEMV router/preload (``rows <= bodies_moe.GEMV_MAX_BATCH``)."""
    return not (use_iod and (rows <= bodies_moe.GEMV_MAX_BATCH))


@flyc.jit
def _run_ar_pre(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_l0: bool,
    is_global: bool,
    signal_x_ready: bool,
    allow_xcd_gram: bool = True,
):
    rows = rt.ink_rows
    H = rt.ink_hidden
    slots = rt.ink_ar_slots
    bs = rt.ink_ar_block_size
    eps = rt.ink_eps
    num_queries = 3 if is_global else 1
    out_bases = (
        (_ubase(bufs.ink_x_q), _ubase(bufs.ink_x_k), _ubase(bufs.ink_x_v))
        if is_global
        else (_ubase(bufs.ink_x_q),)
    )
    use_iod = rt.ink_use_iod
    use_peer = rt.ink_tp > 1
    codec = LineCodec(rt.ink_codec)

    if fx.const_expr(is_l0 and use_peer):
        attnres.embed_peer_norm_l0(
            ctx,
            rt,
            pages,
            bufs.ink_ar_fmb,
            step,
            site,
            bufs.moe_peer_prev,
            _u64(ink_engine.weight(rt, WeightKind.EMBED_NORM, 0)),
            _u64(ink_engine.weight(rt, WeightKind.INPUT_NORM, 0)),
            _ubase(bufs.ar_partial),
            out_bases,
            rows=rows,
            hidden=H,
            num_queries=num_queries,
            eps=eps,
            use_iod_flags=use_iod,
            signal_x_ready=signal_x_ready,
            codec=codec,
        )
        return

    layer = mem.readfirstlane(fx.Int32(site.position))
    nb = i32(0) if is_l0 else fx.min((layer + i32(bs - 1)) // i32(bs), i32(slots))
    commit_block = i32(0) != i32(0)
    commit_slot = i32(0)
    bypass = (i32(1) != i32(0)) if is_l0 else (i32(0) != i32(0))
    with_delta = not is_l0
    has_delta = (i32(0) != i32(0)) if is_l0 else (i32(1) != i32(0))

    prev_idx = i32(0) if is_l0 else fx.max(layer - i32(1), i32(0))
    query_base = (
        fx.Int64(0)
        if is_l0
        else _u64(ink_engine.weight(rt, WeightKind.AR_PRE_QUERY, layer))
    )
    norm_base = _u64(ink_engine.weight(rt, WeightKind.INPUT_NORM, layer))
    sc_st = (
        _u64(ink_engine.state(rt, StateKind.MLP_SCONV_STATE, prev_idx))
        if with_delta
        else fx.Int64(0)
    )
    sc_w = (
        _u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, prev_idx))
        if with_delta
        else fx.Int64(0)
    )
    sc_slot = _ubase(bufs.ink_sconv_slot) if with_delta else fx.Int64(0)
    sc_win = (
        _u64(ink_engine.state(rt, StateKind.MLP_SCONV_WINDOW, prev_idx))
        if (with_delta and rt.ink_attn_q > 1)
        else None
    )
    sc_track = (
        _ubase(bufs.ink_sconv_track_slot)
        if (with_delta and rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None
    )
    delta_base = _ubase(bufs.moe_out) if (with_delta and not use_peer) else fx.Int64(0)
    delta_peer = bufs.moe_peer_prev if (with_delta and use_peer) else None
    tap_base, tap_write, tap_slot, tap_total = (
        _tap_args(rt, bufs, site) if with_delta else (None, None, None, 0)
    )

    attnres.fused_sconv_attnres_norm(
        ctx,
        rt,
        pages,
        bufs.ink_ar_fmb,
        step,
        site,
        _ubase(bufs.ar_blocks),
        _ubase(bufs.ar_partial),
        delta_base,
        query_base,
        norm_base,
        _ubase(bufs.ink_x_q),
        sc_st,
        sc_w,
        sc_slot,
        nb,
        commit_block,
        commit_slot,
        bypass,
        has_delta,
        rows=rows,
        hidden=H,
        slots=slots,
        num_queries=num_queries,
        eps=eps,
        kind="pre",
        with_delta=with_delta,
        with_sconv=with_delta,
        with_norm=True,
        sconv_slots=rt.ink_attn_sconv_slots,
        sconv_state_f32=rt.ink_attn_sconv_state_f32,
        sconv_weight_f32=rt.ink_attn_sconv_weight_f32,
        use_iod_flags=use_iod,
        signal_x_ready=signal_x_ready,
        sconv_time_first=rt.ink_attn_sconv_time_first,
        sconv_track_base=sc_track,
        out_bases=out_bases,
        delta_peer=delta_peer,
        codec=codec,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        q=rt.ink_attn_q,
        sconv_window_base=sc_win,
        sconv_window_reqs=rt.ink_attn_sconv_window_reqs,
        sconv_window_dedup=rt.ink_attn_sconv_window_dedup,
        sconv_slot_zero_guard=rt.ink_attn_sconv_slot_zero_guard,
        aux_tap_packed=rt.ink_aux_tap_packed,
        aux_tap_count=len(rt.ink_aux_tap_layers) if rt.ink_aux_tap_layers else 1,
        aux_tap_post_norm=False,
        allow_xcd_gram=allow_xcd_gram,
    )


@flyc.jit
def _run_ar_post(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    signal_x_ready: bool,
    allow_xcd_gram: bool = True,
):
    rows = rt.ink_rows
    H = rt.ink_hidden
    slots = rt.ink_ar_slots
    bs = rt.ink_ar_block_size
    eps = rt.ink_eps
    use_iod = rt.ink_use_iod
    use_peer = rt.ink_tp > 1
    codec = LineCodec(rt.ink_codec)

    layer = mem.readfirstlane(fx.Int32(site.position))
    commit_block = (layer % i32(bs)) == i32(0)
    commit_slot = fx.min(layer // i32(bs), i32(slots - 1))
    nb = fx.min((layer // i32(bs)) + i32(1), i32(slots))
    sc_win = (
        _u64(ink_engine.state(rt, StateKind.ATTN_SCONV_WINDOW, layer))
        if rt.ink_attn_q > 1
        else None
    )
    sc_track = (
        _ubase(bufs.ink_sconv_track_slot)
        if (rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None
    )
    ar_fmb = (
        bufs.ink_ar_fmb
        if hasattr(bufs, "ink_ar_fmb")
        else rtm.Accessor(
            "ink_ar_fmb",
            rt.ink_ar_fmb,
            Scope.DEVICE,
            DType.I32,
            writable=True,
            base=0,
            coherent=True,
        )
    )
    ar_blocks_base = (
        _ubase(bufs.ar_blocks)
        if hasattr(bufs, "ar_blocks")
        else _u64(mem.base_i64(rt.ar_blocks))
    )
    ar_partial_base = (
        _ubase(bufs.ar_partial)
        if hasattr(bufs, "ar_partial")
        else _u64(mem.base_i64(rt.ar_partial))
    )

    attnres.fused_sconv_attnres_norm(
        ctx,
        rt,
        pages,
        ar_fmb,
        step,
        site,
        ar_blocks_base,
        ar_partial_base,
        fx.Int64(0) if use_peer else _ubase(bufs.ink_wo_out),
        _u64(ink_engine.weight(rt, WeightKind.AR_POST_QUERY, layer)),
        _u64(ink_engine.weight(rt, WeightKind.POST_ATTN_NORM, layer)),
        _ubase(bufs.moe_x),
        _u64(ink_engine.state(rt, StateKind.ATTN_SCONV_STATE, layer)),
        _u64(ink_engine.weight(rt, WeightKind.ATTN_SCONV_W, layer)),
        _ubase(bufs.ink_sconv_slot),
        nb,
        commit_block,
        commit_slot,
        i32(0) != i32(0),
        i32(1) != i32(0),
        rows=rows,
        hidden=H,
        slots=slots,
        num_queries=1,
        eps=eps,
        kind="post",
        with_delta=True,
        with_sconv=True,
        with_norm=True,
        sconv_slots=rt.ink_attn_sconv_slots,
        sconv_state_f32=rt.ink_attn_sconv_state_f32,
        sconv_weight_f32=rt.ink_attn_sconv_weight_f32,
        use_iod_flags=use_iod,
        signal_x_ready=signal_x_ready,
        sconv_time_first=rt.ink_attn_sconv_time_first,
        sconv_track_base=sc_track,
        delta_peer=bufs.attn_peer if use_peer else None,
        codec=codec,
        q=rt.ink_attn_q,
        sconv_window_base=sc_win,
        sconv_window_reqs=rt.ink_attn_sconv_window_reqs,
        sconv_window_dedup=rt.ink_attn_sconv_window_dedup,
        sconv_slot_zero_guard=rt.ink_attn_sconv_slot_zero_guard,
        allow_xcd_gram=allow_xcd_gram,
    )


@flyc.jit
def _epilogue_ar_final(ctx, rt, pages, bufs, *, site, step):
    """Epilogue: prev layer's ``mlp_sconv`` + residual add + ``FINAL_AR_QUERY`` + ``FINAL_NORM`` -> ``ink_final_hidden``."""
    rows = rt.ink_rows
    H = rt.ink_hidden
    slots = rt.ink_ar_slots
    bs = rt.ink_ar_block_size
    num_layers = rt.ink_num_layers
    eps = rt.ink_eps
    use_iod = rt.ink_use_iod
    use_peer = rt.ink_tp > 1
    codec = LineCodec(rt.ink_codec)

    nb = i32(min((num_layers + bs - 1) // bs, slots))
    last_idx = i32(num_layers - 1)
    tap_base, tap_write, tap_slot, tap_total = _tap_args(rt, bufs, site)
    sc_win = (
        _u64(ink_engine.state(rt, StateKind.MLP_SCONV_WINDOW, last_idx))
        if rt.ink_attn_q > 1
        else None
    )
    sc_track = (
        _ubase(bufs.ink_sconv_track_slot)
        if (rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None
    )

    attnres.fused_sconv_attnres_norm(
        ctx,
        rt,
        pages,
        bufs.ink_ar_fmb,
        step,
        site,
        _ubase(bufs.ar_blocks),
        _ubase(bufs.ar_partial),
        fx.Int64(0) if use_peer else _ubase(bufs.moe_out),
        _u64(ink_engine.weight(rt, WeightKind.FINAL_AR_QUERY, 0)),
        _u64(ink_engine.weight(rt, WeightKind.FINAL_NORM, 0)),
        _ubase(bufs.ink_final_hidden),
        _u64(ink_engine.state(rt, StateKind.MLP_SCONV_STATE, last_idx)),
        _u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, last_idx)),
        _ubase(bufs.ink_sconv_slot),
        nb,
        i32(0) != i32(0),
        i32(0),
        i32(0) != i32(0),
        i32(1) != i32(0),
        rows=rows,
        hidden=H,
        slots=slots,
        num_queries=1,
        eps=eps,
        kind="final",
        with_delta=True,
        with_sconv=True,
        with_norm=True,
        sconv_slots=rt.ink_attn_sconv_slots,
        sconv_state_f32=rt.ink_attn_sconv_state_f32,
        sconv_weight_f32=rt.ink_attn_sconv_weight_f32,
        use_iod_flags=use_iod,
        signal_x_ready=False,
        sconv_time_first=rt.ink_attn_sconv_time_first,
        sconv_track_base=sc_track,
        delta_peer=bufs.moe_peer_prev if use_peer else None,
        codec=codec,
        tap_base=tap_base,
        tap_write=tap_write,
        tap_slot=tap_slot,
        tap_total=tap_total,
        q=rt.ink_attn_q,
        sconv_window_base=sc_win,
        sconv_window_reqs=rt.ink_attn_sconv_window_reqs,
        sconv_window_dedup=rt.ink_attn_sconv_window_dedup,
        sconv_slot_zero_guard=rt.ink_attn_sconv_slot_zero_guard,
        aux_tap_packed=rt.ink_aux_tap_packed,
        aux_tap_count=len(rt.ink_aux_tap_layers) if rt.ink_aux_tap_layers else 1,
        aux_tap_post_norm=rt.ink_aux_tap_final_normed,
    )


# ---------------------------------------------------------------------------
# 3-Island IOD-flag fused phase bodies (use_iod_flags=True)
# ---------------------------------------------------------------------------


def _scf_if_bf16_pending(
    ctx, cond, n_rows: int, hidden: int, then_fn, else_preload_fn
) -> gemv.Pending:
    """Emit a single wave-uniform ``scf.IfOp`` running ``then_fn()`` on true (yielding zero dummy vectors)
    and ``else_preload_fn() -> gemv.Pending`` on false, so the consumer GEMV is emitted only ONCE."""
    lane = ctx.tid % i32(LANES)
    ks, valid = gemv._chunks(lane, hidden, 8, LANES)
    chunks = len(ks)
    count = n_rows * chunks
    vec_ty = ir.VectorType.get([4], fx.Int32.ir_type)
    op = scf.IfOp(cond.ir_value(), [vec_ty] * count, has_else=True)
    with ir.InsertionPoint(op.then_block):
        then_fn()
        z = fx.Vector.from_elements(
            [i32(0), i32(0), i32(0), i32(0)], fx.Int32
        ).ir_value()
        scf.YieldOp([z] * count)
    with ir.InsertionPoint(op.else_block):
        pre = else_preload_fn()
        vals = pre.__extract_to_ir_values__()
        if len(vals) != count:
            raise ValueError(
                f"expected {count} preload vectors ({n_rows}x{chunks}), got {len(vals)}"
            )
        scf.YieldOp(vals)
    results = list(op.results)
    readers = []
    for r_idx, orig in enumerate(pre.readers):
        out = object.__new__(type(orig))
        out.codec = orig.codec
        out.ks = ks
        out.valid = valid
        out.raw = [fx.Vector(v) for v in results[r_idx * chunks : (r_idx + 1) * chunks]]
        out.scales = None
        readers.append(out)
    return gemv.Pending(readers)


@flyc.jit
def _island_a_impl(ctx, rt, pages, bufs, *, site, step, is_l0: bool, is_global: bool):
    allow_pre_xcd = _allow_ar_pre_xcd_gram(
        rt.ink_rows, rt.ink_hidden, use_iod=rt.ink_use_iod
    )
    na = attnres.x_ready_count(
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        q=rt.ink_attn_q,
        num_queries=3 if is_global else 1,
        with_norm=True,
        use_iod_flags=rt.ink_use_iod,
        is_l0_peer=bool(is_l0 and rt.ink_tp > 1),
        allow_xcd_gram=allow_pre_xcd,
    )
    use_overlapped = (
        (rt.ink_rows <= bodies_attn.GEMV_MAX_BATCH)
        and rt.ink_attn_wait_iod
        and (na < 256)
    )
    use_overlapped_tiled = (
        bodies_attn.GEMV_MAX_BATCH < rt.ink_rows <= bodies_attn.HP_MAX_BATCH
    ) and rt.ink_attn_wait_iod
    use_preload = (rt.ink_rows <= bodies_attn.GEMV_MAX_BATCH) and (na < 256)
    if fx.const_expr(use_overlapped):
        qkvrs_units = bodies_attn.qkvrs_gemv_units(
            rt.ink_attn_hq, rt.ink_attn_hkv, is_global
        )
        can_disjoint = (not bodies_attn.PROJ_GEMV_LOCAL_XCD) and (
            na + qkvrs_units <= bodies_attn.MAX_GLOBAL_WORK
        )
        if fx.const_expr(can_disjoint):
            bodies_attn.run_attn_proj_and_attend_gemv(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_global=is_global,
                ar_pre_fn=lambda: _run_ar_pre(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    site=site,
                    step=step,
                    is_l0=is_l0,
                    is_global=is_global,
                    signal_x_ready=True,
                    allow_xcd_gram=allow_pre_xcd,
                ),
                na=na,
                x_ready_tag=attnres.x_ready_tag(step, site, "pre"),
            )
            return
        wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
        qkvrs_rows = bodies_attn.qkvrs_gemv_preload_rows(
            rt.ink_attn_hq, rt.ink_attn_hkv, is_global, rt.ink_rows
        )
        pre = _scf_if_bf16_pending(
            ctx,
            wid < i32(na),
            qkvrs_rows,
            rt.ink_hidden,
            lambda: _run_ar_pre(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_l0=is_l0,
                is_global=is_global,
                signal_x_ready=True,
                allow_xcd_gram=allow_pre_xcd,
            ),
            lambda: bodies_attn.preload_attn_proj_qkvrs_first_row(
                ctx, rt, site=site, is_global=is_global
            ),
        )
        iod.poll_iod_range(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_X_READY_BASE,
            na,
            4,
            attnres.x_ready_tag(step, site, "pre"),
        )
        bodies_attn.run_attn_proj_and_attend_gemv(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_global=is_global,
            preloaded=pre,
            preloaded_from=na,
        )
        return
    if fx.const_expr(use_overlapped_tiled):
        _run_ar_pre(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_l0=is_l0,
            is_global=is_global,
            signal_x_ready=True,
            allow_xcd_gram=allow_pre_xcd,
        )
        iod.poll_iod_range(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_X_READY_BASE,
            na,
            4,
            attnres.x_ready_tag(step, site, "pre"),
        )
        bodies_attn.run_attn_proj_and_attend_tiled(
            ctx, rt, pages, bufs, site=site, step=step, is_global=is_global
        )
        return
    if fx.const_expr(use_preload):
        wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
        pre = _scf_if_bf16_pending(
            ctx,
            wid < i32(na),
            2,
            rt.ink_hidden,
            lambda: _run_ar_pre(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                is_l0=is_l0,
                is_global=is_global,
                signal_x_ready=True,
                allow_xcd_gram=allow_pre_xcd,
            ),
            lambda: bodies_attn.preload_attn_proj_first_row(
                ctx, rt, site=site, is_global=is_global
            ),
        )
        iod.poll_iod_range(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_X_READY_BASE,
            na,
            4,
            attnres.x_ready_tag(step, site, "pre"),
        )
        if fx.const_expr(is_global):
            bodies_attn.attn_proj_prep_global(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                preloaded=pre,
                preloaded_from=na,
            )
        else:
            bodies_attn.attn_proj_prep_local(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                preloaded=pre,
                preloaded_from=na,
            )
    else:
        _run_ar_pre(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            is_l0=is_l0,
            is_global=is_global,
            signal_x_ready=True,
            allow_xcd_gram=allow_pre_xcd,
        )
        iod.poll_iod_range(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_X_READY_BASE,
            na,
            4,
            attnres.x_ready_tag(step, site, "pre"),
        )
        if fx.const_expr(is_global):
            bodies_attn.attn_proj_prep_global(
                ctx, rt, pages, bufs, site=site, step=step
            )
        else:
            bodies_attn.attn_proj_prep_local(ctx, rt, pages, bufs, site=site, step=step)
    fx.barrier()
    if fx.const_expr(rt.ink_attn_wait_iod):
        if fx.const_expr(is_global):
            bodies_attn.attend_relbias_global(
                ctx, rt, pages, bufs, site=site, step=step
            )
        else:
            bodies_attn.attend_relbias_local(ctx, rt, pages, bufs, site=site, step=step)


@flyc.jit
def _island_a_local_l0(ctx, rt, pages, bufs, *, site, step):
    _island_a_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_l0=True, is_global=False
    )


@flyc.jit
def _island_a_global_l0(ctx, rt, pages, bufs, *, site, step):
    _island_a_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_l0=True, is_global=True
    )


@flyc.jit
def _island_a_local(ctx, rt, pages, bufs, *, site, step):
    _island_a_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_l0=False, is_global=False
    )


@flyc.jit
def _island_a_global(ctx, rt, pages, bufs, *, site, step):
    _island_a_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_l0=False, is_global=True
    )


@flyc.jit
def _island_b_impl(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    is_mxfp8: bool,
    fuse_fp4_moe: bool = False,
    prefetched=None,
):
    allow_post_xcd = _allow_ar_post_xcd_gram(
        rt.ink_rows, rt.ink_hidden, use_iod=rt.ink_use_iod
    )
    post_xcd9 = attnres.use_xcd9_gram(
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        q=rt.ink_attn_q,
        num_queries=1,
        with_norm=True,
        use_iod_flags=rt.ink_use_iod,
        allow_xcd_gram=allow_post_xcd,
    )
    na = (
        attnres.xcd9_ctas(rt.ink_rows) if post_xcd9 else (rt.ink_hidden // attnres.COLS)
    )
    use_peer = rt.ink_tp > 1
    codec = LineCodec(rt.ink_codec)

    wo_bufs = bufs
    if fx.const_expr(not hasattr(bufs, "ink_attn_o")):
        wo_bufs = rtm.Handles(
            **bufs.__dict__,
            ink_attn_o=rtm.Accessor(
                "ink_attn_o",
                rt.ink_attn_o,
                Scope.DEVICE,
                DType.BF16,
                writable=False,
                base=0,
                coherent=True,
            ),
        )

    if fx.const_expr(use_peer):
        bodies_attn.run_attn_wo(
            ctx,
            rt,
            pages,
            wo_bufs,
            site=site,
            step=step,
            peer=bufs.attn_peer,
            codec=codec,
            prefetched=prefetched,
        )
    else:
        bodies_attn.run_attn_wo(
            ctx,
            rt,
            pages,
            wo_bufs,
            site=site,
            step=step,
            signal_iod=True,
            prefetched=prefetched,
        )
        if fx.const_expr(post_xcd9):
            ar_post_active = (
                mem.readfirstlane(fx.Int32(ctx.xcd_id))
                < i32(attnres.xcd9_cohorts(rt.ink_rows))
            ) & (mem.readfirstlane(fx.Int32(ctx.xcd_rank)) < i32(attnres.XCD_COHORT_NC))
        else:
            ar_post_active = mem.readfirstlane(fx.Int32(ctx.xcd_worker)) < i32(na)
        if ar_post_active:
            wo_groups = rt.ink_hidden // tiled.ROWS
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_EXP_DONE_BASE,
                wo_groups,
                1,
                iod.iod_step_pos_tag(step, site, sub_id=3),
            )
    fx.barrier()

    router_active = -(-rt.ink_experts // WAVES)
    can_disjoint_router = (
        (rt.ink_rows <= bodies_moe.GEMV_MAX_BATCH)
        and rt.ink_use_iod
        and rt.ink_signal_route_iod
        and (na + router_active <= bodies_moe.MAX_ROUTER_UNITS)
    )
    use_router_preload = (
        (rt.ink_rows <= bodies_moe.GEMV_MAX_BATCH)
        and (na < router_active)
        and rt.ink_use_iod
        and rt.ink_signal_route_iod
    )
    if fx.const_expr(can_disjoint_router):
        wid_b = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
        if wid_b < i32(na):
            _run_ar_post(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                signal_x_ready=True,
                allow_xcd_gram=allow_post_xcd,
            )
        elif wid_b < i32(na + router_active):
            r_wid = wid_b - i32(na)
            pre_r = bodies_moe.preload_router_disjoint(
                ctx, rt, site=site, r_wid=r_wid, use_nt=True
            )
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_X_READY_BASE,
                na,
                4,
                attnres.x_ready_tag(step, site, "post"),
            )
            bodies_moe.finish_router_ep_disjoint(
                ctx, rt, pages, bufs, site=site, step=step, r_wid=r_wid, preloaded=pre_r
            )
    elif fx.const_expr(use_router_preload):
        wid_b = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
        if wid_b < i32(router_active):
            pre_r = _scf_if_bf16_pending(
                ctx,
                wid_b < i32(na),
                1,
                rt.ink_hidden,
                lambda: _run_ar_post(
                    ctx,
                    rt,
                    pages,
                    bufs,
                    site=site,
                    step=step,
                    signal_x_ready=True,
                    allow_xcd_gram=allow_post_xcd,
                ),
                lambda: bodies_moe.preload_router_first_row(ctx, rt, site=site),
            )
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_X_READY_BASE,
                na,
                4,
                attnres.x_ready_tag(step, site, "post"),
            )
            bodies_moe.moe_router_ep(
                ctx,
                rt,
                pages,
                bufs,
                site=site,
                step=step,
                preloaded=pre_r,
                preloaded_from=na,
            )
    else:
        _run_ar_post(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            signal_x_ready=True,
            allow_xcd_gram=allow_post_xcd,
        )
        if fx.const_expr(fuse_fp4_moe):
            # Only CTAs participating in moe_router_ep consume moe_x (others wait on ROUTE_READY);
            # prevents an idle CTA from polling INK_IOD_X_READY_BASE after next layer's island_a overwrites it.
            plan_r = bodies_moe.router_plan(rt.ink_experts, rt.ink_hidden)
            can_ovl = (
                hasattr(bufs, "moe_router_cnt")
                and hasattr(bufs, "moe_logits")
                and (plan_r.units + rt.ink_rows <= bodies_moe.MAX_ROUTER_UNITS)
            )
            if fx.const_expr(can_ovl):
                if (ctx.worker < i32(plan_r.units + rt.ink_rows)) | (
                    ctx.workers < i32(plan_r.units + rt.ink_rows)
                ):
                    iod.poll_iod_range(
                        ctx,
                        rt,
                        pages.control,
                        iod.INK_IOD_X_READY_BASE,
                        na,
                        4,
                        attnres.x_ready_tag(step, site, "post"),
                    )
            else:
                iod.poll_iod_range(
                    ctx,
                    rt,
                    pages.control,
                    iod.INK_IOD_X_READY_BASE,
                    na,
                    4,
                    attnres.x_ready_tag(step, site, "post"),
                )
        else:
            iod.poll_iod_range(
                ctx,
                rt,
                pages.control,
                iod.INK_IOD_X_READY_BASE,
                na,
                4,
                attnres.x_ready_tag(step, site, "post"),
            )
        bodies_moe.moe_router_ep(ctx, rt, pages, bufs, site=site, step=step)
    if fx.const_expr(not fuse_fp4_moe):
        fx.barrier()
        bodies_moe.run_moe_up(
            ctx,
            rt,
            pages,
            bufs,
            site=site,
            step=step,
            use_mxfp8=is_mxfp8,
            wait_route_iod=True,
        )


@flyc.jit
def _island_b_fp4(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    _island_b_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_mxfp8=False,
        fuse_fp4_moe=False,
        prefetched=prefetched,
    )


@flyc.jit
def _island_b_fp4_fused(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    _island_b_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_mxfp8=False,
        fuse_fp4_moe=True,
        prefetched=prefetched,
    )


@flyc.jit
def _island_b_fp8(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    _island_b_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_mxfp8=True,
        fuse_fp4_moe=False,
        prefetched=prefetched,
    )


@flyc.jit
def _island_c_fp4_fused(ctx, rt, pages, bufs, *, site, step):
    peer = bufs.moe_peer if rt.ink_tp > 1 else None
    fused_bufs = bufs
    if fx.const_expr((not hasattr(bufs, "moe_x8")) or (not hasattr(bufs, "moe_route"))):
        extra = {}
        if fx.const_expr(not hasattr(bufs, "moe_x8")):
            extra["moe_x8"] = rtm.Accessor(
                "moe_x8",
                rt.moe_x8,
                Scope.DEVICE,
                DType.BF16,
                writable=False,
                base=0,
                coherent=True,
            )
        if fx.const_expr(not hasattr(bufs, "moe_route")):
            extra["moe_route"] = rtm.Accessor(
                "moe_route",
                rt.moe_route,
                Scope.DEVICE,
                DType.I32,
                writable=False,
                base=0,
                coherent=True,
            )
        fused_bufs = rtm.Handles(**bufs.__dict__, **extra)
    bodies_moe.run_moe_up_down_fused_fp4(
        ctx,
        rt,
        pages,
        fused_bufs,
        site=site,
        step=step,
        peer=peer,
        codec=LineCodec(rt.ink_codec),
        wait_route_iod=True,
    )


@flyc.jit
def _island_c_fp4(ctx, rt, pages, bufs, *, site, step):
    peer = bufs.moe_peer if rt.ink_tp > 1 else None
    bodies_moe.run_moe_down(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        use_mxfp8=False,
        peer=peer,
        codec=LineCodec(rt.ink_codec),
    )


@flyc.jit
def _island_c_fp8(ctx, rt, pages, bufs, *, site, step):
    peer = bufs.moe_peer if rt.ink_tp > 1 else None
    bodies_moe.run_moe_down(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        use_mxfp8=True,
        peer=peer,
        codec=LineCodec(rt.ink_codec),
    )


# ---------------------------------------------------------------------------
# Non-IOD standalone phase bodies (use_iod_flags=False fallback)
# ---------------------------------------------------------------------------


@flyc.jit
def _ar_pre_local_l0_phase(ctx, rt, pages, bufs, *, site, step):
    _run_ar_pre(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_l0=True,
        is_global=False,
        signal_x_ready=False,
    )


@flyc.jit
def _ar_pre_global_l0_phase(ctx, rt, pages, bufs, *, site, step):
    _run_ar_pre(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_l0=True,
        is_global=True,
        signal_x_ready=False,
    )


@flyc.jit
def _ar_pre_local_phase(ctx, rt, pages, bufs, *, site, step):
    _run_ar_pre(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_l0=False,
        is_global=False,
        signal_x_ready=False,
    )


@flyc.jit
def _ar_pre_global_phase(ctx, rt, pages, bufs, *, site, step):
    _run_ar_pre(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_l0=False,
        is_global=True,
        signal_x_ready=False,
    )


@flyc.jit
def _attn_wo_phase(ctx, rt, pages, bufs, *, site, step):
    peer = bufs.attn_peer if rt.ink_tp > 1 else None
    bodies_attn.run_attn_wo(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        peer=peer,
        codec=LineCodec(rt.ink_codec),
    )


@flyc.jit
def _ar_post_phase(ctx, rt, pages, bufs, *, site, step):
    _run_ar_post(ctx, rt, pages, bufs, site=site, step=step, signal_x_ready=False)


# ---------------------------------------------------------------------------
# TapeSpec builder
# ---------------------------------------------------------------------------


def make_tape_spec(
    engine: Inkling2Engine,
    *,
    cu_lds_bytes: int = 163840,
    codec: LineCodec = LineCodec.BF16,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
) -> tuple[TapeSpec, dict]:
    """Construct and validate the full step-mode Inkling-2-Small ``TapeSpec``."""
    c = engine.config
    if engine.head_mode not in ("none", "logits"):
        raise NotImplementedError(
            f"Inkling-2 model tape currently supports head_mode='none' or 'logits', got {engine.head_mode!r}"
        )
    if engine.rows > attnres.MAX_ROWS:
        raise ValueError(
            f"Inkling-2 model tape supports rows <= {attnres.MAX_ROWS}, got {engine.rows}"
        )
    if engine.q > 1 and (c.gqa_ratio * engine.q) % 16 != 0:
        raise ValueError(
            f"Inkling-2 verify mode requires (gqa_ratio * q) % 16 == 0, got gqa={c.gqa_ratio}, q={engine.q}"
        )
    codec = LineCodec(codec)
    rows = engine.rows
    H = c.hidden_size
    use_peer = c.tp > 1
    use_iod = bool(engine.use_iod_flags and rtm.IOD_SYNC)

    if embed_vocab_local is None:
        vocab_local = (
            (c.vocab_size // c.tp)
            if (use_peer and c.vocab_size % c.tp == 0)
            else c.vocab_size
        )
    else:
        vocab_local = embed_vocab_local
    if vocab_local <= 0 or vocab_local > c.vocab_size:
        raise ValueError(
            f"embed_vocab_local ({vocab_local}) must be in [1, {c.vocab_size}]"
        )
    embed_sharded = vocab_local < c.vocab_size
    if embed_vocab_offset is None:
        vocab_off_const = -1 if use_peer else 0
    else:
        vocab_off_const = embed_vocab_offset

    # Unified attention configs (local SWA + global ragged GQA) sharing one buffer set
    has_global = any(c.is_global(i) for i in range(c.num_layers))
    local_acfg = bodies_attn.AttnConfig(
        engine=engine,
        is_global=False,
        ragged_global=False,
        signal_iod_kv_ready=use_iod
        and (
            2 * c.local_kv_heads
            + 2 * c.local_q_heads
            + -(-(c.local_q_heads * bodies_attn.D_REL) // bodies_attn.HEAD_DIM)
        )
        <= 32,
        use_iod_kv_handoff=False,
    )
    kv_iod_ok = use_iod and local_acfg.eff_signal_iod
    local_acfg = bodies_attn.AttnConfig(
        engine=engine,
        is_global=False,
        ragged_global=False,
        signal_iod_kv_ready=kv_iod_ok,
        use_iod_kv_handoff=kv_iod_ok,
    )
    global_acfg = bodies_attn.AttnConfig(
        engine=engine,
        is_global=True,
        ragged_global=True,
        signal_iod_kv_ready=kv_iod_ok,
        use_iod_kv_handoff=kv_iod_ok,
    )

    l_bufs = bodies_attn.buffers(local_acfg)
    g_bufs = bodies_attn.buffers(global_acfg)
    m_bufs = bodies_moe.moe_buffers(c, engine, out_dtype=DType.BF16)
    m_pages = bodies_moe.moe_pages(c, engine)

    # Shared device buffers (exact same Buffer object across all layer types)
    input_ids = Buffer("input_ids", DType.I32, Scope.DEVICE, rows)
    positions = l_bufs["positions"]
    kv_table = l_bufs["kv_table"]
    sconv_slot = l_bufs["sconv_slot"]
    sconv_track_slot = l_bufs.get("sconv_track_slot")
    sconv_track_r = (sconv_track_slot,) if sconv_track_slot is not None else ()
    global_work = g_bufs["global_work"]

    ar_blocks = Buffer("ar_blocks", DType.BF16, Scope.DEVICE, rows * c.num_blocks * H)
    ar_partial = Buffer("ar_partial", DType.BF16, Scope.DEVICE, rows * H)
    ar_fmb = attnres.ar_fmb_buffer()
    final_hidden = Buffer("ink_final_hidden", DType.BF16, Scope.DEVICE, rows * H)
    aux_taps_buf = (
        Buffer(
            "ink_aux_taps", DType.BF16, Scope.DEVICE, len(engine.aux_taps) * rows * H
        )
        if engine.aux_taps
        else None
    )

    x_q = l_bufs["x_q"]
    x_k = g_bufs["x_k"]
    x_v = g_bufs["x_v"]
    q_buf = l_bufs["q"]
    r_buf = l_bufs["r"]
    gate_buf = l_bufs["gate"]
    sink_buf = l_bufs["sink"]
    attn_o = l_bufs["attn_o"]
    wo_out = l_bufs["wo_out"]
    gemm_part = Buffer(
        "ink_gemm_part",
        DType.F32,
        Scope.DEVICE,
        max(l_bufs["gemm_part"].count, g_bufs["gemm_part"].count),
    )
    gemm_cnt = Buffer(
        "ink_gemm_cnt",
        DType.I32,
        Scope.DEVICE,
        max(l_bufs["gemm_cnt"].count, g_bufs["gemm_cnt"].count),
    )

    part_counts = [b["attn_part"].count for b in (l_bufs, g_bufs) if "attn_part" in b]
    ml_counts = [b["attn_ml"].count for b in (l_bufs, g_bufs) if "attn_ml" in b]
    cnt_counts = [b["attn_cnt"].count for b in (l_bufs, g_bufs) if "attn_cnt" in b]
    attn_part = (
        Buffer("ink_attn_part", DType.F32, Scope.DEVICE, max(part_counts))
        if part_counts
        else None
    )
    attn_ml = (
        Buffer("ink_attn_ml", DType.F32, Scope.DEVICE, max(ml_counts))
        if ml_counts
        else None
    )
    attn_cnt = (
        Buffer("ink_attn_cnt", DType.I32, Scope.DEVICE, max(cnt_counts))
        if cnt_counts
        else None
    )
    has_local_partials = local_acfg.eff_kv_splits > 1

    moe_x = m_bufs["moe_x"]
    moe_router_part = m_bufs["moe_router_part"]
    moe_logits = m_bufs["moe_logits"]
    moe_router_cnt = m_bufs["moe_router_cnt"]
    moe_x8 = m_bufs["moe_x8"]
    moe_route = m_bufs["moe_route"]
    moe_act8 = m_bufs["moe_act8"]
    moe_up_part = m_bufs["moe_up_part"]
    moe_up_cnt = m_bufs["moe_up_cnt"]
    moe_down_part = m_bufs["moe_down_part"]
    moe_down_cnt = m_bufs["moe_down_cnt"]
    moe_exp_cnt = m_bufs["moe_exp_cnt"]
    moe_exp_ready = m_bufs["moe_exp_ready"]
    moe_out = m_bufs["moe_out"]
    up_split_bufs = (
        (moe_up_part, moe_up_cnt)
        if bodies_moe.up_k_splits(c.hidden_size, c.local_inter_dim, rows) > 1
        else ()
    )
    down_split_bufs = (
        (moe_down_part, moe_down_cnt)
        if bodies_moe.down_k_splits(c.hidden_size, c.local_inter_dim, rows) > 1
        else ()
    )
    exp_ready_bufs = (
        ()
        if bodies_moe.use_iod_exp_ready(c.local_experts, rows, c.top_k)
        else (moe_exp_ready,)
    )

    attn_peer = None
    moe_peer = None
    if use_peer:
        exch_words = exchange_count(c, rows, codec)
        line_dw = LINE_DWORDS[codec]
        attn_peer = Buffer(
            "attn_peer",
            DType.I32,
            Scope.PEER,
            exch_words,
            layered=True,
            lines=True,
            line_dwords=line_dw,
        )
        moe_peer = Buffer(
            "moe_peer",
            DType.I32,
            Scope.PEER,
            exch_words,
            layered=True,
            lines=True,
            line_dwords=line_dw,
        )

    # Shared LDS pages
    scratch = wave_scratch_pages(WAVES)
    word = scratch.arg_idx
    ar_lds = attnres.ar_lds_page()

    _, proj_stage_chunks = bodies_attn._proj_resident(local_acfg)
    proj_stage = tiled.stage_page("ink_attn_stage", rows, proj_stage_chunks)
    min_f32_stage_bf16 = rows * bodies_attn.HEAD_DIM * 2
    if proj_stage.count < min_f32_stage_bf16:
        proj_stage = Page("ink_attn_stage", DType.BF16, min_f32_stage_bf16)
    side_lds = Page("ink_side_lds", DType.F32, rows * bodies_attn.SIDE_MAX)
    attn_lds = bodies_attn.attn_lds_page(local_acfg)

    _, wo_stage_chunks = bodies_attn._wo_resident(local_acfg)
    wo_stage = tiled.stage_page("ink_wo_stage", rows, wo_stage_chunks)
    min_wo_f32_bf16 = rows * tiled.ROWS * 2
    if wo_stage.count < min_wo_f32_bf16:
        wo_stage = Page("ink_wo_stage", DType.BF16, min_wo_f32_bf16)

    list_pages = (
        m_pages["moe_ids"],
        m_pages["moe_wts"],
        m_pages["moe_elist"],
        m_pages["moe_emask"],
        m_pages["moe_items"],
        m_pages["moe_scan"],
    )

    # Constants merged across all subsystems
    constants: dict = {
        **bodies_attn.constants(local_acfg),
        **bodies_moe.moe_constants(
            c, engine, signal_route_iod=use_iod, runtime_ep_rank=True
        ),
        "ink_attn_ragged_global": True,
        "ink_ar_slots": c.num_blocks,
        "ink_ar_block_size": c.n_layers_per_attn_res_block,
        "ink_num_layers": c.num_layers,
        "ink_eps": float(c.rms_norm_eps),
        "ink_tp": c.tp,
        "ink_codec": codec.value,
        "ink_embed_vocab_local": vocab_local,
        "ink_embed_vocab_offset": vocab_off_const,
        "ink_embed_sharded": embed_sharded,
        "ink_has_global": has_global,
        "ink_aux_tap_layers": engine.aux_taps,
        "ink_aux_tap_packed": bool(engine.aux_tap_packed),
        "ink_aux_tap_final_normed": bool(engine.aux_tap_final_normed),
    }
    if engine.head_mode == "logits":
        from . import bodies_head

        constants.update(bodies_head.head_constants(c, engine))

    # Prologue
    plan_writes = (global_work,) if has_global else ()
    plan_pages = (bodies_attn.PLAN_GLOBAL_LDS,) if has_global else ()
    if use_peer:
        # When head_mode=='none', epilogue ends with ar_final reading moe_peer.prev;
        # a single Sync.GRID on prologue breaks the loop-carried WAR/RAW seam into L0.
        prologue_sync = Sync.GRID if engine.head_mode == "none" else Sync.NONE
        prologue = LayerSpec(
            "prologue",
            (
                Phase(
                    "embed_push",
                    _prologue_tp_push,
                    pages=plan_pages,
                    reads=(input_ids, positions),
                    writes=(moe_peer, *plan_writes),
                    sync_before=prologue_sync,
                ),
            ),
        )
    else:
        prologue_sync = Sync.GRID if engine.head_mode == "none" else Sync.NONE
        prologue = LayerSpec(
            "prologue",
            (
                Phase(
                    "embed",
                    _prologue_tp1,
                    pages=(*plan_pages, _EMBED_LDS),
                    reads=(input_ids, positions),
                    writes=(ar_partial, *plan_writes),
                    sync_before=prologue_sync,
                ),
            ),
        )

    # Decoder layer builder
    schedule = make_schedule(c)
    needed_types = dict.fromkeys(name for pattern, _ in schedule for name in pattern)

    def _build_decoder_layer(name: str) -> LayerSpec:
        is_l0 = "_l0_" in name
        is_global = name.startswith("global")
        is_mxfp8 = name.endswith("_fp8")

        x_out = (x_q, x_k, x_v) if is_global else (x_q,)
        tap_w = (aux_taps_buf,) if (aux_taps_buf is not None and not is_l0) else ()
        has_p = is_global or has_local_partials
        p_writes = (attn_part, attn_ml, attn_cnt) if has_p else ()
        gwork_r = (global_work,) if is_global else ()

        if use_iod:
            # --- 3-Island IOD-flag pipeline (2 Sync.GRIDs/layer on TP>1, 3 on TP1) ---
            allow_pre_xcd = _allow_ar_pre_xcd_gram(rows, H, use_iod=use_iod)
            allow_post_xcd = _allow_ar_post_xcd_gram(rows, H, use_iod=use_iod)
            pre_xcd9 = (not (is_l0 and use_peer)) and attnres.use_xcd9_gram(
                rows=rows,
                hidden=H,
                q=engine.q,
                num_queries=3 if is_global else 1,
                with_norm=True,
                use_iod_flags=use_iod,
                allow_xcd_gram=allow_pre_xcd,
            )
            post_xcd9 = attnres.use_xcd9_gram(
                rows=rows,
                hidden=H,
                q=engine.q,
                num_queries=1,
                with_norm=True,
                use_iod_flags=use_iod,
                allow_xcd_gram=allow_post_xcd,
            )
            ia_ar_lds = () if pre_xcd9 else (ar_lds,)
            ib_ar_lds = () if post_xcd9 else (ar_lds,)
            ia_body = (
                (_island_a_global_l0 if is_global else _island_a_local_l0)
                if is_l0
                else (_island_a_global if is_global else _island_a_local)
            )
            ia_pages = (
                (CONTROL, *ia_ar_lds, proj_stage, side_lds, word, attn_lds)
                if kv_iod_ok
                else (CONTROL, *ia_ar_lds, proj_stage, side_lds, word)
            )
            ia_reads = [
                ar_blocks,
                ar_partial,
                ar_fmb,
                positions,
                kv_table,
                sconv_slot,
                *sconv_track_r,
                *gwork_r,
            ]
            if not is_l0 and not use_peer:
                ia_reads.append(moe_out)
            elif use_peer:
                ia_reads.append(moe_peer.prev)
            ia_writes = [
                ar_fmb,
                *x_out,
                q_buf,
                r_buf,
                gate_buf,
                sink_buf,
                gemm_part,
                gemm_cnt,
                *tap_w,
            ]
            if not is_l0 or use_peer:
                ia_writes.insert(0, ar_partial)
            if kv_iod_ok:
                ia_writes.extend((attn_o, *p_writes))
            # On TP>1, Island C only pushed moe_peer (Scope.PEER), and prologue pushed moe_peer
            # (with Sync.GRID separating the prior epilogue); Sync.WORKGROUP suffices unless L0 is global.
            ia_sync = (
                Sync.WORKGROUP
                if (use_peer and not (is_l0 and is_global))
                else Sync.GRID
            )

            phases: list[Phase] = [
                Phase(
                    "island_a",
                    ia_body,
                    pages=ia_pages,
                    reads=tuple(ia_reads),
                    writes=tuple(ia_writes),
                    sync_before=ia_sync,
                )
            ]
            if not kv_iod_ok:
                phases.append(
                    Phase(
                        "attend_relbias",
                        bodies_attn.attend_relbias_global
                        if is_global
                        else bodies_attn.attend_relbias_local,
                        pages=(attn_lds, word, CONTROL),
                        reads=(
                            q_buf,
                            r_buf,
                            gate_buf,
                            sink_buf,
                            positions,
                            kv_table,
                            *gwork_r,
                        ),
                        writes=(attn_o, *p_writes),
                        sync_before=Sync.GRID,
                    )
                )

            fuse_fp4_moe = (not is_mxfp8) and bodies_moe.can_fuse_fp4_moe(
                c.hidden_size, c.local_inter_dim, rows, use_iod=use_iod
            )
            ib_body = (
                _island_b_fp8
                if is_mxfp8
                else (_island_b_fp4_fused if fuse_fp4_moe else _island_b_fp4)
            )
            if fuse_fp4_moe:
                ib_pages = (
                    CONTROL,
                    wo_stage,
                    word,
                    *ib_ar_lds,
                    m_pages["moe_xs"],
                    m_pages["moe_route_lds"],
                )
            else:
                ib_pages = (
                    CONTROL,
                    wo_stage,
                    word,
                    *ib_ar_lds,
                    m_pages["moe_xs"],
                    m_pages["moe_route_lds"],
                    m_pages["moe_act_lds"],
                    *list_pages,
                )
            if fuse_fp4_moe and use_peer:
                # Fused island_b -> island_c (Sync.WORKGROUP) -> next layer's island_a (Sync.WORKGROUP):
                # attn_o and ar_* are ordered by island_b's Sync.GRID (entry) and attn_peer -> X_READY ->
                # ROUTE_READY -> moe_peer (exit), and accessed via rt.* inside island_b.
                ib_reads = [
                    sconv_slot,
                    *sconv_track_r,
                    moe_router_part,
                    moe_logits,
                    attn_peer,
                ]
                ib_writes = [
                    attn_peer,
                    gemm_part,
                    gemm_cnt,
                    moe_x,
                    moe_router_part,
                    moe_logits,
                    moe_router_cnt,
                    moe_x8,
                    moe_route,
                ]
            else:
                ib_reads = [
                    attn_o,
                    ar_blocks,
                    ar_partial,
                    ar_fmb,
                    sconv_slot,
                    *sconv_track_r,
                    moe_router_part,
                    moe_logits,
                ]
                ib_writes = [
                    gemm_part,
                    gemm_cnt,
                    ar_blocks,
                    ar_partial,
                    ar_fmb,
                    moe_x,
                    moe_router_part,
                    moe_logits,
                    moe_router_cnt,
                    moe_x8,
                    moe_route,
                ]
                if not fuse_fp4_moe:
                    ib_writes.extend((moe_act8, *up_split_bufs))
                if use_peer:
                    ib_reads.append(attn_peer)
                    ib_writes.insert(0, attn_peer)
                else:
                    ib_writes.insert(0, wo_out)

            phases.append(
                Phase(
                    "island_b",
                    ib_body,
                    pages=ib_pages,
                    reads=tuple(ib_reads),
                    writes=tuple(ib_writes),
                    sync_before=Sync.GRID,
                )
            )

            if fuse_fp4_moe:
                # Fused mt2_up -> mt2_down behind Sync.WORKGROUP (0 Sync.GRID): awaits
                # INK_IOD_ROUTE_READY_BASE internally, reads moe_x8/moe_route via rt.*, and
                # pushes moe_peer in its own phase (so PeerLines never pushes after a poll).
                ic_pages = (
                    CONTROL,
                    m_pages["moe_xs"],
                    m_pages["moe_act_lds"],
                    m_pages["moe_down_acc"],
                    *list_pages,
                )
                ic_writes = (
                    (moe_act8, moe_exp_cnt, *exp_ready_bufs, *down_split_bufs, moe_peer)
                    if use_peer
                    else (
                        moe_act8,
                        moe_exp_cnt,
                        *exp_ready_bufs,
                        *down_split_bufs,
                        moe_out,
                    )
                )
                phases.append(
                    Phase(
                        "island_c",
                        _island_c_fp4_fused,
                        pages=ic_pages,
                        reads=(),
                        writes=ic_writes,
                        sync_before=Sync.WORKGROUP,
                    )
                )
            else:
                ic_body = _island_c_fp8 if is_mxfp8 else _island_c_fp4
                ic_pages = (m_pages["moe_xs"], m_pages["moe_down_acc"], *list_pages)
                ic_writes = (
                    (moe_peer, *down_split_bufs)
                    if use_peer
                    else (moe_out, *down_split_bufs)
                )
                phases.append(
                    Phase(
                        "island_c",
                        ic_body,
                        pages=ic_pages,
                        reads=(moe_act8, moe_route),
                        writes=ic_writes,
                        sync_before=Sync.GRID,
                    )
                )

            # Alias Island A, Island B, and Island C pages separated by Sync.GRID / Sync.WORKGROUP.
            aliases = (
                (proj_stage, m_pages["moe_xs"]),
                (attn_lds, wo_stage, m_pages["moe_down_acc"]),
                (side_lds, m_pages["moe_act_lds"]),
            )
            return LayerSpec(name, tuple(phases), aliases=aliases)

        # --- Non-IOD fallback (separate Sync.GRID phases) ---
        pre_body = (
            (_ar_pre_global_l0_phase if is_global else _ar_pre_local_l0_phase)
            if is_l0
            else (_ar_pre_global_phase if is_global else _ar_pre_local_phase)
        )
        pre_reads = [ar_blocks, ar_partial, ar_fmb]
        if not is_l0:
            pre_reads.append(sconv_slot)
            pre_reads.extend(sconv_track_r)
            pre_reads.append(moe_peer.prev if use_peer else moe_out)
        elif use_peer:
            pre_reads.append(moe_peer.prev)
        pre_writes = [ar_fmb, *x_out, *tap_w]
        if not is_l0 or use_peer:
            pre_writes.insert(0, ar_partial)

        phases = [
            Phase(
                "ar_pre",
                pre_body,
                pages=(CONTROL, ar_lds),
                reads=tuple(pre_reads),
                writes=tuple(pre_writes),
                sync_before=Sync.WORKGROUP
                if (use_peer and not (is_l0 and is_global))
                else Sync.GRID,
            ),
            Phase(
                "attn_proj_prep",
                bodies_attn.attn_proj_prep_global
                if is_global
                else bodies_attn.attn_proj_prep_local,
                pages=(proj_stage, side_lds, word),
                reads=(*x_out, positions, kv_table, sconv_slot, *sconv_track_r),
                writes=(q_buf, r_buf, gate_buf, sink_buf, gemm_part, gemm_cnt),
                sync_before=Sync.GRID,
            ),
            Phase(
                "attend_relbias",
                bodies_attn.attend_relbias_global
                if is_global
                else bodies_attn.attend_relbias_local,
                pages=(attn_lds, word, CONTROL),
                reads=(q_buf, r_buf, gate_buf, sink_buf, positions, kv_table, *gwork_r),
                writes=(attn_o, *p_writes),
                sync_before=Sync.GRID,
            ),
            Phase(
                "attn_wo",
                _attn_wo_phase,
                pages=(wo_stage, word),
                reads=(attn_o,),
                writes=(attn_peer if use_peer else wo_out, gemm_part, gemm_cnt),
                sync_before=Sync.GRID,
            ),
            Phase(
                "ar_post",
                _ar_post_phase,
                pages=(CONTROL, ar_lds),
                reads=(
                    ar_blocks,
                    ar_partial,
                    ar_fmb,
                    sconv_slot,
                    *sconv_track_r,
                    attn_peer if use_peer else wo_out,
                ),
                writes=(ar_blocks, ar_partial, ar_fmb, moe_x),
                sync_before=Sync.WORKGROUP if use_peer else Sync.GRID,
            ),
            Phase(
                "moe_router_gemm",
                bodies_moe.moe_router_gemm,
                pages=(m_pages["moe_xs"], m_pages["moe_route_lds"]),
                reads=(moe_x,),
                writes=(moe_router_part, moe_logits, moe_router_cnt, moe_x8),
                sync_before=Sync.GRID,
            ),
            Phase(
                "moe_router_select_ep",
                bodies_moe.moe_router_select_ep,
                pages=(m_pages["moe_route_lds"],),
                reads=(moe_logits,),
                writes=(moe_route,),
                sync_before=Sync.GRID,
            ),
            Phase(
                "moe_up",
                bodies_moe.moe_up_mxfp8 if is_mxfp8 else bodies_moe.moe_up_mxfp4,
                pages=(m_pages["moe_xs"], m_pages["moe_act_lds"], *list_pages),
                reads=(moe_x8, moe_route),
                writes=(moe_act8, *up_split_bufs),
                sync_before=Sync.GRID,
            ),
            Phase(
                "moe_down",
                _island_c_fp8 if is_mxfp8 else _island_c_fp4,
                pages=(m_pages["moe_xs"], m_pages["moe_down_acc"], *list_pages),
                reads=(moe_act8, moe_route),
                writes=(moe_peer, *down_split_bufs)
                if use_peer
                else (moe_out, *down_split_bufs),
                sync_before=Sync.GRID,
            ),
        ]
        aliases = (
            (proj_stage, attn_lds, wo_stage, m_pages["moe_xs"]),
            (ar_lds, m_pages["moe_act_lds"], m_pages["moe_down_acc"]),
        )
        return LayerSpec(name, tuple(phases), aliases=aliases)

    layer_types = tuple(_build_decoder_layer(name) for name in needed_types)

    # Epilogue
    epi_tap_w = (aux_taps_buf,) if aux_taps_buf is not None else ()
    final_xcd9 = attnres.use_xcd9_gram(
        rows=rows,
        hidden=H,
        q=engine.q,
        num_queries=1,
        with_norm=True,
        use_iod_flags=use_iod,
    )
    epi_phases: list[Phase] = [
        Phase(
            "ar_final",
            _epilogue_ar_final,
            pages=(CONTROL,) if final_xcd9 else (CONTROL, ar_lds),
            reads=(
                ar_blocks,
                ar_partial,
                ar_fmb,
                sconv_slot,
                *sconv_track_r,
                moe_peer.prev if use_peer else moe_out,
            ),
            writes=(ar_partial, ar_fmb, final_hidden, *epi_tap_w),
            sync_before=Sync.WORKGROUP if use_peer else Sync.GRID,
        )
    ]
    if engine.head_mode == "logits":
        from . import bodies_head

        head_rows = bodies_head.effective_head_rows(c, engine)
        logits_buf = Buffer("ink_logits", DType.F32, Scope.DEVICE, rows * head_rows)
        head_pages = bodies_head.make_softcap_head_pages(rows)
        epi_phases.append(
            Phase(
                "lm_head_softcap_logits",
                bodies_head.epilogue_lm_head,
                pages=head_pages,
                reads=(final_hidden,),
                writes=(logits_buf,),
                sync_before=Sync.GRID,
            )
        )
    epilogue = LayerSpec("epilogue", tuple(epi_phases))

    spec = TapeSpec(
        name=f"inkling2_b{engine.requests}_q{engine.q}_l{c.num_layers}_tp{c.tp}_iod{int(use_iod)}_{engine.head_mode}",
        envelope=KernelEnvelope(THREADS, cu_lds_bytes, waves_per_eu=1),
        prologue=prologue,
        layer_types=layer_types,
        epilogue=epilogue,
        schedule=schedule,
        runtime_pages=(CONTROL, *scratch),
        ranks=c.tp,
    )
    spec.check()
    return spec, constants


# ---------------------------------------------------------------------------
# Compiler & step-mode session wrapper
# ---------------------------------------------------------------------------


def compile_inkling2(
    engine: Inkling2Engine,
    *,
    cu_lds_bytes: int = 163840,
    codec: LineCodec = LineCodec.BF16,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    coherent: bool = True,
):
    """Compile the whole-step Inkling-2-Small decode kernel over ``buffer_table`` + ``wtab``/``stab``."""
    keyed = (("sources", SOURCES),) + tuple(
        (k, repr(v)) for k, v in sorted(locals().items())
    )
    spec, constants = make_tape_spec(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
    )
    declared = tuple(b for b in spec.buffers if b.scope is not Scope.PEER)
    names = tuple(b.name for b in declared)
    prefetch = None
    if engine.use_iod_flags:
        prefetch = {
            _island_b_fp4: bodies_attn.preload_attn_wo_first_row,
            _island_b_fp4_fused: bodies_attn.preload_attn_wo_first_row,
            _island_b_fp8: bodies_attn.preload_attn_wo_first_row,
        }
    program = rtm.Program(
        spec,
        prefetch=prefetch,
        constants=(
            replace(engine, rank=0),
            tuple(sorted(constants.items())),
            trace_phases,
            coherent,
        ),
    )
    has_peers = bool(program.derived.peers)

    @flyc.kernel(
        name=f"inkling2_decode_{program.fingerprint}", known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        buffer_table: fx.Tensor,
        wtab: fx.Tensor,
        stab: fx.Tensor,
        sync: fx.Tensor,
        worker_map: fx.Tensor,
        mailbox: fx.Tensor,
        step_ticks: fx.Tensor,
        phase_ticks: fx.Tensor,
        peer_table: fx.Tensor,
        max_steps: fx.Int32,
        expected_workers: fx.Int32,
        timeout_ticks: fx.Int64,
        rank: fx.Int32,
    ):
        _ = keyed
        buffers = {}
        for index, buffer in enumerate(declared):
            elem = _FX_DTYPES[buffer.dtype]
            count = buffer.elements(expected_workers)
            buffers[buffer.name] = TableView(
                index, elem.ir_type, elem.width // 8, count
            )
        rt = rtm.Handles(
            max_steps=max_steps,
            rank=rank,
            sync=sync,
            mailbox=mailbox,
            timeout_ticks=timeout_ticks,
            ink_tables=EngineRt(engine, wtab=wtab, stab=stab),
            **constants,
            **buffers,
        )
        program.serve_step(
            rt,
            buffers,
            seed=_seed,
            sync=sync,
            worker_map=worker_map,
            mailbox=mailbox,
            expected_workers=expected_workers,
            timeout_ticks=timeout_ticks,
            phase_ticks=phase_ticks if trace_phases else None,
            coherent=coherent,
            peers=PeerBinding(peer_table, rank) if has_peers else None,
            table=buffer_table,
        )

    @flyc.jit
    def launch(
        buffer_table: fx.Tensor,
        wtab: fx.Tensor,
        stab: fx.Tensor,
        sync: fx.Tensor,
        worker_map: fx.Tensor,
        mailbox: fx.Tensor,
        step_ticks: fx.Tensor,
        phase_ticks: fx.Tensor,
        peer_table: fx.Tensor,
        max_steps: fx.Int32,
        expected_workers: fx.Int32,
        timeout_ticks: fx.Int64,
        rank: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            buffer_table,
            wtab,
            stab,
            sync,
            worker_map,
            mailbox,
            step_ticks,
            phase_ticks,
            peer_table,
            max_steps,
            expected_workers,
            timeout_ticks,
            rank,
            value_attrs=program.value_attrs,
        ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.program = program
    launch.buffer_names = names
    launch.trace_phases = trace_phases
    launch.execution = "step"
    return launch


@dataclass
class Inkling2Session:
    """Thin graph-stable ``StepSession`` wrapper for Inkling-2-Small (zero checkpoint loaders)."""

    engine: Inkling2Engine
    launch: object | None
    spec: TapeSpec
    session: rtm.StepSession
    buffer_table: torch.Tensor
    wtab: torch.Tensor
    stab: torch.Tensor
    bound_buffers: dict[str, torch.Tensor]
    arguments: dict
    tables: list[PointerTables] = field(default_factory=list)

    @property
    def status(self) -> rtm.ExitStatus:
        return self.session.status

    @property
    def buffers(self) -> dict[str, torch.Tensor]:
        return self.bound_buffers

    _RESET_ZERO_BUFFERS = (
        "ink_ar_fmb",
        "ink_gemm_cnt",
        "ink_attn_cnt",
        "moe_router_cnt",
        "moe_up_cnt",
        "moe_down_cnt",
        "moe_exp_cnt",
        "moe_exp_ready",
    )

    def reset(self, sequence: int = 0) -> None:
        self.session.reset(sequence)
        for name in self._RESET_ZERO_BUFFERS:
            buf = self.bound_buffers.get(name)
            if buf is not None:
                buf.zero_()

    def bind(self, tables: PointerTables) -> None:
        if tables.wtab.shape != (len(WeightKind), MAX_INDEX) or tables.stab.shape != (
            len(StateKind),
            MAX_INDEX,
        ):
            raise ValueError("pointer tables have wrong shape")
        self.wtab.copy_(tables.wtab.reshape(-1))
        self.stab.copy_(tables.stab.reshape(-1))
        self.tables = [tables]

    def rebind_buffers(self, overrides: Mapping[str, torch.Tensor]) -> None:
        declared = tuple(b for b in self.spec.buffers if b.scope is not Scope.PEER)
        for name, tensor in overrides.items():
            self.bound_buffers[name] = tensor
        ptrs = []
        for b in declared:
            t = self.bound_buffers[b.name]
            if not t.is_contiguous() or t.numel() < b.elements(self.session.grid):
                raise ValueError(
                    f"buffer {b.name!r} must be contiguous with at least {b.elements(self.session.grid)} elements"
                )
            ptrs.append(t.data_ptr())
        self.buffer_table.copy_(
            torch.tensor(ptrs, dtype=torch.int64, device=self.buffer_table.device)
        )

    def update(self, inputs: Mapping[str, torch.Tensor]) -> None:
        for name, src in inputs.items():
            if name not in self.bound_buffers:
                continue
            dst = self.bound_buffers[name]
            dst[: src.numel()].copy_(src.reshape(-1))

    def run(self, stream=None) -> None:
        if self.launch is None:
            raise RuntimeError("Inkling2Session has no compiled launch")
        self.arguments["stream"] = (
            torch.cuda.current_stream(self.buffer_table.device)
            if stream is None
            else stream
        )
        self.launch(**self.arguments)


def check_xcd9_population(
    worker_map: torch.Tensor, *, xcd_cohorts: int = attnres.XCD_COHORT_XCDS
) -> tuple[int, ...] | None:
    """Validate per-XCD CTA population recorded in ``worker_map`` for ``xcd9_gram``.

    Returns the ``xcd_cohorts``-element per-XCD count tuple once ``worker_map`` has been
    populated, or ``None`` if no launch has written ``worker_map`` yet. Raises ``RuntimeError``
    if any of the first ``xcd_cohorts`` XCDs received fewer than ``XCD_COHORT_NC`` resident CTAs.
    """
    if worker_map.numel() < 3:
        return None
    xcds = worker_map.view(-1, 3)[:, 0].detach().cpu()
    if int(xcds[0].item()) < 0:
        return None
    valid = xcds[xcds >= 0]
    if valid.numel() == 0:
        return None
    counts = tuple(int((valid == x).sum().item()) for x in range(xcd_cohorts))
    if min(counts) < attnres.XCD_COHORT_NC:
        raise RuntimeError(
            f"xcd9_gram AttnRes requires >= {attnres.XCD_COHORT_NC} resident CTAs on each of "
            f"{xcd_cohorts} XCDs, got per-XCD counts {counts}"
        )
    return counts


def _make_shared_step_session(
    spec: TapeSpec,
    shared_step: rtm.StepSession,
    *,
    grid: int,
    device: torch.device,
    trace_phases: bool,
    peers: PeerGroup | None,
) -> rtm.StepSession:
    """Build a width-specific ``StepSession`` reusing ``shared_step``'s sync/calibration without re-probing IOD."""
    rtm._check_peers(spec, peers)
    if shared_step.grid != grid or shared_step.peers is not peers:
        raise ValueError("shared_step must use the same grid and PeerGroup")
    if shared_step.sync.device != device:
        raise ValueError("shared_step must reside on the same device")
    session = object.__new__(rtm.StepSession)
    session.spec = spec
    session.grid = grid
    session.peers = peers
    session.sync = shared_step.sync
    session.worker_map = shared_step.worker_map
    session.mailbox = shared_step.mailbox
    if trace_phases:
        from ...runtime_tools import phase_trace_shape

        rows, slots = phase_trace_shape(spec)
        session.phase_ticks = torch.zeros(
            rows * slots, dtype=torch.int64, device=device
        )
    else:
        session.phase_ticks = None
    session.buffers = {
        b.name: torch.zeros(
            b.elements(grid), dtype=rtm.TORCH_DTYPES[b.dtype], device=device
        )
        for b in spec.buffers
        if b.scope is not Scope.PEER
    }
    return session


def inkling2_session(
    engine: Inkling2Engine,
    *,
    grid: int,
    cu_lds_bytes: int = 163840,
    device="cuda",
    peers: PeerGroup | None = None,
    shared_step: rtm.StepSession | None = None,
    rank: int | None = None,
    codec: LineCodec = LineCodec.BF16,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    timeout_seconds: float = 20.0,
) -> Inkling2Session:
    """Allocate a fixed-address ``Inkling2Session`` without compiling the kernel yet.

    Pass ``shared_step`` when multiple decode widths share one ``PeerGroup`` so all
    widths advance the SAME ``sync`` (``STEP_SEQUENCE`` + IOD calibration) without
    re-running IOD calibration and never reuse mailbox tags when switching batch sizes.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    spec, _ = make_tape_spec(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
    )
    uses_xcd9 = attnres.use_xcd9_gram(
        rows=engine.rows,
        hidden=engine.config.hidden_size,
        q=engine.q,
        num_queries=1,
        with_norm=True,
        use_iod_flags=bool(engine.use_iod_flags and rtm.IOD_SYNC),
    )
    req_xcds = attnres.xcd9_cohorts(engine.rows)
    req_ctas = attnres.xcd9_ctas(engine.rows)
    if uses_xcd9 and grid < req_ctas:
        raise ValueError(
            f"xcd9_gram AttnRes requires grid >= {req_ctas} across {req_xcds} XCDs, got grid={grid}"
        )
    transport_peers = None if engine.config.tp == 1 else peers
    if shared_step is not None:
        if uses_xcd9:
            check_xcd9_population(shared_step.worker_map, xcd_cohorts=req_xcds)
        session = _make_shared_step_session(
            spec,
            shared_step,
            grid=grid,
            device=device,
            trace_phases=trace_phases,
            peers=transport_peers,
        )
    else:
        session = rtm.StepSession(
            spec,
            grid=grid,
            device=device,
            trace_phases=trace_phases,
            peers=transport_peers,
        )
    declared = tuple(b for b in spec.buffers if b.scope is not Scope.PEER)
    bound = {b.name: session.buffers[b.name] for b in declared}
    buffer_table = torch.tensor(
        [bound[b.name].data_ptr() for b in declared], dtype=torch.int64, device=device
    )
    wtab = torch.zeros(len(WeightKind) * MAX_INDEX, dtype=torch.int64, device=device)
    stab = torch.zeros(len(StateKind) * MAX_INDEX, dtype=torch.int64, device=device)
    eff_rank = engine.rank if rank is None else rank
    dummy = buffer_table
    args = {
        "buffer_table": buffer_table,
        "wtab": wtab,
        "stab": stab,
        "sync": session.sync,
        "worker_map": session.worker_map,
        "mailbox": session.mailbox,
        "step_ticks": dummy,
        "phase_ticks": session.phase_ticks if trace_phases else dummy,
        "peer_table": session.peers.table if session.peers is not None else dummy,
        "max_steps": 1,
        "expected_workers": session.grid,
        "timeout_ticks": math.ceil(timeout_seconds * rtm.REALTIME_HZ),
        "rank": eff_rank,
        "grid": session.grid,
    }
    return Inkling2Session(
        engine=engine,
        launch=None,
        spec=spec,
        session=session,
        buffer_table=buffer_table,
        wtab=wtab,
        stab=stab,
        bound_buffers=bound,
        arguments=args,
    )


def prepare_inkling2(
    engine: Inkling2Engine,
    *,
    device="cuda",
    peers: PeerGroup | None = None,
    rank: int | None = None,
    grid: int | None = None,
    cu_lds_bytes: int | None = None,
    codec: LineCodec = LineCodec.BF16,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    coherent: bool = True,
    timeout_seconds: float = 20.0,
) -> Inkling2Session:
    """Build ``Inkling2Session`` and attach the compiled ``compile_inkling2`` launcher."""
    if grid is None or cu_lds_bytes is None:
        info = rtm.detect_device()
        grid = info.cu_count if grid is None else grid
        cu_lds_bytes = info.cu_lds_bytes if cu_lds_bytes is None else cu_lds_bytes
    bundle = inkling2_session(
        engine,
        grid=grid,
        cu_lds_bytes=cu_lds_bytes,
        device=device,
        peers=peers,
        rank=rank,
        codec=codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
        trace_phases=trace_phases,
        timeout_seconds=timeout_seconds,
    )
    bundle.launch = compile_inkling2(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
        trace_phases=trace_phases,
        coherent=coherent,
    )
    return bundle


__all__ = [
    "STEP_INPUT_NAMES",
    "Inkling2Session",
    "compile_inkling2",
    "inkling2_session",
    "make_schedule",
    "make_tape_spec",
    "prepare_inkling2",
]
