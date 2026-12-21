# SPDX-License-Identifier: Apache-2.0
"""Whole-step Inkling-2-Small model tape (`embed -> L layers -> ar_final [-> lm_head]`).

Zero checkpoint/HF/safetensors loaders live here — all weights and KV/ShortConv
state buffers are passed through ``wtab``/``stab`` (``PointerTables``) by the
host runtime or test fixture.

Step-mode execution uses ``TableView`` buffer indirection for low SGPR pressure,
RLE-compressed layer scheduling across ``local_l0`` / ``local`` / ``global`` ×
``fp4`` / ``fp8``, and a 3-Island IOD-flag pipeline
reducing 48-layer TP8/EP8 grid barriers from ~434 to **97** (2 per layer + 1 on L0).
"""

from __future__ import annotations

from dataclasses import replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import math as fm

from sgl_amd_mono.common.plan import kernel_sources

from ... import runtime_core as rtm
from ...blocks import gemv, mem, tiled
from ...blocks.exchange import (
    EXCH_COLS,
    EXCH_TOKENS,
    LINE_DWORDS,
    LineCodec,
    exchange_count,
    exchange_groups,
    exchange_groups_per_rank,
    exchange_lines_per_group,
    publish_line_rs,
    push_line,
    push_line_rs,
    reduce_and_broadcast_ag,
    two_shot_exchange_count,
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
from .engine import EngineRt, Inkling2Engine, StateKind, WeightKind
from .session import (
    Inkling2Session,
    check_xcd9_population,
    inkling2_session,
    prepare_inkling2,
)

SOURCES = kernel_sources(__name__)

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
    total_lines = exchange_groups(H) * lpg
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


def use_two_shot_exchange(
    config: Inkling2Config,
    rows: int,
    two_shot: bool | None = None,
) -> bool:
    """Return whether ``config`` + ``rows`` uses two-shot ``PeerLines`` (RS + AG)."""
    if type(rows) is not int or rows < 1:
        raise ValueError(f"rows must be a positive int, got {rows!r}")
    if two_shot is not None and type(two_shot) is not bool:
        raise ValueError(f"two_shot must be None or bool, got {two_shot!r}")
    if two_shot is False:
        return False
    groups = exchange_groups(config)
    if two_shot is True:
        if config.tp < 2 or groups % config.tp != 0:
            raise ValueError(
                f"two-shot exchange requires tp >= 2 and exchange_groups ({groups}) % tp ({config.tp}) == 0"
            )
        return True
    return config.tp >= 4 and rows >= 64 and (groups % config.tp == 0)


@flyc.jit
def _prologue_tp_two_shot(ctx, rt, pages, bufs, *, site, step):
    """TP>1 two-shot prologue: ``plan_global_splits`` + ``EMBED`` RS push + reduce/AG -> ``moe_ag_peer``."""
    rows = rt.ink_rows
    H = rt.ink_hidden
    hkv = rt.ink_attn_hkv
    vocab_local = rt.ink_embed_vocab_local
    vocab_off = rt.ink_embed_vocab_offset
    sharded = rt.ink_embed_sharded
    rs_codec = LineCodec(rt.ink_codec)
    ag_codec = LineCodec(rt.ink_ag_codec)
    gpr = rt.ink_two_shot_gpr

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

    peer = bufs.moe_rs_peer
    lpg = exchange_lines_per_group(rows)
    total_lines = exchange_groups(H) * lpg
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

    lane = ctx.tid % i32(LANES)
    stride = ctx.workers * i32(WAVES)
    for base in range(rtm.spread(ctx, WAVES), i32(total_lines), stride * i32(4)):
        for k in fx.range_constexpr(4):
            line = base + i32(k) * stride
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
            push_line_rs(
                peer,
                rs_codec,
                line,
                rows,
                lane,
                values,
                in_capture,
                line_live=in_range,
                groups_per_rank=gpr,
                publish=False,
            )
        rtm.wait_stores()
        for k in fx.range_constexpr(4):
            line = base + i32(k) * stride
            publish_line_rs(
                peer,
                rows,
                line,
                lane,
                line_live=(line < i32(total_lines)),
                groups_per_rank=gpr,
                drained=True,
            )

    reduce_and_broadcast_ag(
        ctx, bufs.moe_rs_peer, bufs.moe_ag_peer, rs_codec, ag_codec, rows, gpr
    )


# ---------------------------------------------------------------------------
# Internal AttnRes dispatch helpers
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


def _allow_ar_pre_xcd_gram(rows: int, hidden: int) -> bool:
    """Disable ``xcd4x9`` on ``ar_pre`` when ``_island_a_impl`` co-executes ``ar_pre`` on ``wid < na``
    concurrently with ``qkvrs`` or weight preloading on ``wid >= na`` (``rows <= bodies_attn.GEMV_MAX_BATCH``)."""
    return not ((rows <= bodies_attn.GEMV_MAX_BATCH) and (hidden // attnres.COLS < 256))


def _allow_ar_post_xcd_gram(rows: int) -> bool:
    """Disable ``xcd9_gram`` on ``ar_post`` if ``_island_b_impl`` co-executes ``ar_post`` on ``wid < na``
    with GEMV router/preload (``rows <= bodies_moe.GEMV_MAX_BATCH``)."""
    return not (rows <= bodies_moe.GEMV_MAX_BATCH)


def _call_attnres(
    ctx,
    rt,
    pages,
    bufs,
    *,
    site,
    step,
    ar_fmb,
    blocks_base,
    partial_base,
    delta_base,
    query_base,
    norm_base,
    out_base,
    sconv_state_base,
    sconv_w_base,
    sconv_slot_base,
    nb,
    commit_block,
    commit_slot,
    bypass,
    has_delta,
    kind: str,
    num_queries: int = 1,
    with_delta: bool = True,
    signal_x_ready: bool = False,
    out_bases=None,
    delta_peer=None,
    sc_win=None,
    sc_track=None,
    tap_args=(None, None, None, 0),
    aux_tap_post_norm: bool = False,
    allow_xcd_gram: bool = True,
    codec: LineCodec | None = None,
    peer_two_shot_gpr: int = 0,
):
    tap_base, tap_write, tap_slot, tap_total = tap_args
    eff_codec = LineCodec(rt.ink_codec) if codec is None else LineCodec(codec)
    attnres.fused_sconv_attnres_norm(
        ctx,
        rt,
        pages,
        ar_fmb,
        step,
        site,
        blocks_base,
        partial_base,
        delta_base,
        query_base,
        norm_base,
        out_base,
        sconv_state_base,
        sconv_w_base,
        sconv_slot_base,
        nb,
        commit_block,
        commit_slot,
        bypass,
        has_delta,
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        slots=rt.ink_ar_slots,
        num_queries=num_queries,
        eps=rt.ink_eps,
        kind=kind,
        with_delta=with_delta,
        with_sconv=with_delta,
        sconv_slots=rt.ink_attn_sconv_slots,
        sconv_state_f32=rt.ink_attn_sconv_state_f32,
        sconv_weight_f32=rt.ink_attn_sconv_weight_f32,
        signal_x_ready=signal_x_ready,
        sconv_time_first=rt.ink_attn_sconv_time_first,
        sconv_track_base=sc_track,
        out_bases=out_bases,
        delta_peer=delta_peer,
        codec=eff_codec,
        peer_two_shot_gpr=peer_two_shot_gpr,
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
        aux_tap_post_norm=aux_tap_post_norm,
        allow_xcd_gram=allow_xcd_gram,
    )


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
    num_queries = 3 if is_global else 1
    out_bases = (
        (_ubase(bufs.ink_x_q), _ubase(bufs.ink_x_k), _ubase(bufs.ink_x_v))
        if is_global
        else (_ubase(bufs.ink_x_q),)
    )
    use_peer = rt.ink_tp > 1
    use_two_shot = bool(use_peer and rt.ink_two_shot)
    in_peer = (
        (bufs.moe_ag_peer_prev if use_two_shot else bufs.moe_peer_prev)
        if use_peer
        else None
    )
    ag_codec = LineCodec(rt.ink_ag_codec if use_two_shot else rt.ink_codec)
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0

    if fx.const_expr(is_l0 and use_peer):
        attnres.embed_peer_norm_l0(
            ctx,
            rt,
            pages,
            bufs.ink_ar_fmb,
            step,
            site,
            in_peer,
            _u64(ink_engine.weight(rt, WeightKind.EMBED_NORM, 0)),
            _u64(ink_engine.weight(rt, WeightKind.INPUT_NORM, 0)),
            _ubase(bufs.ar_partial),
            out_bases,
            rows=rt.ink_rows,
            hidden=rt.ink_hidden,
            num_queries=num_queries,
            eps=rt.ink_eps,
            signal_x_ready=signal_x_ready,
            codec=ag_codec,
            peer_two_shot_gpr=gpr,
        )
        return

    layer = mem.readfirstlane(fx.Int32(site.position))
    slots, bs = rt.ink_ar_slots, rt.ink_ar_block_size
    with_delta = not is_l0
    prev_idx = i32(0) if is_l0 else fx.max(layer - i32(1), i32(0))
    _call_attnres(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        ar_fmb=bufs.ink_ar_fmb,
        blocks_base=_ubase(bufs.ar_blocks),
        partial_base=_ubase(bufs.ar_partial),
        delta_base=_ubase(bufs.moe_out)
        if (with_delta and not use_peer)
        else fx.Int64(0),
        query_base=fx.Int64(0)
        if is_l0
        else _u64(ink_engine.weight(rt, WeightKind.AR_PRE_QUERY, layer)),
        norm_base=_u64(ink_engine.weight(rt, WeightKind.INPUT_NORM, layer)),
        out_base=_ubase(bufs.ink_x_q),
        sconv_state_base=_u64(ink_engine.state(rt, StateKind.MLP_SCONV_STATE, prev_idx))
        if with_delta
        else fx.Int64(0),
        sconv_w_base=_u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, prev_idx))
        if with_delta
        else fx.Int64(0),
        sconv_slot_base=_ubase(bufs.ink_sconv_slot) if with_delta else fx.Int64(0),
        nb=i32(0) if is_l0 else fx.min((layer + i32(bs - 1)) // i32(bs), i32(slots)),
        commit_block=i32(0) != i32(0),
        commit_slot=i32(0),
        bypass=(i32(1) != i32(0)) if is_l0 else (i32(0) != i32(0)),
        has_delta=(i32(0) != i32(0)) if is_l0 else (i32(1) != i32(0)),
        kind="pre",
        num_queries=num_queries,
        with_delta=with_delta,
        signal_x_ready=signal_x_ready,
        out_bases=out_bases,
        delta_peer=in_peer if (with_delta and use_peer) else None,
        sc_win=_u64(ink_engine.state(rt, StateKind.MLP_SCONV_WINDOW, prev_idx))
        if (with_delta and rt.ink_attn_q > 1)
        else None,
        sc_track=_ubase(bufs.ink_sconv_track_slot)
        if (with_delta and rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None,
        tap_args=_tap_args(rt, bufs, site) if with_delta else (None, None, None, 0),
        allow_xcd_gram=allow_xcd_gram,
        codec=ag_codec,
        peer_two_shot_gpr=gpr,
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
    use_peer = rt.ink_tp > 1
    use_two_shot = bool(use_peer and rt.ink_two_shot)
    in_peer = (
        (bufs.attn_ag_peer if use_two_shot else bufs.attn_peer) if use_peer else None
    )
    ag_codec = LineCodec(rt.ink_ag_codec if use_two_shot else rt.ink_codec)
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
    slots, bs = rt.ink_ar_slots, rt.ink_ar_block_size
    layer = mem.readfirstlane(fx.Int32(site.position))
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
    _call_attnres(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        ar_fmb=ar_fmb,
        blocks_base=_ubase(bufs.ar_blocks)
        if hasattr(bufs, "ar_blocks")
        else _u64(mem.base_i64(rt.ar_blocks)),
        partial_base=_ubase(bufs.ar_partial)
        if hasattr(bufs, "ar_partial")
        else _u64(mem.base_i64(rt.ar_partial)),
        delta_base=fx.Int64(0) if use_peer else _ubase(bufs.ink_wo_out),
        query_base=_u64(ink_engine.weight(rt, WeightKind.AR_POST_QUERY, layer)),
        norm_base=_u64(ink_engine.weight(rt, WeightKind.POST_ATTN_NORM, layer)),
        out_base=_ubase(bufs.moe_x),
        sconv_state_base=_u64(ink_engine.state(rt, StateKind.ATTN_SCONV_STATE, layer)),
        sconv_w_base=_u64(ink_engine.weight(rt, WeightKind.ATTN_SCONV_W, layer)),
        sconv_slot_base=_ubase(bufs.ink_sconv_slot),
        nb=fx.min((layer // i32(bs)) + i32(1), i32(slots)),
        commit_block=(layer % i32(bs)) == i32(0),
        commit_slot=fx.min(layer // i32(bs), i32(slots - 1)),
        bypass=i32(0) != i32(0),
        has_delta=i32(1) != i32(0),
        kind="post",
        signal_x_ready=signal_x_ready,
        delta_peer=in_peer,
        sc_win=_u64(ink_engine.state(rt, StateKind.ATTN_SCONV_WINDOW, layer))
        if rt.ink_attn_q > 1
        else None,
        sc_track=_ubase(bufs.ink_sconv_track_slot)
        if (rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None,
        allow_xcd_gram=allow_xcd_gram,
        codec=ag_codec,
        peer_two_shot_gpr=gpr,
    )


@flyc.jit
def _epilogue_ar_final(ctx, rt, pages, bufs, *, site, step):
    """Epilogue: prev layer's ``mlp_sconv`` + residual add + ``FINAL_AR_QUERY`` + ``FINAL_NORM`` -> ``ink_final_hidden``."""
    use_peer = rt.ink_tp > 1
    use_two_shot = bool(use_peer and rt.ink_two_shot)
    in_peer = (
        (bufs.moe_ag_peer_prev if use_two_shot else bufs.moe_peer_prev)
        if use_peer
        else None
    )
    ag_codec = LineCodec(rt.ink_ag_codec if use_two_shot else rt.ink_codec)
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
    slots, bs, num_layers = rt.ink_ar_slots, rt.ink_ar_block_size, rt.ink_num_layers
    last_idx = i32(num_layers - 1)
    _call_attnres(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        ar_fmb=bufs.ink_ar_fmb,
        blocks_base=_ubase(bufs.ar_blocks),
        partial_base=_ubase(bufs.ar_partial),
        delta_base=fx.Int64(0) if use_peer else _ubase(bufs.moe_out),
        query_base=_u64(ink_engine.weight(rt, WeightKind.FINAL_AR_QUERY, 0)),
        norm_base=_u64(ink_engine.weight(rt, WeightKind.FINAL_NORM, 0)),
        out_base=_ubase(bufs.ink_final_hidden),
        sconv_state_base=_u64(
            ink_engine.state(rt, StateKind.MLP_SCONV_STATE, last_idx)
        ),
        sconv_w_base=_u64(ink_engine.weight(rt, WeightKind.MLP_SCONV_W, last_idx)),
        sconv_slot_base=_ubase(bufs.ink_sconv_slot),
        nb=i32(min((num_layers + bs - 1) // bs, slots)),
        commit_block=i32(0) != i32(0),
        commit_slot=i32(0),
        bypass=i32(0) != i32(0),
        has_delta=i32(1) != i32(0),
        kind="final",
        delta_peer=in_peer,
        sc_win=_u64(ink_engine.state(rt, StateKind.MLP_SCONV_WINDOW, last_idx))
        if rt.ink_attn_q > 1
        else None,
        sc_track=_ubase(bufs.ink_sconv_track_slot)
        if (rt.ink_attn_sconv_track and rt.ink_attn_q == 1)
        else None,
        tap_args=_tap_args(rt, bufs, site),
        aux_tap_post_norm=rt.ink_aux_tap_final_normed,
        codec=ag_codec,
        peer_two_shot_gpr=gpr,
    )


# ---------------------------------------------------------------------------
# 3-Island IOD-flag fused phase bodies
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
    allow_pre_xcd = _allow_ar_pre_xcd_gram(rt.ink_rows, rt.ink_hidden)
    na = attnres.x_ready_count(
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        q=rt.ink_attn_q,
        num_queries=3 if is_global else 1,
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
    allow_post_xcd = _allow_ar_post_xcd_gram(rt.ink_rows)
    post_xcd9 = attnres.use_xcd9_gram(
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        q=rt.ink_attn_q,
        num_queries=1,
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
            k_max = (
                1
                if rt.ink_rows <= attnres.ROW_BLOCK
                else min(
                    attnres.XCD_MAX_COHORTS_PER_XCD,
                    -(-(rt.ink_rows // attnres.xcd9_cohorts(rt.ink_rows)) // 4),
                )
            )
            ar_post_active = (
                mem.readfirstlane(fx.Int32(ctx.xcd_id))
                < i32(attnres.xcd9_cohorts(rt.ink_rows))
            ) & (
                mem.readfirstlane(fx.Int32(ctx.xcd_rank))
                < i32(attnres.XCD_COHORT_NC * k_max)
            )
        else:
            g_max = (
                1
                if rt.ink_rows <= attnres.ROW_BLOCK
                else min(
                    -(-rt.ink_rows // attnres.ROW_BLOCK),
                    attnres.MAX_SPATIAL_CTAS // na,
                )
            )
            ar_post_active = mem.readfirstlane(fx.Int32(ctx.xcd_worker)) < i32(
                na * g_max
            )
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
        and rt.ink_signal_route_iod
        and (na + router_active <= bodies_moe.MAX_ROUTER_UNITS)
    )
    use_router_preload = (
        (rt.ink_rows <= bodies_moe.GEMV_MAX_BATCH)
        and (na < router_active)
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
            m_blocks = (
                -(-rt.ink_rows // bodies_moe.WIDE_BATCH_TILE)
                if rt.ink_rows > bodies_moe.WIDE_BATCH_TILE
                else 1
            )
            non_ovl_ctas = max(m_blocks * plan_r.units, rt.ink_rows)
            can_ovl = (
                (rt.ink_rows <= bodies_moe.WIDE_BATCH_TILE)
                and hasattr(bufs, "moe_router_cnt")
                and hasattr(bufs, "moe_logits")
                and (plan_r.units + rt.ink_rows <= bodies_moe.MAX_ROUTER_UNITS)
            )
            if fx.const_expr(can_ovl):
                active_router_ctas = (
                    ctx.workers >= i32(plan_r.units + rt.ink_rows)
                ).select(i32(plan_r.units + rt.ink_rows), i32(non_ovl_ctas))
            else:
                active_router_ctas = i32(non_ovl_ctas)
            if ctx.worker < active_router_ctas:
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
def _wo_rs_push(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    rs_codec = LineCodec(rt.ink_codec)
    gpr = rt.ink_two_shot_gpr
    rows = rt.ink_rows
    H = rt.ink_hidden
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
    if fx.const_expr(rows <= bodies_attn.GEMV_MAX_BATCH):
        bodies_attn.run_attn_wo(
            ctx,
            rt,
            pages,
            wo_bufs,
            site=site,
            step=step,
            peer=None,
            signal_iod=True,
            prefetched=prefetched,
        )
        wo_groups = H // tiled.ROWS
        iod.poll_iod_range(
            ctx,
            rt,
            pages.control,
            iod.INK_IOD_EXP_DONE_BASE,
            wo_groups,
            1,
            iod.iod_step_pos_tag(step, site, sub_id=3),
        )
        lpg = exchange_lines_per_group(rows)
        total_lines = exchange_groups(H) * lpg
        lane = ctx.tid % i32(LANES)
        stride = ctx.workers * i32(WAVES)
        for base in range(rtm.spread(ctx, WAVES), i32(total_lines), stride * i32(4)):
            for k in fx.range_constexpr(4):
                line = base + i32(k) * stride
                in_range = line < i32(total_lines)
                safe_line = in_range.select(line, i32(0))
                tok = (safe_line % i32(lpg)) * i32(EXCH_TOKENS) + lane // i32(8)
                in_capture = in_range & (tok < i32(rows))
                safe_tok = in_capture.select(tok, i32(0))
                col = (safe_line // i32(lpg)) * i32(EXCH_COLS) + (lane % i32(8)) * i32(
                    8
                )
                loaded = bufs.ink_wo_out.vload(safe_tok * i32(H) + col, 8)
                vals = [in_capture.select(loaded[e], f32(0.0)) for e in range(8)]
                push_line_rs(
                    bufs.attn_rs_peer,
                    rs_codec,
                    line,
                    rows,
                    lane,
                    vals,
                    in_capture,
                    line_live=in_range,
                    groups_per_rank=gpr,
                    publish=False,
                )
            rtm.wait_stores()
            for k in fx.range_constexpr(4):
                line = base + i32(k) * stride
                publish_line_rs(
                    bufs.attn_rs_peer,
                    rows,
                    line,
                    lane,
                    line_live=(line < i32(total_lines)),
                    groups_per_rank=gpr,
                    drained=True,
                )
        return
    bodies_attn.run_attn_wo(
        ctx,
        rt,
        pages,
        wo_bufs,
        site=site,
        step=step,
        peer=bufs.attn_rs_peer,
        codec=rs_codec,
        prefetched=prefetched,
        two_shot_gpr=gpr,
    )


@flyc.jit
def _wo_reduce_ag(ctx, rt, pages, bufs, *, site, step):
    reduce_and_broadcast_ag(
        ctx,
        bufs.attn_rs_peer,
        bufs.attn_ag_peer,
        LineCodec(rt.ink_codec),
        LineCodec(rt.ink_ag_codec),
        rt.ink_rows,
        rt.ink_two_shot_gpr,
    )


@flyc.jit
def _island_b_post_impl(
    ctx, rt, pages, bufs, *, site, step, is_mxfp8: bool, fuse_fp4_moe: bool = False
):
    allow_post_xcd = _allow_ar_post_xcd_gram(rt.ink_rows)
    post_xcd9 = attnres.use_xcd9_gram(
        rows=rt.ink_rows,
        hidden=rt.ink_hidden,
        q=rt.ink_attn_q,
        num_queries=1,
        allow_xcd_gram=allow_post_xcd,
    )
    na = (
        attnres.xcd9_ctas(rt.ink_rows) if post_xcd9 else (rt.ink_hidden // attnres.COLS)
    )
    router_active = -(-rt.ink_experts // WAVES)
    can_disjoint_router = (
        (rt.ink_rows <= bodies_moe.GEMV_MAX_BATCH)
        and rt.ink_signal_route_iod
        and (na + router_active <= bodies_moe.MAX_ROUTER_UNITS)
    )
    use_router_preload = (
        (rt.ink_rows <= bodies_moe.GEMV_MAX_BATCH)
        and (na < router_active)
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
            plan_r = bodies_moe.router_plan(rt.ink_experts, rt.ink_hidden)
            m_blocks = (
                -(-rt.ink_rows // bodies_moe.WIDE_BATCH_TILE)
                if rt.ink_rows > bodies_moe.WIDE_BATCH_TILE
                else 1
            )
            non_ovl_ctas = max(m_blocks * plan_r.units, rt.ink_rows)
            can_ovl = (
                (rt.ink_rows <= bodies_moe.WIDE_BATCH_TILE)
                and hasattr(bufs, "moe_router_cnt")
                and hasattr(bufs, "moe_logits")
                and (plan_r.units + rt.ink_rows <= bodies_moe.MAX_ROUTER_UNITS)
            )
            if fx.const_expr(can_ovl):
                active_router_ctas = (
                    ctx.workers >= i32(plan_r.units + rt.ink_rows)
                ).select(i32(plan_r.units + rt.ink_rows), i32(non_ovl_ctas))
            else:
                active_router_ctas = i32(non_ovl_ctas)
            if ctx.worker < active_router_ctas:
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
def _island_b_post_fp4(ctx, rt, pages, bufs, *, site, step):
    _island_b_post_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_mxfp8=False, fuse_fp4_moe=False
    )


@flyc.jit
def _island_b_post_fp4_fused(ctx, rt, pages, bufs, *, site, step):
    _island_b_post_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_mxfp8=False, fuse_fp4_moe=True
    )


@flyc.jit
def _island_b_post_fp8(ctx, rt, pages, bufs, *, site, step):
    _island_b_post_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_mxfp8=True, fuse_fp4_moe=False
    )


@flyc.jit
def _island_b_post_fp8_fused(ctx, rt, pages, bufs, *, site, step):
    _island_b_post_impl(
        ctx, rt, pages, bufs, site=site, step=step, is_mxfp8=True, fuse_fp4_moe=True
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
def _island_b_fp8_fused(ctx, rt, pages, bufs, *, site, step, prefetched=None):
    _island_b_impl(
        ctx,
        rt,
        pages,
        bufs,
        site=site,
        step=step,
        is_mxfp8=True,
        fuse_fp4_moe=True,
        prefetched=prefetched,
    )


@flyc.jit
def _island_c_fp4_fused(ctx, rt, pages, bufs, *, site, step):
    use_two_shot = bool(rt.ink_tp > 1 and rt.ink_two_shot)
    peer = (
        (bufs.moe_rs_peer if use_two_shot else bufs.moe_peer) if rt.ink_tp > 1 else None
    )
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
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
        two_shot_gpr=gpr,
    )


@flyc.jit
def _island_c_fp8_fused(ctx, rt, pages, bufs, *, site, step):
    use_two_shot = bool(rt.ink_tp > 1 and rt.ink_two_shot)
    peer = (
        (bufs.moe_rs_peer if use_two_shot else bufs.moe_peer) if rt.ink_tp > 1 else None
    )
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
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
    bodies_moe.run_moe_up_down_fused_fp8(
        ctx,
        rt,
        pages,
        fused_bufs,
        site=site,
        step=step,
        peer=peer,
        codec=LineCodec(rt.ink_codec),
        wait_route_iod=True,
        two_shot_gpr=gpr,
    )


@flyc.jit
def _island_c_fp4(ctx, rt, pages, bufs, *, site, step):
    use_two_shot = bool(rt.ink_tp > 1 and rt.ink_two_shot)
    peer = (
        (bufs.moe_rs_peer if use_two_shot else bufs.moe_peer) if rt.ink_tp > 1 else None
    )
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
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
        two_shot_gpr=gpr,
    )


@flyc.jit
def _island_c_fp8(ctx, rt, pages, bufs, *, site, step):
    use_two_shot = bool(rt.ink_tp > 1 and rt.ink_two_shot)
    peer = (
        (bufs.moe_rs_peer if use_two_shot else bufs.moe_peer) if rt.ink_tp > 1 else None
    )
    gpr = rt.ink_two_shot_gpr if use_two_shot else 0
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
        two_shot_gpr=gpr,
    )


@flyc.jit
def _moe_reduce_ag(ctx, rt, pages, bufs, *, site, step):
    reduce_and_broadcast_ag(
        ctx,
        bufs.moe_rs_peer,
        bufs.moe_ag_peer,
        LineCodec(rt.ink_codec),
        LineCodec(rt.ink_ag_codec),
        rt.ink_rows,
        rt.ink_two_shot_gpr,
    )


# ---------------------------------------------------------------------------
# TapeSpec builder
# ---------------------------------------------------------------------------


def make_tape_spec(
    engine: Inkling2Engine,
    *,
    cu_lds_bytes: int = 163840,
    codec: LineCodec = LineCodec.BF16,
    ag_codec: LineCodec | None = None,
    two_shot: bool | None = None,
    peer_capacity_rows: int | None = None,
    peer_codec: LineCodec | None = None,
    peer_ag_codec: LineCodec | None = None,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
) -> tuple[TapeSpec, dict]:
    """Construct and validate the full step-mode Inkling-2-Small ``TapeSpec``."""
    if not rtm.IOD_SYNC:
        raise RuntimeError("Inkling-2 tape requires IOD_SYNC")
    c = engine.config
    if engine.head_mode not in ("none", "logits"):
        raise NotImplementedError(
            f"Inkling-2 model tape currently supports head_mode='none' or 'logits', got {engine.head_mode!r}"
        )
    if engine.rows > attnres.MAX_ROWS:
        raise ValueError(
            f"Inkling-2 model tape supports rows <= {attnres.MAX_ROWS}, got {engine.rows}"
        )
    if (
        engine.q > 1
        and engine.q not in (4, 6, 8)
        and (c.gqa_ratio * engine.q) % 16 != 0
    ):
        raise ValueError(
            f"Inkling-2 verify mode requires q in (4, 6, 8) or (gqa_ratio * q) % 16 == 0, "
            f"got gqa={c.gqa_ratio}, q={engine.q}"
        )
    if peer_capacity_rows is not None and (
        type(peer_capacity_rows) is not int or peer_capacity_rows < 1
    ):
        raise ValueError(
            f"peer_capacity_rows must be a positive int, got {peer_capacity_rows!r}"
        )
    codec = LineCodec(codec)
    eff_ag_codec = codec if ag_codec is None else LineCodec(ag_codec)
    eff_peer_codec = codec if peer_codec is None else LineCodec(peer_codec)
    if peer_ag_codec is not None:
        eff_peer_ag_codec = LineCodec(peer_ag_codec)
    elif peer_codec is not None:
        eff_peer_ag_codec = eff_peer_codec
    else:
        eff_peer_ag_codec = eff_ag_codec
    if LINE_DWORDS[eff_peer_codec] < LINE_DWORDS[codec]:
        raise ValueError(
            f"peer_codec ({eff_peer_codec.value}, {LINE_DWORDS[eff_peer_codec]} dwords/line) is smaller than "
            f"codec ({codec.value}, {LINE_DWORDS[codec]} dwords/line)"
        )
    if LINE_DWORDS[eff_peer_ag_codec] < LINE_DWORDS[eff_ag_codec]:
        raise ValueError(
            f"peer_ag_codec ({eff_peer_ag_codec.value}, {LINE_DWORDS[eff_peer_ag_codec]} dwords/line) is smaller than "
            f"ag_codec ({eff_ag_codec.value}, {LINE_DWORDS[eff_ag_codec]} dwords/line)"
        )
    rows = engine.rows
    H = c.hidden_size
    use_peer = c.tp > 1
    use_two_shot = use_two_shot_exchange(c, rows, two_shot=two_shot)
    gpr = exchange_groups_per_rank(c, c.tp) if use_two_shot else 0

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
    r_groups = -(-(c.local_q_heads * bodies_attn.D_REL) // bodies_attn.HEAD_DIM)
    kv_iod_ok = (2 * c.local_kv_heads + 2 * c.local_q_heads + r_groups) <= 32
    local_acfg = bodies_attn.AttnConfig(
        engine=engine,
        is_global=False,
        signal_iod_kv_ready=kv_iod_ok,
        use_iod_kv_handoff=kv_iod_ok,
    )
    global_acfg = bodies_attn.AttnConfig(
        engine=engine,
        is_global=True,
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
    flag_counts = [b["attn_flags"].count for b in (l_bufs, g_bufs) if "attn_flags" in b]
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
    attn_flags = (
        Buffer("ink_attn_flags", DType.I32, Scope.DEVICE, max(flag_counts))
        if flag_counts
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
    moe_down_part = m_bufs["moe_down_part"]
    moe_down_cnt = m_bufs["moe_down_cnt"]
    moe_exp_cnt = m_bufs["moe_exp_cnt"]
    moe_exp_ready = m_bufs["moe_exp_ready"]
    moe_out = m_bufs["moe_out"]
    down_split_bufs = (
        (moe_down_part, moe_down_cnt)
        if (
            rows > bodies_moe.WIDE_BATCH_TILE
            or bodies_moe.down_k_splits(c.hidden_size, c.local_inter_dim, rows) > 1
        )
        else ()
    )
    exp_ready_bufs = (
        ()
        if bodies_moe.use_iod_exp_ready(c.local_experts, rows, c.top_k)
        else (moe_exp_ready,)
    )

    attn_peer = None
    moe_peer = None
    attn_rs_peer = None
    attn_ag_peer = None
    moe_rs_peer = None
    moe_ag_peer = None
    if use_peer:
        cap_rows = (
            max(rows, peer_capacity_rows) if peer_capacity_rows is not None else rows
        )
        if use_two_shot:
            rs_words = two_shot_exchange_count(c, cap_rows, c.tp, eff_peer_codec)
            ag_words = two_shot_exchange_count(c, cap_rows, c.tp, eff_peer_ag_codec)
            rs_dw = LINE_DWORDS[eff_peer_codec]
            ag_dw = LINE_DWORDS[eff_peer_ag_codec]
            attn_rs_peer = Buffer(
                "attn_rs_peer",
                DType.I32,
                Scope.PEER,
                rs_words,
                layered=True,
                lines=True,
                line_dwords=rs_dw,
            )
            attn_ag_peer = Buffer(
                "attn_ag_peer",
                DType.I32,
                Scope.PEER,
                ag_words,
                layered=True,
                lines=True,
                line_dwords=ag_dw,
            )
            moe_rs_peer = Buffer(
                "moe_rs_peer",
                DType.I32,
                Scope.PEER,
                rs_words,
                layered=True,
                lines=True,
                line_dwords=rs_dw,
            )
            moe_ag_peer = Buffer(
                "moe_ag_peer",
                DType.I32,
                Scope.PEER,
                ag_words,
                layered=True,
                lines=True,
                line_dwords=ag_dw,
            )
        else:
            exch_words = exchange_count(c, cap_rows, eff_peer_codec)
            line_dw = LINE_DWORDS[eff_peer_codec]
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

    proj_stage = bodies_attn.proj_stage_page(local_acfg)
    side_lds = bodies_attn.side_lds_page(local_acfg)
    attn_lds = bodies_attn.attn_lds_page(local_acfg)
    wo_stage = bodies_attn.wo_stage_page(local_acfg)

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
            c, engine, signal_route_iod=True, runtime_ep_rank=True
        ),
        "ink_ar_slots": c.num_blocks,
        "ink_ar_block_size": c.n_layers_per_attn_res_block,
        "ink_num_layers": c.num_layers,
        "ink_eps": float(c.rms_norm_eps),
        "ink_tp": c.tp,
        "ink_codec": codec.value,
        "ink_ag_codec": eff_ag_codec.value,
        "ink_two_shot": use_two_shot,
        "ink_two_shot_gpr": gpr,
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
    # When head_mode=='none', epilogue ends with ar_final reading moe[_ag]_peer.prev;
    # a single Sync.GRID on prologue breaks the loop-carried WAR/RAW seam into L0.
    prologue_sync = Sync.GRID if engine.head_mode == "none" else Sync.NONE
    if use_peer and use_two_shot:
        prologue = LayerSpec(
            "prologue",
            (
                Phase(
                    "embed_push",
                    _prologue_tp_two_shot,
                    pages=plan_pages,
                    reads=(input_ids, positions),
                    writes=(moe_rs_peer, moe_ag_peer, *plan_writes),
                    sync_before=prologue_sync,
                ),
            ),
        )
    elif use_peer:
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
        p_writes = (
            (
                attn_part,
                attn_ml,
                attn_cnt,
                *((attn_flags,) if attn_flags is not None else ()),
            )
            if has_p
            else ()
        )
        gwork_r = (global_work,) if is_global else ()

        # 3-Island IOD-flag pipeline (2 Sync.GRIDs/layer on TP>1, 3 on TP1)
        allow_pre_xcd = _allow_ar_pre_xcd_gram(rows, H)
        allow_post_xcd = _allow_ar_post_xcd_gram(rows)
        pre_xcd9 = (not (is_l0 and use_peer)) and attnres.use_xcd9_gram(
            rows=rows,
            hidden=H,
            q=engine.q,
            num_queries=3 if is_global else 1,
            allow_xcd_gram=allow_pre_xcd,
        )
        post_xcd9 = attnres.use_xcd9_gram(
            rows=rows,
            hidden=H,
            q=engine.q,
            num_queries=1,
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
            ia_reads.append(moe_ag_peer.prev if use_two_shot else moe_peer.prev)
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
        # On TP>1, Island C only pushed moe_peer / moe_ag_peer (Scope.PEER), and prologue pushed it
        # (with Sync.GRID separating the prior epilogue); Sync.WORKGROUP suffices unless L0 is global.
        ia_sync = (
            Sync.WORKGROUP if (use_peer and not (is_l0 and is_global)) else Sync.GRID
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
            c.hidden_size, c.local_inter_dim, rows
        )
        fuse_fp8_moe = is_mxfp8 and bodies_moe.can_fuse_fp8_moe(
            c.hidden_size, c.local_inter_dim, rows
        )
        fuse_moe = fuse_fp4_moe or fuse_fp8_moe
        if use_peer and use_two_shot:
            wo_gemv_writes = (wo_out,) if rows <= bodies_attn.GEMV_MAX_BATCH else ()
            phases.append(
                Phase(
                    "wo_rs_push",
                    _wo_rs_push,
                    pages=(CONTROL, wo_stage, word),
                    reads=() if fuse_moe else (attn_o,),
                    writes=(attn_rs_peer, gemm_part, gemm_cnt, *wo_gemv_writes),
                    sync_before=Sync.GRID,
                )
            )
            phases.append(
                Phase(
                    "wo_reduce_ag",
                    _wo_reduce_ag,
                    pages=(),
                    reads=(attn_rs_peer,),
                    writes=(attn_ag_peer,),
                    sync_before=Sync.NONE,
                )
            )
            ib_post_body = (
                (_island_b_post_fp8_fused if fuse_fp8_moe else _island_b_post_fp8)
                if is_mxfp8
                else (_island_b_post_fp4_fused if fuse_fp4_moe else _island_b_post_fp4)
            )
            if fuse_moe:
                ib_post_pages = (
                    CONTROL,
                    word,
                    *ib_ar_lds,
                    m_pages["moe_xs"],
                    m_pages["moe_route_lds"],
                )
                ib_post_reads = (
                    sconv_slot,
                    *sconv_track_r,
                    moe_router_part,
                    moe_logits,
                    attn_ag_peer,
                )
                ib_post_writes = (
                    moe_x,
                    moe_router_part,
                    moe_logits,
                    moe_router_cnt,
                    moe_x8,
                    moe_route,
                )
            else:
                ib_post_pages = (
                    CONTROL,
                    word,
                    *ib_ar_lds,
                    m_pages["moe_xs"],
                    m_pages["moe_route_lds"],
                    m_pages["moe_act_lds"],
                    *list_pages,
                )
                ib_post_reads = (
                    ar_blocks,
                    ar_partial,
                    ar_fmb,
                    sconv_slot,
                    *sconv_track_r,
                    moe_router_part,
                    moe_logits,
                    attn_ag_peer,
                )
                ib_post_writes = (
                    ar_blocks,
                    ar_partial,
                    ar_fmb,
                    moe_x,
                    moe_router_part,
                    moe_logits,
                    moe_router_cnt,
                    moe_x8,
                    moe_route,
                    moe_act8,
                )
            phases.append(
                Phase(
                    "island_b_post",
                    ib_post_body,
                    pages=ib_post_pages,
                    reads=ib_post_reads,
                    writes=ib_post_writes,
                    sync_before=Sync.WORKGROUP,
                )
            )
        else:
            ib_body = (
                (_island_b_fp8_fused if fuse_fp8_moe else _island_b_fp8)
                if is_mxfp8
                else (_island_b_fp4_fused if fuse_fp4_moe else _island_b_fp4)
            )
            if fuse_moe:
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
            if fuse_moe and use_peer:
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
                if not fuse_moe:
                    ib_writes.append(moe_act8)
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

        out_moe_peer = moe_rs_peer if use_two_shot else moe_peer
        if fuse_moe:
            # Fused mt2_up -> mt2_down behind Sync.WORKGROUP (0 Sync.GRID): awaits
            # INK_IOD_ROUTE_READY_BASE internally, reads moe_x8/moe_route via rt.*, and
            # pushes moe_peer in its own phase (so PeerLines never pushes after a poll).
            ic_body = _island_c_fp8_fused if fuse_fp8_moe else _island_c_fp4_fused
            ic_pages = (
                CONTROL,
                m_pages["moe_xs"],
                m_pages["moe_act_lds"],
                m_pages["moe_down_acc"],
                *list_pages,
            )
            ic_writes = (
                (moe_act8, moe_exp_cnt, *exp_ready_bufs, *down_split_bufs, out_moe_peer)
                if use_peer
                else (moe_act8, moe_exp_cnt, *exp_ready_bufs, *down_split_bufs, moe_out)
            )
            phases.append(
                Phase(
                    "island_c",
                    ic_body,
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
                (out_moe_peer, *down_split_bufs)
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
        if use_peer and use_two_shot:
            phases.append(
                Phase(
                    "moe_reduce_ag",
                    _moe_reduce_ag,
                    pages=(),
                    reads=(moe_rs_peer,),
                    writes=(moe_ag_peer,),
                    sync_before=Sync.NONE,
                )
            )

        # Alias Island A, Island B, and Island C pages separated by Sync.GRID / Sync.WORKGROUP.
        aliases = (
            (proj_stage, m_pages["moe_xs"]),
            (attn_lds, wo_stage, m_pages["moe_down_acc"]),
            (side_lds, m_pages["moe_act_lds"]),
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
                (moe_ag_peer.prev if use_two_shot else moe_peer.prev)
                if use_peer
                else moe_out,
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
        name=f"inkling2_b{engine.requests}_q{engine.q}_l{c.num_layers}_tp{c.tp}_{engine.head_mode}",
        envelope=KernelEnvelope(THREADS, cu_lds_bytes, waves_per_eu=1),
        prologue=prologue,
        layer_types=layer_types,
        epilogue=epilogue,
        schedule=schedule,
        runtime_pages=(CONTROL, *scratch),
        metadata={
            "codec": codec.value,
            "ag_codec": eff_ag_codec.value,
            "peer_codec": eff_peer_codec.value,
            "peer_ag_codec": eff_peer_ag_codec.value,
            "two_shot": use_two_shot,
        },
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
    ag_codec: LineCodec | None = None,
    two_shot: bool | None = None,
    peer_capacity_rows: int | None = None,
    peer_codec: LineCodec | None = None,
    peer_ag_codec: LineCodec | None = None,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    coherent: bool = True,
    stop_on_timeout: bool = False,
):
    """Compile the whole-step Inkling-2-Small decode kernel over ``buffer_table`` + ``wtab``/``stab``."""
    keyed = (("sources", SOURCES),) + tuple(
        (k, repr(v)) for k, v in sorted(locals().items())
    )
    spec, constants = make_tape_spec(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        ag_codec=ag_codec,
        two_shot=two_shot,
        peer_capacity_rows=peer_capacity_rows,
        peer_codec=peer_codec,
        peer_ag_codec=peer_ag_codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
    )
    declared = tuple(b for b in spec.buffers if b.scope is not Scope.PEER)
    names = tuple(b.name for b in declared)
    prefetch = {
        _island_b_fp4: bodies_attn.preload_attn_wo_first_row,
        _island_b_fp4_fused: bodies_attn.preload_attn_wo_first_row,
        _island_b_fp8: bodies_attn.preload_attn_wo_first_row,
        _island_b_fp8_fused: bodies_attn.preload_attn_wo_first_row,
        _wo_rs_push: bodies_attn.preload_attn_wo_first_row,
    }
    program = rtm.Program(
        spec,
        prefetch=prefetch,
        constants=(
            replace(engine, rank=0),
            tuple(sorted(constants.items())),
            trace_phases,
            coherent,
            stop_on_timeout,
        ),
        stop_on_timeout=stop_on_timeout,
    )
    has_peers = bool(program.derived.peers)

    @flyc.kernel(
        name=f"inkling2_decode_{program.fingerprint}{'_stop' if stop_on_timeout else ''}",
        known_block_size=[THREADS, 1, 1],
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
            timeout_ticks=rtm.grid_timeout_ticks(timeout_ticks),
            stop_on_timeout=stop_on_timeout,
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


__all__ = [
    "STEP_INPUT_NAMES",
    "Inkling2Session",
    "check_xcd9_population",
    "compile_inkling2",
    "inkling2_session",
    "make_schedule",
    "make_tape_spec",
    "prepare_inkling2",
    "use_two_shot_exchange",
]
