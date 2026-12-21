# SPDX-License-Identifier: Apache-2.0
"""Layout, codecs and the element protocol of the tensor-parallel exchanges (``Buffer(lines=True)``).

A rank's ``attn_y`` or ``moe_y`` partial (``[batch, hidden]``, f32 sums in the producer) is stored in lines,
ordered by (column group, token block): group ``g`` is columns ``64 g .. 64 g + 63``, the unit of the output
GEMM, and a line holds eight tokens of one group.  Lane ``l`` of the wave that writes a line holds token
``l // 8`` of the block, segment ``l % 8`` (columns ``8 (l % 8) .. + 7`` of the group).  The line's ``LineCodec``:

* ``bf16`` (exact): 256 dwords (1 KiB).  A lane's eight columns are four packed bf16 pairs, one 16-byte store
  at dword ``32 t + 4 s`` (token ``t`` of the line, segment ``s``).
* ``int4``: 80 dwords (320 B).  QuickReduce's INT4 codec with a bf16 group scale: a group is 16 columns (the
  lane pair ``l``, ``l ^ 1``), ``scale = bf16(extremum / -8)`` where the extremum is the group's value of
  larger magnitude, sign kept (the larger of max and -min; on a tie, the min), and a value's code is
  ``roundeven(x * (1 / scale))`` clamped to ``[-8, 7]`` (zero codes under a zero scale), stored with an offset
  of 8.  A lane's eight codes are one dword at ``8 t + s``, value ``e`` in bits ``4 e ..``; the token's four
  group scales are two dwords at ``64 + 2 t`` (groups 0 and 1, then 2 and 3, the lower group in the low half).

Readers sum the ranks' decoded copies, their own included, in rank order in f32 and round the sum to bf16, so
every rank holds the same bits.  A reader that wants a token's eight columns polls the flag of its line, then
loads the line's 16 bytes (bf16) or its code and scale dwords (int4); ``peer_sums`` polls once for many such pieces
and issues all their loads before it decodes any.
"""

from __future__ import annotations

from enum import Enum

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from ..runtime_core import WorkerWord, wait_stores
from . import mem
from .primitives import LANES, WAVES

EXCH_COLS = 64
"""Columns of one exchange group: a unit of the output GEMM (64 weight rows) produces one group."""
EXCH_TOKENS = 8
"""Tokens of one exchange line: a token's 64 columns are eight lanes of eight columns."""
INT4_GROUP = 16
"""Columns under one scale of an ``int4`` line: a lane pair."""


class LineCodec(str, Enum):
    """Payload format of the tiled tape's exchange lines (``make_tape_spec(allreduce=...)``).

    Measured int4 against bf16 lines (TP2 MXFP4, full shape, 128-token prompt, 8 ABBA rounds of the median device
    step, paired mean and standard error; ``docs/multi-gpu.md``): B16 +0.73 ± 0.10 %, B32 -0.96 ± 0.05 %,
    B64 -1.41 ± 0.07 %, B128 -3.03 ± 0.04 % (8192-token prompt: -2.81 ± 0.10 %)."""

    BF16 = "bf16"
    INT4 = "int4"


LINE_DWORDS = {LineCodec.BF16: 256, LineCodec.INT4: 80}
"""Payload dwords of a line (one flag each): eight tokens' 64 columns."""
_INT4_SCALES = 64
"""Dword of an ``int4`` line where the scales start, after the 64 code dwords."""


def i32(value) -> fx.Int32:
    return fx.Int32(value)


def f32(value) -> fx.Float32:
    return fx.Float32(value)


def exchange_groups(hidden_size: int | object) -> int:
    """Number of column groups for a size or an object with ``hidden_size``."""
    hidden_size = (
        hidden_size if isinstance(hidden_size, int) else hidden_size.hidden_size
    )
    if hidden_size % EXCH_COLS:
        raise ValueError(f"hidden size {hidden_size} is not a multiple of {EXCH_COLS}")
    return hidden_size // EXCH_COLS


def exchange_groups_per_rank(hidden_size: int | object, tp: int) -> int:
    """Number of 64-column exchange groups owned by each rank in two-shot reduce-scatter + all-gather."""
    if type(tp) is not int or tp < 1:
        raise ValueError(f"tp must be a positive integer, got {tp!r}")
    groups = exchange_groups(hidden_size)
    if groups % tp:
        raise ValueError(f"exchange groups ({groups}) must be divisible by tp ({tp})")
    return groups // tp


def exchange_lines_per_group(batch: int) -> int:
    return -(-batch // EXCH_TOKENS)


def exchange_count(c, batch: int, codec: LineCodec = LineCodec.BF16) -> int:
    """Dwords of a ``lines`` exchange."""

    return (
        exchange_groups(c)
        * exchange_lines_per_group(batch)
        * LINE_DWORDS[LineCodec(codec)]
    )


def two_shot_exchange_count(
    c, batch: int, tp: int, codec: LineCodec = LineCodec.BF16
) -> int:
    """Dwords per rank row of a two-shot (reduce-scatter or all-gather) ``lines`` exchange."""

    return (
        exchange_groups_per_rank(c, tp)
        * exchange_lines_per_group(batch)
        * LINE_DWORDS[LineCodec(codec)]
    )


def exchange_line(batch: int, group, token):
    """Line of ``token``'s columns of ``group``."""

    return group * i32(exchange_lines_per_group(batch)) + token // i32(EXCH_TOKENS)


def _check(lines, codec: LineCodec) -> None:
    if lines.line_dwords < LINE_DWORDS[codec]:
        raise ValueError(
            f"{lines.name!r} has {lines.line_dwords}-dword lines, codec {codec.value} needs {LINE_DWORDS[codec]}"
        )


def _check_two_shot_lines(lines, batch: int, groups_per_rank: int) -> int:
    if type(batch) is not int or batch < 1:
        raise ValueError(f"batch must be a positive integer, got {batch!r}")
    if type(groups_per_rank) is not int or groups_per_rank < 1:
        raise ValueError(
            f"groups_per_rank must be a positive integer, got {groups_per_rank!r}"
        )
    lpg = exchange_lines_per_group(batch)
    need_words = groups_per_rank * lpg * lines.line_dwords
    if need_words > lines.count:
        raise ValueError(
            f"two-shot buffer {lines.name!r} count ({lines.count}) is smaller than "
            f"groups_per_rank * lpg * line_dwords ({need_words})"
        )
    return lpg


def _lane_xor(value, mask: int):
    """``value`` of lane ``lane ^ mask`` (1 or 2) of a 32-bit Numeric, by a quad-permute DPP move."""

    bits = value.bitcast(fx.Int32).ir_value()
    moved = fx.rocdl.update_dpp(
        T.i32, bits, bits, {1: 0xB1, 2: 0x4E}[mask], 0xF, 0xF, False
    )
    return fx.Int32(moved).bitcast(type(value))


def int4_encode(values):
    """A lane's eight f32 ``values`` (segment ``lane % 8`` of its token) as one dword of 4-bit codes under its
    group's scale, and the dword of the bf16 scales of its group and of lane ``lane ^ 2``'s (meaningful on the
    lanes with ``lane % 4 == 0``, which store it).  Every lane of the wave must execute this: the group extremum
    and the scales cross lanes."""

    values = [f32(v) for v in values]
    hi, lo = values[0], values[0]
    for v in values[1:]:
        hi = fx.max(v, hi)
        lo = fx.min(v, lo)
    hi = fx.max(_lane_xor(hi, 1), hi)
    lo = fx.min(_lane_xor(lo, 1), lo)
    extremum = (hi > -lo).select(hi, lo)
    scale = (extremum * f32(-0.125)).to(fx.BFloat16).to(fx.Float32)
    inverse = (scale == f32(0.0)).select(f32(0.0), f32(1.0) / scale)
    codes = i32(0)
    for e in fx.range_constexpr(8):
        q = fly_math.roundeven(values[e] * inverse)
        q = fx.min(fx.max(q, f32(-8.0)), f32(7.0))
        codes = codes | ((fx.Int32(q) + i32(8)) << i32(4 * e))
    bits = (scale.bitcast(fx.Int32) >> i32(16)) & i32(0xFFFF)
    return codes, bits | (_lane_xor(bits, 2) << i32(16))


def int4_decode(codes, scales, seg):
    """The eight f32 of segment ``seg`` from its code dword and its token's scale dword ``seg // 4``."""

    scale = ((scales >> ((seg // i32(2) % i32(2)) * i32(16))) << i32(16)).bitcast(
        fx.Float32
    )
    return [
        fx.Float32(((codes >> i32(4 * e)) & i32(15)) - i32(8)) * scale for e in range(8)
    ]


def _encode_line_payload(codec: LineCodec, values):
    if codec is LineCodec.BF16:
        return (
            fx.Vector.from_elements(list(values), dtype=fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)
        )
    return int4_encode(values)


def _push_line_payload(
    lines, line, words: int, lane, codec: LineCodec, payload, live_eff
) -> None:
    if codec is LineCodec.BF16:
        lines.push(line * i32(words) + lane * i32(4), payload, 4, live=live_eff)
    else:
        codes, scales = payload
        lines.push(line * i32(words) + lane, codes, 1, live=live_eff)
        lines.push(
            line * i32(words) + i32(_INT4_SCALES) + lane // i32(4),
            scales,
            1,
            live=live_eff & (lane % i32(4) == i32(0)),
        )


def _push_line_to_payload(
    lines, dst, local_line, words: int, lane, codec: LineCodec, payload, live_eff
) -> None:
    if codec is LineCodec.BF16:
        lines.push_to(
            dst, local_line * i32(words) + lane * i32(4), payload, 4, live=live_eff
        )
    else:
        codes, scales = payload
        lines.push_to(dst, local_line * i32(words) + lane, codes, 1, live=live_eff)
        lines.push_to(
            dst,
            local_line * i32(words) + i32(_INT4_SCALES) + lane // i32(4),
            scales,
            1,
            live=live_eff & (lane % i32(4) == i32(0)),
        )


def publish_line(lines, line, lane, line_live=None, *, drained: bool = False) -> None:
    """Publish flag ``line`` across every rank (with ``drained=True`` when stores are already drained)."""

    first = lane == i32(0)
    lines.publish(
        line, live=first if line_live is None else line_live & first, drained=drained
    )


def push_line(
    lines,
    codec,
    line,
    lane,
    values,
    live,
    line_live=None,
    *,
    publish: bool = True,
    drained: bool = False,
):
    """Push lane ``lane``'s eight f32 ``values`` (token ``lane // 8`` of ``line``'s block, segment ``lane % 8``)
    in ``codec`` into every rank's copy of ``line``, then drain and publish the line from lane 0.

    Physical line capacity may exceed the codec payload (the exact embedding
    first use); only the payload is written.

    Every lane of the wave calls this in convergent control flow (the int4 groups pair lanes); a lane whose
    ``live`` is false stores no payload, and ``line_live`` (default: true) gates both payload stores and
    the flag of a wave whose line is past the exchange."""

    codec = LineCodec(codec)
    _check(lines, codec)
    live_eff = live if line_live is None else (live & line_live)
    payload = _encode_line_payload(codec, values)
    _push_line_payload(lines, line, lines.line_dwords, lane, codec, payload, live_eff)
    if publish:
        publish_line(lines, line, lane, line_live=line_live, drained=drained)


def _rs_target(lines, lpg: int, line, line_live):
    ranks = lines._peers.ranks
    safe_line = line if line_live is None else line_live.select(line, i32(0))
    group = safe_line // i32(lpg)
    block = safe_line % i32(lpg)
    if ranks == 1:
        return i32(0), group * i32(lpg) + block
    return group % i32(ranks), (group // i32(ranks)) * i32(lpg) + block


def publish_line_rs(
    lines,
    batch: int,
    line,
    lane,
    line_live=None,
    *,
    groups_per_rank: int,
    drained: bool = False,
) -> None:
    """Publish Stage-1 RS flag for global ``line`` to its interleaved owning rank."""

    lpg = _check_two_shot_lines(lines, batch, groups_per_rank)
    dst, local_line = _rs_target(lines, lpg, line, line_live)
    first = lane == i32(0)
    lines.publish_to(
        dst,
        local_line,
        live=first if line_live is None else line_live & first,
        drained=drained,
    )


def push_line_rs(
    lines,
    codec,
    line,
    batch: int,
    lane,
    values,
    live,
    line_live=None,
    *,
    groups_per_rank: int,
    publish: bool = True,
    drained: bool = False,
):
    """Stage 1 of two-shot ``PeerLines`` (Reduce-Scatter): unicast global ``line`` to interleaved owning rank
    ``dst = group % ranks`` at compact ``local_line = (group // ranks) * lpg + block``."""

    codec = LineCodec(codec)
    _check(lines, codec)
    lpg = _check_two_shot_lines(lines, batch, groups_per_rank)
    dst, local_line = _rs_target(lines, lpg, line, line_live)
    live_eff = live if line_live is None else (live & line_live)
    payload = _encode_line_payload(codec, values)
    _push_line_to_payload(
        lines, dst, local_line, lines.line_dwords, lane, codec, payload, live_eff
    )
    if publish:
        first = lane == i32(0)
        lines.publish_to(
            dst,
            local_line,
            live=first if line_live is None else line_live & first,
            drained=drained,
        )


def _split_ag_targets(ranks: int, r0, wave, ok):
    targets = []
    for step_r in range(0, ranks, WAVES):
        step_off = i32(step_r) + wave
        if ranks & (ranks - 1) == 0:
            dst = (r0 + step_off) & i32(ranks - 1)
        else:
            dst = (r0 + step_off) % i32(ranks)
        ok_step = ok if (ranks % WAVES == 0) else (ok & (step_off < i32(ranks)))
        targets.append((dst, ok_step))
    return targets


@flyc.jit
def reduce_and_broadcast_ag(
    ctx,
    rs_lines,
    ag_lines,
    rs_codec,
    ag_codec,
    batch: int,
    groups_per_rank: int,
):
    """Stage 2 of two-shot ``PeerLines``: owning rank waits on all ranks' Stage-1 partials for its
    ``groups_per_rank`` owned groups, sums in FP32 in rank order, and broadcasts into ``ag_lines``."""

    rs_codec = LineCodec(rs_codec)
    ag_codec = LineCodec(ag_codec)
    _check(rs_lines, rs_codec)
    _check(ag_lines, ag_codec)
    lpg = _check_two_shot_lines(rs_lines, batch, groups_per_rank)
    _check_two_shot_lines(ag_lines, batch, groups_per_rank)
    ranks = rs_lines._peers.ranks
    rs_words = rs_lines.line_dwords
    ag_words = ag_lines.line_dwords
    num_local_lines = groups_per_rank * lpg
    tid = ctx.tid
    wave = mem.readfirstlane(tid // i32(LANES))
    lane = tid % i32(LANES)
    t8, seg = lane // i32(EXCH_TOKENS), lane % i32(EXCH_TOKENS)
    worker_slot = getattr(ctx, "xcd_worker", ctx.worker)
    split_ag = (num_local_lines < 256) and (ranks >= WAVES)
    start_line = worker_slot if split_ag else (wave * ctx.workers + worker_slot)
    stride_lines = ctx.workers if split_ag else (ctx.workers * i32(WAVES))

    for local_line in range(start_line, i32(num_local_lines), stride_lines):
        token = (local_line % i32(lpg)) * i32(EXCH_TOKENS) + t8
        live = token < i32(batch)
        gates = rs_lines.wait([local_line])[0]
        stop_on_timeout = bool(getattr(rs_lines._peers, "stop_on_timeout", False))
        ok = (
            (i32(1) == i32(1))
            if fx.const_expr(stop_on_timeout)
            else (
                mem.readfirstlane(rs_lines._peers.words[WorkerWord.ABORTED]) == i32(0)
            )
        )
        base = local_line * i32(rs_words)
        if fx.const_expr(rs_codec is LineCodec.BF16):
            loaded = [
                rs_lines.load(src, base + lane * i32(4), gates[src], 4)
                for src in range(ranks)
            ]
            parts = [fx.Vector(q).bitcast(fx.BFloat16).to(fx.Float32) for q in loaded]
            acc = [parts[0][e] for e in range(8)]
            for src in fx.range_constexpr(1, ranks):
                for e in fx.range_constexpr(8):
                    acc[e] = acc[e] + parts[src][e]
        else:
            loaded = [
                (
                    rs_lines.load(src, base + lane, gates[src], 1),
                    rs_lines.load(
                        src, base + i32(_INT4_SCALES) + lane // i32(4), gates[src], 1
                    ),
                )
                for src in range(ranks)
            ]
            parts = [int4_decode(c, s, seg) for c, s in loaded]
            acc = list(parts[0])
            for src in fx.range_constexpr(1, ranks):
                acc = [acc[e] + parts[src][e] for e in range(8)]
        if fx.const_expr(split_ag):
            payload = _encode_line_payload(ag_codec, acc)
            r0 = mem.readfirstlane(fx.Int32(ag_lines._peers.rank))
            targets = _split_ag_targets(ranks, r0, wave, ok)
            for dst, ok_step in targets:
                _push_line_to_payload(
                    ag_lines,
                    dst,
                    local_line,
                    ag_words,
                    lane,
                    ag_codec,
                    payload,
                    live & ok_step,
                )
            wait_stores()
            first = lane == i32(0)
            for dst, ok_step in targets:
                ag_lines.publish_to(dst, local_line, live=first & ok_step, drained=True)
        else:
            push_line(
                ag_lines, ag_codec, local_line, lane, acc, live & ok, line_live=ok
            )


def _piece_spans(codec: LineCodec, line, words: int, token, seg):
    base, t8 = line * i32(words), token % i32(EXCH_TOKENS)
    if codec is LineCodec.BF16:
        return [(base + t8 * i32(32) + seg * i32(4), 4)]
    return [
        (base + t8 * i32(8) + seg, 1),
        (base + i32(_INT4_SCALES) + t8 * i32(2) + seg // i32(4), 1),
    ]


def peer_sums(lines, codec, batch: int, pieces):
    """For each ``(token, col)`` of ``pieces`` (``col`` a multiple of 8), a function that returns ``token``'s eight
    columns ``col .. col + 7`` of every rank's copy, decoded, added in rank order in f32 and rounded to bf16 (as a
    vector of eight f32).  One poll covers every piece's line and every piece's payload is loaded before this
    returns (``PeerLines.fetch``); the functions decode, so call each where its sum is used.  The lanes need not be
    convergent."""

    codec = LineCodec(codec)
    _check(lines, codec)
    words = lines.line_dwords
    reads, segs = [], []
    for token, col in pieces:
        group, seg = col // i32(EXCH_COLS), col % i32(EXCH_COLS) // i32(8)
        line = exchange_line(batch, group, token)
        reads.append((line, _piece_spans(codec, line, words, token, seg)))
        segs.append(seg)
    loaded = lines.fetch(reads)

    def total(per_rank, seg):
        if codec is LineCodec.BF16:
            parts = [
                fx.Vector(quad).bitcast(fx.BFloat16).to(fx.Float32)
                for (quad,) in per_rank
            ]
            parts = [[part[e] for e in range(8)] for part in parts]
        else:
            parts = [int4_decode(codes, scales, seg) for codes, scales in per_rank]
        out = parts[0]
        for part in parts[1:]:
            out = [out[e] + part[e] for e in range(8)]
        return (
            fx.Vector.from_elements(out, dtype=fx.Float32)
            .to(fx.BFloat16)
            .to(fx.Float32)
        )

    return [
        lambda per_rank=per_rank, seg=seg: total(per_rank, seg)
        for per_rank, seg in zip(loaded, segs)
    ]


def peer_load_ag(lines, codec, batch: int, pieces, *, groups_per_rank: int):
    """Stage 3 of two-shot ``PeerLines``: for each ``(token, col)`` of ``pieces`` (``col`` a multiple of 8),
    a function returning ``token``'s eight columns loaded from the single owning rank in ``lines`` (decoded and
    rounded to bf16 as a vector of eight f32).  One poll covers every piece's ``(owner, line)``."""

    codec = LineCodec(codec)
    _check(lines, codec)
    lpg = _check_two_shot_lines(lines, batch, groups_per_rank)
    words = lines.line_dwords
    ranks = lines._peers.ranks
    reads, segs = [], []
    for token, col in pieces:
        group = col // i32(EXCH_COLS)
        seg = col % i32(EXCH_COLS) // i32(8)
        src = 0 if ranks == 1 else group % i32(ranks)
        local_line = (group if ranks == 1 else group // i32(ranks)) * i32(
            lpg
        ) + token // i32(EXCH_TOKENS)
        reads.append(
            (src, local_line, _piece_spans(codec, local_line, words, token, seg))
        )
        segs.append(seg)
    loaded = lines.fetch_from(reads)

    def decode(per_src, seg):
        if codec is LineCodec.BF16:
            (quad,) = per_src
            return fx.Vector(quad).bitcast(fx.BFloat16).to(fx.Float32)
        codes, scales = per_src
        return (
            fx.Vector.from_elements(int4_decode(codes, scales, seg), dtype=fx.Float32)
            .to(fx.BFloat16)
            .to(fx.Float32)
        )

    return [
        lambda item=item, seg=seg: decode(item, seg) for item, seg in zip(loaded, segs)
    ]


BF16_HIGH = -65536
"""``0xFFFF0000`` as an i32: the high half of a packed bf16 pair of an element exchange."""


def bf16_round(x):
    """``x`` rounded to bf16 (nearest even), as f32."""

    return fx.Float32(x).to(fx.BFloat16).to(fx.Float32)


def y_pack(lo, hi):
    """The dword of two f32 partials rounded to bf16 (to nearest even), ``lo`` in the low half."""

    return (bf16_round(hi).bitcast(fx.Int32) & i32(BF16_HIGH)) | (
        (bf16_round(lo).bitcast(fx.Int32) >> i32(16)) & i32(0xFFFF)
    )


def y_unpack(word, high):
    """The f32 of one bf16 half of a packed dword (``high`` a traced or static bool)."""

    lo, hi = (
        (word << i32(16)).bitcast(fx.Float32),
        (word & i32(BF16_HIGH)).bitcast(fx.Float32),
    )
    if isinstance(high, bool):
        return hi if high else lo
    return high.select(hi, lo)


def push_y(exchange, index, value, live):
    """Element ``index`` of this rank's f32 partial into the sublayer exchange: a tagged pair, or in a lines
    exchange half a bf16 dword, the even lane of each lane pair (elements ``index``, ``index + 1``) storing it.
    Every thread calls it in convergent control flow, lane ``l`` of a wave on element ``index_0 + l``."""

    if exchange.lines:
        other = fx.Float32(fx.shuffle_xor(fx.Float32(value), i32(1), i32(LANES)))
        even = (index % i32(2)) == i32(0)
        exchange.push(index // i32(2), y_pack(value, other), 1, live=live & even)
    else:
        exchange.push(index, value.bitcast(fx.Int32), live=live)


def publish_y(ctx, exchange, index, live, drained=False):
    """After a wave's ``push_y`` of the consecutive elements of one line from its lane 0's ``index`` (a packed
    bf16 lines exchange, two elements a dword): that line's flag, from lane 0. Nothing for tagged pairs, whose
    tag is the element's. ``drained`` as ``PeerLines.publish``'s."""

    if exchange.lines:
        line = index // i32(exchange.line_dwords * 2)
        exchange.publish(
            line, live=live & (ctx.tid % i32(LANES) == i32(0)), drained=drained
        )
