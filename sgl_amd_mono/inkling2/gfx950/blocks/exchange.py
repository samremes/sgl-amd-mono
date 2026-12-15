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

import flydsl.expr as fx
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from .primitives import LANES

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


def exchange_lines_per_group(batch: int) -> int:
    return -(-batch // EXCH_TOKENS)


def exchange_count(c, batch: int, codec: LineCodec = LineCodec.BF16) -> int:
    """Dwords of a ``lines`` exchange."""

    return (
        exchange_groups(c)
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

    hi, lo = values[0], values[0]
    for v in values[1:]:
        hi = (v > hi).select(v, hi)
        lo = (v < lo).select(v, lo)
    other = _lane_xor(hi, 1)
    hi = (other > hi).select(other, hi)
    other = _lane_xor(lo, 1)
    lo = (other < lo).select(other, lo)
    extremum = (hi > -lo).select(hi, lo)
    scale = (extremum * f32(-0.125)).to(fx.BFloat16).to(fx.Float32)
    inverse = (scale == f32(0.0)).select(f32(0.0), f32(1.0) / scale)
    codes = i32(0)
    for e in fx.range_constexpr(8):
        q = fly_math.roundeven(values[e] * inverse)
        q = (q < f32(-8.0)).select(f32(-8.0), (q > f32(7.0)).select(f32(7.0), q))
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


def push_line(lines, codec, line, lane, values, live, line_live=None):
    """Push lane ``lane``'s eight f32 ``values`` (token ``lane // 8`` of ``line``'s block, segment ``lane % 8``)
    in ``codec`` into every rank's copy of ``line``, then drain and publish the line from lane 0.

    Physical line capacity may exceed the codec payload (the exact embedding
    first use); only the payload is written.

    Every lane of the wave calls this in convergent control flow (the int4 groups pair lanes); a lane whose
    ``live`` is false stores no payload, and ``line_live`` (default: true) gates the flag of a wave whose line
    is past the exchange."""

    codec = LineCodec(codec)
    _check(lines, codec)
    words = lines.line_dwords
    if codec is LineCodec.BF16:
        packed = (
            fx.Vector.from_elements(list(values), dtype=fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)
        )
        lines.push(line * i32(words) + lane * i32(4), packed, 4, live=live)
    else:
        codes, scales = int4_encode(values)
        lines.push(line * i32(words) + lane, codes, 1, live=live)
        lines.push(
            line * i32(words) + i32(_INT4_SCALES) + lane // i32(4),
            scales,
            1,
            live=live & (lane % i32(4) == i32(0)),
        )
    first = lane == i32(0)
    lines.publish(line, live=first if line_live is None else line_live & first)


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
        base, t8 = line * i32(words), token % i32(EXCH_TOKENS)
        if codec is LineCodec.BF16:
            spans = [(base + t8 * i32(32) + seg * i32(4), 4)]
        else:
            spans = [
                (base + t8 * i32(8) + seg, 1),
                (base + i32(_INT4_SCALES) + t8 * i32(2) + seg // i32(4), 1),
            ]
        reads.append((line, spans))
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
