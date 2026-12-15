# SPDX-License-Identifier: Apache-2.0
"""MX activations on the scaled matrix instruction (gfx950): MXFP4 below, MXFP8 (vLLM's rule) from ``mxfp8_code``.

A 32-value group of an activation is stored as sixteen bytes of e2m1 codes (low nibble first) and
one E8M0 scale code, the group's RCEIL scale: ``ceil_pow2(amax / 6)``, clamped to codes
1 ... 253.  ``mfma_f4`` multiplies two 16 x 128 operands of such groups: a lane holds row
(or token) ``lane % 16`` and the 32 K values of block ``lane / 16``, with that block's scale code
in the low byte of a 32-bit register.  ``x4`` buffers hold the codes as ``Int32`` words and the
scale codes as one ``Int32`` each.

The host oracle is ``quant.mx_fake_quant``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from .primitives import LANES, f32, i32

GROUP = 32
"""Values per scale."""

MAX_E2M1 = 6.0
CODE_MIN, CODE_MAX = 1, 253


def scale_code(amax):
    """The E8M0 code of a group whose largest magnitude is ``amax`` (f32): the exponent of
    ``amax / 6`` rounded up to a power of two, clamped to 1 ... 253."""

    bits = (amax / f32(MAX_E2M1)).bitcast(fx.Int32)
    code = ((bits >> i32(23)) & i32(0xFF)) + ((bits & i32(0x7FFFFF)) != i32(0)).select(
        i32(1), i32(0)
    )
    return fx.min(fx.max(code, i32(CODE_MIN)), i32(CODE_MAX))


def scale_value(code):
    """``2 ** (code - 127)`` as f32."""

    return (code << i32(23)).bitcast(fx.Float32)


def _pack_f32(word, a, b, scale, byte: int):
    """Two f32 over ``scale`` rounded to e2m1 (nearest even, saturating) into byte ``byte`` of ``word``."""

    return fx.Int32(
        fx.rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32, word.ir_value(), a.ir_value(), b.ir_value(), scale.ir_value(), byte
        )
    )


def _pack_bf16(word, pair, scale, byte: int):
    """Two bf16 (the 32-bit ``pair``) over ``scale`` into byte ``byte`` of ``word``."""

    v = fx.Vector.from_elements([pair], fx.Int32).bitcast(fx.BFloat16)
    return fx.Int32(
        fx.rocdl.cvt_scalef32_pk_fp4_bf16(
            T.i32, word.ir_value(), v.ir_value(), scale.ir_value(), byte
        )
    )


def pack_f32(values, scale):
    """Four f32 over ``scale`` as two e2m1 bytes in the low half of an ``Int32``."""

    word = _pack_f32(i32(0), values[0], values[1], scale, 0)
    return _pack_f32(word, values[2], values[3], scale, 1)


def quant_bf16_group(pairs, code):
    """The sixteen bf16 pairs (``Int32``) of a 32-value group as four ``Int32`` words of e2m1 codes."""

    scale = scale_value(code)
    words = []
    for w in range(4):
        word = i32(0)
        for j in range(4):
            word = _pack_bf16(word, pairs[4 * w + j], scale, j)
        words.append(word)
    return words


def quant_bf16_vecs(vecs):
    """Four 8-bf16 vectors (one 32-value group) as a 4-``Int32`` e2m1 vector and its E8M0 ``code``."""

    pairs, amax = [], f32(0.0)
    for raw in vecs:
        values = fx.Vector(raw).to(fx.Float32)
        for e in fx.range_constexpr(8):
            magnitude = fly_math.absf(values[e])
            amax = (magnitude > amax).select(magnitude, amax)
        words = fx.Vector(raw).bitcast(fx.Int32)
        pairs.extend(words[w] for w in range(4))
    code = scale_code(amax)
    return fx.Vector.from_elements(quant_bf16_group(pairs, code), dtype=fx.Int32), code


def quant_lanes_bf16(raw_i32x4):
    """Four adjacent lanes holding four 8-bf16 vectors (``Int32x4``) of a 32-value group -> ``(word, code)``."""

    values = fx.Vector(raw_i32x4).bitcast(fx.BFloat16).to(fx.Float32)
    amax = f32(0.0)
    for e in fx.range_constexpr(8):
        magnitude = fly_math.absf(values[e])
        amax = (magnitude > amax).select(magnitude, amax)
    for lanes in (1, 2):
        other = fx.shuffle_xor(amax, i32(lanes), i32(LANES))
        amax = (other > amax).select(other, amax)
    code = scale_code(amax)
    scale = scale_value(code)
    word = i32(0)
    for j in range(4):
        word = _pack_bf16(word, raw_i32x4[j], scale, j)
    return word, code


def _quant_store_group(src, x4, x4s, row, col, cols: int, unit):
    vecs = [
        src.vload(row * i32(cols) + col + i32(8 * m), 8, widen=False)
        for m in range(GROUP // 8)
    ]
    words, code = quant_bf16_vecs(vecs)
    x4.vstore(unit * i32(4), words, 4)
    x4s.store(unit, code)


@flyc.jit
def quantize_rows(tid, slot, slots, rows: int, cols: int, src, x4, x4s, live_rows=None):
    """Wave-striped BF16 row quantizer writing ``[rows, cols // 8]`` e2m1 words to ``x4`` and E8M0 codes to ``x4s``."""

    groups = cols // GROUP
    total = rows * groups
    lane = tid % i32(LANES)
    for run in range(slot, i32(-(-total // LANES)), slots):
        unit = run * i32(LANES) + lane
        if fx.const_expr(total % LANES):
            unit = (unit < i32(total)).select(unit, i32(total - 1))
        row = unit // i32(groups)
        col = (unit % i32(groups)) * i32(GROUP)
        if fx.const_expr(live_rows is None):
            _quant_store_group(src, x4, x4s, row, col, cols, unit)
        else:
            if row < live_rows:
                _quant_store_group(src, x4, x4s, row, col, cols, unit)


def requant_group(panel, token, group):
    """One LDS [token, column] panel's 32 f32 values as four code words and an E8M0 code."""

    return requant_values(
        [panel[token, group * i32(GROUP) + i32(e)] for e in range(GROUP)]
    )


def requant_values(values):
    """32 f32 values as four code words and an E8M0 code."""

    amax = f32(0.0)
    for value in values:
        magnitude = fly_math.absf(value)
        amax = (magnitude > amax).select(magnitude, amax)
    code = scale_code(amax)
    scale = scale_value(code)
    words = []
    for w in range(4):
        low = pack_f32(values[8 * w : 8 * w + 4], scale)
        high = pack_f32(values[8 * w + 4 : 8 * w + 8], scale)
        words.append(low | (high << i32(16)))
    return words, code


def _unpack_bf16(word, scale, byte: int):
    """Byte ``byte`` of ``word``: two e2m1 codes times ``scale`` as one bf16 pair (an ``Int32``)."""

    pair = fx.rocdl.cvt_scalef32_pk_bf16_fp4(
        T.vec(2, T.bf16), word.ir_value(), scale.ir_value(), byte
    )
    return fx.Vector(pair).bitcast(fx.Int32)[0]


def _group_scale(values):
    """The RCEIL scale (f32 ``2 ** (code - 127)``) of the 32-value group of four adjacent lanes whose own
    eight values are ``values`` (f32)."""

    amax = f32(0.0)
    for e in fx.range_constexpr(8):
        magnitude = fly_math.absf(values[e])
        amax = (magnitude > amax).select(magnitude, amax)
    for lanes in (1, 2):
        other = fx.shuffle_xor(amax, i32(lanes), i32(64))
        amax = (other > amax).select(other, amax)
    return scale_value(scale_code(amax))


def _unpacked(word, scale):
    return fx.Vector.from_elements(
        [_unpack_bf16(word, scale, j) for j in range(4)], dtype=fx.Int32
    ).bitcast(fx.BFloat16)


def fake_quant_lanes(raw):
    """``raw`` (8 bf16 of a lane, as stored) rounded to MXFP4 and back.  The 32-value group is four
    adjacent lanes; every lane of the four takes the group's scale."""

    scale = _group_scale(raw.to(fx.Float32))
    pairs = fx.Vector(raw).bitcast(fx.Int32)
    word = i32(0)
    for j in range(4):
        word = _pack_bf16(word, pairs[j], scale, j)
    return _unpacked(word, scale)


def fake_quant_lanes_f32(values):
    """``values`` (8 f32 of a lane) rounded to MXFP4 and back, as 8 bf16 (an e2m1 value times a power of
    two is exact in bf16); the f32 are quantized without a bf16 rounding in between."""

    scale = _group_scale(values)
    low, high = pack_f32(values[:4], scale), pack_f32(values[4:], scale)
    return _unpacked(low | (high << i32(16)), scale)


FP8_MAX = 448.0
FMT_FP8, FMT_FP4 = 0, 4
"""The scaled MFMA's operand format codes (``cbsz`` / ``blgp``): e4m3 and e2m1."""


def mxfp8_code(amax):
    """``quant.mxfp8_scale_code`` (vLLM's ROCm MXFP8 rule) of a group whose largest magnitude is ``amax``: the
    smallest code with ``amax <= 448 * 2 ** (code - 127)``, clamped to 0 ... 254.  As integer arithmetic on
    ``amax``'s bits: 448 is 1.75 * 2 ** 8, so the code is the biased exponent less 8, one more above a mantissa of
    1.75.  The same code as rounding ``amax / 448`` to f32 first: a float above ``448 * 2 ** k`` is at least
    ``2 ** -23 / 1.75`` of it above, more than the half ulp that rounding would take back."""

    bits = amax.bitcast(fx.Int32)
    code = (
        ((bits >> i32(23)) & i32(0xFF))
        - i32(8)
        + ((bits & i32(0x7FFFFF)) > i32(0x600000)).select(i32(1), i32(0))
    )
    return fx.min(fx.max(code, i32(0)), i32(254))


def mxfp8_lanes(values):
    """``values`` (8 f32 of a lane) as two words of e4m3 codes and the E8M0 code of the 32-value group of four
    adjacent lanes (each lane of the four gets it): x times ``2 ** (127 - code)``, clamped to +-448, rounded to
    nearest even (``quant.mxfp8_quantize``)."""

    amax = f32(0.0)
    for e in fx.range_constexpr(8):
        magnitude = fly_math.absf(values[e])
        amax = (magnitude > amax).select(magnitude, amax)
    for lanes in (1, 2):
        other = fx.shuffle_xor(amax, i32(lanes), i32(64))
        amax = (other > amax).select(other, amax)
    code = mxfp8_code(amax)
    # ldexp, not a multiply by 2 ** (127 - code): LLVM packs those into v_pk_mul_f32, whose broadcast operand
    # names a register pair, and when the pair's other half is a pending load's destination the wait drains every
    # load issued before it (TP2 B48 ``moe_down``'s next-unit loads: +8 us a layer). The code is at most 248.
    power = (i32(127) - code).ir_value()
    scaled = [
        fx.min(
            fx.max(
                fx.Float32(llvm.intr_ldexp(T.f32, values[e].ir_value(), power)),
                f32(-FP8_MAX),
            ),
            f32(FP8_MAX),
        )
        for e in range(8)
    ]
    words = []
    for w in range(2):
        a, b, c, d = (v.ir_value() for v in scaled[4 * w : 4 * w + 4])
        low = fx.rocdl.cvt_pk_fp8_f32(T.i32, a, b, i32(0).ir_value(), False)
        words.append(fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, c, d, low, True)))
    return words, code


def mfma_mx(a, b, acc, sa, sb, fmt_a: int, fmt_b: int):
    """``acc + A @ B.T`` over 128 K values of two scaled operands: ``a`` and ``b`` ``Vector``s of ``Int32`` (a lane's
    32 values: four words of e2m1, eight of e4m3), ``fmt_a`` / ``fmt_b`` their formats (``FMT_FP8``,
    ``FMT_FP4``), ``sa`` and ``sb`` the lane's E8M0 codes (``Int32``, low byte)."""

    return fx.Vector(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                a.ir_value(),
                b.ir_value(),
                acc.ir_value(),
                fmt_a,
                fmt_b,
                0,
                sa.ir_value(),
                0,
                sb.ir_value(),
            ],
        )
    )


def mfma_f4(a, b, acc, sa, sb, opsel_a=0):
    """``acc + A @ B.T`` over 128 K values: ``a`` and ``b`` are ``Vector``s of four ``Int32`` (a lane's 32 e2m1
    values), ``sa`` and ``sb`` the lane's scale codes (``Int32``).  ``opsel_a`` (a Python int, 0-3) picks which byte of
    the ``sa`` word is A's scale, so one dword can hold four codes; ``sb`` is its low byte."""

    return fx.Vector(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                a.ir_value(),
                b.ir_value(),
                acc.ir_value(),
                4,
                4,
                opsel_a,
                sa.ir_value(),
                0,
                sb.ir_value(),
            ],
        )
    )
