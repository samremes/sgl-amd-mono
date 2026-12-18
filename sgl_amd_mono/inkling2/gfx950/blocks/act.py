# SPDX-License-Identifier: Apache-2.0
"""Elementwise f32 activations."""

from __future__ import annotations

import math

import flydsl.expr as fx
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def sigmoid(x):
    """Bare `v_exp_f32` and `v_rcp_f32`: an underflowing exp gives 1, an overflowing one gives 0."""

    e = fx.rocdl.exp2(T.f32, (x * fx.Float32(-LOG2E)).ir_value())
    return fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + fx.Float32(e)))


def silu(x):
    return x * sigmoid(x)


def tanh(x):
    """Libcall-free ``tanh(x)`` within a few f32 ulps: ``(1 - e) / (1 + e)`` with ``e = exp(-2 |x|)`` above
    ``|x| = 1/8``, and the degree-9 odd Taylor polynomial on ``[-1/8, 1/8]`` where ``1 - e`` cancels."""

    ax = fly_math.absf(x)
    e = fx.Float32(fx.rocdl.exp2(T.f32, (ax * fx.Float32(-2.0 * LOG2E)).ir_value()))
    t = (fx.Float32(1.0) - e) * fx.Float32(
        fx.rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value())
    )
    signed = (x < fx.Float32(0.0)).select(-t, t)
    sq = x * x
    small = x * (
        fx.Float32(1.0)
        + sq
        * (
            fx.Float32(-1.0 / 3.0)
            + sq
            * (
                fx.Float32(2.0 / 15.0)
                + sq * (fx.Float32(-17.0 / 315.0) + sq * fx.Float32(62.0 / 2835.0))
            )
        )
    )
    return (ax <= fx.Float32(0.125)).select(small, signed)


def situ(gate, up):
    """Accuracy-preserving 2-exp / 1-rcp paired SiTU ``(4, 25)``:
    ``(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(up / 25))``.

    With ``e = exp(-|g|/2) in [0, 1]`` and ``f = exp(-2|u|/25) in [0, 1]``,
    ``den = (1 + e) * (1 + e^2) * (1 + f)`` lies strictly in ``[1, 8]`` (overflow-free)
    and uses a single ``v_rcp_f32``. For ``|g| <= 0.5`` or ``|u| <= 3.125``, ``1 - e`` /
    ``1 - f`` uses the degree-9 odd Taylor polynomial times ``(1 + e)`` / ``(1 + f)`` to
    preserve full f32 accuracy down to sub-``1e-20`` inputs.
    """

    return situ_batch([gate], [up])[0]


def situ_batch(gates, ups):
    """Batch-scheduled 2-exp / 1-rcp SiTU ``(4, 25)`` issuing all ``exp2``s before ``rcp``s."""

    one = fx.Float32(1.0)
    zero = fx.Float32(0.0)
    ags = [fly_math.absf(g) for g in gates]
    aus = [fly_math.absf(u) for u in ups]
    es = [
        fx.Float32(fx.rocdl.exp2(T.f32, (ag * fx.Float32(-0.5 * LOG2E)).ir_value()))
        for ag in ags
    ]
    fs = [
        fx.Float32(
            fx.rocdl.exp2(T.f32, (au * fx.Float32(-2.0 * LOG2E / 25.0)).ir_value())
        )
        for au in aus
    ]
    e2s = [e * e for e in es]
    one_p_es = [one + e for e in es]
    one_p_fs = [one + f for f in fs]
    dens = [one_p_es[i] * (one + e2s[i]) * one_p_fs[i] for i in range(len(gates))]
    inv_dens = [fx.Float32(fx.rocdl.rcp(T.f32, d.ir_value())) for d in dens]
    out = []
    for i in range(len(gates)):
        g, u = gates[i], ups[i]
        ag, au = ags[i], aus[i]
        e, f, e2 = es[i], fs[i], e2s[i]
        xg = g * fx.Float32(0.25)
        sqg = xg * xg
        small_g = xg * (
            one
            + sqg
            * (
                fx.Float32(-1.0 / 3.0)
                + sqg
                * (
                    fx.Float32(2.0 / 15.0)
                    + sqg
                    * (fx.Float32(-17.0 / 315.0) + sqg * fx.Float32(62.0 / 2835.0))
                )
            )
        )
        one_m_e = one - e
        signed_ge = (g < zero).select(-one_m_e, one_m_e)
        num_g_base = (ag <= fx.Float32(0.5)).select(small_g * one_p_es[i], signed_ge)
        num_g = (g < zero).select(num_g_base * e2, num_g_base)

        xu = u * fx.Float32(1.0 / 25.0)
        squ = xu * xu
        small_u = xu * (
            one
            + squ
            * (
                fx.Float32(-1.0 / 3.0)
                + squ
                * (
                    fx.Float32(2.0 / 15.0)
                    + squ
                    * (fx.Float32(-17.0 / 315.0) + squ * fx.Float32(62.0 / 2835.0))
                )
            )
        )
        one_m_f = one - f
        signed_uf = (u < zero).select(-one_m_f, one_m_f)
        num_u = (au <= fx.Float32(3.125)).select(small_u * one_p_fs[i], signed_uf)
        out.append(fx.Float32(100.0) * num_g * num_u * inv_dens[i])
    return out


def log1p(u):
    """``log(1 + u)`` within 4 ulps: ``log(w) + c``, ``w = 1 + u``, ``c = u - (w - 1)``. The device
    ``math.log1p`` is ``log(1 + u)``: 0 below ``u = 6e-8`` and 19% off at ``1e-7``.

    For ``|u| <= 1`` ``c`` is ``w``'s exact rounding error and ``log(1 + u) = log(w) + c / w``; below ``w = 2``
    ``c`` stands in for ``c / w`` to about an ulp, above it ``c / w`` is under an ulp of ``log(w)`` and ``c`` is
    dropped. ``log(w)`` is a bare ``v_log_f32`` times ln 2: ``w`` is 0 or at least 2^-24, never denormal.
    ``+inf``, ``-1`` and NaN give ``+inf``, ``-inf`` and NaN with no selects of their own."""

    w = fx.Float32(1.0) + u
    c = (w < fx.Float32(2.0)).select(u - (w - fx.Float32(1.0)), fx.Float32(0.0))
    return fx.Float32(fx.rocdl.log(T.f32, w.ir_value())) * fx.Float32(LN2) + c


def softplus(x):
    """``log(1 + u)``, ``u = exp(x)``, as ``log(w) + c / w``: an fma by ``v_rcp_f32(w)`` in place of ``log1p``'s
    ``w < 2`` select, one instruction fewer. Not a general ``log1p``: it is NaN at ``u = -1`` and ``+inf``, but
    here ``0 <= u <= e^20``."""

    u = fly_math.exp(x)
    w = fx.Float32(1.0) + u
    log_w = fx.Float32(fx.rocdl.log(T.f32, w.ir_value())) * fx.Float32(LN2)
    reciprocal = fx.Float32(fx.rocdl.rcp(T.f32, w.ir_value()))
    corrected = fly_math.fma(u - (w - fx.Float32(1.0)), reciprocal, log_w)
    return (x > fx.Float32(20.0)).select(x, corrected)


NEG_INF = -math.inf
"""The attention online softmax's empty running state."""


def fmax(a, b):
    """A f32 max through a select (the compiler folds the NaN semantics the hardware max would apply)."""

    return (b > a).select(b, a)


def online_step(q, key, m, total, acc, scale: float):
    """One key of a wave's online softmax: the wave's dot of ``q`` and ``key`` (``VEC`` dims a lane) and the
    running max, denominator and ``VEC``-wide weighted sum."""

    from .gemv import VEC
    from .mem import wave_sum

    dot = q[0] * key[0]
    for e in range(1, VEC):
        dot = dot + q[e] * key[e]
    score = wave_sum(dot) * fx.Float32(scale)
    peak = fmax(m, score)
    keep, p = fly_math.exp(m - peak), fly_math.exp(score - peak)
    acc = fx.Vector.from_elements(
        [acc[e] * keep + p * key[e] for e in range(VEC)], dtype=fx.Float32
    )
    return peak, total * keep + p, acc


def online_steps(q, keys, live, m, total, acc, scale: float, guard: bool = False):
    """``online_step`` over several keys at once (``live[i]`` false: key ``i`` takes no weight): their dots and wave
    sums together, one running-max update for the group.  Unless ``guard``, the group's first key must be live
    (a group with no live key over an empty running state would weigh by ``exp(-inf + inf)``)."""

    from .gemv import VEC
    from .mem import wave_sum

    scores = []
    for key, ok in zip(keys, live):
        dot = q[0] * key[0]
        for e in range(1, VEC):
            dot = dot + q[e] * key[e]
        scores.append(dot)
    scores = [wave_sum(dot) * fx.Float32(scale) for dot in scores]
    scores = [
        score if ok is None else ok.select(score, fx.Float32(NEG_INF))
        for score, ok in zip(scores, live)
    ]
    peak = m
    for score in scores:
        peak = fmax(peak, score)
    base = (peak > fx.Float32(NEG_INF)).select(peak, fx.Float32(0.0)) if guard else peak
    keep = fly_math.exp(m - base)
    ps = [fly_math.exp(score - base) for score in scores]
    total = total * keep
    values = [acc[e] * keep for e in range(VEC)]
    for p, key in zip(ps, keys):
        total = total + p
        values = [values[e] + p * key[e] for e in range(VEC)]
    return peak, total, fx.Vector.from_elements(values, dtype=fx.Float32)
