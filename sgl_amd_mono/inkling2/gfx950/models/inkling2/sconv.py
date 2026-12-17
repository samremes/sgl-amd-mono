# SPDX-License-Identifier: Apache-2.0
"""Width-4 causal ShortConv helpers for Inkling-2-Small.

Implements both Inkling-2-Small ShortConv variants in FP32 with in-place 3-slot
ring-state shifts ``[s0, s1, s2] -> [s1, s2, x]`` indexed by ``sconv_slot[row]``:

1. **Static ShortConv (W = 4)** (``attn_sconv``, ``mlp_sconv``, local ``k_sconv``/``v_sconv``):
   ``y = (s0*w0 + s1*w1 + s2*w2 + x*w3 + x) / sqrt(5.0)``
   Weight layout ``[C, 4]`` (Conv1d tap order ``[t-3, t-2, t-1, t]``).
   State layout ``[max_slots, 3, C]`` (time-first) or ``[max_slots, C, 3]``.
   The column-slice vector helper ``static_short_conv_vec8`` runs directly on
   in-register vectors so ``attnres.py`` fuses ``attn_sconv`` and ``mlp_sconv``
   with zero extra global memory passes.

2. **Dynamic ShortConv (W = 4)** (global ``k_sconv``/``v_sconv``):
   ``w_eff[lag] = static_w[lag, c] + dyn_w[kv_head, lag]`` for ``lag = 0..3``
   where ``lag=0`` weights current ``x``, ``lag=1`` weights ``s[2]``,
   ``lag=2`` weights ``s[1]``, and ``lag=3`` weights ``s[0]``.
   ``y = (sum_{lag} w_eff[lag] * win[lag] + x) / 3.0``.
   Static weight layout ``[4, C]`` (lag order ``0..3``).
"""

from __future__ import annotations

import math

import flydsl.expr as fx
from flydsl.expr import math as fm

from ...blocks import mem

THREADS = 256
LANES = 64
WAVES = THREADS // LANES
COLS = 128

INV_SQRT5 = 1.0 / math.sqrt(5.0)
INV_3 = 1.0 / 3.0


def _i(x) -> fx.Int32:
    return fx.Int32(x)


def _f(x) -> fx.Float32:
    return fx.Float32(x)


def _load_vec8_f32(
    base, offset, elem, total_elems: int, policy: mem.CachePolicy
) -> fx.Vector:
    if elem is fx.BFloat16:
        return mem.load(base, offset, fx.BFloat16, 8, policy, extent=total_elems).to(
            fx.Float32
        )
    lo = mem.load(base, offset, fx.Float32, 4, policy, extent=total_elems)
    hi = mem.load(base, offset + _i(4), fx.Float32, 4, policy, extent=total_elems)
    return fx.Vector.from_elements(
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]], dtype=fx.Float32
    )


def _store_vec8_f32(
    base, offset, vec: fx.Vector, elem, total_elems: int, policy: mem.CachePolicy
) -> None:
    if elem is fx.BFloat16:
        mem.store(
            base,
            offset,
            vec.to(fx.BFloat16),
            fx.BFloat16,
            8,
            policy,
            extent=total_elems,
        )
        return
    lo = fx.Vector.from_elements([vec[0], vec[1], vec[2], vec[3]], dtype=fx.Float32)
    hi = fx.Vector.from_elements([vec[4], vec[5], vec[6], vec[7]], dtype=fx.Float32)
    mem.store(base, offset, lo, fx.Float32, 4, policy, extent=total_elems)
    mem.store(base, offset + _i(4), hi, fx.Float32, 4, policy, extent=total_elems)


# ---------------------------------------------------------------------------
# Vectorized 8-channel inline helpers (callable from attnres.py / bodies_attn.py)
# ---------------------------------------------------------------------------


def load_sconv_state_vec8(
    state_base: fx.Int64,
    slot: fx.Int32,
    col: fx.Int32,
    channels: int,
    max_slots: int,
    active,
    *,
    state_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
):
    """Load 3-tap history ``[s0, s1, s2]`` for 8 consecutive channels starting at ``col``."""
    state_total = max_slots * channels * 3
    slot_ge = (slot > _i(0)) if slot_zero_guard else (slot >= _i(0))
    slot_ok = active & slot_ge & (slot < _i(max_slots))
    safe_slot = slot_ok.select(slot, _i(0))

    if time_first:
        st_off_eff = slot_ok.select(safe_slot * _i(3 * channels) + col, _i(state_total))
        vs = [
            _load_vec8_f32(
                state_base,
                st_off_eff + _i(t * channels),
                state_elem,
                state_total,
                policy,
            )
            for t in range(3)
        ]
        return (
            [vs[0][e] for e in range(8)],
            [vs[1][e] for e in range(8)],
            [vs[2][e] for e in range(8)],
            st_off_eff,
            state_total,
        )

    st_off_eff = slot_ok.select(
        (safe_slot * _i(channels) + col) * _i(3), _i(state_total)
    )
    w = 4 if state_elem is fx.Float32 else 8
    raw = [
        mem.load(
            state_base,
            st_off_eff + _i(w * k),
            state_elem,
            w,
            policy,
            extent=state_total,
        ).to(fx.Float32)
        if state_elem is fx.BFloat16
        else mem.load(
            state_base,
            st_off_eff + _i(w * k),
            fx.Float32,
            w,
            policy,
            extent=state_total,
        )
        for k in range(24 // w)
    ]
    s0 = [raw[(3 * e) // w][(3 * e) % w] for e in range(8)]
    s1 = [raw[(3 * e + 1) // w][(3 * e + 1) % w] for e in range(8)]
    s2 = [raw[(3 * e + 2) // w][(3 * e + 2) % w] for e in range(8)]
    return s0, s1, s2, st_off_eff, state_total


def _store_sconv_window_vec8(
    state_base: fx.Int64,
    st_off_eff: fx.Int32,
    s1: list,
    s2: list,
    x_vec: fx.Vector,
    channels: int,
    state_total: int,
    *,
    state_elem=fx.Float32,
    time_first: bool = False,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> None:
    if time_first:
        _store_vec8_f32(
            state_base,
            st_off_eff,
            fx.Vector.from_elements(s1, dtype=fx.Float32),
            state_elem,
            state_total,
            policy,
        )
        _store_vec8_f32(
            state_base,
            st_off_eff + _i(channels),
            fx.Vector.from_elements(s2, dtype=fx.Float32),
            state_elem,
            state_total,
            policy,
        )
        _store_vec8_f32(
            state_base,
            st_off_eff + _i(2 * channels),
            x_vec,
            state_elem,
            state_total,
            policy,
        )
        return
    flat = [v for e in range(8) for v in (s1[e], s2[e], x_vec[e])]
    w = 4 if state_elem is fx.Float32 else 8
    for k in range(24 // w):
        vec = fx.Vector.from_elements(flat[w * k : w * (k + 1)], dtype=fx.Float32)
        if state_elem is fx.BFloat16:
            vec = vec.to(fx.BFloat16)
        mem.store(
            state_base,
            st_off_eff + _i(w * k),
            vec,
            state_elem,
            w,
            policy,
            extent=state_total,
        )


def store_sconv_state_vec8(
    state_base: fx.Int64,
    st_off_eff: fx.Int32,
    s1: list,
    s2: list,
    x_vec: fx.Vector,
    state_total: int,
    *,
    channels: int = 0,
    max_slots: int = 0,
    col: fx.Int32 | None = None,
    active=None,
    track_slot: fx.Int32 | None = None,
    state_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> None:
    """Shift and store 3-tap history ``[s1, s2, x]`` in place (and optionally snapshot ``track_slot``)."""
    _store_sconv_window_vec8(
        state_base,
        st_off_eff,
        s1,
        s2,
        x_vec,
        channels,
        state_total,
        state_elem=state_elem,
        time_first=time_first,
        policy=policy,
    )
    if track_slot is not None:
        track_ge = (track_slot > _i(0)) if slot_zero_guard else (track_slot >= _i(0))
        track_ok = track_ge & (track_slot < _i(max_slots))
        if active is not None:
            track_ok = active & track_ok
        safe_t = track_ok.select(track_slot, _i(0))
        tr_off_eff = track_ok.select(
            (safe_t * _i(3 * channels) + col)
            if time_first
            else ((safe_t * _i(channels) + col) * _i(3)),
            _i(state_total),
        )
        _store_sconv_window_vec8(
            state_base,
            tr_off_eff,
            s1,
            s2,
            x_vec,
            channels,
            state_total,
            state_elem=state_elem,
            time_first=time_first,
            policy=policy,
        )


def load_static_sconv_w_vec8(
    w_base: fx.Int64, col: fx.Int32, channels: int, active, *, weight_elem=fx.Float32
):
    """Load static ShortConv weights ``[C, 4]`` (taps ``[t-3, t-2, t-1, t]``) for 8 channels."""
    w_total = channels * 4
    w_off = active.select(col * _i(4), _i(w_total))
    if weight_elem is fx.Float32:
        raw = [
            mem.load(w_base, w_off + _i(4 * e), fx.Float32, 4, extent=w_total)
            for e in range(8)
        ]
        return tuple([raw[e][t] for e in range(8)] for t in range(4))
    raw = [
        mem.load(w_base, w_off + _i(8 * k), fx.BFloat16, 8, extent=w_total).to(
            fx.Float32
        )
        for k in range(4)
    ]
    return tuple([raw[e // 2][4 * (e % 2) + t] for e in range(8)] for t in range(4))


def _load_dynamic_sconv_w_vec8(
    static_w_base: fx.Int64,
    col: fx.Int32,
    channels: int,
    active,
    *,
    weight_elem=fx.Float32,
):
    w_total = 4 * channels
    return [
        _load_vec8_f32(
            static_w_base,
            active.select(_i(lag * channels) + col, _i(w_total)),
            weight_elem,
            w_total,
            mem.CachePolicy.CACHED,
        )
        for lag in range(4)
    ]


def _short_conv_vec8(
    x_vec: fx.Vector,
    state_base: fx.Int64,
    slot: fx.Int32,
    col: fx.Int32,
    w_base: fx.Int64,
    channels: int,
    max_slots: int,
    active,
    *,
    is_dynamic: bool,
    dyn_w_vec4: fx.Vector | None = None,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    track_slot: fx.Int32 | None = None,
    state_policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> fx.Vector:
    s0, s1, s2, st_off_eff, state_total = load_sconv_state_vec8(
        state_base,
        slot,
        col,
        channels,
        max_slots,
        active,
        state_elem=state_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        policy=state_policy,
    )
    if is_dynamic:
        sw = _load_dynamic_sconv_w_vec8(
            w_base, col, channels, active, weight_elem=weight_elem
        )
        dw0, dw1, dw2, dw3 = dyn_w_vec4[0], dyn_w_vec4[1], dyn_w_vec4[2], dyn_w_vec4[3]
        inv_3 = _f(INV_3)
        out = [
            (
                (sw[0][e] + dw0) * x_vec[e]
                + (sw[1][e] + dw1) * s2[e]
                + (sw[2][e] + dw2) * s1[e]
                + (sw[3][e] + dw3) * s0[e]
                + x_vec[e]
            )
            * inv_3
            for e in range(8)
        ]
    else:
        w0, w1, w2, w3 = load_static_sconv_w_vec8(
            w_base, col, channels, active, weight_elem=weight_elem
        )
        inv_sqrt5 = _f(INV_SQRT5)
        out = [
            (
                s0[e] * w0[e]
                + s1[e] * w1[e]
                + s2[e] * w2[e]
                + x_vec[e] * w3[e]
                + x_vec[e]
            )
            * inv_sqrt5
            for e in range(8)
        ]
    store_sconv_state_vec8(
        state_base,
        st_off_eff,
        s1,
        s2,
        x_vec,
        state_total,
        channels=channels,
        max_slots=max_slots,
        col=col,
        active=active,
        track_slot=track_slot,
        state_elem=state_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        policy=state_policy,
    )
    return fx.Vector.from_elements(out, dtype=fx.Float32)


def static_short_conv_vec8(
    x_vec: fx.Vector,
    state_base: fx.Int64,
    slot: fx.Int32,
    col: fx.Int32,
    w_base: fx.Int64,
    channels: int,
    max_slots: int,
    active,
    *,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    track_slot: fx.Int32 | None = None,
    state_policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> fx.Vector:
    """Apply W=4 static causal ShortConv in FP32 and shift ring state ``[s0, s1, s2] -> [s1, s2, x]``."""
    return _short_conv_vec8(
        x_vec,
        state_base,
        slot,
        col,
        w_base,
        channels,
        max_slots,
        active,
        is_dynamic=False,
        state_elem=state_elem,
        weight_elem=weight_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        track_slot=track_slot,
        state_policy=state_policy,
    )


def dynamic_short_conv_vec8(
    x_vec: fx.Vector,
    state_base: fx.Int64,
    slot: fx.Int32,
    col: fx.Int32,
    static_w_base: fx.Int64,
    dyn_w_vec4: fx.Vector,
    channels: int,
    max_slots: int,
    active,
    *,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    track_slot: fx.Int32 | None = None,
    state_policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> fx.Vector:
    """Apply W=4 dynamic causal ShortConv in FP32 and shift ring state ``[s0, s1, s2] -> [s1, s2, x]``."""
    return _short_conv_vec8(
        x_vec,
        state_base,
        slot,
        col,
        static_w_base,
        channels,
        max_slots,
        active,
        is_dynamic=True,
        dyn_w_vec4=dyn_w_vec4,
        state_elem=state_elem,
        weight_elem=weight_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        track_slot=track_slot,
        state_policy=state_policy,
    )


def store_sconv_verify_window_vec8(
    win_base: fx.Int64,
    req: fx.Int32,
    qi: int,
    s1: list,
    s2: list,
    x_vec: fx.Vector,
    col: fx.Int32,
    channels: int,
    max_reqs: int,
    q: int,
    active,
    *,
    state_elem=fx.BFloat16,
    dedup: bool = True,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> None:
    """Write post-token 3-tap rollback window ``[s1, s2, x[qi]]`` for verify token ``qi``."""
    win_ok = active & (win_base != fx.Int64(0)) & (req >= _i(0)) & (req < _i(max_reqs))
    safe_req = win_ok.select(req, _i(0))
    if dedup:
        win_total = max_reqs * (q + 2) * channels
        req_base = safe_req * _i(q + 2)
        if qi == 0:
            v1 = fx.Vector.from_elements(s1, dtype=fx.Float32)
            v2 = fx.Vector.from_elements(s2, dtype=fx.Float32)
            _store_vec8_f32(
                win_base,
                win_ok.select(req_base * _i(channels) + col, _i(win_total)),
                v1,
                state_elem,
                win_total,
                policy,
            )
            _store_vec8_f32(
                win_base,
                win_ok.select((req_base + _i(1)) * _i(channels) + col, _i(win_total)),
                v2,
                state_elem,
                win_total,
                policy,
            )
        off_x = win_ok.select(
            (req_base + _i(2 + qi)) * _i(channels) + col, _i(win_total)
        )
        _store_vec8_f32(win_base, off_x, x_vec, state_elem, win_total, policy)
        return

    win_total = max_reqs * q * 3 * channels
    v1 = fx.Vector.from_elements(s1, dtype=fx.Float32)
    v2 = fx.Vector.from_elements(s2, dtype=fx.Float32)
    base_off = win_ok.select(
        ((safe_req * _i(q) + _i(qi)) * _i(3)) * _i(channels) + col, _i(win_total)
    )
    _store_vec8_f32(win_base, base_off, v1, state_elem, win_total, policy)
    _store_vec8_f32(
        win_base, base_off + _i(channels), v2, state_elem, win_total, policy
    )
    _store_vec8_f32(
        win_base, base_off + _i(2 * channels), x_vec, state_elem, win_total, policy
    )


def _short_conv_verify_vec8(
    x_vecs: list[fx.Vector],
    state_base: fx.Int64,
    win_base: fx.Int64 | None,
    slot: fx.Int32,
    req: fx.Int32,
    col: fx.Int32,
    w_base: fx.Int64,
    channels: int,
    max_slots: int,
    max_reqs: int,
    active,
    *,
    is_dynamic: bool,
    dyn_vecs: list[tuple[fx.Float32, fx.Float32, fx.Float32, fx.Float32]] | None = None,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    dedup: bool = True,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> list[fx.Vector]:
    q = len(x_vecs)
    if is_dynamic and (dyn_vecs is None or len(dyn_vecs) != q):
        raise ValueError(
            f"dyn_vecs length ({len(dyn_vecs) if dyn_vecs is not None else 0}) must match x_vecs length ({q})"
        )
    s0, s1, s2, _, _ = load_sconv_state_vec8(
        state_base,
        slot,
        col,
        channels,
        max_slots,
        active,
        state_elem=state_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        policy=policy,
    )
    if is_dynamic:
        sw = _load_dynamic_sconv_w_vec8(
            w_base, col, channels, active, weight_elem=weight_elem
        )
        scale = _f(INV_3)
    else:
        w0, w1, w2, w3 = load_static_sconv_w_vec8(
            w_base, col, channels, active, weight_elem=weight_elem
        )
        scale = _f(INV_SQRT5)

    y_vecs: list[fx.Vector] = []
    for qi, x_vec in enumerate(x_vecs):
        out = []
        if is_dynamic:
            dw0, dw1, dw2, dw3 = dyn_vecs[qi]
            for e in range(8):
                xe = x_vec[e]
                acc = fm.fma(
                    sw[3][e] + dw3,
                    s0[e],
                    fm.fma(
                        sw[2][e] + dw2,
                        s1[e],
                        fm.fma(sw[1][e] + dw1, s2[e], fm.fma(sw[0][e] + dw0, xe, xe)),
                    ),
                )
                out.append(acc * scale)
        else:
            for e in range(8):
                xe = x_vec[e]
                acc = fm.fma(
                    xe,
                    w3[e],
                    fm.fma(
                        s2[e], w2[e], fm.fma(s1[e], w1[e], fm.fma(s0[e], w0[e], xe))
                    ),
                )
                out.append(acc * scale)
        y_vecs.append(fx.Vector.from_elements(out, dtype=fx.Float32))
        if win_base is not None:
            store_sconv_verify_window_vec8(
                win_base,
                req,
                qi,
                s1,
                s2,
                x_vec,
                col,
                channels,
                max_reqs,
                q,
                active,
                state_elem=state_elem,
                dedup=dedup,
                policy=policy,
            )
        s0, s1, s2 = s1, s2, [x_vec[e] for e in range(8)]
    return y_vecs


def static_short_conv_verify_vec8(
    x_vecs: list[fx.Vector],
    state_base: fx.Int64,
    win_base: fx.Int64 | None,
    slot: fx.Int32,
    req: fx.Int32,
    col: fx.Int32,
    w_base: fx.Int64,
    channels: int,
    max_slots: int,
    max_reqs: int,
    active,
    *,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    dedup: bool = True,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> list[fx.Vector]:
    """Read-only-cache causal ``q > 1`` static ShortConv in registers with optional rollback window."""
    return _short_conv_verify_vec8(
        x_vecs,
        state_base,
        win_base,
        slot,
        req,
        col,
        w_base,
        channels,
        max_slots,
        max_reqs,
        active,
        is_dynamic=False,
        state_elem=state_elem,
        weight_elem=weight_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        dedup=dedup,
        policy=policy,
    )


def dynamic_short_conv_verify_vec8(
    x_vecs: list[fx.Vector],
    dyn_vecs: list[tuple[fx.Float32, fx.Float32, fx.Float32, fx.Float32]],
    state_base: fx.Int64,
    win_base: fx.Int64 | None,
    slot: fx.Int32,
    req: fx.Int32,
    col: fx.Int32,
    static_w_base: fx.Int64,
    channels: int,
    max_slots: int,
    max_reqs: int,
    active,
    *,
    state_elem=fx.Float32,
    weight_elem=fx.Float32,
    time_first: bool = False,
    slot_zero_guard: bool = False,
    dedup: bool = True,
    policy: mem.CachePolicy = mem.CachePolicy.AGENT,
) -> list[fx.Vector]:
    """Read-only-cache causal ``q > 1`` dynamic ShortConv in registers with optional rollback window."""
    return _short_conv_verify_vec8(
        x_vecs,
        state_base,
        win_base,
        slot,
        req,
        col,
        static_w_base,
        channels,
        max_slots,
        max_reqs,
        active,
        is_dynamic=True,
        dyn_vecs=dyn_vecs,
        state_elem=state_elem,
        weight_elem=weight_elem,
        time_first=time_first,
        slot_zero_guard=slot_zero_guard,
        dedup=dedup,
        policy=policy,
    )
