# SPDX-License-Identifier: Apache-2.0
"""Width-4 causal ShortConv helpers and standalone Slice-testable phases for Inkling-2-Small.

Implements both Inkling-2-Small ShortConv variants in FP32 with in-place 3-slot
ring-state shifts ``[s0, s1, s2] -> [s1, s2, x]`` indexed by ``sconv_slot[row]``:

1. **Static ShortConv (W = 4)** (``attn_sconv``, ``mlp_sconv``, local ``k_sconv``/``v_sconv``):
   ``y = (s0*w0 + s1*w1 + s2*w2 + x*w3 + x) / sqrt(5.0)``
   Weight layout ``[C, 4]`` (Conv1d tap order ``[t-3, t-2, t-1, t]``).
   State layout ``[max_slots, C, 3]`` (history ``[t-3, t-2, t-1]``).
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
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm

from ...blocks import mem
from ...spec import Buffer, DType, LayerSpec, Phase, Scope, Sync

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


def _u64(addr: fx.Int64) -> fx.Int64:
    lo = mem.readfirstlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)))
    hi = mem.readfirstlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _ubase(accessor, offset_elems: int = 0) -> fx.Int64:
    return _u64(accessor.address(_i(offset_elems)))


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
    """Load 3-tap history ``[s0, s1, s2]`` for 8 consecutive channels starting at ``col``.

    Supports both channel-first ``[max_slots, C, 3]`` (``time_first=False``) and SGLang's
    native time-first ``[max_slots, 3, C]`` (``time_first=True``).
    When ``slot_zero_guard=True``, ``slot == 0`` is treated as out-of-range (reads zeros).
    Returns ``(s0, s1, s2, st_off_eff, state_total)`` where ``s0``, ``s1``, ``s2``
    are 8-element lists of FP32 scalars representing ``[t-3, t-2, t-1]``.
    """
    state_total = max_slots * channels * 3
    slot_ge = (slot > _i(0)) if slot_zero_guard else (slot >= _i(0))
    slot_ok = active & slot_ge & (slot < _i(max_slots))
    safe_slot = slot_ok.select(slot, _i(0))

    if time_first:
        st_off_eff = slot_ok.select(safe_slot * _i(3 * channels) + col, _i(state_total))
        v0 = _load_vec8_f32(state_base, st_off_eff, state_elem, state_total, policy)
        v1 = _load_vec8_f32(
            state_base, st_off_eff + _i(channels), state_elem, state_total, policy
        )
        v2 = _load_vec8_f32(
            state_base, st_off_eff + _i(2 * channels), state_elem, state_total, policy
        )
        s0 = [v0[e] for e in range(8)]
        s1 = [v1[e] for e in range(8)]
        s2 = [v2[e] for e in range(8)]
        return s0, s1, s2, st_off_eff, state_total

    st_off_eff = slot_ok.select(
        (safe_slot * _i(channels) + col) * _i(3), _i(state_total)
    )

    if state_elem is fx.Float32:
        raw = [
            mem.load(
                state_base,
                st_off_eff + _i(4 * k),
                fx.Float32,
                4,
                policy,
                extent=state_total,
            )
            for k in range(6)
        ]
        s0 = [raw[(3 * e) // 4][(3 * e) % 4] for e in range(8)]
        s1 = [raw[(3 * e + 1) // 4][(3 * e + 1) % 4] for e in range(8)]
        s2 = [raw[(3 * e + 2) // 4][(3 * e + 2) % 4] for e in range(8)]
    else:
        raw = [
            mem.load(
                state_base,
                st_off_eff + _i(8 * k),
                fx.BFloat16,
                8,
                policy,
                extent=state_total,
            ).to(fx.Float32)
            for k in range(3)
        ]
        s0 = [raw[(3 * e) // 8][(3 * e) % 8] for e in range(8)]
        s1 = [raw[(3 * e + 1) // 8][(3 * e + 1) % 8] for e in range(8)]
        s2 = [raw[(3 * e + 2) // 8][(3 * e + 2) % 8] for e in range(8)]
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
        v1 = fx.Vector.from_elements(s1, dtype=fx.Float32)
        v2 = fx.Vector.from_elements(s2, dtype=fx.Float32)
        _store_vec8_f32(state_base, st_off_eff, v1, state_elem, state_total, policy)
        _store_vec8_f32(
            state_base, st_off_eff + _i(channels), v2, state_elem, state_total, policy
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
    if state_elem is fx.Float32:
        for k in range(6):
            vec4 = fx.Vector.from_elements(flat[4 * k : 4 * k + 4], dtype=fx.Float32)
            mem.store(
                state_base,
                st_off_eff + _i(4 * k),
                vec4,
                fx.Float32,
                4,
                policy,
                extent=state_total,
            )
    else:
        for k in range(3):
            vec8 = fx.Vector.from_elements(
                flat[8 * k : 8 * k + 8], dtype=fx.Float32
            ).to(fx.BFloat16)
            mem.store(
                state_base,
                st_off_eff + _i(8 * k),
                vec8,
                fx.BFloat16,
                8,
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
    """Shift and store 3-tap history ``[s1, s2, x]`` in place for 8 consecutive channels.

    When ``track_slot`` is provided and in ``[0, max_slots)`` (or ``(0, max_slots)`` when
    ``slot_zero_guard=True``) and ``active`` is true, also snapshots the exact same shifted
    window into ``state[track_slot]`` for radix prefix-cache checkpointing.
    """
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
        if time_first:
            tr_off_eff = track_ok.select(
                safe_t * _i(3 * channels) + col, _i(state_total)
            )
        else:
            tr_off_eff = track_ok.select(
                (safe_t * _i(channels) + col) * _i(3), _i(state_total)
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
    w_base: fx.Int64,
    col: fx.Int32,
    channels: int,
    active,
    *,
    weight_elem=fx.Float32,
):
    """Load static ShortConv weights ``[C, 4]`` (taps ``[t-3, t-2, t-1, t]``) for 8 channels."""
    w_total = channels * 4
    w_off = active.select(col * _i(4), _i(w_total))
    if weight_elem is fx.Float32:
        raw = [
            mem.load(w_base, w_off + _i(4 * e), fx.Float32, 4, extent=w_total)
            for e in range(8)
        ]
        w0 = [raw[e][0] for e in range(8)]
        w1 = [raw[e][1] for e in range(8)]
        w2 = [raw[e][2] for e in range(8)]
        w3 = [raw[e][3] for e in range(8)]
    else:
        raw = [
            mem.load(w_base, w_off + _i(8 * k), fx.BFloat16, 8, extent=w_total).to(
                fx.Float32
            )
            for k in range(4)
        ]
        w0 = [raw[e // 2][4 * (e % 2) + 0] for e in range(8)]
        w1 = [raw[e // 2][4 * (e % 2) + 1] for e in range(8)]
        w2 = [raw[e // 2][4 * (e % 2) + 2] for e in range(8)]
        w3 = [raw[e // 2][4 * (e % 2) + 3] for e in range(8)]
    return w0, w1, w2, w3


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
    w0, w1, w2, w3 = load_static_sconv_w_vec8(
        w_base, col, channels, active, weight_elem=weight_elem
    )
    inv_sqrt5 = _f(INV_SQRT5)
    out = [
        (s0[e] * w0[e] + s1[e] * w1[e] + s2[e] * w2[e] + x_vec[e] * w3[e] + x_vec[e])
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
    """Apply W=4 dynamic causal ShortConv in FP32 and shift ring state ``[s0, s1, s2] -> [s1, s2, x]``.

    ``static_w_base`` points to ``[4, C]`` indexed by backward lag ``0..3``
    (``lag=0`` current ``x``, ``lag=1`` ``s[2]``, ``lag=2`` ``s[1]``, ``lag=3`` ``s[0]``).
    ``dyn_w_vec4`` holds ``[dyn_w[kv_head, 0..3]]`` in FP32.
    """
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
    w_total = 4 * channels
    sw = []
    for lag in range(4):
        lag_off = active.select(_i(lag * channels) + col, _i(w_total))
        sw.append(
            _load_vec8_f32(
                static_w_base, lag_off, weight_elem, w_total, mem.CachePolicy.CACHED
            )
        )

    dw0, dw1, dw2, dw3 = dyn_w_vec4[0], dyn_w_vec4[1], dyn_w_vec4[2], dyn_w_vec4[3]
    inv_3 = _f(INV_3)
    out = []
    for e in range(8):
        xe = x_vec[e]
        conv = (
            (sw[0][e] + dw0) * xe
            + (sw[1][e] + dw1) * s2[e]
            + (sw[2][e] + dw2) * s1[e]
            + (sw[3][e] + dw3) * s0[e]
        )
        out.append((conv + xe) * inv_3)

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
    """Write post-token 3-tap rollback window ``[s1, s2, x[qi]]`` for verify token ``qi``.

    Supports both SGLang's deduplicated layout (``dedup=True``, physical ``[max_reqs, q + 2, C]``
    viewed as ``[max_reqs, q, 3, C]`` via ``stride_q == stride_tap == C``) and dense
    ``[max_reqs, q, 3, C]`` (``dedup=False``).
    """
    win_ok = active & (win_base != fx.Int64(0)) & (req >= _i(0)) & (req < _i(max_reqs))
    safe_req = win_ok.select(req, _i(0))
    if dedup:
        win_total = max_reqs * (q + 2) * channels
        req_base = safe_req * _i(q + 2)
        if qi == 0:
            v1 = fx.Vector.from_elements(s1, dtype=fx.Float32)
            v2 = fx.Vector.from_elements(s2, dtype=fx.Float32)
            off0 = win_ok.select(req_base * _i(channels) + col, _i(win_total))
            off1 = win_ok.select((req_base + _i(1)) * _i(channels) + col, _i(win_total))
            _store_vec8_f32(win_base, off0, v1, state_elem, win_total, policy)
            _store_vec8_f32(win_base, off1, v2, state_elem, win_total, policy)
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
    q = len(x_vecs)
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
    w0, w1, w2, w3 = load_static_sconv_w_vec8(
        w_base, col, channels, active, weight_elem=weight_elem
    )
    inv_sqrt5 = _f(INV_SQRT5)
    y_vecs: list[fx.Vector] = []
    for qi, x_vec in enumerate(x_vecs):
        out = []
        for e in range(8):
            xe = x_vec[e]
            acc = fm.fma(s0[e], w0[e], xe)
            acc = fm.fma(s1[e], w1[e], acc)
            acc = fm.fma(s2[e], w2[e], acc)
            acc = fm.fma(xe, w3[e], acc)
            out.append(acc * inv_sqrt5)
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
    q = len(x_vecs)
    if len(dyn_vecs) != q:
        raise ValueError(
            f"dyn_vecs length ({len(dyn_vecs)}) must match x_vecs length ({q})"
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
    w_total = 4 * channels
    sw = []
    for lag in range(4):
        lag_off = active.select(_i(lag * channels) + col, _i(w_total))
        sw.append(
            _load_vec8_f32(
                static_w_base, lag_off, weight_elem, w_total, mem.CachePolicy.CACHED
            )
        )

    inv_3 = _f(INV_3)
    y_vecs: list[fx.Vector] = []
    for qi, (x_vec, dyn) in enumerate(zip(x_vecs, dyn_vecs)):
        dw0, dw1, dw2, dw3 = dyn[0], dyn[1], dyn[2], dyn[3]
        out = []
        for e in range(8):
            xe = x_vec[e]
            acc = fm.fma(sw[0][e] + dw0, xe, xe)
            acc = fm.fma(sw[1][e] + dw1, s2[e], acc)
            acc = fm.fma(sw[2][e] + dw2, s1[e], acc)
            acc = fm.fma(sw[3][e] + dw3, s0[e], acc)
            out.append(acc * inv_3)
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


# ---------------------------------------------------------------------------
# Reusable @flyc.jit CTA-slice kernels
# ---------------------------------------------------------------------------


@flyc.jit
def run_static_short_conv(
    ctx,
    x_base: fx.Int64,
    y_base: fx.Int64,
    state_base: fx.Int64,
    w_base: fx.Int64,
    slot_base: fx.Int64,
    rows: int,
    channels: int,
    max_slots: int,
    io_f32: bool,
    state_f32: bool,
    weight_f32: bool,
    time_first: bool = False,
    track_slot_base: fx.Int64 | None = None,
):
    """Column-sliced static W=4 ShortConv across ``ceil(channels / 128)`` CTAs."""
    na = (channels + COLS - 1) // COLS
    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    if wid < _i(na):
        tid = ctx.tid
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        col = wid * _i(COLS) + lane16 * _i(8)
        col_ok = col < _i(channels)
        safe_col = col_ok.select(col, _i(0))
        io_elem = fx.Float32 if io_f32 else fx.BFloat16
        state_elem = fx.Float32 if state_f32 else fx.BFloat16
        weight_elem = fx.Float32 if weight_f32 else fx.BFloat16
        io_total = rows * channels

        for r_base in fx.range_constexpr(0, rows, 16):
            row = _i(r_base) + r16
            row_live = (row < _i(rows)) & col_ok
            safe_r = fx.min(row, _i(rows - 1))
            slot = mem.load(
                slot_base, safe_r, fx.Int32, 1, mem.CachePolicy.AGENT, extent=rows
            )
            track_slot = (
                mem.load(
                    track_slot_base,
                    safe_r,
                    fx.Int32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=rows,
                )
                if track_slot_base is not None
                else None
            )
            at_io = row_live.select(safe_r * _i(channels) + safe_col, _i(io_total))
            x_vec = _load_vec8_f32(
                x_base, at_io, io_elem, io_total, mem.CachePolicy.AGENT
            )
            y_vec = static_short_conv_vec8(
                x_vec,
                state_base,
                slot,
                safe_col,
                w_base,
                channels,
                max_slots,
                row_live,
                state_elem=state_elem,
                weight_elem=weight_elem,
                time_first=time_first,
                track_slot=track_slot,
            )
            _store_vec8_f32(
                y_base, at_io, y_vec, io_elem, io_total, mem.CachePolicy.AGENT
            )


@flyc.jit
def run_dynamic_short_conv(
    ctx,
    x_base: fx.Int64,
    y_base: fx.Int64,
    state_base: fx.Int64,
    static_w_base: fx.Int64,
    dyn_w_base: fx.Int64,
    slot_base: fx.Int64,
    rows: int,
    kv_heads: int,
    head_dim: int,
    max_slots: int,
    io_f32: bool,
    state_f32: bool,
    weight_f32: bool,
    time_first: bool = False,
    track_slot_base: fx.Int64 | None = None,
):
    """Column-sliced dynamic W=4 ShortConv across ``ceil(kv_heads * head_dim / 128)`` CTAs."""
    channels = kv_heads * head_dim
    na = (channels + COLS - 1) // COLS
    wid = mem.readfirstlane(fx.Int32(ctx.xcd_worker))
    if wid < _i(na):
        tid = ctx.tid
        r16 = tid // _i(16)
        lane16 = tid % _i(16)
        col = wid * _i(COLS) + lane16 * _i(8)
        col_ok = col < _i(channels)
        safe_col = col_ok.select(col, _i(0))
        kv_head = safe_col // _i(head_dim)
        io_elem = fx.Float32 if io_f32 else fx.BFloat16
        state_elem = fx.Float32 if state_f32 else fx.BFloat16
        weight_elem = fx.Float32 if weight_f32 else fx.BFloat16
        io_total = rows * channels
        dyn_total = rows * kv_heads * 4

        for r_base in fx.range_constexpr(0, rows, 16):
            row = _i(r_base) + r16
            row_live = (row < _i(rows)) & col_ok
            safe_r = fx.min(row, _i(rows - 1))
            slot = mem.load(
                slot_base, safe_r, fx.Int32, 1, mem.CachePolicy.AGENT, extent=rows
            )
            track_slot = (
                mem.load(
                    track_slot_base,
                    safe_r,
                    fx.Int32,
                    1,
                    mem.CachePolicy.AGENT,
                    extent=rows,
                )
                if track_slot_base is not None
                else None
            )
            at_io = row_live.select(safe_r * _i(channels) + safe_col, _i(io_total))
            x_vec = _load_vec8_f32(
                x_base, at_io, io_elem, io_total, mem.CachePolicy.AGENT
            )
            at_dyn = row_live.select(
                (safe_r * _i(kv_heads) + kv_head) * _i(4), _i(dyn_total)
            )
            dyn_w_vec4 = mem.load(
                dyn_w_base,
                at_dyn,
                fx.Float32,
                4,
                mem.CachePolicy.AGENT,
                extent=dyn_total,
            )
            y_vec = dynamic_short_conv_vec8(
                x_vec,
                state_base,
                slot,
                safe_col,
                static_w_base,
                dyn_w_vec4,
                channels,
                max_slots,
                row_live,
                state_elem=state_elem,
                weight_elem=weight_elem,
                time_first=time_first,
                track_slot=track_slot,
            )
            _store_vec8_f32(
                y_base, at_io, y_vec, io_elem, io_total, mem.CachePolicy.AGENT
            )


# ---------------------------------------------------------------------------
# Standalone Slice-testable LayerSpec / Phase wrappers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticSConvConfig:
    rows: int
    channels: int
    sconv_slots: int = 16
    io_dtype: DType = DType.BF16
    state_dtype: DType = DType.F32
    weight_dtype: DType = DType.F32
    time_first: bool = False
    track_enabled: bool = False

    def __post_init__(self) -> None:
        for name in ("rows", "channels", "sconv_slots"):
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.channels % 8 != 0:
            raise ValueError(f"channels ({self.channels}) must be a multiple of 8")
        for name in ("io_dtype", "state_dtype", "weight_dtype"):
            if getattr(self, name) not in (DType.BF16, DType.F32):
                raise ValueError(f"{name} must be BF16 or F32")


@dataclass(frozen=True)
class DynamicSConvConfig:
    rows: int
    kv_heads: int = 1
    head_dim: int = 128
    sconv_slots: int = 16
    io_dtype: DType = DType.BF16
    state_dtype: DType = DType.F32
    weight_dtype: DType = DType.F32
    time_first: bool = False
    track_enabled: bool = False

    def __post_init__(self) -> None:
        for name in ("rows", "kv_heads", "head_dim", "sconv_slots"):
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.head_dim % 8 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be a multiple of 8")
        for name in ("io_dtype", "state_dtype", "weight_dtype"):
            if getattr(self, name) not in (DType.BF16, DType.F32):
                raise ValueError(f"{name} must be BF16 or F32")

    @property
    def channels(self) -> int:
        return self.kv_heads * self.head_dim


def static_constants(config: StaticSConvConfig) -> dict:
    return {
        "sc_rows": config.rows,
        "sc_channels": config.channels,
        "sc_slots": config.sconv_slots,
        "sc_io_f32": config.io_dtype is DType.F32,
        "sc_state_f32": config.state_dtype is DType.F32,
        "sc_weight_f32": config.weight_dtype is DType.F32,
        "sc_time_first": config.time_first,
        "sc_track": config.track_enabled,
    }


def dynamic_constants(config: DynamicSConvConfig) -> dict:
    return {
        "dsc_rows": config.rows,
        "dsc_kv_heads": config.kv_heads,
        "dsc_head_dim": config.head_dim,
        "dsc_slots": config.sconv_slots,
        "dsc_io_f32": config.io_dtype is DType.F32,
        "dsc_state_f32": config.state_dtype is DType.F32,
        "dsc_weight_f32": config.weight_dtype is DType.F32,
        "dsc_time_first": config.time_first,
        "dsc_track": config.track_enabled,
    }


@flyc.jit
def sconv_static_phase(ctx, rt, pages, bufs, *, site, step):
    run_static_short_conv(
        ctx,
        _ubase(bufs.sc_x),
        _ubase(bufs.sc_y),
        _ubase(bufs.sc_state),
        _ubase(bufs.sc_w),
        _ubase(bufs.sconv_slot),
        rt.sc_rows,
        rt.sc_channels,
        rt.sc_slots,
        rt.sc_io_f32,
        rt.sc_state_f32,
        rt.sc_weight_f32,
        rt.sc_time_first,
        _ubase(bufs.sconv_track_slot) if rt.sc_track else None,
    )


@flyc.jit
def sconv_dynamic_phase(ctx, rt, pages, bufs, *, site, step):
    run_dynamic_short_conv(
        ctx,
        _ubase(bufs.dsc_x),
        _ubase(bufs.dsc_y),
        _ubase(bufs.dsc_state),
        _ubase(bufs.dsc_w),
        _ubase(bufs.dsc_dyn_w),
        _ubase(bufs.sconv_slot),
        rt.dsc_rows,
        rt.dsc_kv_heads,
        rt.dsc_head_dim,
        rt.dsc_slots,
        rt.dsc_io_f32,
        rt.dsc_state_f32,
        rt.dsc_weight_f32,
        rt.dsc_time_first,
        _ubase(bufs.sconv_track_slot) if rt.dsc_track else None,
    )


def make_static_layer(config: StaticSConvConfig) -> LayerSpec:
    sc_x = Buffer("sc_x", config.io_dtype, Scope.DEVICE, config.rows * config.channels)
    sc_y = Buffer("sc_y", config.io_dtype, Scope.DEVICE, config.rows * config.channels)
    sc_state = Buffer(
        "sc_state",
        config.state_dtype,
        Scope.DEVICE,
        config.sconv_slots * config.channels * 3,
    )
    sc_w = Buffer("sc_w", config.weight_dtype, Scope.DEVICE, config.channels * 4)
    sconv_slot = Buffer("sconv_slot", DType.I32, Scope.DEVICE, config.rows)
    reads = [sc_x, sc_state, sc_w, sconv_slot]
    if config.track_enabled:
        reads.append(Buffer("sconv_track_slot", DType.I32, Scope.DEVICE, config.rows))
    phase = Phase(
        "sconv_static",
        sconv_static_phase,
        reads=tuple(reads),
        writes=(sc_y, sc_state),
        sync_before=Sync.GRID,
    )
    return LayerSpec("inkling2_sconv_static", (phase,))


def make_dynamic_layer(config: DynamicSConvConfig) -> LayerSpec:
    c = config.channels
    dsc_x = Buffer("dsc_x", config.io_dtype, Scope.DEVICE, config.rows * c)
    dsc_y = Buffer("dsc_y", config.io_dtype, Scope.DEVICE, config.rows * c)
    dsc_state = Buffer(
        "dsc_state", config.state_dtype, Scope.DEVICE, config.sconv_slots * c * 3
    )
    dsc_w = Buffer("dsc_w", config.weight_dtype, Scope.DEVICE, 4 * c)
    dsc_dyn_w = Buffer(
        "dsc_dyn_w", DType.F32, Scope.DEVICE, config.rows * config.kv_heads * 4
    )
    sconv_slot = Buffer("sconv_slot", DType.I32, Scope.DEVICE, config.rows)
    reads = [dsc_x, dsc_state, dsc_w, dsc_dyn_w, sconv_slot]
    if config.track_enabled:
        reads.append(Buffer("sconv_track_slot", DType.I32, Scope.DEVICE, config.rows))
    phase = Phase(
        "sconv_dynamic",
        sconv_dynamic_phase,
        reads=tuple(reads),
        writes=(dsc_y, dsc_state),
        sync_before=Sync.GRID,
    )
    return LayerSpec("inkling2_sconv_dynamic", (phase,))
