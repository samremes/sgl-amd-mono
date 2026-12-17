# SPDX-License-Identifier: Apache-2.0
"""CDNA4 DPP (Data-Parallel Primitives) wave and row reductions.

Self-contained leaf module (imports only ``flydsl`` and ``blocks/mem`` + ``blocks/primitives``)
so AST-closure exports stay minimal without pulling in full workgroup reductions.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from . import mem
from .primitives import i32

_ROW_DPP = (0xB1, 0x4E, 0x141, 0x140)
_ROW_KEEP = (0b0101, 0b0110, 0b1100, 0b1000)


def row_sum2_dpp(a0: fx.Float32, a1: fx.Float32) -> list[fx.Float32]:
    """16-lane row sum of 2 FP32 values via interleaved ``v_add_f32_dpp`` (8 VALUs vs 16 for 2x ``mem.row_reduce``)."""
    f32_t = ir.F32Type.get()
    ret_t = llvm.StructType.get_literal([f32_t, f32_t])
    # Leading s_nop 3 satisfies CDNA4 v_dot2c -> DPP VGPR read hazard since LLVM treats inline asm as opaque.
    asm = (
        "s_nop 3\n"
        "v_add_f32_dpp $0, $2, $2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $3, $3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_add_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_mirror row_mask:0xf bank_mask:0xf"
    )
    res = llvm.InlineAsmOp(
        ret_t,
        [fx.Float32(a0).ir_value(), fx.Float32(a1).ir_value()],
        asm,
        "=&v,=&v,v,v",
        has_side_effects=False,
    ).res
    return [fx.Float32(llvm.extractvalue(f32_t, res, [i])) for i in range(2)]


def row_sum4_dpp(
    a0: fx.Float32, a1: fx.Float32, a2: fx.Float32, a3: fx.Float32
) -> list[fx.Float32]:
    """16-lane row sum of 4 FP32 values via 16 interleaved ``v_add_f32_dpp`` (zero inter-stage ``s_nop``)."""
    f32_t = ir.F32Type.get()
    ret_t = llvm.StructType.get_literal([f32_t, f32_t, f32_t, f32_t])
    # Leading s_nop 3 satisfies CDNA4 v_dot2c -> DPP VGPR read hazard; 3 intervening VALUs cover inter-stage hazards.
    asm = (
        "s_nop 3\n"
        "v_add_f32_dpp $0, $4, $4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $5, $5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $6, $6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $7, $7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $1, $1, $1 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $2, $2, $2 row_mirror row_mask:0xf bank_mask:0xf\n"
        "v_add_f32_dpp $3, $3, $3 row_mirror row_mask:0xf bank_mask:0xf"
    )
    res = llvm.InlineAsmOp(
        ret_t,
        [
            fx.Float32(a0).ir_value(),
            fx.Float32(a1).ir_value(),
            fx.Float32(a2).ir_value(),
            fx.Float32(a3).ir_value(),
        ],
        asm,
        "=&v,=&v,=&v,=&v,v,v,v,v",
        has_side_effects=False,
    ).res
    return [fx.Float32(llvm.extractvalue(f32_t, res, [i])) for i in range(4)]


def wave_fmax_dpp(val: fx.Float32) -> fx.Float32:
    """Single-wave 64-lane FP32 max using native ``v_max_f32_dpp`` (half the instructions of ``mem.wave_reduce``)."""
    f32_t = ir.F32Type.get()
    # Leading s_nop 1 satisfies CDNA VALU->DPP 2-wait-state hazard since LLVM treats inline asm as opaque.
    asm = (
        "s_nop 1\n"
        "v_max_f32_dpp $0, $1, $1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "s_nop 1\n"
        "v_max_f32_dpp $0, $0, $0 row_mirror row_mask:0xf bank_mask:0xf"
    )
    row_max = fx.Float32(
        llvm.InlineAsmOp(
            f32_t,
            [fx.Float32(val).ir_value()],
            asm,
            "=&v,v",
            has_side_effects=False,
        ).res
    )
    r0 = mem.readlane(row_max, i32(0))
    r1 = mem.readlane(row_max, i32(16))
    r2 = mem.readlane(row_max, i32(32))
    r3 = mem.readlane(row_max, i32(48))
    return fx.max(fx.max(r0, r1), fx.max(r2, r3))


def _dpp_f32(val: fx.Float32, ctrl: int) -> fx.Float32:
    """Poison-old DPP move so AMDGPU LLVM folds ``update_dpp`` directly into ``v_add_f32_dpp``."""
    poison = llvm.PoisonOp(T.i32).result
    bits = fx.Float32(val).bitcast(fx.Int32).ir_value()
    moved = fx.rocdl.update_dpp(T.i32, poison, bits, ctrl, 0xF, 0xF, False)
    return fx.Int32(moved).bitcast(fx.Float32)


def _dpp_swap_f32(level: int, x: fx.Float32, y: fx.Float32):
    swap = fx.rocdl.permlane16_swap if level == 4 else fx.rocdl.permlane32_swap
    pair = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        fx.Float32(x).bitcast(fx.Int32).ir_value(),
        fx.Float32(y).bitcast(fx.Int32).ir_value(),
        False,
        False,
    )
    return (
        fx.Int32(llvm.extractvalue(T.i32, pair, [0])).bitcast(fx.Float32),
        fx.Int32(llvm.extractvalue(T.i32, pair, [1])).bitcast(fx.Float32),
    )


def lane_halving_masks(lane):
    """Precompute the 4 lane-parity masks shared across DPP halving reductions."""
    masks = []
    for k in range(4):
        parity = i32(0)
        for b in range(4):
            if (_ROW_KEEP[k] >> b) & 1:
                parity = parity ^ (lane >> i32(b))
        masks.append((parity & i32(1)) != i32(0))
    return masks


def halve_sums_dpp(items: list[fx.Float32], high_masks, *, depth: int) -> fx.Float32:
    """Poison-old DPP halving reduction over ``2**depth`` lanes (16 or 64) for ``<= 2**depth`` items."""
    n = len(items)
    q = 1 << (n - 1).bit_length()
    levels = q.bit_length() - 1
    slots: list[fx.Float32 | None] = [None] * q
    for l in range(n):
        idx = sum(
            (((l & _ROW_KEEP[k]).bit_count() & 1) if k < 4 else ((l >> k) & 1))
            << (levels - 1 - k)
            for k in range(levels)
        )
        slots[idx] = fx.Float32(items[l])
    for k in range(depth):
        if k >= levels:
            if k < 4:
                slots = [
                    None if s is None else s + _dpp_f32(s, _ROW_DPP[k]) for s in slots
                ]
            else:
                nxt = []
                for s in slots:
                    if s is None:
                        nxt.append(None)
                    else:
                        x, y = _dpp_swap_f32(k, s, s)
                        nxt.append(x + y)
                slots = nxt
        else:
            half = len(slots) // 2
            nxt = []
            for a, b in zip(slots[:half], slots[half:]):
                if a is None and b is None:
                    nxt.append(None)
                elif a is None or b is None:
                    v = a if a is not None else b
                    if k < 4:
                        nxt.append(v + _dpp_f32(v, _ROW_DPP[k]))
                    else:
                        x, y = _dpp_swap_f32(k, v, v)
                        nxt.append(x + y)
                elif k >= 4:
                    x, y = _dpp_swap_f32(k, a, b)
                    nxt.append(x + y)
                else:
                    keep = high_masks[k].select(b, a)
                    send = high_masks[k].select(a, b)
                    nxt.append(keep + _dpp_f32(send, _ROW_DPP[k]))
            slots = nxt
    return slots[0]


__all__ = [
    "halve_sums_dpp",
    "lane_halving_masks",
    "row_sum2_dpp",
    "row_sum4_dpp",
    "wave_fmax_dpp",
]
