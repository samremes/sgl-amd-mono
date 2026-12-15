# SPDX-License-Identifier: Apache-2.0
"""Wide global accesses through buffer descriptors.

A descriptor view keeps the base in SGPRs and a 32-bit offset per access, so
one view spans at most 4 GiB; tensors larger than that are addressed from a
64-bit base per matrix (per layer, per expert).  The base must be uniform
across the wave: a lane-varying base (a per-lane gather row) faults, so
gathers put the row in ``index`` instead.

Cache policy for data other workers exchange: ``AGENT`` sets ``sc1``, the
bits the LLVM AMDGPU memory model uses for agent-scope monotonic atomics on
gfx942/gfx950 (the runtime's scalar device-scope accessors), so a vector
access follows the same coherence path.  ``SYSTEM`` sets ``sc0`` as well, the
bits of a system-scope monotonic access.
"""

from __future__ import annotations

from enum import IntFlag

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

VEC = 8  # bf16 elements per 16-byte access


class CachePolicy(IntFlag):
    """The ``sc0``/``sc1`` bits of a buffer access."""

    CACHED = 0
    SC0 = 0x1
    NT = 0x2
    SC1 = 0x10
    AGENT = SC1
    SYSTEM = SC0 | SC1


_ATOMS = {
    16: fx.rocdl.BufferCopy128b,
    8: fx.rocdl.BufferCopy64b,
    4: fx.rocdl.BufferCopy32b,
    2: fx.rocdl.BufferCopy16b,
    1: fx.rocdl.BufferCopy8b,
}
_MAX_ELEMS = 0xFFFFFFFF


def base_i64(tensor) -> fx.Int64:
    """Byte address of a tensor kernel argument (an ``Int64`` is already one)."""

    if isinstance(tensor, fx.Int64):
        return tensor
    raw = extract_to_ir_values(tensor)[0]
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


def _view(base, elem, unit_elems, extent=None):
    """``extent`` limits the descriptor to that many elements: an access at or past
    it is dropped by the hardware (a store) or returns zero (a load)."""

    layout = fx.make_layout(
        (_MAX_ELEMS if extent is None else extent, unit_elems), (1, 1)
    )
    pointer = fx.PointerType.get(
        elem.ir_type, address_space=fx.AddressSpace.Global, alignment=elem.width // 8
    )
    view = fx.make_view(fx.inttoptr(pointer, base), layout)
    if extent is None:
        return fx.rocdl.make_buffer_tensor(view)
    return fx.rocdl.make_buffer_tensor(
        view, num_records_bytes=fx.Int64(extent * elem.width // 8)
    )


def load(base, index, elem=fx.Float32, n=1, policy=CachePolicy.CACHED, extent=None):
    """``n`` consecutive elements at element ``index`` from byte address ``base``; with ``extent``, an index at or
    past it reads zeros without a memory access."""

    view = _view(base, elem, n, extent)
    fragment = fx.make_rmem_tensor(n, elem)
    fx.copy(
        fx.make_copy_atom(_ATOMS[n * elem.width // 8](policy), elem),
        fx.slice(view, (index, None)),
        fragment,
    )
    value = Vec(fragment.load())
    return value[0] if n == 1 else value


def bf16_at(base, index):
    return fx.BFloat16(load(base, index, fx.BFloat16, 1)).to(fx.Float32)


def bf16_vec(base, index, n: int = VEC):
    """``n`` bf16 as f32, at an element index that is a multiple of ``n``."""

    return fx.Vector(load(base, index, fx.BFloat16, n)).to(fx.Float32)


def store(
    base, index, value, elem=fx.Float32, n=1, policy=CachePolicy.CACHED, extent=None
):
    view = _view(base, elem, n, extent)
    fragment = fx.make_rmem_tensor(n, elem)
    fragment.store(Vec.from_elements([value], elem) if n == 1 else Vec(value))
    fx.copy(
        fx.make_copy_atom(_ATOMS[n * elem.width // 8](policy), elem),
        fragment,
        fx.slice(view, (index, None)),
    )


def gather(address, elem, n=1):
    """``n`` consecutive elements at a per-lane 64-bit byte ``address`` (no descriptor)."""

    pointer = fx.PointerType.get(
        elem.ir_type,
        address_space=fx.AddressSpace.Global,
        alignment=n * elem.width // 8,
    )
    return fx.generic_load(fx.inttoptr(pointer, address), dtype=elem, count=n)


def gather_bytes(row_bytes: int, threads: int = 256) -> int:
    """LDS bytes ``gather_rows_lds`` writes for sixteen rows of ``row_bytes``: whole workgroup rounds."""

    return -(-16 * row_bytes // (threads * 16)) * threads * 16


def gather_rows_lds(
    base,
    rows,
    row_bytes: int,
    page,
    tid,
    *,
    threads: int = 256,
    policy=CachePolicy.AGENT,
):
    """DMA sixteen gathered rows to a contiguous i32 LDS page (gfx950).

    ``rows(token)`` returns a valid source row even for padded tokens. The caller
    waits for the async mark and barriers before reading or reusing ``page``.
    ``policy`` is the loads' cache policy: the default ``AGENT`` reads rows other
    workers wrote earlier in the launch, past stale lines in this XCD's L2 (FlyDSL's
    DMA copy atom has no policy, so the op is emitted directly).  When the rows end
    inside a workgroup round, the round's later transactions copy the last row's last
    vector again into the page past the rows: the page holds ``gather_bytes``.
    """

    if row_bytes % 16:
        raise ValueError("gathered rows must be whole 16-byte transactions")
    vectors = row_bytes // 16
    total = 16 * vectors
    ownership = fx.make_layout((16, vectors), (vectors, 1))
    global_ptr, shared_ptr = (
        ir.Type.parse("!llvm.ptr<1>"),
        ir.Type.parse("!llvm.ptr<3>"),
    )
    wave = tid // fx.Int32(64)
    lds = fx.Int32(fx.ptrtoint(page.ptr))
    for r in fx.range_constexpr(-(-total // threads)):
        transaction = tid + fx.Int32(r * threads)
        if (r + 1) * threads > total:
            transaction = fx.min(transaction, fx.Int32(total - 1))
        token, vector = fx.idx2crd(transaction, ownership).unpack()
        address = (
            base
            + fx.Int64(rows(token)) * fx.Int64(row_bytes)
            + fx.Int64(vector) * fx.Int64(16)
        )
        # The DMA adds the lane's 16-byte offset to this wave-uniform LDS base.
        dst = readfirstlane(lds + wave * fx.Int32(1024) + fx.Int32(r * threads * 16))
        fx.rocdl.global_load_async_lds(
            llvm.IntToPtrOp(global_ptr, address.ir_value()).result,
            llvm.IntToPtrOp(shared_ptr, dst.ir_value()).result,
            16,
            0,
            aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(policy)),
        )


# DPP moves that, combined in turn, reduce each 16-lane row: quad xor 1, quad
# xor 2, row_half_mirror, row_mirror.  The first 1, 2 or 3 reduce each 2, 4 or 8 lanes.
_ROW_REDUCE_DPP = (0xB1, 0x4E, 0x141, 0x140)


# DPP moves that reduce the lanes of each class inside a 16-lane row, the class being the
# lane number modulo 4 (row_ror:4, row_ror:8).
_CLASS_REDUCE_DPP = {4: (0x124, 0x128)}


def _bits(v):
    return v.bitcast(fx.Int32).ir_value()


def group_reduce(value, combine, lanes: int):
    """``combine`` over each aligned group of ``lanes`` (2, 4, 8 or 16) lanes of a wave
    for a 32-bit Numeric, every lane of the group receiving its group's result."""

    if lanes not in (2, 4, 8, 16):
        raise ValueError(
            f"a DPP group reduction covers 2, 4, 8 or 16 lanes, got {lanes}"
        )
    dtype = type(value)
    for ctrl in _ROW_REDUCE_DPP[: lanes.bit_length() - 1]:
        moved = fx.rocdl.update_dpp(
            T.i32, _bits(value), _bits(value), ctrl, 0xF, 0xF, False
        )
        value = combine(value, fx.Int32(moved).bitcast(dtype))
    return value


def row_reduce(value, combine):
    """``combine`` over each 16-lane row of a wave for a 32-bit Numeric, every
    lane of the row receiving its row's result."""

    return group_reduce(value, combine, 16)


def wave_reduce(value, combine):
    """``combine`` over a wave64's lanes for a 32-bit Numeric, every lane receiving
    it: DPP inside each 16-lane row, then the four rows by ``readlane``."""

    dtype = type(value)
    value = row_reduce(value, combine)
    rows = [
        fx.Int32(fx.rocdl.readlane(T.i32, _bits(value), fx.Int32(16 * r))).bitcast(
            dtype
        )
        for r in range(4)
    ]
    return combine(combine(rows[0], rows[1]), combine(rows[2], rows[3]))


def class_reduce(value, combine, classes: int):
    """``combine`` over the lanes of each 16-lane row that share ``lane % classes``
    (only 4 is defined), for a 32-bit Numeric; every lane receives its class's result."""

    dtype = type(value)
    for ctrl in _CLASS_REDUCE_DPP[classes]:
        moved = fx.rocdl.update_dpp(
            T.i32, _bits(value), _bits(value), ctrl, 0xF, 0xF, False
        )
        value = combine(value, fx.Int32(moved).bitcast(dtype))
    return value


def readlane(value, lane):
    """Lane ``lane`` (an int or a wave-uniform Int32) of a 32-bit Numeric, as a wave-uniform value."""

    dtype = type(value)
    return fx.Int32(fx.rocdl.readlane(T.i32, _bits(value), fx.Int32(lane))).bitcast(
        dtype
    )


def readfirstlane(value):
    """The first active lane's value of an Int32, as a wave-uniform value held in a
    scalar register."""

    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _bits(value)))


def wave_sum(value):
    return wave_reduce(fx.Float32(value), lambda a, b: a + b)


# The partner on each ``_ROW_REDUCE_DPP`` level is the lane xor 1, 2, 7 and 15. In ``wave_sums`` the
# parity of these lane bits picks the half a lane keeps there: bit 0 ^ bit 2, bit 1 ^ bit 2,
# bit 2 ^ bit 3, bit 3. A level's partners agree on every earlier level's choice, so they hold
# the same values.
_ROW_KEEP = (0b0101, 0b0110, 0b1100, 0b1000)


def _keeps_high(lane: int, level: int) -> int:
    return (
        bin(lane & _ROW_KEEP[level]).count("1") & 1 if level < 4 else lane >> level & 1
    )


def _swap(level: int, x, y):
    """``v_permlane16_swap`` (level 4) or ``v_permlane32_swap`` (level 5) of ``(x, y)``."""

    swap = fx.rocdl.permlane16_swap if level == 4 else fx.rocdl.permlane32_swap
    pair = swap(
        llvm.StructType.get_literal([T.i32, T.i32]), _bits(x), _bits(y), False, False
    )
    return [
        fx.Int32(llvm.extractvalue(T.i32, pair, [j])).bitcast(fx.Float32)
        for j in range(2)
    ]


def _dpp(value, level: int):
    return fx.Int32(
        fx.rocdl.update_dpp(
            T.i32, _bits(value), _bits(value), _ROW_REDUCE_DPP[level], 0xF, 0xF, False
        )
    ).bitcast(fx.Float32)


def wave_sums(items, lane, lanes: int = 64):
    """``wave_sum`` of every value of ``items[l]`` for lane ``l``, in fewer instructions.

    ``items`` is a power-of-two list (at most ``lanes``) of equal-length lists of Float32, or ``None``
    for an unused item. Lane ``l < len(items)`` receives ``[wave_sum(v) for v in items[l]]``;
    other lanes and the lanes of ``None`` items receive junk. With ``lanes`` 32 the sums are over each
    half-wave instead, lane ``32 + l`` receiving the upper half's. Each sum is bitwise
    ``wave_sum``'s: the same add tree over the lanes, level by level (lane bits 0 to 5), with
    the operands of some adds swapped. On the first log2(len(items)) levels each lane keeps half
    of its values and receives its partner's copy of that half, so an add serves one item
    instead of all of them."""

    if lanes not in (32, 64):
        raise ValueError(f"wave_sums sums over 32 or 64 lanes, got {lanes}")
    q = len(items)
    levels, depth = q.bit_length() - 1, lanes.bit_length() - 1
    if q != 1 << levels or levels > depth:
        raise ValueError(f"wave_sums takes a power of two up to {lanes} items, got {q}")
    # The lane holding position p after the halving levels: position bit levels-1-k is the
    # lane's choice on level k.
    slots = [None] * q
    for l in range(q):
        slots[sum(_keeps_high(l, k) << (levels - 1 - k) for k in range(levels))] = (
            items[l]
        )
    high = [None] * 4
    for k in range(min(levels, 4)):
        bits = [b for b in range(4) if _ROW_KEEP[k] >> b & 1]
        parity = fx.Int32(0)
        for b in bits:
            parity = parity ^ (lane >> fx.Int32(b))
        high[k] = (parity & fx.Int32(1)) != fx.Int32(0)
    for k in range(depth):
        if k >= levels:
            slots = [
                None if s is None else [_reduce_level(v, k) for v in s] for s in slots
            ]
            continue
        lo, hi = slots[: len(slots) // 2], slots[len(slots) // 2 :]
        slots = [_halve(a, b, k, high[k] if k < 4 else None) for a, b in zip(lo, hi)]
    return slots[0]


def _reduce_level(value, level: int):
    if level < 4:
        return value + _dpp(value, level)
    x, y = _swap(level, value, value)
    return x + y


def _halve(lo, hi, level: int, keeps_high):
    """One halving level over the paired items ``lo`` and ``hi`` (either may be ``None``)."""

    if lo is None and hi is None:
        return None
    if lo is None or hi is None:
        return [_reduce_level(v, level) for v in lo or hi]
    if level >= 4:
        # Lanes of even rows (level 4) or of the low half (level 5) keep ``lo``.
        out = []
        for a, b in zip(lo, hi):
            x, y = _swap(level, a, b)
            out.append(x + y)
        return out
    out = []
    for a, b in zip(lo, hi):
        keep, send = keeps_high.select(b, a), keeps_high.select(a, b)
        out.append(keep + _dpp(send, level))
    return out
