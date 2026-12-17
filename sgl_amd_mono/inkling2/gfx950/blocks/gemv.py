# SPDX-License-Identifier: Apache-2.0
"""Wave-owned weight-row GEMVs over activations staged in an LDS page.

``dots`` is the one GEMV core: a wave owns whole weight rows, issues every
16-byte weight load of its rows before the first FMA (one wave per SIMD hides
latency only through loads in flight), reads the activations from LDS and
reduces across the wave.  Activations come from a bf16 page; the products
are ``v_dot2_f32_bf16`` on packed pairs straight from the load registers (fp8
weights convert exactly to bf16 pairs first), accumulated in fp32.

Weights are read through a ``Stack`` whose ``Codec`` decodes one storage
format (``quant.Format``): bf16, fp8 E4M3 with a bf16 scale per 128x128
block, or MXFP4 with an E8M0 scale per 32 columns of a row.  A new format
needs a codec: its load width, conversion to bf16 pairs and scale lookup.

A ``Plan`` is a GEMV phase's work split into units dealt round-robin over the
grid's waves.  ``pipelined`` stages the activations and runs every unit with
the next unit's loads in flight; ``prefetch_hook`` issues the first unit's
loads before the phase's grid sync.  Everything here assumes ``THREADS``
threads per workgroup.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from .. import formats
from .. import runtime_core as rtm
from . import mem
from .mem import VEC
from .primitives import (
    LANES,
    THREADS,
    WAVES,
    e8m0_group_offset,
    e8m0_row_offset,
    f32,
    i32,
)

BF16 = 2


def row_base(tensor, matrix, row, row_elems: int, matrix_rows: int):
    """Byte address of a bf16 stack row; an Int64 base starts at matrix 0."""

    base = tensor if isinstance(tensor, fx.Int64) else mem.base_i64(tensor)
    return base + (fx.Int64(matrix) * fx.Int64(matrix_rows) + fx.Int64(row)) * fx.Int64(
        row_elems * BF16
    )


class Codec(rtm.TraceInvariant):
    """How a wave reads one weight format: ``vec`` elements per 16-byte lane load,
    converted to bf16 pairs, and for block-scaled formats the scale of a lane's chunk.
    ``elem`` is the type a load moves (fp4 moves its Int32 words) and ``bits`` the
    stored width of one element.  In the 16x16 shuffled layout the chunk at column
    ``kk`` of a row is at byte ``16 * kk`` from the row's base (see ``Stack.row``,
    ``Stack.group``).  A scale applies to a whole lane chunk, or to a block that holds
    whole chunks."""

    def __init__(self, fmt: formats.Format):
        if fmt.element is formats.Element.BF16:
            self.elem, self.bits, self.vec = fx.BFloat16, 16, 8
        elif fmt.element is formats.Element.FP8_E4M3:
            self.elem, self.bits, self.vec = fx.Float8E4M3FN, 8, 16
        elif fmt.element is formats.Element.FP4_E2M1:
            self.elem, self.bits, self.vec = fx.Int32, 4, 32
        else:
            raise NotImplementedError(f"no device decoder for {fmt.name} weights")
        if fmt.scale is None:
            self.scale_elem = None
        elif fmt.scale is formats.Element.BF16:
            self.scale_elem = fx.BFloat16
        elif fmt.scale is formats.Element.E8M0:
            self.scale_elem = fx.Uint8
        elif fmt.scale is formats.Element.FP32:
            self.scale_elem = fx.Float32
        else:
            raise NotImplementedError(f"no device decoder for {fmt.scale.value} scales")
        self.fmt = fmt
        self.shuffled = fmt.layout is formats.Layout.SHUFFLE_16X16
        if self.shuffled and self.vec * self.bits != 128:
            raise ValueError(
                f"{fmt.name}: a lane load must be one 16-byte piece of the shuffled tile"
            )
        self.per_channel = fmt.per_channel
        self.block = fmt.block if (fmt.scaled and not self.per_channel) else None
        self.scale_shuffled = self.shuffled and fmt.element is formats.Element.FP4_E2M1
        self.scale_transposed = fmt.layout is formats.Layout.ROWS_SCALE_T
        """Scales ``[cols / 32, rows]``: a row's next group is ``rows`` bytes on (``scale_index``)."""
        if self.block is not None and self.block[1] % self.vec:
            raise ValueError(f"{fmt.name}: a lane load must not straddle a scale block")

    @property
    def scale_bytes(self) -> int:
        return self.scale_elem.width // 8

    def row_bytes(self, cols: int) -> int:
        return cols * self.bits // 8

    def _load(self, base, index, policy=mem.CachePolicy.CACHED):
        return mem.load(
            base, index, self.elem, self.vec * self.bits // self.elem.width, policy
        )

    def load(self, base, kk):
        """The chunk at logical column ``kk`` of a row (``base`` is the row's first 16 bytes)."""

        if self.shuffled:
            return self.load_at(base, kk * i32(256 // self.vec))
        per = self.elem.width // self.bits
        return self._load(base, kk if per == 1 else kk >> i32(per.bit_length() - 1))

    def load_at(self, base, byte, policy=mem.CachePolicy.CACHED):
        """The chunk at byte offset ``byte`` (a multiple of the load size) from ``base``."""

        shift = (self.elem.width // 8).bit_length() - 1
        return self._load(base, byte if shift == 0 else byte >> i32(shift), policy)

    def chunk_offset(self, kk, const=i32):
        """Bytes from a row's first chunk to the chunk at logical column ``kk`` (``const`` builds the constants:
        ``int`` evaluates the mapping on host integers or tensors)."""

        return (
            kk * const(256 // self.vec)
            if self.shuffled
            else kk * const(self.bits) >> const(3)
        )

    def scale_index(self, group, rows: int = 0, const=i32):
        """Scale elements from a row's own scale offset (``Stack.lane_offsets``) to scale block column ``group``:
        ``e8m0_group_offset`` when shuffled, ``rows`` a group when transposed, else one."""

        if self.scale_shuffled:
            return e8m0_group_offset(group, const)
        if self.scale_transposed:
            return group * const(rows)
        return group

    def pairs(self, raw):
        """The loaded elements as packed bf16 pairs, in column order (exact for fp8 and fp4)."""

        words = fx.Vector(raw).bitcast(fx.Int32)
        words = [words[i] for i in range(self.vec * self.bits // 32)]
        if self.elem is fx.BFloat16:
            return [_pair(w) for w in words]
        one = fx.Float32(f32(1.0)).ir_value()
        if self.bits == 4:
            return [
                fx.Vector(
                    fx.rocdl.cvt_scalef32_pk_bf16_fp4(
                        T.vec(2, T.bf16), fx.Int32(w).ir_value(), one, sel
                    )
                )
                for w in words
                for sel in range(4)
            ]
        return [
            fx.Vector(
                fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), fx.Int32(w).ir_value(), one, high
                )
            )
            for w in words
            for high in (False, True)
        ]

    def gather(self, address):
        """One lane load (``vec`` elements, 16 bytes) at a per-lane byte ``address``
        as bf16.  A global load of an fp8 vector has no LLVM type, so fp8 loads i32
        words."""

        if self.bits == 4:
            raise NotImplementedError(
                f"{self.fmt.name}: only the n-gram table is gathered, and it is fp8"
            )
        if self.elem is fx.BFloat16:
            return fx.Vector(mem.gather(address, fx.BFloat16, self.vec))
        pairs = self.pairs(fx.Vector(mem.gather(address, fx.Int32, 4)))
        words = [p.bitcast(fx.Int32)[0] for p in pairs]
        return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)

    def scale(self, scale_row, kk, rows: int = 0):
        """A lane chunk's scale as stored, unconverted: widening it where it is loaded
        lets the scheduler wait for each scale load in turn.  ``rows`` is the matrix's, for transposed scales."""

        bc = self.block[1]
        index = kk >> i32(bc.bit_length() - 1) if bc & (bc - 1) == 0 else kk // i32(bc)
        index = self.scale_index(index, rows)
        return self.scale_elem(mem.load(scale_row, index, self.scale_elem, 1))

    def scale_f32(self, scale):
        """The f32 value of a stored scale: an E8M0 byte is the exponent field of ``2 ** (byte - 127)``
        (byte 0 is 0 here, not 2 ** -127)."""

        if self.scale_elem is fx.Uint8:
            return (scale.to(fx.Int32) << i32(23)).bitcast(fx.Float32)
        return scale.to(fx.Float32)


class Row:
    """One weight row: its byte address, its scale row (if blocked), optional per-channel fp32 scale address,
    and codec.  ``rows`` is the matrix's, the group stride of transposed scales."""

    def __init__(self, base, scale, codec: Codec, rows: int = 0, row_scale=None):
        self.base, self.scale, self.codec, self.rows, self.row_scale = (
            base,
            scale,
            codec,
            rows,
            row_scale,
        )

    def load(self, kk):
        """The chunk at logical column ``kk``."""

        return self.codec.load(self.base, kk)

    def load_scale(self, kk):
        """The stored scale of the chunk at logical column ``kk``."""

        return self.codec.scale(self.scale, kk, self.rows)


class LaneRow(Row):
    """A row that may differ between the lanes of a wave: the matrix's (uniform) data and scale bases with the row's
    per-lane offsets, so every load keeps a uniform buffer base (a per-lane base would make the compiler loop over
    the lanes' distinct rows)."""

    def __init__(self, base, offset, scale, scale_offset, codec: Codec, rows: int = 0):
        super().__init__(base, scale, codec, rows)
        self.offset, self.scale_offset = offset, scale_offset

    def load(self, kk):
        return self.codec.load_at(self.base, self.offset + self.codec.chunk_offset(kk))

    def load_scale(self, kk):
        codec = self.codec
        bc = codec.block[1]
        group = kk >> i32(bc.bit_length() - 1) if bc & (bc - 1) == 0 else kk // i32(bc)
        group = codec.scale_index(group, self.rows)
        return codec.scale_elem(
            mem.load(self.scale, self.scale_offset + group, codec.scale_elem, 1)
        )


class Stack(rtm.TraceInvariant):
    """``[..., rows, cols]`` weight matrices of one format, flat-indexed by matrix and ``gap`` bytes apart
    (``quant.spaced``); the scales stay dense. ``data`` and ``scale`` may instead be
    wave-uniform ``fx.Int64`` byte bases: matrix 0 starts at each supplied base.
    A per-layer pointer must use matrix 0 (inner expert indices still apply)."""

    def __init__(
        self,
        data,
        rows: int,
        cols: int,
        fmt: formats.Format = formats.BF16,
        scale=None,
        *,
        gap: int = 0,
    ):
        self.codec = Codec(fmt)
        if self.codec.shuffled and (rows % 16 or cols % 32):
            raise ValueError(
                f"the 16x16 shuffled layout needs rows % 16 == 0 and cols % 32 == 0, got {rows}x{cols}"
            )
        if gap < 0 or gap % 16:
            raise ValueError(
                f"the gap between matrices must be a non-negative multiple of 16 bytes, got {gap}"
            )
        self.rows, self.cols = rows, cols
        self.matrix_bytes = rows * self.codec.row_bytes(cols) + gap
        self.base = data if isinstance(data, fx.Int64) else mem.base_i64(data)
        self.scale_base = (
            (scale if isinstance(scale, fx.Int64) else mem.base_i64(scale))
            if (self.codec.block is not None or self.codec.per_channel)
            else None
        )

    def row(self, matrix, row) -> Row:
        row_bytes = self.codec.row_bytes(self.cols)
        row_scale = (
            self.scale_base
            + (fx.Int64(matrix) * fx.Int64(self.rows) + fx.Int64(row)) * fx.Int64(4)
            if self.codec.per_channel
            else None
        )
        if self.codec.shuffled:
            # The row's first chunk is at ``16 * (row % 16)`` in its tile; the chunks follow at 256 bytes.
            base = (
                self.matrix_base(matrix)
                + fx.Int64(row >> i32(4)) * fx.Int64(16 * row_bytes)
                + fx.Int64((row & i32(15)) * i32(16))
            )
            scale = None
            if self.codec.scale_shuffled:
                scale = self.scale_matrix_base(matrix) + fx.Int64(
                    e8m0_row_offset(row, formats.scale_groups(self.cols))
                )
            elif self.codec.block is not None:
                raise ValueError(
                    f"{self.codec.fmt.name}: shuffled rows with per-row block scales are not read singly"
                )
            return Row(base, scale, self.codec, row_scale=row_scale)
        base = self.matrix_base(matrix) + fx.Int64(row) * fx.Int64(row_bytes)
        scale = None
        if self.codec.scale_transposed:
            return Row(
                base,
                self.scale_matrix_base(matrix) + fx.Int64(row),
                self.codec,
                self.rows,
            )
        if self.codec.block is not None:
            br, bc = self.codec.block
            srow = fx.Int64(matrix) * fx.Int64(self.rows // br) + fx.Int64(
                row // i32(br)
            )
            scale = self.scale_base + srow * fx.Int64(
                self.cols // bc * self.codec.scale_bytes
            )
        return Row(base, scale, self.codec, row_scale=row_scale)

    def lane_row(self, matrix, row) -> LaneRow:
        """``row(matrix, row)`` for a ``row`` that differs between lanes."""

        codec = self.codec
        if codec.per_channel:
            raise NotImplementedError(
                f"{codec.fmt.name}: per-channel scales are not supported in lane_row"
            )
        if codec.shuffled and codec.block is not None and not codec.scale_shuffled:
            raise ValueError(
                f"{codec.fmt.name}: shuffled rows with per-row block scales are not read singly"
            )
        offset, scale_offset = self.lane_offsets(row)
        scale = None if scale_offset is None else self.scale_matrix_base(matrix)
        return LaneRow(
            self.matrix_base(matrix), offset, scale, scale_offset, codec, self.rows
        )

    def lane_offsets(self, row, const=i32):
        """``(data, scale)``: row ``row``'s offsets from its matrix's data base in bytes and from its scale base in
        scale elements (``None`` without block scales).  ``Codec.chunk_offset`` and ``Codec.scale_index`` step to a
        column's chunk and scale; ``const=int`` evaluates the mapping on the host."""

        codec, row_bytes = self.codec, self.codec.row_bytes(self.cols)
        scale_offset = None
        if codec.shuffled:
            offset = (row >> const(4)) * const(16 * row_bytes) + (
                row & const(15)
            ) * const(16)
            if codec.scale_shuffled:
                scale_offset = e8m0_row_offset(
                    row, formats.scale_groups(self.cols), const
                )
        else:
            offset = row * const(row_bytes)
            if codec.scale_transposed:
                scale_offset = row
            elif codec.block is not None:
                br, bc = codec.block
                scale_offset = row // const(br) * const(self.cols // bc)
        return offset, scale_offset

    def matrix_base(self, matrix) -> fx.Int64:
        """Byte address of matrix ``matrix``."""

        return self.base + fx.Int64(matrix) * fx.Int64(self.matrix_bytes)

    def scale_matrix_base(self, matrix) -> fx.Int64:
        """Byte address of matrix ``matrix``'s block scales."""

        br, bc = self.codec.block
        if self.codec.scale_shuffled:
            return self.scale_base + fx.Int64(matrix) * fx.Int64(
                self.rows * formats.scale_groups(self.cols)
            )
        return self.scale_base + fx.Int64(matrix) * fx.Int64(
            self.rows // br * (self.cols // bc) * self.codec.scale_bytes
        )

    def group(self, g, r, size: int):
        """Row ``size * g + r`` of a matrix as ``(byte offset of its first 16-byte chunk,
        bytes between its chunks)``.  In the shuffled layout the rows of a group share
        ``16 * size`` bytes of each 128-byte line, and ``size`` must divide the 16 rows of a
        tile and be a power of two."""

        row_bytes = self.codec.row_bytes(self.cols)
        if self.codec.shuffled:
            per_tile = 16 // size
            if size & (size - 1) or per_tile * size != 16:
                raise ValueError(
                    f"a row group of the shuffled layout must divide a 16-row tile, got {size}"
                )
            return (
                (g >> i32(per_tile.bit_length() - 1)) * i32(16 * row_bytes)
                + (g & i32(per_tile - 1)) * i32(16 * size)
                + r * i32(16),
                256,
            )
        return (g * i32(size) + r) * i32(row_bytes), 16


def _chunks(lane, k: int, vec: int, lanes: int = LANES):
    """A lane's chunk columns when ``lanes`` lanes (``lane`` counted among them) share a row: chunk ``i`` is the
    ``i``-th run of ``lanes`` consecutive chunks; past ``k`` a lane loads column 0 (``valid`` false)."""

    chunk = lanes * vec
    count = -(-k // chunk)
    ks = [i32(i * chunk) + lane * i32(vec) for i in range(count)]
    valid = None
    if k % chunk:
        valid = ks[-1] < i32(k)
        ks[-1] = valid.select(ks[-1], i32(0))
    return ks, valid


def _pair(word):
    return fx.Vector.from_elements([word], fx.Int32).bitcast(fx.BFloat16)


def _page_pairs(page, index, n: int):
    """``n`` bf16 of a bf16 page from ``index`` as packed pairs, without widening."""

    words = page.vread(index, n).bitcast(fx.Int32)
    return [_pair(words[i]) for i in range(n // 2)]


def _dot2(a, b, acc):
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16(
            T.f32, a.ir_value(), b.ir_value(), fx.Float32(acc).ir_value(), clamp=False
        ).result
    )


class _Reader:
    """A row's loads for every chunk, issued at construction, converted on demand."""

    def __init__(self, lane, row: Row, k: int, lanes: int = LANES):
        self.codec = row.codec
        self.ks, self.valid = _chunks(lane, k, row.codec.vec, lanes)
        self.raw = [row.load(kk) for kk in self.ks]
        self.scales = (
            None if row.scale is None else [row.load_scale(kk) for kk in self.ks]
        )
        self.row_scale = (
            None
            if row.row_scale is None
            else fx.Float32(mem.load(row.row_scale, i32(0), fx.Float32, 1))
        )

    def values(self):
        """Raw loads as i32 words: a loop cannot carry fp8 vectors through lowering."""

        words = [fx.Vector(r).bitcast(fx.Int32).ir_value() for r in self.raw]
        out = words + [x.ir_value() for x in self.scales or []]
        if self.row_scale is not None:
            out.append(self.row_scale.ir_value())
        return out

    def rebuilt(self, values):
        out = object.__new__(_Reader)
        out.codec, out.ks, out.valid = self.codec, self.ks, self.valid
        n = len(self.raw)
        out.raw = [fx.Vector(v) for v in values[:n]]
        ns = len(self.scales) if self.scales is not None else 0
        out.scales = (
            None
            if self.scales is None
            else [self.codec.scale_elem(v) for v in values[n : n + ns]]
        )
        out.row_scale = None if self.row_scale is None else fx.Float32(values[n + ns])
        return out

    def _masked(self, i):
        return i == len(self.ks) - 1 and self.valid is not None

    def pairs(self, i):
        values = self.codec.pairs(self.raw[i])
        if self._masked(i):
            zero = fx.Vector.from_elements([f32(0.0), f32(0.0)], fx.Float32).to(
                fx.BFloat16
            )
            values = [self.valid.select(v, zero) for v in values]
        return values

    def _scaled(self, acc, i, part):
        return (
            acc + part
            if self.scales is None
            else fly_math.fma(part, self.codec.scale_f32(self.scales[i]), acc)
        )

    def add(self, acc, i, w, xs):
        """``w`` from ``pairs``, ``xs`` from ``_page_pairs``."""

        part = f32(0.0)
        for e in range(len(w)):
            part = _dot2(w[e], xs[e], part)
        return self._scaled(acc, i, part)


class Pending:
    """Weight loads of one GEMV unit, in flight until ``finish``.

    A dynamic loop carries it as IR values, so a body can issue the next unit
    before finishing the current one, or issue the first unit before staging
    its activations.  ``extras`` are epilogue operands loaded with the unit,
    carried as loaded: a conversion ahead of a loop edge would wait for the
    load there, and ``vmcnt`` would make it wait for the weights issued before it."""

    def __init__(self, readers, extras=()):
        self.readers = readers
        self.extras = list(extras)

    def with_extras(self, extras):
        return Pending(self.readers, extras)

    def __extract_to_ir_values__(self):
        return [v for r in self.readers for v in r.values()] + [
            _carried(x) for x in self.extras
        ]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar):
        readers, cursor = [], 0
        for r in exemplar.readers:
            n = len(r.values())
            readers.append(r.rebuilt(values[cursor : cursor + n]))
            cursor += n
        return cls(
            readers,
            [_uncarried(x, v) for x, v in zip(exemplar.extras, values[cursor:])],
        )


def _carried(value):
    """A loop-carried IR value of ``value``; a bf16 vector goes as i32 words."""

    if (
        isinstance(value, fx.Vector)
        and value.dtype is fx.BFloat16
        and value.numel % 2 == 0
    ):
        return value.bitcast(fx.Int32).ir_value()
    return value.ir_value()


def _uncarried(exemplar, value):
    if isinstance(exemplar, fx.Vector):
        value = fx.Vector(value)
        return (
            value.bitcast(exemplar.dtype)
            if value.dtype is not exemplar.dtype
            else value
        )
    return type(exemplar)(value)


def issue(lane, rows, k: int) -> Pending:
    """Start the loads of ``rows`` (each ``k`` long).  The scheduling barrier
    keeps the machine scheduler from sinking them below later code, such as a
    staging wait."""

    pending = Pending([_Reader(lane, row, k) for row in rows])
    fx.rocdl.sched_barrier(0)
    return pending


def finish(pending: Pending, page, x_offsets):
    """``out[r][j] = sum_k W_r[k] * page[x_offsets[j] + k]`` for rows of one codec."""

    return [
        [
            mem.wave_sum(a) * r.row_scale
            if r.row_scale is not None
            else mem.wave_sum(a)
            for a in row
        ]
        for r, row in zip(pending.readers, partials(pending, page, x_offsets))
    ]


def partials(pending: Pending, page, x_offsets):
    """``finish`` before the wave reduction: each lane's part of each sum."""

    readers = pending.readers
    first = readers[0]
    if any(r.codec.fmt != first.codec.fmt for r in readers):
        raise ValueError("dots rows must share a codec")
    vec = first.codec.vec
    acc = [[f32(0.0) for _ in x_offsets] for _ in readers]
    for i, kk in enumerate(first.ks):
        xs = [_page_pairs(page, xo + kk, vec) for xo in x_offsets]
        for r, reader in enumerate(readers):
            w = reader.pairs(i)
            for j in range(len(x_offsets)):
                acc[r][j] = reader.add(acc[r][j], i, w, xs[j])
    return acc


def finish_weighted(pending: Pending, page, x_offsets, weights):
    """``sum_s weights[s] * sum_k W_s[k] * page[x_offsets[s] + k]`` with one wave
    reduction; rows may differ in codec."""

    total = f32(0.0)
    for reader, xo, w in zip(pending.readers, x_offsets, weights):
        acc = f32(0.0)
        for i, kk in enumerate(reader.ks):
            acc = reader.add(
                acc, i, reader.pairs(i), _page_pairs(page, xo + kk, reader.codec.vec)
            )
        if reader.row_scale is not None:
            acc = acc * reader.row_scale
        total = fly_math.fma(acc, w, total)
    return mem.wave_sum(total)


def dots(lane, rows, k: int, page, x_offsets):
    return finish(issue(lane, rows, k), page, x_offsets)


def first_unit(waves, n_units):
    """This wave's first unit and the lane its loads use.

    A wave without units issues the last unit's loads with every lane on lane
    0's chunks, so it touches one line per load instead of whole rows."""

    idle = waves.id >= n_units
    return idle.select(n_units - i32(1), waves.id), idle.select(i32(0), waves.lane)


def later_unit(waves, unit, n_units, ahead: int = 1):
    """The unit ``ahead`` turns after ``unit`` and the lane its loads use.  Past
    this wave's last unit it is ``unit`` again, issued as by an idle wave in
    ``first_unit``: one line per load."""

    nxt = unit + waves.count * i32(ahead)
    more = nxt < n_units
    return more.select(nxt, unit), more.select(waves.lane, i32(0))


def stage_load(tid, src, src_offset, count: int):
    """The loads of ``stage``, all issued before any is used: one 16-byte vector
    per thread and iteration (indices past ``count`` reload element 0)."""

    if count % VEC:
        raise ValueError(f"stage count {count} is not a multiple of {VEC}")
    loads = []
    for it in range(-(-count // (VEC * THREADS))):
        index = i32(it * VEC * THREADS) + tid * i32(VEC)
        loads.append(
            src.vload(
                src_offset + (index < i32(count)).select(index, i32(0)),
                VEC,
                widen=False,
            )
        )
    return loads


@flyc.jit
def stage_write(tid, page, page_offset, loads, count):
    for it in fx.range_constexpr(len(loads)):
        index = i32(it * VEC * THREADS) + tid * i32(VEC)
        if index < i32(count):
            page.vwrite(page_offset + index, loads[it])


def stage(tid, page, page_offset, src, src_offset, count: int):
    """``page[page_offset + i] = src[src_offset + i]`` for ``i < count``: a bf16
    buffer into a bf16 page, 16 bytes per thread as stored, in one round trip."""

    stage_write(tid, page, page_offset, stage_load(tid, src, src_offset, count), count)


class Waves(rtm.TraceInvariant):
    """Global wave id and count, for work that one wave owns."""

    def __init__(self, ctx, spread: bool = False):
        self.lane = ctx.tid % i32(LANES)
        wave = ctx.tid // i32(LANES)
        self.id = (
            wave * ctx.workers + ctx.worker
            if spread
            else ctx.worker * i32(WAVES) + wave
        )
        self.count = ctx.workers * i32(WAVES)

    def rotated(self, shift: int):
        """Wave ids for units that continue a round-robin ``shift`` units in."""

        out = object.__new__(Waves)
        out.lane, out.count = self.lane, self.count
        out.id = (self.id + self.count - i32(shift) % self.count) % self.count
        return out


class Plan(rtm.TraceInvariant):
    """A GEMV phase's work: unit ``u`` reads rows ``rows_of(u)`` of
    ``weights[matrix]``, each dotted with the staged batch.  Units are dealt
    round-robin over the grid's waves, starting ``shift`` units in.  Waves are
    numbered workgroup by workgroup, so fewer units than waves load only the first
    workgroups; ``spread`` numbers them wave slot by wave slot instead, one unit per
    workgroup first, which matters when no grid sync hides those workgroups' fetch.
    ``reduced=False`` hands the epilogue each lane's ``partials`` instead of the sums,
    for an epilogue that reduces them itself."""

    def __init__(
        self,
        weights,
        matrix,
        n_units,
        rows_of,
        shift: int = 0,
        slots: int = 1,
        spread: bool = False,
        reduced: bool = True,
    ):
        self.weights, self.matrix, self.n_units, self.rows_of = (
            weights,
            matrix,
            i32(n_units),
            rows_of,
        )
        if slots not in (1, 2):
            raise ValueError(f"a GEMV plan keeps 1 or 2 units in flight, got {slots}")
        self.shift, self.slots, self.spread, self.reduced = (
            shift,
            slots,
            spread,
            reduced,
        )

    def waves(self, ctx):
        waves = Waves(ctx, self.spread)
        return waves.rotated(self.shift) if self.shift else waves

    def issue(self, lane, unit):
        return issue(
            lane,
            [self.weights.row(self.matrix, row) for row in self.rows_of(unit)],
            self.weights.cols,
        )

    def finish(self, unit, pending, page, batch: int):
        k = self.weights.cols
        return (finish if self.reduced else partials)(
            pending, page, [i32(b * k) for b in range(batch)]
        )


class RowGroups(Plan):
    """Units of ``per_unit`` consecutive rows, a row to each group of ``L = LANES / per_unit`` lanes: lane ``l`` reads
    row ``l / L`` of the unit at chunks ``l % L``, ``L + l % L``, ..., so a load instruction covers ``L`` consecutive
    chunks of every row of the unit (``16 L`` contiguous bytes a row, or ``16 per_unit`` bytes of each 16x16 shuffled
    piece), and no lane idles on a ragged last chunk when ``L`` chunks divide the row.  Rows differ between lanes, so
    they are read through ``Stack.lane_row``.  ``finish`` reduces each row over its lanes and hands the epilogue
    ``acc[r][b]`` wave-uniform, as ``Plan`` does."""

    def __init__(
        self,
        weights,
        matrix,
        n_rows: int,
        per_unit: int,
        slots: int = 1,
        shift: int = 0,
    ):
        lanes = LANES // per_unit
        if per_unit * lanes != LANES or lanes & (lanes - 1):
            raise ValueError(
                f"{per_unit} rows do not split the {LANES} lanes into power-of-two groups"
            )
        self.lanes, self.n_rows, self.per_unit = lanes, n_rows, per_unit

        def rows_of(unit):
            return [unit * i32(per_unit) + i32(r) for r in range(per_unit)]

        super().__init__(
            weights, matrix, -(-n_rows // per_unit), rows_of, shift=shift, slots=slots
        )

    def issue(self, lane, unit):
        row = unit * i32(self.per_unit) + lane // i32(self.lanes)
        row = (row < i32(self.n_rows)).select(row, i32(self.n_rows - 1))
        reader = _Reader(
            lane % i32(self.lanes),
            self.weights.lane_row(self.matrix, row),
            self.weights.cols,
            self.lanes,
        )
        pending = Pending([reader])
        fx.rocdl.sched_barrier(0)
        return pending

    def finish(self, unit, pending, page, batch: int):
        k = self.weights.cols
        own = partials(pending, page, [i32(b * k) for b in range(batch)])[0]
        sums = [
            mem.group_reduce(a, lambda x, y: x + y, min(self.lanes, 16)) for a in own
        ]
        acc = []
        for r in range(self.per_unit):
            row = []
            for b in range(batch):
                total = mem.readlane(sums[b], r * self.lanes)
                for h in range(1, self.lanes // 16):
                    total = total + mem.readlane(sums[b], r * self.lanes + 16 * h)
                row.append(total)
            acc.append(row)
        return acc


def row_blocks(
    weights,
    matrix,
    n_rows: int,
    per_unit: int,
    slots: int = 1,
    spread: bool = False,
    shift: int = 0,
):
    """Units of ``per_unit`` consecutive rows over the first ``n_rows``, dealt from ``shift`` units in (``Plan``)."""

    def rows_of(unit):
        rows = [unit * i32(per_unit) + i32(r) for r in range(per_unit)]
        return [(row < i32(n_rows)).select(row, i32(n_rows - 1)) for row in rows]

    plan = Plan(
        weights,
        matrix,
        -(-n_rows // per_unit),
        rows_of,
        shift=shift,
        slots=slots,
        spread=spread,
    )
    plan.n_rows, plan.per_unit = n_rows, per_unit
    return plan


def prefetch_hook(make_plan):
    """Prefetch hook: ``make_plan(rt, site)``, returned with the first unit's
    weight loads in flight."""

    def hook(ctx, rt, *, site, step):
        plan = make_plan(rt, site)
        unit, lane = first_unit(plan.waves(ctx), plan.n_units)
        return plan, plan.issue(lane, unit)

    return hook


def issue_first(plan, waves):
    unit, lane = first_unit(waves, plan.n_units)
    return plan.issue(lane, unit)


def _issue(plan, lane, unit, extras_of):
    pending = plan.issue(lane, unit)
    return pending if extras_of is None else pending.with_extras(extras_of(unit))


@flyc.jit
def _retire(page, batch, plan, waves, unit, pending, epilogue):
    epilogue(unit, plan.finish(unit, pending, page, batch), pending.extras, waves.lane)


@flyc.jit
def _drain_one(page, batch, plan, waves, pending, extras_of, epilogue):
    for unit in range(waves.id, plan.n_units, waves.count):
        nxt, lane = later_unit(waves, unit, plan.n_units)
        ahead = _issue(plan, lane, nxt, extras_of)
        _retire(page, batch, plan, waves, unit, pending, epilogue)
        pending = ahead


@flyc.jit
def _drain_two(page, batch, plan, waves, pending, extras_of, epilogue):
    """Two units per iteration, as ``_up_groups``: the second is issued before the
    first is finished and the next iteration's first before the second is, so two
    units are in flight and the set carried across the back edge was just issued."""

    n = plan.n_units
    for unit in range(waves.id, n, waves.count * i32(2)):
        second, lane = later_unit(waves, unit, n)
        ahead = _issue(plan, lane, second, extras_of)
        _retire(page, batch, plan, waves, unit, pending, epilogue)
        after, lane = later_unit(waves, unit, n, 2)
        pending = _issue(plan, lane, after, extras_of)
        if unit + waves.count < n:
            _retire(page, batch, plan, waves, second, ahead, epilogue)


@flyc.jit
def drain_each(page, batch, plan, waves, pending, extras_of, epilogue):
    """``drain`` without a next unit in flight: retire this wave's first unit from ``pending``, then issue
    and retire each later one in turn.  For a plan with at most one unit per wave on a full grid, where the
    pipelined loop would issue a dummy next unit; a smaller grid still runs every unit."""

    later = waves.id + waves.count  # ahead of the first unit: see ``tiled.gemm_units``
    if waves.id < plan.n_units:
        _retire(page, batch, plan, waves, waves.id, pending, epilogue)
    for unit in range(later, plan.n_units, waves.count):
        _retire(
            page,
            batch,
            plan,
            waves,
            unit,
            _issue(plan, waves.lane, unit, extras_of),
            epilogue,
        )


@flyc.jit
def drain(page, batch, plan, waves, pending, extras_of, epilogue):
    """This wave's units of ``plan`` from ``pending``, its first, on, with ``plan.slots``
    units in flight; every lane runs ``epilogue(unit, acc, extras, lane)``.  One slot issues each
    unit before finishing the previous one and carries it across the loop edge, where
    it is copied behind a full memory wait, so at most one unit is in flight there."""

    if plan.slots == 2:
        _drain_two(page, batch, plan, waves, pending, extras_of, epilogue)
    else:
        _drain_one(page, batch, plan, waves, pending, extras_of, epilogue)


@flyc.jit
def pipelined(ctx, page, batch, plan, pending, prepare, commit, extras_of, epilogue):
    """Every unit of ``plan``, pipelined by ``drain``.

    ``prepare()`` issues the staging loads and ``commit(loads)`` writes them to
    ``page``.  ``pending`` is the first unit's weights from the prefetch hook,
    issued before the grid sync; without it they are issued between the two,
    so they load while the activations stage: ``vmcnt`` counts in issue order,
    so a staging load issued after the weights would wait for them too.
    ``extras_of(unit)`` loads a unit's epilogue operands with its weights."""

    waves = plan.waves(ctx)
    loads = prepare()
    first, lane = first_unit(waves, plan.n_units)
    if pending is None:
        pending = plan.issue(lane, first)
    if extras_of is not None:
        pending = pending.with_extras(extras_of(first))
    commit(loads)
    fx.barrier()
    drain(page, batch, plan, waves, pending, extras_of, epilogue)


@flyc.jit
def _store_rows(out, rows, acc, n_rows: int, stride: int, scale, lane):
    if lane == i32(0):
        for r in fx.range_constexpr(len(rows)):
            if rows[r] < i32(n_rows):
                for b in fx.range_constexpr(len(acc[r])):
                    out.store(i32(b * stride) + rows[r], acc[r][b] * scale)


def block_store(plan, out, scale, stride=None):
    """Epilogue of a ``row_blocks`` plan: ``out[b * stride + row] = scale * acc``, from lane 0."""

    stride = plan.n_rows if stride is None else stride

    def epilogue(unit, acc, extras, lane):
        rows = [unit * i32(plan.per_unit) + i32(r) for r in range(plan.per_unit)]
        _store_rows(out, rows, acc, plan.n_rows, stride, scale, lane)

    return epilogue


def staged_gemv(ctx, page, batch, make_plan, prefetched, out, scale, prepare, commit):
    plan, pending = prefetched or (make_plan(), None)
    pipelined(
        ctx,
        page,
        batch,
        plan,
        pending,
        prepare,
        commit,
        None,
        block_store(plan, out, scale),
    )
