# SPDX-License-Identifier: Apache-2.0
"""Batch-tiled GEMMs on the bf16 matrix unit.

A workgroup computes ``C[token, row] = sum_k X[token, k] * W[row, k]`` for 64
weight rows (one 16-row tile per wave) over a slice of K and every batch row.
Activations stream through LDS in ``CHUNK``-wide K steps shared by the four
waves; weights go from global memory to the A operand registers directly, one
chunk ahead.  The batch is the N dimension of ``v_mfma_f32_16x16x32_bf16``:
``ceil(B / 16)`` token tiles per weight tile, so a larger batch reuses each
weight load without growing the staged activation beyond ``2 * CHUNK`` columns.

Lane ``l`` of a wave holds weight row ``l % 16`` and the 8 K elements at ``group_k * (l / 16) + slice_k * m``
of MFMA K slice ``m`` of a chunk and, in the accumulator of token tile ``t``, output rows ``4 * (l / 16) + e``
(``e`` in 0..3) of token ``16 * t + l % 16``.  The weight reader picks ``group_k`` and ``slice_k`` so a lane's
loads are contiguous in its format, and the B operand is read from LDS at the same offsets.  bf16 rows
(``Weights``) take ``8 (l / 16) + 32 m``: slice ``m`` is the chunk's ``m``-th contiguous 32 elements, so one weight
load instruction reads 64 contiguous bytes of each of its 16 rows (``KSTEP``).  MXFP4 rows (``Mxfp4Weights``) take
``32 (l / 16) + 8 m``: a lane's one 16-byte load holds its 32 K values.

Split-K units (``Gemm.partials``) write f32 partials ``[split, token, row]``;
a later phase reduces them in a fixed order.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T

from .. import formats
from .. import runtime_core as rtm
from ..spec import DType, Page
from . import mem, mx
from .primitives import (
    LANES,
    THREADS,
    WAVES,
    e8m0_group_offset,
    e8m0_row_offset,
    f32,
    i32,
)

TILE = 16
SLICES = 4
"""MFMA K slices a chunk holds."""
CHUNK = 128
"""K elements per staged step: ``SLICES`` MFMA K slices of 32, one 32-wide group per lane row."""
XSTRIDE = CHUNK + 16
"""LDS row stride in bf16 elements, 18 16-byte units (``conflict_free_units``)."""
ROWS = WAVES * TILE
"""Weight rows a workgroup covers."""
MX_ROW = CHUNK // 2 + 8
"""bf16 elements of a chunk of an MXFP8 stage row (``Gemm(mx8=True)``): its 128 e4m3 bytes, then the four groups'
E8M0 codes, a dword each."""
MX_STRIDE = MX_ROW + 8
"""LDS row stride in bf16 elements of a streamed MXFP8 stage, 10 16-byte units (``conflict_free_units``)."""
KGROUP = 8
"""K elements of a slice a lane holds: one 16-byte load."""
KSTEP = 32
"""K stride between a lane's slices.  The four lanes of a row hold a slice's 32 contiguous elements, so a weight load
instruction reads 64 contiguous bytes per row, whole half lines.  The earlier mapping (a lane's four slices contiguous,
``8 m + 32 (l / 16)``) put a load's four lanes of a row 64 bytes apart: 48 layers, TP2 MXFP4, B2 ``gdn_proj``
502 -> 423 us a step, ``qsa_proj`` 155 -> 127 (traced, one process each)."""


def token_tiles(batch: int) -> int:
    return -(-batch // TILE)


def conflict_free_units(units: int) -> int:
    """The least row stride of at least ``units`` 16-byte units that is 2 mod 4 of them, so a B operand read (16 rows,
    a 16-byte K group a lane) has no LDS bank conflict.  gfx950 serves a ``ds_read_b128`` a half-wave at a time, its
    32 lanes on 512 bytes of banks: rows ``r`` and K groups ``g < 2`` must fall on distinct 16-byte units mod 32,
    which ``r * stride + g`` does for every stride 2 mod 4 and an odd one does not (row 15 of group 1 wraps onto row
    0 of group 0, a 2-way conflict: 8 LDS cycles a read for 4, the decode step's ``SQ_LDS_BANK_CONFLICT`` a third of
    ``SQ_LDS_IDX_ACTIVE``).  ``ds_read_b32`` serves 32 lanes on 128 bytes, so the MXFP8 codes' reads, rows a stride
    apart, then conflict 4-way, not 2-way: a chunk's reads still take 16 cycles for 20.  No step changed (TP2 B48
    5.37 ms either way): the stage reads are off the critical path."""

    return units + (2 - units) % 4


def resident_stride(chunks: int) -> int:
    """LDS row stride of a resident stage of ``chunks`` K chunks (``conflict_free_units``)."""

    return 8 * conflict_free_units(chunks * CHUNK // 8)


def mx_row_stride(chunks: int) -> int:
    """bf16 elements of a token's row of an MXFP8 resident stage of ``chunks`` K chunks: ``MX_ROW`` a chunk and a
    16-byte pad when that is even in 16-byte units.  Odd, so its B operand reads conflict 2-way
    (``conflict_free_units``); a conflict-free stride, which also lays out ``xn``'s MXFP8 copy, moved the
    buffers after it and cost the seams 3-5 us each for the GEMMs' 1-2 (TP2 B48 step unchanged)."""

    return chunks * MX_ROW + (8 if chunks % 2 == 0 else 0)


def mx_put(write, base, col, values):
    """A lane's 8 activations of 16-byte column ``col`` of the MXFP8 stage chunk at element ``base``, through
    ``write(offset, bf16 vector, n)``: their e4m3 bytes, and their group's code (the group's four adjacent lanes
    write the same value)."""

    words, code = mx.mxfp8_lanes(fx.Vector(values).to(fx.Float32))
    write(
        base + col * i32(4),
        fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16),
        4,
    )
    write(
        base + i32(CHUNK // 2) + col // i32(4) * i32(2),
        fx.Vector.from_elements([code], fx.Int32).bitcast(fx.BFloat16),
        2,
    )


def stage_page(name: str, batch: int, resident_chunks: int = 0) -> Page:
    """Two ``CHUNK``-wide buffers of every (padded) batch row, or, if larger, a resident stage of
    ``resident_chunks`` K chunks of the ``batch`` real rows (``Gemm(resident=True)``)."""

    resident = batch * resident_stride(resident_chunks) if resident_chunks else 0
    return Page(
        name, DType.BF16, max(2 * token_tiles(batch) * TILE * XSTRIDE, resident)
    )


def mma(a, b, acc):
    """``acc + A @ B.T`` for 8-element bf16 operand vectors of a lane (see the module doc)."""

    return fx.Vector(
        fx.rocdl.mfma_f32_16x16x32_bf16(
            T.vec(4, T.f32), [a.ir_value(), b.ir_value(), acc.ir_value(), 0, 0, 0]
        )
    )


def zeros8() -> fx.Vector:
    return fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, dtype=fx.BFloat16)


def zeros4() -> fx.Vector:
    return fx.Vector.from_elements([f32(0.0)] * 4, dtype=fx.Float32)


DEPTH = 2
"""Chunks of loads a GEMM keeps in flight.  With the next token tile's B operands read during the current
tile's MFMAs, two is faster than one at every batch (8-layer B 128 step 3388 -> 3356 us, ``gdn_proj`` 219 -> 196 us);
deeper is slower at B 128 (48 layers, TP2 MXFP4, two GPU pairs: 17.41 / 17.12 ms at two, 17.97 / 17.95 at three,
18.66 / 18.30 at four, every tiled phase slower), and one was the choice before the operand prefetch."""

UNROLL = 4
"""K chunks up to which ``Gemm.run`` unrolls its chunk loop and issues each chunk once; a loop re-issues its last
chunk in its last ``DEPTH`` iterations.  B 128, 48 layers, TP2 MXFP4, two rounds: ``mix_up`` (3 chunks) 725 -> 635 us
a step each, ``mix_down`` (2) 500 / 535 -> 435 / 495, ``gdn_out`` (4) 430 -> 365, step -130 / -175 us.  Peeling every
loop's drain instead was slower (``lm_head``, 20 chunks of four weight tiles, 149 -> 700 us; ``gdn_proj`` and
``qsa_proj``, 10 chunks, +50 / +20)."""


class Weights(rtm.TraceInvariant):
    """A bf16 ``[matrices, rows, cols]`` stack read as the MFMA A operand: four 16-byte loads a chunk, used as
    loaded. A wave-uniform ``fx.Int64`` byte address is also accepted: matrix 0
    starts at that base, without a layer offset."""

    group_k, slice_k = KGROUP, KSTEP
    """A lane's K offsets in a chunk: ``group_k`` per K group (``l / 16``), ``slice_k`` per MFMA slice."""

    def __init__(self, tensor, rows: int, cols: int):
        self.base = tensor if isinstance(tensor, fx.Int64) else mem.base_i64(tensor)
        self.rows, self.cols = rows, cols

    def matrix(self, index) -> fx.Int64:
        return self.base + fx.Int64(index) * fx.Int64(self.rows * self.cols * 2)

    def issue(self, matrix_base, row, chunk, group, mask=None):
        """The four 8-element operand loads of a lane's row (clamped into the matrix) at K chunk
        ``chunk``; a column past ``cols`` loads as zero.  With ``mask`` false the loads read zeros and make no
        memory request (an offset past the matrix's extent)."""

        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        k = chunk * i32(CHUNK) + group * i32(KGROUP)
        extent = None if mask is None else self.rows * self.cols

        def load(at):
            if mask is None:
                return fx.Vector(mem.load(matrix_base, at, fx.BFloat16, 8))
            return fx.Vector(
                mem.load(
                    matrix_base,
                    mask.select(at, i32(extent)),
                    fx.BFloat16,
                    8,
                    extent=extent,
                )
            )

        loads = []
        for m in range(SLICES):
            if self.cols % CHUNK:
                live = k + i32(KSTEP * m) < i32(self.cols)
                loads.append(
                    live.select(
                        load(
                            row * i32(self.cols)
                            + live.select(k + i32(KSTEP * m), i32(0))
                        ),
                        zeros8(),
                    )
                )
            else:
                loads.append(load(row * i32(self.cols) + k + i32(KSTEP * m)))
        return loads

    @staticmethod
    def operands(loaded):
        """The four slice operands of ``issue``'s loads."""

        return loaded


class TileMajorWeights(Weights):
    """A bf16 ``[rows, cols]`` matrix tile-major, read as ``Weights`` reads row-major: per 16-row tile, per ``CHUNK``
    of K, per MFMA slice, the 64 lanes' 8-element groups (lane ``16 g + r``: row ``r``, K group ``g``; the host
    layout is ``dsv41.model.tile_major``).  A wave's load is
    1 KB contiguous and a tile's chunk 4 KB, where row-major spreads a load over 16 rows ``cols`` apart.  A stream
    of row-major 64-byte pieces peaks ~5.7 TB/s on gfx950 (``lm_head``'s 662 MB TP2 rank in ~116 us), tile-major
    ~6.5 with ``nt`` loads (~102 us); ``nt`` on row-major is slower (~4.8)."""

    def __init__(self, tensor, rows: int, cols: int):
        if rows % TILE or cols % CHUNK:
            raise ValueError(
                f"tile-major weights need rows % {TILE} == 0 and cols % {CHUNK} == 0, got {rows}x{cols}"
            )
        super().__init__(tensor, rows, cols)

    def issue(self, matrix_base, row, chunk, group, mask=None):
        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        at = (
            row // i32(TILE) * i32(TILE * self.cols)
            + chunk * i32(TILE * CHUNK)
            + (group * i32(TILE) + row % i32(TILE)) * i32(KGROUP)
        )
        extent = None if mask is None else self.rows * self.cols
        if mask is not None:
            at = mask.select(at, i32(extent))
        return [
            fx.Vector(
                mem.load(
                    matrix_base,
                    at + i32(TILE * KSTEP * m),
                    fx.BFloat16,
                    KGROUP,
                    mem.CachePolicy.NT,
                    extent=extent,
                )
            )
            for m in range(SLICES)
        ]


class _Fp4Matrix(rtm.TraceInvariant):
    def __init__(self, data, scale):
        self.data, self.scale = data, scale


class Mxfp4Weights(rtm.TraceInvariant):
    """An MXFP4 ``[matrices, rows, cols]`` stack read as the bf16 MFMA A operand: W4A16, the weights decoded to bf16
    in registers.  ``shuffled``: ``quant.MXFP4_SHUFFLED`` (AITER's 16x16 shuffled bytes, ``e8m0_shuffle`` scales, as
    the MXFP4 experts); else ``quant.MXFP4_SCALE_T`` (vLLM's row-major bytes, scales ``[cols / 32, rows]``).
    ``tensor`` and ``scale`` may be wave-uniform ``fx.Int64`` byte bases, with matrix 0 at each base.  A lane loads
    the 32 codes of K group ``l / 16`` of its row's chunk, one 16-byte load, and that group's E8M0 code.  Shuffled, a
    wave's load is four whole 256-byte pieces of the 16-row tile and its 64 codes lie in one 256-byte scale tile;
    row-major, it is 64 contiguous bytes of each of 16 rows and its codes four runs of 16 contiguous bytes (one per
    group, 16 rows each).  ``issue`` keeps both as stored; ``operands`` decodes them once they are needed, the scale
    folded into the conversion (exact: an e2m1 value times a power of two), so the wait for the loads lands at the
    MFMAs and not at issue.  Slice ``m`` holds K ``32 (l / 16) + 8 m .. + 7`` of the chunk."""

    group_k, slice_k = 4 * KGROUP, KGROUP

    def __init__(self, tensor, scale, rows: int, cols: int, shuffled: bool = True):
        if (shuffled and rows % 32) or cols % CHUNK:
            raise ValueError(
                f"MXFP4 weights need rows % 32 == 0 (shuffled) and cols % {CHUNK} == 0, got {rows}x{cols}"
            )
        self.base = tensor if isinstance(tensor, fx.Int64) else mem.base_i64(tensor)
        self.scale_base = scale if isinstance(scale, fx.Int64) else mem.base_i64(scale)
        self.rows, self.cols, self.shuffled = rows, cols, shuffled
        self.groups8 = formats.scale_groups(cols)
        self.scale_bytes = rows * (self.groups8 if shuffled else cols // 32)
        """Bytes of one matrix's scales."""

    def matrix(self, index) -> _Fp4Matrix:
        return _Fp4Matrix(
            self.base + fx.Int64(index) * fx.Int64(self.rows * self.cols // 2),
            self.scale_base + fx.Int64(index) * fx.Int64(self.scale_bytes),
        )

    def data_offset(self, row, q, const=i32):
        """Byte offset from the matrix's base of the 16 code bytes of ``row``'s 32-column K group ``q`` (chunk
        ``q // SLICES``, lane group ``q % SLICES``); ``const=int`` evaluates the mapping on the host."""

        if self.shuffled:
            return (
                (row >> const(4)) * const(TILE * self.cols // 2)
                + q * const(256)
                + (row & const(15)) * const(16)
            )
        return row * const(self.cols // 2) + q * const(16)

    def scale_offset(self, row, q, const=i32):
        """Byte offset from the matrix's scale base of the E8M0 code of ``row``'s K group ``q``."""

        if self.shuffled:
            return e8m0_row_offset(row, self.groups8, const) + e8m0_group_offset(
                q, const
            )
        return q * const(self.rows) + row

    def issue(self, matrix, row, chunk, group, mask=None):
        """The lane's codes and scale code of K group ``group`` of chunk ``chunk`` of its row (clamped into the
        matrix), as stored.  With ``mask`` false both read zeros and make no memory request."""

        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        q = chunk * i32(SLICES) + group
        at = self.data_offset(row, q) >> i32(2)
        scale_at = self.scale_offset(row, q)
        if mask is None:
            data = fx.Vector(mem.load(matrix.data, at, fx.Int32, 4))
            code = fx.Uint8(mem.load(matrix.scale, scale_at, fx.Uint8, 1))
            return [data, code]
        words, codes = self.rows * self.cols // 8, self.scale_bytes
        data = fx.Vector(
            mem.load(
                matrix.data, mask.select(at, i32(words)), fx.Int32, 4, extent=words
            )
        )
        code = fx.Uint8(
            mem.load(
                matrix.scale,
                mask.select(scale_at, i32(codes)),
                fx.Uint8,
                1,
                extent=codes,
            )
        )
        return [data, code]

    @staticmethod
    def operands(loaded):
        """The four bf16 slice operands of ``issue``'s codes, scaled by the group's E8M0 scale (byte 0 decodes to
        zero, as in ``gemv.Codec.scale_f32``)."""

        data, code = loaded
        scale = (code.to(fx.Int32) << i32(23)).bitcast(fx.Float32).ir_value()
        out = []
        for m in range(SLICES):
            word = fx.Int32(data[m]).ir_value()
            pairs = [
                fx.Vector(
                    fx.rocdl.cvt_scalef32_pk_bf16_fp4(
                        T.vec(2, T.bf16), word, scale, byte
                    )
                ).bitcast(fx.Int32)[0]
                for byte in range(4)
            ]
            out.append(fx.Vector.from_elements(pairs, fx.Int32).bitcast(fx.BFloat16))
        return out

    @staticmethod
    def mx(loaded):
        """``issue``'s codes as the scaled MFMA's A operand: ``(codes, scale code, format)``."""

        data, code = loaded
        return data, code.to(fx.Int32), mx.FMT_FP4


class Mxfp4ShuffledMx(rtm.TraceInvariant):
    """``Mxfp4Weights``' layout read for a ``Gemm(mx8=True)``, K chunks named by Python ints: a lane's 16-byte codes
    as there (a wave's load is one 1 KiB piece of its 16-row tile), and the ``e8m0_shuffle`` dword of its row and K
    group for chunks ``2 p`` and ``2 p + 1``, loaded with chunk ``2 p`` and reused by ``2 p + 1`` (a wave's load is
    256 contiguous bytes where a code a chunk took 64 bytes of 16 rows).  ``mx`` shifts the chunk's code (byte
    ``2 (chunk % 2) + tile % 2``) down when the MFMA takes it, not at issue, so nothing waits for the load there."""

    group_k, slice_k = 4 * KGROUP, KGROUP
    mx8 = True

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        policy=mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        """``gate_up``: the matrices are a gate/up pair in vLLM's AITER rows (``quant.interleave_gate_up``), each
        half padded to ``gate_up`` rows; ``rows`` is the logical gate rows then up rows, and logical row ``r`` (half
        ``h``, row ``j`` of it) is stored row ``32 (j / 16) + 16 h + j % 16``."""

        stored = 2 * gate_up if gate_up else rows
        if (
            stored % 32
            or cols % CHUNK
            or (gate_up and (rows % 2 or gate_up < rows // 2))
        ):
            raise ValueError(
                f"shuffled MXFP4 weights need rows % 32 == 0 and cols % {CHUNK} == 0, got {rows}x{cols}"
                + (f" stored as gate/up halves of {gate_up}" if gate_up else "")
            )
        self.base, self.scale_base = mem.base_i64(tensor), mem.base_i64(scale)
        self.rows, self.cols = rows, cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.groups8 = formats.scale_groups(cols)
        self.scale_bytes = stored * self.groups8
        self.policy = policy
        self._pairs = []
        """``(matrix, row, pair, dword)`` already issued in this trace: the odd chunk takes the even one's value."""

    def matrix(self, index) -> _Fp4Matrix:
        return _Fp4Matrix(
            self.base + fx.Int64(index) * fx.Int64(self.stored * self.cols // 2),
            self.scale_base + fx.Int64(index) * fx.Int64(self.scale_bytes),
        )

    def issue(self, matrix, row, chunk: int, group, mask=None):
        """The lane's codes of K group ``group`` of chunk ``chunk`` of its row (clamped into the matrix), the chunk
        pair's scale dword and the shift to the chunk's code.  With ``mask`` false the loads read zeros and make no
        memory request.  Chunk ``2 p + 1`` of a (matrix, row) must be issued after chunk ``2 p``, in the same block."""

        key = row
        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        if self.half:
            up = row >= i32(self.half)
            j = up.select(row - i32(self.half), row)
            row = (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
        q = i32(chunk * SLICES) + group
        at = (
            (row >> i32(4)) * i32(TILE * self.cols // 2)
            + q * i32(256)
            + (row & i32(15)) * i32(16)
        ) >> i32(2)
        if mask is None:
            data = fx.Vector(mem.load(matrix.data, at, fx.Int32, 4, self.policy))
        else:
            words = self.stored * self.cols // 8
            data = fx.Vector(
                mem.load(
                    matrix.data,
                    mask.select(at, i32(words)),
                    fx.Int32,
                    4,
                    self.policy,
                    extent=words,
                )
            )
        shift = ((row >> i32(4)) & i32(1)) * i32(8) + i32(16 * (chunk % 2))
        return [data, self._scale(matrix, key, row, chunk // 2, group, mask), shift]

    def _scale(self, matrix, key, row, pair: int, group, mask):
        for m, r, p, dword in self._pairs:
            if m is matrix and r is key and p == pair:
                return dword
        at = (
            ((row >> i32(5)) * i32(self.groups8 // 8) + i32(pair)) * i32(64)
            + group * i32(TILE)
            + (row & i32(15))
        )
        if mask is None:
            dword = mem.load(matrix.scale, at, fx.Int32, 1, self.policy)
        else:
            dwords = self.stored * self.groups8 // 4
            dword = mem.load(
                matrix.scale,
                mask.select(at, i32(dwords)),
                fx.Int32,
                1,
                self.policy,
                extent=dwords,
            )
        self._pairs.append((matrix, key, pair, dword))
        return dword

    @staticmethod
    def mx(loaded):
        """``issue``'s codes as the scaled MFMA's A operand: ``(codes, scale code, format)``."""

        data, dword, shift = loaded
        return data, fx.Int32(dword) >> shift, mx.FMT_FP4


def _inside(mask, k, cols: int):
    """``mask`` and'ed with ``k < cols`` (a 32-column group lies wholly on one side) when ``cols`` has a ragged
    last chunk; ``mask`` unchanged otherwise."""

    if cols % CHUNK == 0:
        return mask
    inside = k < i32(cols)
    return inside if mask is None else mask & inside


class Fp8Block32Weights(rtm.TraceInvariant):
    """An e4m3 ``[matrices, rows, cols]`` stack with an E8M0 code per 32x32 block (``quant.FP8_BLOCK32_E8M0``,
    row-major: DeepSeek-V4.1's dense layout) read as the bf16 MFMA A operand. A lane loads the 32 codes of K group
    ``l / 16`` of its row's chunk (two 16-byte loads), which lie in one scale block, and that block's code;
    ``operands`` decodes them with the scale folded into the conversion (exact: an e4m3 value times a power of two
    is a bf16). Slice ``m`` holds K ``32 (l / 16) + 8 m .. + 7`` of the chunk."""

    group_k, slice_k = 4 * KGROUP, KGROUP

    def __init__(self, tensor, scale, rows: int, cols: int, mx8: bool = False):
        if rows % 32 or cols % 32:
            raise ValueError(
                f"block-32 FP8 weights need rows and cols multiples of 32, got {rows}x{cols}"
            )
        self.base, self.scale_base = mem.base_i64(tensor), mem.base_i64(scale)
        self.rows, self.cols = rows, cols
        self.mx8 = mx8
        """Loads in the scaled MFMA's e4m3 layout (``mx``): K bytes ``16 j ..`` and ``64 + 16 j ..`` of the chunk
        (``j = l / 16``), with the code of K group ``j``; ``operands`` does not read this layout."""

    def matrix(self, index) -> _Fp4Matrix:
        return _Fp4Matrix(
            self.base + fx.Int64(index) * fx.Int64(self.rows * self.cols),
            self.scale_base
            + fx.Int64(index) * fx.Int64(self.rows // 32 * (self.cols // 32)),
        )

    def issue(self, matrix, row, chunk, group, mask=None):
        """The lane's 32 codes of K group ``group`` of chunk ``chunk`` of its row (clamped into the matrix) and
        their block's scale code, as stored.  With ``mask`` false, or a group past ``cols``, both read zeros
        and make no memory request."""

        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        k = chunk * i32(CHUNK) + group * i32(4 * KGROUP)
        if self.mx8:
            return self._issue_mx(matrix, row, chunk, group, k, mask)
        mask = _inside(mask, k, self.cols)
        at = (row * i32(self.cols) + k) >> i32(2)
        scale_at = (row >> i32(5)) * i32(self.cols // 32) + (k >> i32(5))
        if mask is None:
            data = [
                fx.Vector(mem.load(matrix.data, at + i32(4 * h), fx.Int32, 4))
                for h in range(2)
            ]
            code = fx.Uint8(mem.load(matrix.scale, scale_at, fx.Uint8, 1))
            return [data, code]
        words, codes = self.rows * self.cols // 4, self.rows // 32 * (self.cols // 32)
        data = [
            fx.Vector(
                mem.load(
                    matrix.data,
                    mask.select(at + i32(4 * h), i32(words)),
                    fx.Int32,
                    4,
                    extent=words,
                )
            )
            for h in range(2)
        ]
        code = fx.Uint8(
            mem.load(
                matrix.scale,
                mask.select(scale_at, i32(codes)),
                fx.Uint8,
                1,
                extent=codes,
            )
        )
        return [data, code]

    def _issue_mx(self, matrix, row, chunk, group, k, mask):
        """``issue`` in the e4m3 layout: the two 16-byte pieces each masked on its own past ``cols`` (a ragged
        last chunk ends inside a lane's pieces' span)."""

        words, codes = self.rows * self.cols // 4, self.rows // 32 * (self.cols // 32)
        data = []
        for h in range(2):
            k_h = chunk * i32(CHUNK) + group * i32(16) + i32(64 * h)
            live = _inside(mask, k_h, self.cols)
            at = (row * i32(self.cols) + k_h) >> i32(2)
            if live is None:
                data.append(fx.Vector(mem.load(matrix.data, at, fx.Int32, 4)))
            else:
                data.append(
                    fx.Vector(
                        mem.load(
                            matrix.data,
                            live.select(at, i32(words)),
                            fx.Int32,
                            4,
                            extent=words,
                        )
                    )
                )
        live = _inside(mask, k, self.cols)
        scale_at = (row >> i32(5)) * i32(self.cols // 32) + (k >> i32(5))
        if live is None:
            code = fx.Uint8(mem.load(matrix.scale, scale_at, fx.Uint8, 1))
        else:
            code = fx.Uint8(
                mem.load(
                    matrix.scale,
                    live.select(scale_at, i32(codes)),
                    fx.Uint8,
                    1,
                    extent=codes,
                )
            )
        return [data, code]

    @staticmethod
    def operands(loaded):
        """The four bf16 slice operands of ``issue``'s codes, scaled by the block's E8M0 scale (byte 0 decodes to
        zero, as in ``Mxfp4Weights``)."""

        data, code = loaded
        scale = (code.to(fx.Int32) << i32(23)).bitcast(fx.Float32).ir_value()
        out = []
        for m in range(SLICES):
            words = [
                fx.Int32(data[m // 2][2 * (m % 2) + w]).ir_value() for w in range(2)
            ]
            pairs = [
                fx.Vector(
                    fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                        T.vec(2, T.bf16), word, scale, high
                    )
                ).bitcast(fx.Int32)[0]
                for word in words
                for high in (False, True)
            ]
            out.append(fx.Vector.from_elements(pairs, fx.Int32).bitcast(fx.BFloat16))
        return out

    @staticmethod
    def mx(loaded):
        """``issue``'s codes as the scaled MFMA's A operand: ``(codes, block scale code, format)``."""

        data, code = loaded
        words = fx.Vector.from_elements(
            [data[h][w] for h in range(2) for w in range(4)], fx.Int32
        )
        return words, code.to(fx.Int32), mx.FMT_FP8


class Mxfp4RowWeights(rtm.TraceInvariant):
    """An MXFP4 ``[matrices, rows, cols]`` stack in the checkpoint layout (``quant.MXFP4``: row-major packed bytes,
    one E8M0 code per 32 columns of a row, DeepSeek-V4.1's experts) read as the bf16 MFMA A operand. A lane loads
    the 32 codes of K group ``l / 16`` of its row's chunk (one 16-byte load) and the group's scale code, and
    ``operands`` decodes them as ``Mxfp4Weights`` does. Slice ``m`` holds K ``32 (l / 16) + 8 m .. + 7``."""

    group_k, slice_k = 4 * KGROUP, KGROUP

    def __init__(
        self, tensor, scale, rows: int, cols: int, policy=mem.CachePolicy.CACHED
    ):
        if cols % 32:
            raise ValueError(
                f"row-major MXFP4 weights need cols % 32 == 0, got {rows}x{cols}"
            )
        self.base, self.scale_base = mem.base_i64(tensor), mem.base_i64(scale)
        self.rows, self.cols = rows, cols
        self.policy = policy
        """The loads' cache policy: ``NT`` streams weights a step reads once past the caches."""

    def matrix(self, index) -> _Fp4Matrix:
        return _Fp4Matrix(
            self.base + fx.Int64(index) * fx.Int64(self.rows * self.cols // 2),
            self.scale_base + fx.Int64(index) * fx.Int64(self.rows * (self.cols // 32)),
        )

    def issue(self, matrix, row, chunk, group, mask=None):
        """The lane's codes and scale code of K group ``group`` of chunk ``chunk`` of its row (clamped into the
        matrix), as stored.  With ``mask`` false, or a group past ``cols``, both read zeros and make no memory
        request."""

        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        k = chunk * i32(CHUNK) + group * i32(4 * KGROUP)
        mask = _inside(mask, k, self.cols)
        at = (row * i32(self.cols) + k) >> i32(3)
        scale_at = row * i32(self.cols // 32) + (k >> i32(5))
        policy = self.policy
        if mask is None:
            data = fx.Vector(mem.load(matrix.data, at, fx.Int32, 4, policy))
            code = fx.Uint8(mem.load(matrix.scale, scale_at, fx.Uint8, 1, policy))
            return [data, code]
        words, codes = self.rows * self.cols // 8, self.rows * (self.cols // 32)
        data = fx.Vector(
            mem.load(
                matrix.data,
                mask.select(at, i32(words)),
                fx.Int32,
                4,
                policy,
                extent=words,
            )
        )
        code = fx.Uint8(
            mem.load(
                matrix.scale,
                mask.select(scale_at, i32(codes)),
                fx.Uint8,
                1,
                policy,
                extent=codes,
            )
        )
        return [data, code]

    operands = staticmethod(Mxfp4Weights.operands)
    mx = staticmethod(Mxfp4Weights.mx)


def reader(
    tensor,
    rows: int,
    cols: int,
    fmt: formats.Format = formats.BF16,
    scale=None,
    policy=None,
    mx8: bool = False,
):
    """The A-operand reader of a ``[matrices, rows, cols]`` stack stored in ``fmt``: bf16, ``formats.MXFP4_SHUFFLED``,
    ``formats.MXFP4_SCALE_T``, ``formats.MXFP4`` or ``formats.FP8_BLOCK32_E8M0``.  ``policy`` (``formats.MXFP4`` only) is
    the loads' cache policy; ``mx8`` reads for a ``Gemm(mx8=True)`` (the scaled formats only)."""

    if policy is not None and fmt != formats.MXFP4:
        raise NotImplementedError(f"a cache policy for {fmt.name} weights")

    if fmt == formats.BF16:
        if mx8:
            raise NotImplementedError("bf16 weights on the scaled MFMA")
        return Weights(tensor, rows, cols)
    if fmt in (formats.MXFP4_SHUFFLED, formats.MXFP4_SCALE_T):
        return Mxfp4Weights(
            tensor, scale, rows, cols, shuffled=fmt == formats.MXFP4_SHUFFLED
        )
    if fmt == formats.MXFP4:
        return Mxfp4RowWeights(
            tensor, scale, rows, cols, policy or mem.CachePolicy.CACHED
        )
    if fmt == formats.FP8_BLOCK32_E8M0:
        return Fp8Block32Weights(tensor, scale, rows, cols, mx8)
    raise NotImplementedError(f"no tiled A-operand reader for {fmt.name} weights")


class TwoStage(rtm.TraceInvariant):
    """An activation source whose arithmetic runs after its loads have landed.

    ``issue(row, k)`` returns a list of raw values (loads, as stored: no widening, no arithmetic on
    them); ``convert(raw)`` turns that list into the 8 bf16 activations.  ``fill`` issues the loads of
    a chunk a K step ahead and ``put`` converts them after the step's MFMAs, so the wait for the loads
    lands behind the matrix work and not at issue time."""

    def __init__(self, issue, convert):
        self.issue = issue
        self.convert = convert


class Gemm(rtm.TraceInvariant):
    """The staged-activation K loop for one batch size.

    ``source(row, k)`` returns the 8 bf16 activations of batch row ``row`` (an Int32, clamped
    to the batch) at element ``k``, as stored; the stage holds them as they are.  A ``TwoStage``
    source splits that into its loads and the arithmetic on them."""

    def __init__(
        self,
        page,
        batch: int,
        tid,
        k_total: int | None = None,
        mtiles: int = 1,
        depth: int = DEPTH,
        resident: bool = False,
        mx8: bool = False,
    ):
        self.page = page
        self.mx8 = mx8
        """W4A8 / W8A8: the activations are staged as MXFP8 (``mx.mxfp8_lanes``, vLLM's quantizer: a 32-group a
        four lanes of a staged row) and the weights' codes go to the scaled MFMA as stored (the reader's ``mx``),
        one ``v_mfma_scale_f32_16x16x128_f8f6f4`` a chunk where bf16 takes four.  A stage row's chunk is ``MX_ROW``
        elements; the accumulator layout is bf16's."""
        self.mtiles = mtiles
        """Weight tiles (16 rows) a wave multiplies per staged activation: each B operand read from LDS feeds
        ``mtiles`` MFMAs, so the LDS reads per weight row fall with it."""
        self.tid = i32(tid)
        self.group = self.tid % i32(LANES) // i32(TILE)
        self.batch = batch
        self.tiles = token_tiles(batch)
        self.k_total = k_total if k_total is not None and k_total % CHUNK else None
        """Set when K is not a multiple of ``CHUNK``: activations past it stage as zero."""
        self.depth = depth
        """Chunks of loads in flight: a short unrolled K loop can issue all of its chunks up front."""
        self.resident = resident
        """Stage a unit's whole K slice of the real batch rows once, then multiply with no barrier per chunk
        (``_resident``); the page must hold ``batch * resident_stride(count)`` elements."""

    def fill(self, source, chunk):
        """This thread's loads of chunk ``chunk``: one 16-byte vector per token tile (a list of raw values
        for a ``TwoStage`` source, followed by its liveness when K is ragged)."""

        tid = self.tid
        staged = isinstance(source, TwoStage)
        out = []
        for t in range(self.tiles):
            v = i32(t * THREADS) + tid
            row = v // i32(CHUNK // 8)
            row = (row < i32(self.batch)).select(row, i32(self.batch - 1))
            k = chunk * i32(CHUNK) + (v % i32(CHUNK // 8)) * i32(8)
            if self.k_total is None:
                out.append(source.issue(row, k) if staged else source(row, k))
            else:
                live = k < i32(self.k_total)
                if staged:
                    out.append(list(source.issue(row, live.select(k, i32(0)))) + [live])
                else:
                    out.append(
                        live.select(source(row, live.select(k, i32(0))), zeros8())
                    )
        return out

    def put(self, buf, items, source):
        """Write the staged items (``fill``'s) to LDS buffer ``buf``, converting a ``TwoStage`` source's raws."""

        tid = self.tid
        for t in range(self.tiles):
            v = i32(t * THREADS) + tid
            row, col = (
                buf * i32(self.tiles * TILE) + v // i32(CHUNK // 8),
                v % i32(CHUNK // 8),
            )
            if self.mx8:
                self._mx_write(
                    row * i32(MX_STRIDE), col, self._values(items[t], source)
                )
            else:
                self.page.vwrite(
                    row * i32(XSTRIDE) + col * i32(8), self._values(items[t], source)
                )

    def _values(self, item, source):
        """A staged item's 8 bf16 activations (a ``TwoStage`` source's raws converted, zeros past a ragged K)."""

        if not isinstance(source, TwoStage):
            return item
        if self.k_total is None:
            return source.convert(item)
        return item[-1].select(source.convert(item[:-1]), zeros8())

    def _mx_write(self, base, col, values):
        """A lane's 8 activations of 16-byte column ``col`` of the MXFP8 stage chunk at element ``base``: their
        e4m3 bytes, and their group's code (the group's four lanes write the same value)."""

        mx_put(lambda at, value, n: self.page.vwrite(at, value), base, col, values)

    def _mx_read(self, base):
        """The lane's B operand of the MXFP8 stage chunk at element ``base`` of its token's row: the scaled MFMA's
        e4m3 layout, K bytes ``16 j ..`` and ``64 + 16 j ..`` of the chunk (``j = lane / 16``), and the code of K
        group ``j`` (the instruction takes lane ``16 j + i``'s code for row ``i``'s K group ``j``)."""

        group = self.tid % i32(LANES) // i32(TILE)
        halves = [
            self.page.vread(base + group * i32(8) + i32(32 * h), 8).bitcast(fx.Int32)
            for h in range(2)
        ]
        words = fx.Vector.from_elements(
            [halves[h][w] for h in range(2) for w in range(4)], fx.Int32
        )
        code = self.page.vread(base + i32(CHUNK // 2) + group * i32(2), 2).bitcast(
            fx.Int32
        )[0]
        return words, code

    def _mx_mma(self, a, b, acc, t):
        """``acc[mt][t]`` plus each weight tile's ``mx`` operand ``a[mt]`` times the B operand ``b``."""

        for mt in range(self.mtiles):
            codes, scale, fmt = a[mt]
            acc[mt][t] = mx.mfma_mx(
                codes, b[0], acc[mt][t], scale, b[1], fmt, mx.FMT_FP8
            )

    def operand(self, buf, t, m, weights):
        """The B operand of token tile ``t`` and slice ``m`` of the current chunk, at the K offsets of ``weights``."""

        lane = self.tid % i32(LANES)
        at = (
            ((buf * i32(self.tiles) + i32(t)) * i32(TILE) + lane % i32(TILE))
            * i32(XSTRIDE)
            + lane // i32(TILE) * i32(weights.group_k)
            + i32(weights.slice_k * m)
        )
        return self.page.vread(at, 8)

    def operands(self, buf, t, weights):
        """The four slice operands of token tile ``t``, read together (``mx8``: the one MXFP8 operand)."""

        if self.mx8:
            lane = self.tid % i32(LANES)
            return self._mx_read(
                ((buf * i32(self.tiles) + i32(t)) * i32(TILE) + lane % i32(TILE))
                * i32(MX_STRIDE)
            )
        return [self.operand(buf, t, m, weights) for m in range(SLICES)]

    def run(
        self,
        source,
        weights,
        matrix_base,
        rows,
        first,
        count: int,
        pending=None,
        limit=None,
        ready=None,
    ):
        """Accumulate chunks ``first .. first + count`` (``count >= 1``, a trace-time count) into one accumulator per
        (weight tile, token tile); ``rows`` are this lane's weight rows, one per weight tile.  ``limit``, when given,
        is a run-time count ``1 <= limit <= count`` that replaces ``count`` (the K loop or the resident stage).

        ``depth`` chunks of loads are in flight: the prologue issues chunks ``0 .. depth - 1``, each
        iteration issues chunk ``c + depth``, multiplies chunk ``c`` (its activations in LDS buffer
        ``c % 2``, its weights in registers) and moves the oldest staged activations, chunk ``c + 1``,
        to the other buffer.  Up to ``UNROLL`` chunks the iterations are unrolled and issue only real
        chunks; a longer loop's last ``depth`` iterations re-issue its last chunk.

        Inside a chunk the B operands of token tile ``t + 1`` are read from LDS while tile ``t``'s
        MFMAs run, so no MFMA waits for its own ``ds_read``.

        ``pending`` is the unit's weights already in flight (``preload``'s, issued in an earlier phase or before the
        phase's grid wait): every chunk of a resident GEMM or of an unrolled loop, else the first ``depth``.

        ``ready()``, when given, runs between the prologue's loads and the first ``put``: what a ``TwoStage``
        source's ``convert`` reads (e.g. LDS behind a barrier) can be finished while those loads are in flight."""

        if limit is not None and not self.resident and count <= UNROLL:
            raise ValueError(
                "a run-time chunk count takes the K loop or the resident stage, not an unrolled loop"
            )
        if self.resident:
            return self._resident(
                source, weights, matrix_base, rows, first, count, pending, ready, limit
            )
        pre = list(pending or ())
        if len(pre) > count:
            raise ValueError(f"{len(pre)} preloaded chunks for a {count}-chunk K loop")
        pre += [None] * (count - len(pre))
        if count <= UNROLL:
            return self._unrolled(
                source, weights, matrix_base, rows, first, count, pre, ready
            )
        if any(p is not None for p in pre[self.depth :]):
            raise ValueError(
                f"a {count}-chunk K loop takes at most its first {self.depth} chunks preloaded"
            )
        return self._loop(
            source,
            weights,
            matrix_base,
            rows,
            first,
            i32(count) if limit is None else limit,
            pre[: self.depth],
            ready,
        )

    def _resident(
        self,
        source,
        weights,
        matrix_base,
        rows,
        first,
        count: int,
        pending=None,
        ready=None,
        limit=None,
    ):
        """The unit's activations first (``count`` chunks of the real batch rows, ``fill_resident``), then the
        weights of every chunk, then the activations to LDS behind one barrier, then the chunks' MFMAs in order,
        each waiting only for its own weights: ``vmcnt`` counts in issue order, so the activations land first and
        the weights stream in under the MFMAs.  A closing barrier frees the stage for the next unit.  ``pending``
        is the unit's weights already in flight (``preload``), issued before the phase's grid wait.  ``limit``, a
        run-time count ``1 <= limit <= count``: the chunks past it stage as zero and load no weights."""

        items = self.fill_resident(source, first, count, limit)
        weight_ops = pending
        if weight_ops is not None and limit is not None:
            raise ValueError(
                "preloaded weights take the whole slice, not a run-time chunk count"
            )
        if weight_ops is None and limit is not None:
            weight_ops = [
                [
                    weights.issue(
                        matrix_base, row, first + i32(c), self.group, i32(c) < limit
                    )
                    for row in rows
                ]
                for c in range(count)
            ]
        if weight_ops is None:
            weight_ops = preload(
                weights, matrix_base, rows, first, count, self.group, resident=True
            )
        if ready is not None:
            ready()
        self.put_resident(items, source, count)
        fx.barrier()
        acc = [[zeros4() for _ in range(self.tiles)] for _ in range(self.mtiles)]
        for c in range(count):
            acc = self.multiply_resident(c, count, weight_ops[c], acc, weights)
        fx.barrier()
        return acc

    def _resident_vectors(self, count: int):
        """``(index, count)`` of this thread's 8-element vectors of a resident stage: every thread takes vectors
        ``tid, tid + THREADS, ...``; past the last one a thread repeats it (the same value to the same address)."""

        n = self.batch * count * (CHUNK // 8)
        out = []
        for r in range(-(-n // THREADS)):
            v = i32(r * THREADS) + self.tid
            if (r + 1) * THREADS > n:
                # mx8: the last whole group, so a group's four lanes quantize the same values.
                last = i32(n - 4) + v % i32(4) if self.mx8 else i32(n - 1)
                v = (v < i32(n)).select(v, last)
            out.append(v)
        return out

    def _resident_row(self, count: int) -> int:
        """Elements of a token's row of a resident stage of ``count`` chunks."""

        return mx_row_stride(count) if self.mx8 else resident_stride(count)

    def fill_resident(self, source, first, count: int, limit=None):
        """This thread's activation loads of chunks ``first .. first + count`` for the real batch rows; with
        ``limit``, zeros past its first ``limit`` chunks."""

        staged = isinstance(source, TwoStage)
        if staged and limit is not None:
            raise NotImplementedError("a TwoStage source with a run-time chunk count")
        per_row = count * (CHUNK // 8)
        out = []
        for v in self._resident_vectors(count):
            row = v // i32(per_row)
            k = first * i32(CHUNK) + v % i32(per_row) * i32(8)
            if limit is not None:
                live = v % i32(per_row) // i32(CHUNK // 8) < limit
                if self.k_total is not None:
                    live = live & (k < i32(self.k_total))
                out.append(live.select(source(row, live.select(k, i32(0))), zeros8()))
            elif self.k_total is None:
                out.append(source.issue(row, k) if staged else source(row, k))
            else:
                live = k < i32(self.k_total)
                if staged:
                    out.append(list(source.issue(row, live.select(k, i32(0)))) + [live])
                else:
                    out.append(
                        live.select(source(row, live.select(k, i32(0))), zeros8())
                    )
        return out

    def put_resident(self, items, source, count: int):
        per_row = count * (CHUNK // 8)
        stride = self._resident_row(count)
        for v, item in zip(self._resident_vectors(count), items):
            if self.mx8:
                chunk, col = v % i32(per_row) // i32(CHUNK // 8), v % i32(CHUNK // 8)
                self._mx_write(
                    v // i32(per_row) * i32(stride) + chunk * i32(MX_ROW),
                    col,
                    self._values(item, source),
                )
            else:
                self.page.vwrite(
                    v // i32(per_row) * i32(stride) + v % i32(per_row) * i32(8),
                    self._values(item, source),
                )

    def operands_resident(self, c: int, count: int, t: int, weights):
        """The four slice operands of token tile ``t`` at chunk ``c`` of a resident stage, at the K offsets of
        ``weights``; a token past the batch reads the last row (its accumulator column is not stored)."""

        lane = self.tid % i32(LANES)
        token = i32(t * TILE) + lane % i32(TILE)
        if (t + 1) * TILE > self.batch:
            token = (token < i32(self.batch)).select(token, i32(self.batch - 1))
        if self.mx8:
            return self._mx_read(
                token * i32(self._resident_row(count)) + i32(c * MX_ROW)
            )
        at = (
            token * i32(resident_stride(count))
            + i32(c * CHUNK)
            + lane // i32(TILE) * i32(weights.group_k)
        )
        return [
            self.page.vread(at + i32(weights.slice_k * m), 8) for m in range(SLICES)
        ]

    def multiply_resident(self, c: int, count: int, a, acc, weights):
        acc = [list(row) for row in acc]
        a = [self._a_operands(weights, w) for w in a]
        ops = self.operands_resident(c, count, 0, weights)
        for t in range(self.tiles):
            ahead = (
                self.operands_resident(c, count, t + 1, weights)
                if t + 1 < self.tiles
                else None
            )
            self._multiply_tile(a, ops, acc, t)
            ops = ahead
        return acc

    def _a_operands(self, weights, loaded):
        if not self.mx8:
            return weights.operands(loaded)
        if not hasattr(weights, "mx") or not getattr(weights, "mx8", True):
            raise NotImplementedError(
                f"{type(weights).__name__} does not read the scaled-MFMA operand "
                "(``reader(mx8=True)``)"
            )
        return weights.mx(loaded)

    def _multiply_tile(self, a, ops, acc, t: int):
        """Token tile ``t``'s MFMAs of a chunk: ``a`` the weight tiles' operands, ``ops`` the tile's B operands."""

        if self.mx8:
            self._mx_mma(a, ops, acc, t)
            return
        for m in range(SLICES):
            for mt in range(self.mtiles):
                acc[mt][t] = mma(a[mt][m], ops[m], acc[mt][t])

    def _unrolled(
        self, source, weights, matrix_base, rows, first, count: int, pre, ready=None
    ):
        depth = min(self.depth, count)
        acc = [[zeros4() for _ in range(self.tiles)] for _ in range(self.mtiles)]
        staged = [
            self.stage(source, weights, matrix_base, rows, first, count, i32(i), pre[i])
            for i in range(depth)
        ]
        if ready is not None:
            ready()
        self.put(i32(0), staged[0][0], source)
        fx.barrier()
        for c in range(count):
            if c + depth < count:
                staged.append(
                    self.stage(
                        source,
                        weights,
                        matrix_base,
                        rows,
                        first,
                        count,
                        i32(c + depth),
                        pre[c + depth],
                    )
                )
            acc = self.multiply(i32(c % 2), staged[c][1], acc, weights)
            if c + 1 < count:
                self.put(i32(1 - c % 2), staged[c + 1][0], source)
            fx.barrier()
        return acc

    @flyc.jit
    def _loop(self, source, weights, matrix_base, rows, first, count, pre, ready=None):
        """The K loop over a run-time ``count`` (an Int32)."""

        depth = self.depth
        acc = [[zeros4() for _ in range(self.tiles)] for _ in range(self.mtiles)]
        staged = [
            self.stage(source, weights, matrix_base, rows, first, count, i32(i), pre[i])
            for i in range(depth)
        ]
        a = staged[0][1]
        if fx.const_expr(ready is not None):
            ready()
        self.put(i32(0), staged[0][0], source)
        ring_xs = [stage[0] for stage in staged[1:]]
        ring_a = [stage[1] for stage in staged[1:]]
        fx.barrier()
        for c in range(i32(0), count, i32(1)):
            new_xs, new_a = self.stage(
                source, weights, matrix_base, rows, first, count, c + i32(depth)
            )
            buf = c % i32(2)
            acc = self.multiply(buf, a, acc, weights)
            self.put(i32(1) - buf, (ring_xs + [new_xs])[0], source)
            fx.barrier()
            a = (ring_a + [new_a])[0]
            ring_xs = (ring_xs + [new_xs])[1:]
            ring_a = (ring_a + [new_a])[1:]
        return acc

    def multiply(self, buf, a, acc, weights):
        """``acc`` plus the chunk in LDS buffer ``buf`` times the weight loads ``a`` (``weights.issue``'s, one per
        weight tile)."""

        acc = [list(row) for row in acc]
        a = [self._a_operands(weights, w) for w in a]
        ops = self.operands(buf, 0, weights)
        for t in range(self.tiles):
            ahead = self.operands(buf, t + 1, weights) if t + 1 < self.tiles else None
            self._multiply_tile(a, ops, acc, t)
            ops = ahead
        return acc

    def stage(self, source, weights, matrix_base, rows, first, count: int, i, pre=None):
        """The activation and weight loads of chunk ``first + min(i, count - 1)``, in that order (``put`` waits for
        the activations, and ``vmcnt`` counts in issue order: weights issued first would make it wait for them too,
        48 layers TP2 MXFP4 B128 +1.3% a step); ``pre``: its weight loads, already issued (``preload``)."""

        n = i32(count) if isinstance(count, int) else count
        chunk = first + (i < n).select(i, n - i32(1))
        xs = self.fill(source, chunk)
        if pre is None:
            pre = [weights.issue(matrix_base, row, chunk, self.group) for row in rows]
        return xs, pre


class SplitK(rtm.TraceInvariant):
    """A GEMM of ``rows`` weight rows from row ``base`` over ``k`` columns cut into ``splits`` K slices, one unit per
    (64-row group, slice).  The partials index rows from ``base``.

    ``uneven``: ``splits`` need not divide the chunks; every slice takes ``per = ceil(chunks / splits)`` chunks but
    the last, which takes the rest (``last``, at least one).  Its units run a K loop (``Gemm.run``'s ``limit``)."""

    def __init__(
        self,
        rows: int,
        k: int,
        splits: int,
        mtiles: int = 1,
        base: int = 0,
        uneven: bool = False,
    ):
        chunks = -(-k // CHUNK)
        self.uneven = uneven and chunks % splits != 0
        if chunks % splits and not self.uneven:
            raise ValueError(f"{chunks} K chunks do not split {splits} ways")
        self.per = -(-chunks // splits)
        self.last = chunks - (splits - 1) * self.per
        """Chunks of the last slice (``per`` unless ``uneven``)."""
        if self.last < 1:
            raise ValueError(
                f"{chunks} K chunks leave no last slice in {splits} slices of {self.per}"
            )
        if self.uneven and self.per <= UNROLL:
            raise ValueError(
                f"uneven slices of {self.per} chunks would unroll; they take the K loop"
            )
        self.rows, self.k, self.splits, self.mtiles, self.base = (
            rows,
            k,
            splits,
            mtiles,
            base,
        )
        self.unit_rows = ROWS * mtiles
        """Weight rows a unit covers: ``mtiles`` 16-row tiles a wave."""
        if base % self.unit_rows:
            raise ValueError(
                f"base row {base} is not a multiple of the {self.unit_rows}-row group"
            )
        self.groups = -(-rows // self.unit_rows)
        self.padded = self.groups * self.unit_rows
        """Row stride of the partials."""

    @property
    def units(self) -> int:
        return self.groups * self.splits

    def limit(self, split):
        """The chunk count of slice ``split`` when ``uneven`` (an Int32), else ``None`` (every slice ``per``)."""

        if not self.uneven:
            return None
        return (split == i32(self.splits - 1)).select(i32(self.last), i32(self.per))

    def partial_count(self, batch: int) -> int:
        return self.splits * batch * self.padded


def staged_chunks(count: int, resident: bool = False, depth: int = DEPTH) -> int:
    """K chunks of a unit's weights ``Gemm.run`` takes already in flight (``pending``): every chunk of a resident
    GEMM or of an unrolled K loop (``count <= UNROLL``), else the first ``depth``, which its loop stages before it
    starts."""

    return count if resident or count <= UNROLL else min(depth, count)


def preload(
    weights,
    matrix_base,
    rows,
    first,
    count: int,
    group,
    *,
    resident: bool = False,
    depth: int = DEPTH,
    mask=None,
):
    """The weight loads ``Gemm.run`` takes as ``pending`` for chunks ``first .. first + count`` of a lane's ``rows``
    (the first ``staged_chunks``), indexed ``[chunk][row]``.  Weights do not depend on the phases before, so a phase
    can issue them before its grid wait or an earlier phase can (``runtime.Preload``); with ``mask`` false they make
    no memory request."""

    return [
        [weights.issue(matrix_base, row, first + i32(c), group, mask) for row in rows]
        for c in range(staged_chunks(count, resident, depth))
    ]


def unit_preload(
    ctx,
    weights,
    matrix_base,
    plan,
    *,
    resident: bool = False,
    depth: int = DEPTH,
    slot=None,
):
    """``preload`` of the first unit this worker runs in ``gemm_units`` (with the same ``slot``), its ``pending``; a
    worker without a unit makes no memory request."""

    tid = i32(ctx.tid)
    first = ctx.worker if slot is None else slot
    live = first < i32(plan.units)
    _, split, _, rows = _unit_rows(plan, live.select(first, i32(0)), tid)
    return preload(
        weights,
        matrix_base,
        rows,
        split * i32(plan.per),
        plan.per,
        tid % i32(LANES) // i32(TILE),
        resident=resident,
        depth=depth,
        mask=live,
    )


def _unit_rows(plan, unit, tid):
    """``(group, split, firsts, rows)`` of ``unit``: the wave's first weight row and the lane's row per weight tile."""

    wave, lane = tid // i32(LANES), tid % i32(LANES)
    group, split = unit % i32(plan.groups), unit // i32(plan.groups)
    firsts = [
        i32(plan.base)
        + group * i32(plan.unit_rows)
        + (i32(mt * WAVES) + wave) * i32(TILE)
        for mt in range(plan.mtiles)
    ]
    return group, split, firsts, [first + lane % i32(TILE) for first in firsts]


@flyc.jit
def gemm_unit(
    gemm,
    source,
    weights,
    matrix_base,
    plan,
    epilogue,
    unit,
    after=None,
    pending=None,
    ready=None,
):
    """Unit ``unit`` of ``plan`` (``gemm_units``' arguments)."""

    lane = gemm.tid % i32(LANES)
    group, split, firsts, rows = _unit_rows(plan, unit, gemm.tid)
    acc = gemm.run(
        source,
        weights,
        matrix_base,
        rows,
        split * i32(plan.per),
        plan.per,
        pending,
        limit=plan.limit(split),
        ready=ready,
    )
    for mt in fx.range_constexpr(plan.mtiles):
        epilogue(unit, split, firsts[mt], lane, acc[mt])
    if after is not None:
        after(group, split)


@flyc.jit
def gemm_units(
    ctx,
    gemm,
    source,
    weights,
    matrix_base,
    plan,
    epilogue,
    after=None,
    pending=None,
    slot=None,
    ready=None,
):
    """Run every unit of ``plan``; ``epilogue(unit, split, first_row, lane, acc)`` finishes it,
    ``first_row`` being the wave's first weight row.  ``after(group, split)``, when given, runs once per
    unit behind all four waves' epilogues, in workgroup-uniform control flow.  ``pending``, when given, is the
    first unit's weights already in flight (``unit_preload``).  ``ready()``, when given, runs once on every worker,
    workgroup-uniform: inside its first unit's ``Gemm.run`` (behind the prologue's loads), else before the loop.  A worker runs units ``slot, slot + workers, ...``:
    ``slot`` defaults to ``ctx.worker`` (consecutive units on one XCD); ``ctx.xcd_worker`` deals them round-robin
    over the XCDs."""

    if gemm.mtiles != plan.mtiles:
        raise ValueError(
            f"the GEMM multiplies {gemm.mtiles} weight tiles a wave, the plan has {plan.mtiles}"
        )
    first = ctx.worker if slot is None else slot
    start = first
    if fx.const_expr(pending is not None or ready is not None):
        # The loop start must be computed ahead of the first unit: computed after it, the block that adds
        # ``workers`` is identical to the loop latch and MLIR's block merging (after the scf-to-cf lowering) joins
        # them, so the first unit's fold joins the loop body and the loop gets a second entry.  LLVM then runs the
        # irreducible loop under a partial exec mask (the lane-divergent ``token < batch`` stores), which breaks its
        # cooperative LDS staging and MFMAs.
        start = first + ctx.workers
        idle = ready if ready is not None else (lambda: None)
        if first >= i32(plan.units):
            idle()
        if first < i32(plan.units):
            gemm_unit(
                gemm,
                source,
                weights,
                matrix_base,
                plan,
                epilogue,
                first,
                after,
                pending,
                ready,
            )
    for unit in range(start, i32(plan.units), ctx.workers):
        gemm_unit(gemm, source, weights, matrix_base, plan, epilogue, unit, after)


def store_epilogue(gemm, rows, out, scale=None):
    """Store each unit's accumulators, times ``scale`` when given, as ``out[token, row]`` (bf16 or f32)."""

    @flyc.jit
    def epilogue(unit, split, first_row, lane, acc):
        for t in fx.range_constexpr(gemm.tiles):
            token = i32(t * TILE) + lane % i32(TILE)
            row = first_row + lane // i32(TILE) * i32(4)
            value = (
                acc[t]
                if scale is None
                else fx.Vector.from_elements(
                    [acc[t][e] * scale for e in range(4)], dtype=fx.Float32
                )
            )
            if (token < i32(gemm.batch)) & (row < i32(rows)):
                out.vstore(token * i32(rows) + row, value, 4)

    return epilogue


def partial_epilogue(gemm, plan, partials, offset: int = 0):
    """Store each unit's accumulators as ``partials[offset + (split, token, row - plan.base)]`` (f32)."""

    @flyc.jit
    def epilogue(unit, split, first_row, lane, acc):
        for t in fx.range_constexpr(gemm.tiles):
            token = i32(t * TILE) + lane % i32(TILE)
            if token < i32(gemm.batch):
                row = first_row - i32(plan.base) + lane // i32(TILE) * i32(4)
                partials.vstore(
                    i32(offset)
                    + (split * i32(gemm.batch) + token) * i32(plan.padded)
                    + row,
                    acc[t],
                    4,
                )

    return epilogue


@flyc.jit
def arrive(ctx, word, counters, index):
    """This workgroup's memory operations drained, then one arrival on ``counters[index]``; returns the arrivals
    before it, the same for every thread (broadcast through the LDS word ``word[0]``)."""

    rtm.wait_stores()
    fx.barrier()
    if ctx.tid == i32(0):
        word[0] = counters.atomic_add(index, i32(1))
    fx.barrier()
    seen = word[0]
    fx.memory_fence(syncscope=rtm.WORKGROUP, ordering=fx.AtomicOrdering.Acquire)
    return seen


FOLD_LOADS = 16
"""16-byte partial loads the last arriver of ``fold`` keeps in flight: all the token tiles of a two-way split at
once, one tile of a deeper one."""


def fold(
    ctx,
    gemm,
    plan,
    partials,
    counters,
    word,
    finish,
    *,
    begin=None,
    other=None,
    by_row: bool = False,
    close=None,
    flush=None,
):
    """Split-K units with a last-arriver fold, as the ``(epilogue, after)`` pair of ``gemm_units``: every unit stores
    its f32 partials and arrives on its row group's counter (``counters[group]``, broadcast through the LDS word
    ``word``, see ``arrive``); the group's last arriver resets the counter, adds the splits' partials in split order,
    in the accumulator layout, and finishes each weight tile with ``finish(group, split, first_row, lane, acc)``.

    ``begin(group, first_row, lane)``, when given, issues loads ``finish`` needs that do not depend on the partials and
    returns them; ``finish`` then takes them as a sixth argument.  The last arriver issues them as its fold starts,
    ahead of its partial loads, so the round trips overlap.  ``other(group)`` (two splits only), when given, runs on
    the group's first arriver, which the fold leaves idle otherwise.

    With ``by_row`` the last arriver adds the partials a value a thread, consecutive threads on consecutive rows of
    a token, and calls ``finish(token, row, value, live)`` (``row`` from ``plan.base``; ``live`` false past the batch
    or the plan's rows) in workgroup-uniform control flow: a wave's 64 results are contiguous in a row-major
    output, where the accumulator layout's lanes are 16 tokens apart (an exchange push). ``close(token, row, live)``,
    when given, runs for each of the thread's places after every ``finish`` and one drain of the thread's stores
    (``wait_stores``): a line exchange's flags, published ``drained``. ``flush(group)``, when given instead, runs
    once after every ``finish``, in workgroup-uniform control flow (a ``finish`` that staged its values)."""

    if other is not None and plan.splits != 2:
        raise ValueError(
            f"other runs on the first arriver of a two-way fold, the plan has {plan.splits} splits"
        )
    if by_row and (begin is not None or other is not None):
        raise ValueError("a by-row fold takes no begin or other")
    if (close is not None or flush is not None) and not by_row:
        raise ValueError("close and flush run on a by-row fold")
    if close is not None and flush is not None:
        raise ValueError("a fold takes close or flush, not both")
    B = gemm.batch
    span = max(1, FOLD_LOADS // plan.splits)
    trace_probes = rtm._trace_probes_count()
    tools = None
    if trace_probes > 0:
        from .. import runtime_tools as tools

    def firsts(group):
        wave = ctx.tid // i32(LANES)
        return [
            group * i32(plan.unit_rows) + (i32(mt * WAVES) + wave) * i32(TILE)
            for mt in range(plan.mtiles)
        ]

    @flyc.jit
    def last_by_row(group, split):
        began = rtm.realtime() if trace_probes else None
        if ctx.tid == i32(0):
            counters.store(group, i32(0))
        per = plan.unit_rows
        places = []
        for i in fx.range_constexpr(-(-B * per // THREADS)):
            q = i32(i * THREADS) + ctx.tid
            token, local = q // i32(per), q % i32(per)
            row = group * i32(per) + local
            live = (token < i32(B)) & (row < i32(plan.rows))
            places.append((live.select(token, i32(0)), live.select(row, i32(0)), live))
        # Every load before the first add (``sum_partials``) and the first finish: a load between two pushes
        # drains the pushes before it.
        loads = [
            [
                partials.load((i32(s * B) + token) * i32(plan.padded) + row)
                for s in range(plan.splits)
            ]
            for token, row, _ in places
        ]
        for (token, row, live), split_values in zip(places, loads):
            total = split_values[0]
            for value in split_values[1:]:
                total = total + value
            finish(token, i32(plan.base) + row, total, live)
        pushed = rtm.realtime() if trace_probes else None
        if close is not None:
            rtm.wait_stores()
            for token, row, live in places:
                close(token, i32(plan.base) + row, live)
        if flush is not None:
            flush(group)
        if fx.const_expr(trace_probes > 0):
            rtm.wait_stores()
            tools.probe(0, pushed - began)
            tools.probe(1, rtm.realtime() - pushed)
            tools.probe(2, 1)

    @flyc.jit
    def last_by_tile(group, split):
        if ctx.tid == i32(0):
            counters.store(group, i32(0))
        lane = ctx.tid % i32(LANES)
        tops = firsts(group)
        for mt in fx.range_constexpr(plan.mtiles):
            top = i32(plan.base) + tops[mt]
            staged = begin(group, top, lane) if begin is not None else None
            row = tops[mt] + lane // i32(TILE) * i32(4)
            tokens = [i32(t * TILE) + lane % i32(TILE) for t in range(gemm.tiles)]
            tokens = [(token < i32(B)).select(token, i32(B - 1)) for token in tokens]
            acc = []
            for t0 in fx.range_constexpr(0, gemm.tiles, span):
                tiles = range(t0, min(t0 + span, gemm.tiles))
                loads = [
                    [
                        partials.vload(
                            (i32(s * B) + tokens[t]) * i32(plan.padded) + row, 4
                        )
                        for t in tiles
                    ]
                    for s in range(plan.splits)
                ]
                for i in fx.range_constexpr(len(tiles)):
                    total = [loads[0][i][e] for e in range(4)]
                    for s in fx.range_constexpr(1, plan.splits):
                        total = [total[e] + loads[s][i][e] for e in range(4)]
                    acc.append(fx.Vector.from_elements(total, dtype=fx.Float32))
            if begin is None:
                finish(group, split, top, lane, acc)
            else:
                finish(group, split, top, lane, acc, staged)

    last = last_by_row if by_row else last_by_tile

    @flyc.jit
    def after(group, split):
        reached = rtm.realtime() if trace_probes else None
        seen = arrive(ctx, word, counters, group)
        if fx.const_expr(trace_probes > 0):
            tools.probe(3, rtm.realtime() - reached)
        if seen == i32(plan.splits - 1):
            last(group, split)

    @flyc.jit
    def after_other(group, split):
        if arrive(ctx, word, counters, group) == i32(plan.splits - 1):
            last(group, split)
        else:
            other(group)

    return partial_epilogue(
        gemm, plan, partials
    ), after if other is None else after_other


def sum_partials(partials, plan, batch: int, token, row):
    """The splits' partials of ``(token, row)`` added in split order.

    Every split's load is issued before the first add: a scalar device load is an atomic the
    compiler keeps in program order, and an add between two of them makes each wait for the
    one before it (a dependent chain of ``splits`` memory latencies)."""

    loads = [
        partials.load((i32(s * batch) + token) * i32(plan.padded) + row)
        for s in range(plan.splits)
    ]
    total = loads[0]
    for value in loads[1:]:
        total = total + value
    return total


def sum_partials_pair(partials, plan, batch: int, token, row):
    """``(sum_partials(row), sum_partials(row + 1))`` for an even ``row`` through one 8-byte load per
    split, all issued before the first add, the splits added in order."""

    loads = [
        partials.vload((i32(s * batch) + token) * i32(plan.padded) + row, 2)
        for s in range(plan.splits)
    ]
    low, high = loads[0][0], loads[0][1]
    for value in loads[1:]:
        low, high = low + value[0], high + value[1]
    return low, high


def sum_partials_wide(partials, plan, batch: int, token, row, n: int = 8):
    """``n`` consecutive rows ``row .. row + n - 1`` (``row`` a multiple of ``n``, ``n`` a multiple of 4) of
    ``sum_partials``: every split's 16-byte loads are issued before the first add, the splits added in
    order, so each element equals the scalar sum bit for bit."""

    loads = [
        [
            partials.vload(
                (i32(s * batch) + token) * i32(plan.padded) + row + i32(4 * h), 4
            )
            for h in range(n // 4)
        ]
        for s in range(plan.splits)
    ]
    totals = [loads[0][e // 4][e % 4] for e in range(n)]
    for split in loads[1:]:
        totals = [totals[e] + split[e // 4][e % 4] for e in range(n)]
    return totals
