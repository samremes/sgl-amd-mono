# SPDX-License-Identifier: Apache-2.0
"""AITER ``(16, 16)`` shuffled MXFP8 (1x32 E4M3 + ``e8m0_shuffle``) reader for ``tiled.Gemm(mx8=True)``.

Modeled directly on ``tiled.Mxfp4ShuffledMx`` for ``v_mfma_scale_f32_16x16x128_f8f6f4``
with FP8 A and FP8 B (``mx.FMT_FP8``) on gfx950:

* Weights are 1 byte/element (``float8_e4m3fn``) in AITER ``shuffle_weight(layout=(16, 16))``:
  each 16-row x 32-column tile is stored as two 16-row x 16-byte K-halves (256 bytes each),
  so a 16-row tile spans ``16 * cols`` bytes and K-half ``k16 = k_col // 16`` starts at
  ``(row >> 4) * (16 * cols) + k16 * 256 + (row & 15) * 16``.
* For a 128-element K chunk, ``v_mfma_scale_f32_16x16x128_f8f6f4`` with ``mx.FMT_FP8``
  expects lane ``16 * group + r`` (``group in 0..3``, ``r in 0..15``) to hold:
  - ``v[0:3]`` (16 bytes): K bytes ``16 * group .. +15`` (``k16 = chunk * 8 + group``)
  - ``v[4:7]`` (16 bytes): K bytes ``64 + 16 * group .. +15`` (``k16 = chunk * 8 + 4 + group``)
  - scale byte (bits ``[7:0]``): the E8M0 scale of 32-element K group ``chunk * 4 + group``.
  Each half is a single contiguous 1 KiB wave load (64 lanes x 16 bytes), and the two
  halves sit back-to-back (+256 dwords = +1 KiB).
* Scales are 1x32 uint8 E8M0 in AITER ``e8m0_shuffle`` layout (identical to MXFP4): one
  dword holds two 16-row tile halves and two consecutive 128-col K chunks, loaded once on
  chunk ``2 * p`` and reused by chunk ``2 * p + 1`` when K chunks are Python ints.
* Optional ``gate_up`` interleaving matches ``quant.interleave_gate_up`` (AITER / SGLang
  zero-copy weight layout): logical gate rows ``[0, half)`` and up rows ``[half, 2 * half)``
  interleaved by 16-row tile with each half padded to ``gate_up`` rows.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import math as fly_math
from flydsl.expr.typing import T

from .. import formats
from .. import runtime_core as rtm
from . import gemv, mem, mx, tiled
from .pipeline import pipelined
from .primitives import LANES, f32, i32


class _MxMatrix(rtm.TraceInvariant):
    def __init__(self, data: fx.Int64, scale: fx.Int64):
        self.data = data
        self.scale = scale


class Mxfp8ShuffledMx(rtm.TraceInvariant):
    """AITER ``(16, 16)`` shuffled MXFP8 ``[matrices, rows, cols]`` stack read for ``tiled.Gemm(mx8=True)``.

    Accepts either Python ``int`` K chunks (caching the shared ``e8m0_shuffle`` scale dword
    across chunk pairs ``2p`` and ``2p + 1``, identical to ``tiled.Mxfp4ShuffledMx``) or
    runtime ``fx.Int32`` K chunks (for ``tiled.Gemm.run`` / ``tiled.gemm_units`` loops).
    """

    group_k, slice_k = 4 * tiled.KGROUP, tiled.KGROUP
    mx8 = True

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        stored = 2 * gate_up if gate_up else rows
        if (
            stored % 32
            or cols % 32
            or (gate_up and (rows % 2 or gate_up < rows // 2 or gate_up % 16))
        ):
            raise ValueError(
                f"shuffled MXFP8 weights need stored rows % 32 == 0 and cols % 32 == 0, got {rows}x{cols}"
                + (f" stored as gate/up halves of {gate_up}" if gate_up else "")
            )
        self.base = mem.base_i64(tensor)
        self.scale_base = mem.base_i64(scale)
        self.rows = rows
        self.cols = cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.groups8 = formats.scale_groups(cols)
        self.scale_bytes = stored * self.groups8
        self.policy = policy
        self._pairs: list[tuple] = []

    def matrix(self, index) -> _MxMatrix:
        return _MxMatrix(
            self.base + fx.Int64(index) * fx.Int64(self.stored * self.cols),
            self.scale_base + fx.Int64(index) * fx.Int64(self.scale_bytes),
        )

    def data_offset(self, row, k16, const=i32):
        """Byte offset from the matrix base of the 16-byte K-half ``k16 = k_col // 16`` of stored ``row``."""
        return (
            (row >> const(4)) * const(tiled.TILE * self.cols)
            + k16 * const(256)
            + (row & const(15)) * const(16)
        )

    def scale_dword_offset(self, row, pair, group, const=i32):
        """Dword offset from the matrix scale base of the ``e8m0_shuffle`` word for ``(row, pair, group)``."""
        return (
            ((row >> const(5)) * const(self.groups8 // 8) + pair) * const(64)
            + group * const(tiled.TILE)
            + (row & const(15))
        )

    def _stored_row(self, row):
        row = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        if self.half:
            up = row >= i32(self.half)
            j = up.select(row - i32(self.half), row)
            row = (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
        return row

    def _load_data_half(self, matrix: _MxMatrix, at, k_h, mask):
        words = self.stored * self.cols // 4
        if self.cols % tiled.CHUNK:
            inside = k_h < i32(self.cols)
            live = inside if mask is None else mask & inside
        else:
            live = mask
        if live is None:
            return fx.Vector(mem.load(matrix.data, at, fx.Int32, 4, self.policy))
        return fx.Vector(
            mem.load(
                matrix.data,
                live.select(at, i32(words)),
                fx.Int32,
                4,
                self.policy,
                extent=words,
            )
        )

    def _scale_load(self, matrix: _MxMatrix, row, pair, group, mask):
        at = self.scale_dword_offset(row, pair, group)
        if mask is None:
            return mem.load(matrix.scale, at, fx.Int32, 1, self.policy)
        dwords = self.stored * self.groups8 // 4
        return mem.load(
            matrix.scale,
            mask.select(at, i32(dwords)),
            fx.Int32,
            1,
            self.policy,
            extent=dwords,
        )

    def _scale_cached(self, matrix: _MxMatrix, key, row, pair: int, group, mask):
        for m, r, p, mk, dword in self._pairs:
            if m is matrix and r is key and p == pair and mk is mask:
                return dword
        dword = self._scale_load(matrix, row, i32(pair), group, mask)
        self._pairs.append((matrix, key, pair, mask, dword))
        return dword

    def issue(self, matrix: _MxMatrix, row, chunk, group, mask=None):
        """Load the lane's 32 FP8 codes (two 16-byte halves) and ``e8m0_shuffle`` scale dword + shift."""
        key = row
        stored_row = self._stored_row(row)
        if isinstance(chunk, int):
            k16_0 = i32(chunk * 8) + group
            k_h0 = i32(chunk * tiled.CHUNK) + group * i32(16)
            at0 = self.data_offset(stored_row, k16_0) >> i32(2)
            d0 = self._load_data_half(matrix, at0, k_h0, mask)
            d1 = self._load_data_half(matrix, at0 + i32(256), k_h0 + i32(64), mask)
            dword = self._scale_cached(matrix, key, stored_row, chunk // 2, group, mask)
            shift = ((stored_row >> i32(4)) & i32(1)) * i32(8) + i32(16 * (chunk % 2))
        else:
            chunk_i = i32(chunk)
            k16_0 = chunk_i * i32(8) + group
            k_h0 = chunk_i * i32(tiled.CHUNK) + group * i32(16)
            at0 = self.data_offset(stored_row, k16_0) >> i32(2)
            d0 = self._load_data_half(matrix, at0, k_h0, mask)
            d1 = self._load_data_half(matrix, at0 + i32(256), k_h0 + i32(64), mask)
            dword = self._scale_load(matrix, stored_row, chunk_i >> i32(1), group, mask)
            shift = ((stored_row >> i32(4)) & i32(1)) * i32(8) + (
                chunk_i & i32(1)
            ) * i32(16)
        return [d0, d1, dword, shift]

    @staticmethod
    def mx(loaded):
        """Convert ``issue``'s loads to the scaled MFMA A operand ``(codes_i32x8, scale_code, mx.FMT_FP8)``."""
        d0, d1, dword, shift = loaded
        words = fx.Vector.from_elements(
            [d0[w] for w in range(4)] + [d1[w] for w in range(4)], fx.Int32
        )
        return words, fx.Int32(dword) >> shift, mx.FMT_FP8


class Mxfp8BurstReader(rtm.TraceInvariant):
    """AITER ``(16, 16)`` + ``e8m0_shuffle`` MXFP8 weight reader with precomputed row cursors,
    cache policy control, and shared-scale dual-tile issuance (zero bit-shifts, half scale loads)."""

    def __init__(
        self,
        tensor,
        scale,
        rows: int,
        cols: int,
        *,
        data_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        stored = 2 * gate_up if gate_up else rows
        if (
            stored % 32
            or cols % 32
            or (gate_up and (rows % 2 or gate_up < rows // 2 or gate_up % 16))
        ):
            raise ValueError(
                f"shuffled MXFP8 weights need stored rows % 32 == 0 and cols % 32 == 0, got {rows}x{cols}"
                + (f" stored as gate/up halves of {gate_up}" if gate_up else "")
            )
        self.base = mem.base_i64(tensor)
        self.scale_base = mem.base_i64(scale)
        self.rows = rows
        self.cols = cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.groups8 = formats.scale_groups(cols)
        self.scale_bytes = stored * self.groups8
        self.data_policy = data_policy
        self.scale_policy = scale_policy

    def matrix(self, index) -> _MxMatrix:
        return _MxMatrix(
            self.base + fx.Int64(index) * fx.Int64(self.stored * self.cols),
            self.scale_base + fx.Int64(index) * fx.Int64(self.scale_bytes),
        )

    def cursor(self, matrix: _MxMatrix, row, group):
        r = (row < i32(self.rows)).select(row, i32(self.rows - 1))
        if self.half:
            up = r >= i32(self.half)
            j = up.select(r - i32(self.half), r)
            r = (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
        data_base_i32 = (
            (r >> i32(4)) * i32(tiled.TILE * self.cols)
            + group * i32(256)
            + (r & i32(15)) * i32(16)
        ) >> i32(2)
        scale_base_i32 = (
            (r >> i32(5)) * i32(self.groups8 // 8) * i32(64)
            + group * i32(tiled.TILE)
            + (r & i32(15))
        )
        tile_shift = mem.readfirstlane(i32(((r >> i32(4)) & i32(1)) * i32(8)))
        return (
            matrix.data,
            matrix.scale,
            data_base_i32,
            scale_base_i32,
            tile_shift,
            group,
        )

    def load_data(self, cur, k: int | fx.Int32):
        data_ptr, _, data_base, _, _, group = cur
        at0 = data_base + (i32(k * 512) if isinstance(k, int) else k * i32(512))
        if self.cols % tiled.CHUNK == 0:
            d0 = fx.Vector(mem.load(data_ptr, at0, fx.Int32, 4, self.data_policy))
            d1 = fx.Vector(
                mem.load(data_ptr, at0 + i32(256), fx.Int32, 4, self.data_policy)
            )
        else:
            words = self.stored * self.cols // 4
            k_h0 = (
                i32(k * tiled.CHUNK) if isinstance(k, int) else k * i32(tiled.CHUNK)
            ) + group * i32(16)
            live0 = k_h0 < i32(self.cols)
            live1 = (k_h0 + i32(64)) < i32(self.cols)
            d0 = fx.Vector(
                mem.load(
                    data_ptr,
                    live0.select(at0, i32(words)),
                    fx.Int32,
                    4,
                    self.data_policy,
                    extent=words,
                )
            )
            d1 = fx.Vector(
                mem.load(
                    data_ptr,
                    live1.select(at0 + i32(256), i32(words)),
                    fx.Int32,
                    4,
                    self.data_policy,
                    extent=words,
                )
            )
        return fx.Vector.from_elements(
            [d0[w] for w in range(4)] + [d1[w] for w in range(4)], fx.Int32
        )

    def load_scale_pair(self, cur, pair: int | fx.Int32):
        _, scale_ptr, _, scale_base, _, _ = cur
        p_off = i32(pair * 64) if isinstance(pair, int) else pair * i32(64)
        return fx.Int32(
            mem.load(scale_ptr, scale_base + p_off, fx.Int32, 1, self.scale_policy)
        )

    def make_dual_state(self, cur0, cur1, chunks: int, *, shared_scale: bool):
        """Dual-tile issuer + scale getter for ``pipelined`` (``mtiles=2``)."""
        if shared_scale:
            scale_cache: dict[int, fx.Int32] = {}

            def issue(k: int):
                w0 = self.load_data(cur0, k)
                w1 = self.load_data(cur1, k)
                if k % 2 == 0:
                    scale_cache[k // 2] = self.load_scale_pair(cur0, k // 2)
                return (w0, w1)

            def get_scales(k: int):
                s = scale_cache[k // 2]
                op0 = 2 * (k % 2)
                return s, op0, s, op0 + 1

            return issue, get_scales

        s0_cache: dict[int, fx.Int32] = {}
        s1_cache: dict[int, fx.Int32] = {}
        s0_shift: dict[int, fx.Int32] = {}
        s1_shift: dict[int, fx.Int32] = {}
        sh0, sh1 = cur0[4], cur1[4]

        def issue_sep(k: int):
            w0 = self.load_data(cur0, k)
            w1 = self.load_data(cur1, k)
            if k % 2 == 0:
                p = k // 2
                s0_cache[p] = self.load_scale_pair(cur0, p)
                s1_cache[p] = self.load_scale_pair(cur1, p)
            return (w0, w1)

        def get_scales_sep(k: int):
            p = k // 2
            if p not in s0_shift:
                s0_shift[p] = s0_cache[p].shrui(sh0)
                s1_shift[p] = s1_cache[p].shrui(sh1)
            op = 2 * (k % 2)
            return s0_shift[p], op, s1_shift[p], op

        return issue_sep, get_scales_sep


# ---------------------------------------------------------------------------
# Wave-owned GEMV codec & pipelined reader for AITER (16, 16) shuffled MXFP8/MXFP4
# ---------------------------------------------------------------------------

_MXFP8_SHUFFLED_FMT = formats.Format(
    "mxfp8_shuffle16",
    formats.Element.FP8_E4M3,
    (1, 32),
    formats.Element.E8M0,
    layout=formats.Layout.SHUFFLE_16X16,
)


class Mxfp8ShuffledCodec(rtm.TraceInvariant):
    """``blocks/gemv.py``-compatible codec for AITER ``(16, 16)`` shuffled MXFP8 + ``e8m0_shuffle`` scales.

    Each 16-byte lane load holds 16 ``float8_e4m3fn`` weights (loaded as 4 ``Int32`` words to avoid
    LLVM fp8 vector lowering gaps), converted to 8 packed BF16 pairs via ``cvt_scalef32_pk_bf16_fp8``
    for ``v_dot2_f32_bf16``. Two consecutive 16-byte chunks share one 1x32 E8M0 scale byte in
    ``e8m0_shuffle`` order (byte 0 -> 0.0, byte ``b`` -> ``2 ** (b - 127)``).
    """

    def __init__(
        self,
        *,
        policy: mem.CachePolicy = mem.CachePolicy.NT,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
    ):
        self.elem = fx.Int32
        self.bits = 8
        self.vec = 16
        self.scale_elem = fx.Uint8
        self.fmt = _MXFP8_SHUFFLED_FMT
        self.shuffled = True
        self.block = (1, 32)
        self.scale_shuffled = True
        self.scale_transposed = False
        self.policy = policy
        self.scale_policy = scale_policy

    @property
    def scale_bytes(self) -> int:
        return 1

    def row_bytes(self, cols: int) -> int:
        return cols

    def load(self, base, kk):
        return self.load_at(base, self.chunk_offset(kk))

    def load_at(self, base, byte, policy=None):
        pol = self.policy if policy is None else policy
        return mem.load(base, byte >> i32(2), fx.Int32, 4, pol)

    def chunk_offset(self, kk, const=i32):
        return kk * const(16)

    def scale_index(self, group, rows: int = 0, const=i32):
        return gemv.e8m0_group_offset(group, const)

    def pairs(self, raw):
        words = fx.Vector(raw).bitcast(fx.Int32)
        one = fx.Float32(f32(1.0)).ir_value()
        return [
            fx.Vector(
                fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), fx.Int32(words[w]).ir_value(), one, high
                )
            )
            for w in range(4)
            for high in (False, True)
        ]

    def scale(self, scale_row, kk, rows: int = 0):
        index = gemv.e8m0_group_offset(kk >> i32(5))
        return fx.Uint8(mem.load(scale_row, index, fx.Uint8, 1, self.scale_policy))

    def scale_f32(self, scale):
        return (scale.to(fx.Int32) << i32(23)).bitcast(fx.Float32)


class Mxfp8GemvStack(rtm.TraceInvariant):
    """``blocks/gemv.py``-compatible ``[matrices, rows, cols]`` stack for AITER ``(16, 16)`` shuffled MXFP8.

    Supports optional ``gate_up`` 16-row tile interleaving (``quant.interleave_gate_up``) and works
    directly with ``gemv.dots``, ``gemv.Plan``, ``gemv.RowGroups``, and ``gemv.pipelined``.
    """

    def __init__(
        self,
        data,
        scale,
        rows: int,
        cols: int,
        *,
        policy: mem.CachePolicy = mem.CachePolicy.NT,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        stored = 2 * gate_up if gate_up else rows
        if (
            stored % 32
            or cols % 32
            or (gate_up and (rows % 2 or gate_up < rows // 2 or gate_up % 16))
        ):
            raise ValueError(
                f"shuffled MXFP8 GEMV weights need stored rows % 32 == 0 and cols % 32 == 0, got {rows}x{cols}"
                + (f" stored as gate/up halves of {gate_up}" if gate_up else "")
            )
        self.codec = Mxfp8ShuffledCodec(policy=policy, scale_policy=scale_policy)
        self.rows = rows
        self.cols = cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.groups8 = formats.scale_groups(cols)
        self.matrix_bytes = stored * cols
        self.scale_bytes = stored * self.groups8
        self.base = data if isinstance(data, fx.Int64) else mem.base_i64(data)
        self.scale_base = scale if isinstance(scale, fx.Int64) else mem.base_i64(scale)

    def _stored_row(self, row, const=i32):
        if self.half:
            up = row >= const(self.half)
            j = up.select(row - const(self.half), row)
            return (
                (j >> const(4)) * const(32)
                + up.select(const(16), const(0))
                + (j & const(15))
            )
        return row

    def matrix_base(self, matrix) -> fx.Int64:
        return self.base + fx.Int64(matrix) * fx.Int64(self.matrix_bytes)

    def scale_matrix_base(self, matrix) -> fx.Int64:
        return self.scale_base + fx.Int64(matrix) * fx.Int64(self.scale_bytes)

    def lane_offsets(self, row, const=i32):
        st = self._stored_row(row, const)
        offset = (st >> const(4)) * const(16 * self.cols) + (st & const(15)) * const(16)
        scale_offset = gemv.e8m0_row_offset(st, self.groups8, const)
        return offset, scale_offset

    def row(self, matrix, row) -> gemv.Row:
        offset, scale_offset = self.lane_offsets(row)
        return gemv.Row(
            self.matrix_base(matrix) + fx.Int64(offset),
            self.scale_matrix_base(matrix) + fx.Int64(scale_offset),
            self.codec,
        )

    def lane_row(self, matrix, row) -> gemv.LaneRow:
        offset, scale_offset = self.lane_offsets(row)
        return gemv.LaneRow(
            self.matrix_base(matrix),
            offset,
            self.scale_matrix_base(matrix),
            scale_offset,
            self.codec,
            self.rows,
        )


class _RowGroupCursor(rtm.TraceInvariant):
    """Loop-invariant per-wave bases and per-lane offsets for a ``per_unit``-row slice of a 16-row tile."""

    def __init__(
        self,
        tile_base: fx.Int64,
        scale_tile_base: fx.Int64,
        r_half: fx.Int32,
        r_in_tile: fx.Int32,
        c: fx.Int32,
        data_lane_dw: fx.Int32,
        scale_lane: fx.Int32,
        scale_mode: str,
    ):
        self.tile_base = tile_base
        self.scale_tile_base = scale_tile_base
        self.r_half = r_half
        self.r_in_tile = r_in_tile
        self.c = c
        self.data_lane_dw = data_lane_dw
        self.scale_lane = scale_lane
        self.scale_mode = scale_mode
        self._cached_sdw = None
        self._cached_sdw1 = None


class ShuffledMxGemv(rtm.TraceInvariant):
    """Software-pipelined, 128B-coalesced wave GEMV reader for AITER ``(16, 16)`` MXFP4 & MXFP8.

    A wave owns ``per_unit`` consecutive rows (``per_unit in (2, 4, 8)``, dividing a 16-row tile)
    using lane mapping ``r_sub = lane & (per_unit - 1)``, ``c = lane >> log2(per_unit)``
    (``L = 64 // per_unit`` lanes per row):

    * For ``per_unit = 8`` (``L = 8``): each ``c`` covers 8 consecutive 16-byte rows = 1 exact
      128-byte cache line (1,024 B/wave, 100% coalesced, zero LDS bank conflicts via 8-way
      broadcast), and MXFP8 loads one ``e8m0_shuffle`` dword every 2 K-steps (256 cols).
    * For ``per_unit = 4`` (``L = 16``): each wave covers 64 B per ``k16`` slice; paired waves on
      the same CU share the complementary 64 B halves of the same 128 B cache lines in L1 while
      doubling active SIMDs/CU (critical for MXFP4 VALU throughput at B=1).
    * Supports K-slicing (``slice_cols % 256 == 0``), ``gate_up`` 16-row interleaving, and ragged
      trailing columns.
    """

    def __init__(
        self,
        data,
        scale,
        rows: int,
        cols: int,
        *,
        use_mxfp8: bool,
        policy: mem.CachePolicy = mem.CachePolicy.NT,
        scale_policy: mem.CachePolicy = mem.CachePolicy.CACHED,
        gate_up: int = 0,
    ):
        stored = 2 * gate_up if gate_up else rows
        col_align = 32 if use_mxfp8 else 64
        if (
            stored % 32
            or cols % col_align
            or (gate_up and (rows % 2 or gate_up < rows // 2 or gate_up % 16))
        ):
            raise ValueError(
                f"ShuffledMxGemv needs stored rows % 32 == 0 and cols % {col_align} == 0, got {rows}x{cols}"
            )
        self.use_mxfp8 = use_mxfp8
        self.codec = (
            Mxfp8ShuffledCodec(policy=policy, scale_policy=scale_policy)
            if use_mxfp8
            else gemv.Codec(formats.MXFP4_SHUFFLED)
        )
        self.vec = 16 if use_mxfp8 else 32
        self.rows = rows
        self.cols = cols
        self.half = rows // 2 if gate_up else 0
        self.stored = stored
        self.row_bytes = cols if use_mxfp8 else cols // 2
        self.groups8 = formats.scale_groups(cols)
        self.matrix_bytes = stored * self.row_bytes
        self.scale_bytes = stored * self.groups8
        self.policy = policy
        self.scale_policy = scale_policy
        self.base = data if isinstance(data, fx.Int64) else mem.base_i64(data)
        self.scale_base = scale if isinstance(scale, fx.Int64) else mem.base_i64(scale)

    def matrix(self, index) -> _MxMatrix:
        idx = mem.readfirstlane(i32(index))
        return _MxMatrix(
            self.base + fx.Int64(idx) * fx.Int64(self.matrix_bytes),
            self.scale_base + fx.Int64(idx) * fx.Int64(self.scale_bytes),
        )

    def steps(self, per_unit: int, slice_cols: int | None = None) -> int:
        cols = self.cols if slice_cols is None else slice_cols
        step_cols = (LANES // per_unit) * self.vec
        return -(-cols // step_cols)

    def cursor(
        self,
        matrix: _MxMatrix,
        first_row,
        lane,
        per_unit: int,
        *,
        k_col_start=None,
    ) -> _RowGroupCursor:
        """Build a wave-uniform tile cursor for rows ``first_row .. first_row + per_unit - 1``.

        ``first_row`` must be wave-uniform and a multiple of ``per_unit`` (dividing 16).
        Optional ``k_col_start`` must be wave-uniform and a multiple of 256 columns.
        """
        if per_unit not in (2, 4, 8, 16):
            raise ValueError(f"per_unit must be 2, 4, 8, or 16, got {per_unit}")
        fr = mem.readfirstlane(i32(first_row))
        if self.half:
            up = fr >= i32(self.half)
            j = up.select(fr - i32(self.half), fr)
            st_first = (
                (j >> i32(4)) * i32(32) + up.select(i32(16), i32(0)) + (j & i32(15))
            )
        else:
            st_first = fr
        tile_idx = mem.readfirstlane(i32(st_first >> i32(4)))
        scale_tile_idx = mem.readfirstlane(i32(st_first >> i32(5)))
        r_half = mem.readfirstlane(i32((st_first >> i32(4)) & i32(1)))

        tile_base = matrix.data + fx.Int64(tile_idx) * fx.Int64(16 * self.row_bytes)
        scale_tile_base = matrix.scale + fx.Int64(scale_tile_idx) * fx.Int64(
            (self.groups8 // 8) * 256
        )
        if k_col_start is not None:
            k0 = mem.readfirstlane(i32(k_col_start))
            # k0 is a multiple of 256 cols: 16 * (256 // vec) * 16 bytes data, 1 * 256 bytes e8m0 scale.
            tile_base = tile_base + fx.Int64(
                k0 >> i32(self.vec.bit_length() - 1)
            ) * fx.Int64(256)
            scale_tile_base = scale_tile_base + fx.Int64(k0 >> i32(8)) * fx.Int64(256)

        r_sub = lane & i32(per_unit - 1)
        c = lane >> i32(per_unit.bit_length() - 1)
        r_in_tile = (st_first & i32(15)) + r_sub
        data_lane_dw = (
            lane * i32(4) if per_unit == 16 else (c * i32(64) + r_in_tile * i32(4))
        )

        L = LANES // per_unit
        if self.use_mxfp8 and L == 4:
            scale_mode = "fp8_dw4"
            scale_lane = (c >> i32(1)) * i32(16) + r_in_tile
        elif not self.use_mxfp8 and L == 4:
            scale_mode = "fp4_dw2"
            scale_lane = lane
        elif self.use_mxfp8 and L == 8:
            scale_mode = "fp8_dw2"
            scale_lane = (c >> i32(1)) * i32(16) + r_in_tile
        elif self.use_mxfp8:
            scale_mode = "u8"
            scale_lane = (
                gemv.e8m0_group_offset(c >> i32(1)) + r_half + r_in_tile * i32(4)
            )
        else:
            scale_mode = "u8"
            scale_lane = gemv.e8m0_group_offset(c) + r_half + r_in_tile * i32(4)

        return _RowGroupCursor(
            tile_base,
            scale_tile_base,
            r_half,
            r_in_tile,
            c,
            data_lane_dw,
            scale_lane,
            scale_mode,
        )

    def issue_step(
        self,
        cur: _RowGroupCursor,
        step: int,
        per_unit: int,
        slice_cols: int | None = None,
    ):
        """Issue one 1 KiB weight load + its E8M0 scale load for K-step ``step``."""
        cols = self.cols if slice_cols is None else slice_cols
        L = LANES // per_unit
        step_cols = L * self.vec
        ragged = (step + 1) * step_cols > cols

        if ragged:
            k = i32(step * step_cols) + cur.c * i32(self.vec)
            valid = k < i32(cols)
            safe_k16 = valid.select(i32(step * L) + cur.c, i32(0))
            d_off = safe_k16 * i32(64) + cur.r_in_tile * i32(4)
            raw = fx.Vector(mem.load(cur.tile_base, d_off, fx.Int32, 4, self.policy))
            safe_g = valid.select(k >> i32(5), i32(0))
            s_off = gemv.e8m0_group_offset(safe_g) + cur.r_half + cur.r_in_tile * i32(4)
            sc = fx.Uint8(
                mem.load(cur.scale_tile_base, s_off, fx.Uint8, 1, self.scale_policy)
            )
            return raw, sc, valid

        d_off = cur.data_lane_dw + i32(step * L * 64)
        raw = fx.Vector(mem.load(cur.tile_base, d_off, fx.Int32, 4, self.policy))
        if cur.scale_mode in ("fp8_dw2", "fp4_dw2"):
            if step % 2 == 0:
                sdw = mem.load(
                    cur.scale_tile_base,
                    cur.scale_lane + i32((step // 2) * 64),
                    fx.Int32,
                    1,
                    self.scale_policy,
                )
                cur._cached_sdw = sdw
            else:
                sdw = cur._cached_sdw
            return raw, sdw, None
        if cur.scale_mode == "fp8_dw4":
            mod = step & 3
            if mod == 0:
                sdw = mem.load(
                    cur.scale_tile_base,
                    cur.scale_lane + i32((step // 4) * 64),
                    fx.Int32,
                    1,
                    self.scale_policy,
                )
                cur._cached_sdw = sdw
            elif mod == 1:
                sdw = mem.load(
                    cur.scale_tile_base,
                    cur.scale_lane + i32((step // 4) * 64 + 32),
                    fx.Int32,
                    1,
                    self.scale_policy,
                )
                cur._cached_sdw1 = sdw
            elif mod == 2:
                sdw = cur._cached_sdw
            else:
                sdw = cur._cached_sdw1
            return raw, sdw, None

        # L * vec / 256 is an integer >= 1 (1 for FP4 L=8 / FP8 L=16; 2 for FP4 L=16 / FP8 L=32; 4 for FP4 L=32).
        scale_tile_stride = (step_cols // 256) * 256
        s_off = cur.scale_lane + i32(step * scale_tile_stride)
        sc = fx.Uint8(
            mem.load(cur.scale_tile_base, s_off, fx.Uint8, 1, self.scale_policy)
        )
        return raw, sc, None

    def _scale_to_f32(self, cur: _RowGroupCursor, sc, step: int, ragged: bool):
        if not ragged and cur.scale_mode in ("fp8_dw2", "fp4_dw2"):
            shift = cur.r_half * i32(8) + i32(16 * (step & 1))
            byte = (fx.Int32(sc) >> shift) & i32(0xFF)
            return (byte << i32(23)).bitcast(fx.Float32)
        if not ragged and cur.scale_mode == "fp8_dw4":
            shift = cur.r_half * i32(8) + i32(16 * ((step >> 1) & 1))
            byte = (fx.Int32(sc) >> shift) & i32(0xFF)
            return (byte << i32(23)).bitcast(fx.Float32)
        return (fx.Uint8(sc).to(fx.Int32) << i32(23)).bitcast(fx.Float32)

    def compute_step(
        self,
        cur: _RowGroupCursor,
        step: int,
        loaded,
        per_unit: int,
        page,
        x_offsets,
        acc,
        slice_cols: int | None = None,
    ):
        """Decode loaded weights, read BF16 activations from LDS, and accumulate ``v_dot2_f32_bf16``."""
        L = LANES // per_unit
        step_cols = L * self.vec
        raw, sc, valid = loaded
        ragged = valid is not None
        k = i32(step * step_cols) + cur.c * i32(self.vec)
        safe_k = valid.select(k, i32(0)) if ragged else k
        w_pairs = self.codec.pairs(raw)
        scale_f = self._scale_to_f32(cur, sc, step, ragged)
        out = list(acc)
        for j, xo in enumerate(x_offsets):
            xs = gemv._page_pairs(page, xo + safe_k, self.vec)
            part = f32(0.0)
            for e in range(len(w_pairs)):
                part = gemv._dot2(w_pairs[e], xs[e], part)
            if ragged:
                part = valid.select(part, f32(0.0))
            out[j] = fly_math.fma(part, scale_f, out[j])
        return out

    @staticmethod
    def reduce_rows(val, per_unit: int):
        """Reduce ``val`` across the ``L = 64 // per_unit`` lanes owning each row; lanes ``0..per_unit-1`` hold results."""
        shift = per_unit
        while shift < LANES:
            val = val + fx.Float32(fx.shuffle_xor(val, i32(shift), i32(LANES)))
            shift *= 2
        return val

    def issue_initial(
        self,
        cursors: tuple[_RowGroupCursor, ...],
        per_unit: int,
        *,
        depth: int,
        slice_cols: int | None = None,
    ):
        """Pre-issue the first ``min(depth - 1, steps)`` K-steps for ``cursors`` to overlap with LDS staging."""
        n_steps = self.steps(per_unit, slice_cols=slice_cols)
        eff_depth = min(depth, n_steps)
        n_pre = min(eff_depth - 1, n_steps)
        pre = [
            tuple(
                self.issue_step(cur, s, per_unit, slice_cols=slice_cols)
                for cur in cursors
            )
            for s in range(n_pre)
        ]
        fx.rocdl.sched_barrier(0)
        return pre

    def dot_cursors(
        self,
        cursors: tuple[_RowGroupCursor, ...],
        per_unit: int,
        page,
        x_offsets,
        *,
        depth: int,
        slice_cols: int | None = None,
        prefetched=None,
    ):
        """Software-pipelined dot products for 1+ cursors against ``x_offsets`` in ``page``.

        Returns ``[[reduced_sum for x_off in x_offsets] for cur in cursors]`` (valid on lanes ``0..per_unit-1``).
        """
        n_steps = self.steps(per_unit, slice_cols=slice_cols)
        eff_depth = min(depth, n_steps)
        accs = [[f32(0.0) for _ in x_offsets] for _ in cursors]
        n_pre = len(prefetched) if prefetched is not None else 0

        def issue_k(s):
            if s < n_pre:
                return prefetched[s]
            return tuple(
                self.issue_step(cur, s, per_unit, slice_cols=slice_cols)
                for cur in cursors
            )

        def compute_k(s, loaded):
            for idx, cur in enumerate(cursors):
                accs[idx] = self.compute_step(
                    cur,
                    s,
                    loaded[idx],
                    per_unit,
                    page,
                    x_offsets,
                    accs[idx],
                    slice_cols=slice_cols,
                )

        pipelined(n_steps, eff_depth, issue_k, compute_k)
        return [[self.reduce_rows(a, per_unit) for a in row_accs] for row_accs in accs]


__all__ = [
    "Mxfp8BurstReader",
    "Mxfp8GemvStack",
    "Mxfp8ShuffledCodec",
    "Mxfp8ShuffledMx",
    "ShuffledMxGemv",
]
