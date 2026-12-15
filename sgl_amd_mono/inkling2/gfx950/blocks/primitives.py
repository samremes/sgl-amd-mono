# SPDX-License-Identifier: Apache-2.0
"""Shared FlyDSL thread-geometry constants, scalar constructors, and E8M0 scale indexing."""

from __future__ import annotations

import flydsl.expr as fx

THREADS = 256
LANES = 64
WAVES = THREADS // LANES


def f32(value) -> fx.Float32:
    return fx.Float32(value)


def i32(value) -> fx.Int32:
    return fx.Int32(value)


def e8m0_group_offset(g, const=i32):
    """Byte offset of scale group ``g`` from the row's own offset (``e8m0_row_offset``) in an e8m0-shuffled
    matrix: tile ``g // 8``, then ``(g % 4) * 64 + (g // 4 % 2) * 2``."""

    return (
        (g >> const(3)) * const(256)
        + ((g >> const(2)) & const(1)) * const(2)
        + (g & const(3)) * const(64)
    )


def e8m0_row_offset(row, groups8: int, const=i32):
    """Byte offset of row ``row``'s scales in an e8m0-shuffled matrix of ``groups8`` (a multiple of 8) groups
    per row: tile row ``row // 32``, then ``(row % 16) * 4 + row // 16 % 2``."""

    return (
        (row >> const(5)) * const(groups8 // 8 * 256)
        + ((row >> const(4)) & const(1))
        + (row & const(15)) * const(4)
    )
