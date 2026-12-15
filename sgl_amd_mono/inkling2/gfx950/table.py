# SPDX-License-Identifier: Apache-2.0
"""Per-phase laundered table addressing to avoid entry-block SGPR spills.

Passing dozens of buffer pointers into a persistent or multi-layer megakernel
causes LLVM to load every pointer at kernel entry and keep all 64-bit addresses
live across the entire tape, spilling SGPRs to VGPR lanes.

``launder`` passes the table base through a side-effecting ``s_mov_b64`` once
per phase.  ``TableView`` defers loading a buffer's ``data_ptr()`` until
``bind(obj, table_base)`` runs inside each phase, so only the buffers used by
that phase occupy SGPRs.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .blocks.mem import base_i64

_CONSTANT_PTR = "!llvm.ptr<4>"
ENTRY_BYTES = 8


def launder(root) -> fx.Int64:
    """Pass a 64-bit address through a side-effecting ``s_mov_b64``."""

    return fx.Int64(
        llvm.inline_asm(
            ir.IntegerType.get_signless(64),
            [fx.Int64(root).ir_value()],
            "s_mov_b64 $0, $1",
            "=s,s",
            has_side_effects=True,
        )
    )


def load_address(base, offset: int) -> fx.Int64:
    """Scalar constant load of a 64-bit address at ``base + offset``."""

    address = fx.Int64(base) + fx.Int64(offset) if offset else fx.Int64(base)
    pointer = llvm.inttoptr(ir.Type.parse(_CONSTANT_PTR), address.ir_value())
    return fx.Int64(llvm.LoadOp(T.i64, pointer, alignment=8, invariant=True).result)


class TableView:
    """Deferred buffer view resolved from a phase's laundered table base."""

    def __init__(self, index: int, elem_ir_type, alignment: int, count):
        self.index = index
        self.elem_ir_type = elem_ir_type
        self.alignment = alignment
        self.count = count

    def resolve(self, base: fx.Int64):
        address = load_address(base, self.index * ENTRY_BYTES)
        pointer = fx.PointerType.get(
            self.elem_ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=self.alignment,
        )
        return fx.make_view(
            fx.inttoptr(pointer, address), fx.make_layout((self.count,), (1,))
        )


def bind(obj, base, handles_cls=None):
    """Resolve any ``TableView`` in ``obj`` against ``base`` (no-op when ``base is None``)."""

    if base is None:
        return obj
    if isinstance(obj, TableView):
        return obj.resolve(base)
    if handles_cls is not None and isinstance(obj, handles_cls):
        return handles_cls(
            **{k: bind(v, base, handles_cls) for k, v in obj.__dict__.items()}
        )
    if isinstance(obj, dict):
        return {k: bind(v, base, handles_cls) for k, v in obj.items()}
    return obj


def table_entry(table, index) -> fx.Int64:
    """Entry ``index`` of an int64 table kernel argument, loaded where it is used.

    The table's base first passes a side-effecting ``s_mov_b64``, so LICM cannot hoist the load out of the step
    loop and keep the entry live (in SGPRs, or spilled to VGPR lanes) across every phase; only the table's base
    stays live.  The table does not change during a launch, so the load is a scalar invariant one.  ``index``
    may be a wave-uniform constant or a ``readfirstlane`` value (a dynamic column).
    """

    base = launder(base_i64(table))
    address = base + fx.Int64(index) * fx.Int64(ENTRY_BYTES)
    pointer = llvm.inttoptr(ir.Type.parse(_CONSTANT_PTR), address.ir_value())
    return fx.Int64(llvm.LoadOp(T.i64, pointer, alignment=8, invariant=True).result)
