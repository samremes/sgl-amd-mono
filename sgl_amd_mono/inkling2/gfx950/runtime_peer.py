# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel ``Scope.PEER`` exchange accessors (``PeerTable``, ``PeerAccessor``, ``PeerLines``)."""

from __future__ import annotations

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx

from .blocks import mem
from .runtime_core import (
    MONOTONIC,
    ExitStatus,
    TraceInvariant,
    WorkerWord,
    _affine,
    handle_timeout,
    realtime,
    wait_stores,
)
from .spec import PEER_PAIR_BYTES, DType


def _u64_uniform(addr: fx.Int64) -> fx.Int64:
    """Promote a 64-bit address loaded from memory into wave-uniform SGPRs."""

    lo = mem.readfirstlane(fx.Int32(addr & fx.Int64(0xFFFFFFFF)))
    hi = mem.readfirstlane(fx.Int32((addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


class PeerBinding(NamedTuple):
    """A kernel's handle on its tensor-parallel group: ``PeerGroup.table`` and
    this rank (an Int32)."""

    table: object
    rank: object


class PeerTable(TraceInvariant):
    """What every ``PeerAccessor`` of a kernel shares, built once in ``serve``.

    ``bases[r]`` is rank ``r``'s mailbox allocation as this process maps it and
    ``own`` is this rank's, all loaded once before the request loop into wave-uniform
    SGPRs so descriptors never emit VGPR waterfall loops and a table load between two
    pushes never drains pending stores.  The control words, sync words, mailbox and
    timeout are what ``peer_wait`` needs to give up.
    """

    def __init__(
        self,
        binding,
        ranks,
        words,
        sync,
        mailbox,
        timeout_ticks,
        *,
        stop_on_timeout: bool = False,
    ):
        self.ranks = ranks
        self.rank = binding.rank
        self.bases = tuple(
            _u64_uniform(binding.table[fx.Int32(r)]) for r in range(ranks)
        )
        self.own = (
            self.bases[0] if ranks == 1 else _u64_uniform(binding.table[binding.rank])
        )
        self.words = words
        self.sync = sync
        self.mailbox = mailbox
        self.timeout_ticks = timeout_ticks
        self.stop_on_timeout = bool(stop_on_timeout)
        self._polled_names: set[str] = set()
        """Exchanges polled in the phase being traced; the sequencer clears it per phase."""

    @property
    def polled(self) -> bool:
        """Whether the phase being traced has polled an exchange it also writes; the sequencer clears it per
        phase.  A poll of an exchange only earlier phases write waits for pushes that precede every peer's
        polls of this phase, so pushes after it cannot close a cycle."""
        return bool(self._polled_names)

    @polled.setter
    def polled(self, value: bool) -> None:
        if not value:
            self._polled_names.clear()
        else:
            self._polled_names.add("__legacy__")


class PeerAccessor(TraceInvariant):
    """A phase's view of one ``Scope.PEER`` exchange, bound by the sequencer.

    Element ``(src, i)`` of slot ``s`` is the i64 ``(tag << 32) | value_bits``
    at byte ``offset + ((s * ranks + src) * count + i) * 8`` of every rank's
    allocation, written only by rank ``src``.  ``tag`` is this use's number plus
    one and ``slot`` its parity, both traced Int32 values.
    """

    lines = False

    def __init__(self, name, peers, offset, count, dtype, tag, slot, writable):
        self.name = name
        self._peers = peers
        self._offset = offset
        self._count = count
        self._dtype = dtype
        self._tag = tag
        self._slot = slot
        self._writable = writable

    @property
    def count(self):
        """Elements per rank in a slot."""

        return self._count

    def _element(self, src, index):
        """Byte offset of element ``(src, index)`` in a rank's allocation."""

        row = (self._slot * fx.Int32(self._peers.ranks) + fx.Int32(src)) * fx.Int32(
            self._count
        ) + fx.Int32(index)
        return fx.Int64(self._offset) + fx.Int64(row) * fx.Int64(PEER_PAIR_BYTES)

    @staticmethod
    def _pointer(address):
        return fx.inttoptr(
            fx.PointerType.get(
                fx.Int64.ir_type, fx.AddressSpace.Global, PEER_PAIR_BYTES
            ),
            address,
        )

    def _pair(self, value):
        bits = (
            fx.Float32(value).bitcast(fx.Int32)
            if self._dtype is DType.F32
            else fx.Int32(value)
        )
        return (fx.Int64(self._tag) << fx.Int64(32)) | (
            fx.Int64(bits) & fx.Int64(0xFFFFFFFF)
        )

    def push(self, index, value, live=None):
        """Store this thread's ``value`` as element ``(rank, index)`` of every rank's mailbox."""

        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")
        if self._peers.polled:
            raise RuntimeError(
                f"{self.name!r}: a push after a poll in one phase can deadlock across ranks"
            )
        if live is not None:
            index = live.select(fx.Int32(index), fx.Int32(self._count))
        pair = self._pair(value)
        row = self._element(self._peers.rank, 0)
        for base in self._peers.bases:
            mem.store(
                base + row,
                index,
                pair,
                fx.Int64,
                1,
                mem.CachePolicy.SYSTEM,
                extent=self._count,
            )

    def _load_pairs(self, locations):
        """One system-scope atomic load per ``(src, index)``, as a vector of i64."""

        return fx.Vector.from_elements(
            [
                fx.generic_load(
                    self._pointer(self._peers.own + self._element(src, index)),
                    dtype=fx.Int64,
                    memory_order=MONOTONIC,
                )
                for src, index in locations
            ],
            fx.Int64,
        )

    def _pending(self, pairs, count):
        """Whether any of the ``count`` pairs still carries another use's tag."""

        behind = (pairs[0] >> fx.Int64(32)) != fx.Int64(self._tag)
        for e in fx.range_constexpr(1, count):
            behind = behind | ((pairs[e] >> fx.Int64(32)) != fx.Int64(self._tag))
        return behind

    def _values(self, pairs, count):
        out = [fx.Int32(pairs[e] & fx.Int64(0xFFFFFFFF)) for e in range(count)]
        return out if self._dtype is DType.I32 else [v.bitcast(fx.Float32) for v in out]

    def gather_many(self, indices):
        """For each index, the list of every rank's value, in rank order."""

        self._peers.polled |= self._writable
        ranks = self._peers.ranks
        locations = tuple((src, index) for index in indices for src in range(ranks))
        values = peer_wait(self, locations)
        return [values[i * ranks : (i + 1) * ranks] for i in range(len(indices))]

    def gather_from(self, src, indices):
        """Rank ``src``'s value at each index (``src`` may be traced): for an exchange whose ranks each push
        their own part, read from the rank that owns it."""

        self._peers.polled |= self._writable
        return list(peer_wait(self, tuple((src, index) for index in indices)))

    def sum_many(self, indices):
        """For each index, the f32 sum of every rank's element, added in rank
        order 0, 1, ...  One poll covers all the indices."""

        sums = []
        for parts in self.gather_many(indices):
            total = parts[0]
            for part in parts[1:]:
                total = total + part
            sums.append(total)
        return sums


class PeerLines(TraceInvariant):
    """A phase's view of one ``Scope.PEER`` exchange declared ``lines=True``: packed i32 payload and
    one flag per ``line_dwords`` payload dwords written by one wave."""

    lines = True

    def __init__(
        self, name, peers, offset, count, line_dwords, tag, slot, writable, row_bytes
    ):
        self.name = name
        self._peers = peers
        self._offset = offset
        self._count = count
        self._line_dwords = line_dwords
        self._tag = tag
        self._slot = slot
        self._writable = writable
        self._row_bytes = row_bytes
        self._flags = count // line_dwords
        if (count + self._flags) * 4 >= (1 << 32):
            raise ValueError(
                f"PeerLines {name!r} row extent ({(count + self._flags) * 4} bytes) exceeds 32-bit descriptor limit"
            )

    @property
    def count(self):
        """Payload dwords per rank in a slot."""

        return self._count

    @property
    def line_dwords(self):
        """Payload dwords one flag covers."""

        return self._line_dwords

    def _row(self, src):
        row = self._slot * fx.Int32(self._peers.ranks) + fx.Int32(src)
        return fx.Int64(self._offset) + fx.Int64(row) * fx.Int64(self._row_bytes)

    def _base_for(self, dst):
        """Wave-uniform SGPR base address of rank ``dst``'s mailbox allocation."""
        if isinstance(dst, int):
            if not 0 <= dst < self._peers.ranks:
                raise ValueError(f"dst rank {dst} outside [0, {self._peers.ranks})")
            return self._peers.bases[dst]
        if self._peers.ranks == 1:
            return self._peers.bases[0]
        d = mem.readfirstlane(fx.Int32(dst))
        base = self._peers.bases[0]
        for r in range(1, self._peers.ranks):
            base = (d == fx.Int32(r)).select(self._peers.bases[r], base)
        return base

    def _dst_in_range(self, dst):
        if isinstance(dst, int):
            return None
        d = mem.readfirstlane(fx.Int32(dst))
        return (d >= fx.Int32(0)) & (d < fx.Int32(self._peers.ranks))

    def _rotated_bases(self):
        """Peer mailbox SGPR bases rotated by ``(rank + r) % ranks`` to avoid rank-0 XGMI incast."""
        ranks = self._peers.ranks
        if ranks == 1:
            return (self._peers.bases[0],)
        if isinstance(self._peers.rank, int):
            return tuple(
                self._peers.bases[(self._peers.rank + r) % ranks] for r in range(ranks)
            )
        r0 = mem.readfirstlane(fx.Int32(self._peers.rank))
        out = []
        for step_r in range(ranks):
            if ranks & (ranks - 1) == 0:
                dst = (r0 + fx.Int32(step_r)) & fx.Int32(ranks - 1)
            else:
                dst = (r0 + fx.Int32(step_r)) % fx.Int32(ranks)
            out.append(self._base_for(dst))
        return tuple(out)

    def _mark_polled(self) -> None:
        if self._writable:
            if hasattr(self._peers, "_polled_names"):
                self._peers._polled_names.add(self.name)
            else:
                self._peers.polled = True

    def _check_not_polled(self) -> None:
        if hasattr(self._peers, "_polled_names"):
            blocked = (self.name in self._peers._polled_names) or (
                "__legacy__" in self._peers._polled_names
            )
        else:
            blocked = bool(self._peers.polled)
        if blocked:
            raise RuntimeError(
                f"{self.name!r}: a push after a poll in one phase can deadlock across ranks"
            )

    def push(self, dword, value, n, live=None):
        """Store this thread's ``n`` i32 ``value`` at payload dword ``dword`` of this rank's row in every rank's mailbox."""

        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")
        self._check_not_polled()
        index = (
            fx.Int32(dword)
            if live is None
            else live.select(fx.Int32(dword), fx.Int32(self._count))
        )
        row = self._row(self._peers.rank)
        for base in self._rotated_bases():
            mem.store(
                base + row,
                index,
                value,
                fx.Int32,
                n,
                mem.CachePolicy.SYSTEM,
                extent=self._count,
            )

    def push_to(self, dst, dword, value, n, live=None):
        """Store this thread's ``n`` i32 ``value`` at payload dword ``dword`` of this rank's row in rank ``dst``'s mailbox.

        ``dst`` must be a Python ``int`` or a wave-uniform ``Int32``.
        """

        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")
        self._check_not_polled()
        dst_ok = self._dst_in_range(dst)
        eff_live = (
            live if dst_ok is None else (dst_ok if live is None else (live & dst_ok))
        )
        index = (
            fx.Int32(dword)
            if eff_live is None
            else eff_live.select(fx.Int32(dword), fx.Int32(self._count))
        )
        row = self._row(self._peers.rank)
        base = self._base_for(dst)
        mem.store(
            base + row,
            index,
            value,
            fx.Int32,
            n,
            mem.CachePolicy.SYSTEM,
            extent=self._count,
        )

    def publish(self, line, live=None, drained=False):
        """Drain this thread's stores, then store the use's tag into flag ``line`` of every rank."""

        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")
        self._check_not_polled()
        if not drained:
            wait_stores()
        index = fx.Int32(self._count) + (
            fx.Int32(line)
            if live is None
            else live.select(fx.Int32(line), fx.Int32(self._flags))
        )
        row = self._row(self._peers.rank)
        for base in self._rotated_bases():
            mem.store(
                base + row,
                index,
                fx.Int32(self._tag),
                fx.Int32,
                1,
                mem.CachePolicy.SYSTEM,
                extent=self._count + self._flags,
            )

    def publish_to(self, dst, line, live=None, drained=False):
        """Drain this thread's stores, then store the use's tag into flag ``line`` of rank ``dst``.

        ``dst`` must be a Python ``int`` or a wave-uniform ``Int32``.
        """

        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")
        self._check_not_polled()
        if not drained:
            wait_stores()
        dst_ok = self._dst_in_range(dst)
        eff_live = (
            live if dst_ok is None else (dst_ok if live is None else (live & dst_ok))
        )
        index = fx.Int32(self._count) + (
            fx.Int32(line)
            if eff_live is None
            else eff_live.select(fx.Int32(line), fx.Int32(self._flags))
        )
        row = self._row(self._peers.rank)
        base = self._base_for(dst)
        mem.store(
            base + row,
            index,
            fx.Int32(self._tag),
            fx.Int32,
            1,
            mem.CachePolicy.SYSTEM,
            extent=self._count + self._flags,
        )

    def _flag_pointer(self, src, line):
        address = (
            self._peers.own
            + self._row(src)
            + (fx.Int64(self._count) + fx.Int64(line)) * fx.Int64(4)
        )
        return fx.inttoptr(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4), address
        )

    def _load_pairs(self, locations):
        """One system-scope atomic load per ``(src, line)`` flag, as a vector of i32."""

        return fx.Vector.from_elements(
            [
                fx.generic_load(
                    self._flag_pointer(src, line),
                    dtype=fx.Int32,
                    memory_order=MONOTONIC,
                )
                for src, line in locations
            ],
            fx.Int32,
        )

    def _pending(self, flags, count):
        behind = flags[0] != fx.Int32(self._tag)
        for e in fx.range_constexpr(1, count):
            behind = behind | (flags[e] != fx.Int32(self._tag))
        return behind

    def _values(self, flags, count):
        return [flags[e] - fx.Int32(self._tag) for e in range(count)]

    def wait(self, lines):
        """Poll until every rank's flag of each of ``lines`` carries the tag."""

        self._mark_polled()
        ranks = self._peers.ranks
        locations = tuple((src, line) for line in lines for src in range(ranks))
        gates = peer_wait(self, locations)
        return [gates[i * ranks : (i + 1) * ranks] for i in range(len(lines))]

    def wait_from(self, sources):
        """Poll until each ``(src, line)`` flag carries the tag (``src`` may be static or lane-varying)."""

        self._mark_polled()
        return list(peer_wait(self, tuple(sources)))

    def load(self, src, dword, gate, n):
        """``n`` payload dwords of rank ``src``'s row at ``dword``, after the poll whose difference ``gate`` covers their line."""

        if isinstance(src, int):
            value = mem.load(
                self._peers.own + self._row(src),
                fx.Int32(dword) + gate,
                fx.Int32,
                n,
                mem.CachePolicy.SYSTEM,
                extent=self._count,
            )
        else:
            row_dwords = self._row_bytes // 4
            extent = 2 * self._peers.ranks * row_dwords
            if extent * 4 >= (1 << 32):
                raise ValueError(
                    f"PeerLines {self.name!r} dynamic load extent ({extent * 4} bytes) exceeds 32-bit descriptor limit"
                )
            row_idx = (
                self._slot * fx.Int32(self._peers.ranks) + fx.Int32(src)
            ) * fx.Int32(row_dwords)
            value = mem.load(
                self._peers.own + fx.Int64(self._offset),
                row_idx + fx.Int32(dword) + gate,
                fx.Int32,
                n,
                mem.CachePolicy.SYSTEM,
                extent=extent,
            )
        return fx.Int32(value) if n == 1 else fx.Vector(value)

    def fetch(self, reads):
        """Every rank's payload of each read, ``(line, spans)``: one poll for every read's line, then every load."""

        ranks = self._peers.ranks
        gates = self.wait([line for line, _ in reads])
        return [
            [
                [self.load(src, dword, gate[src], n) for dword, n in spans]
                for src in range(ranks)
            ]
            for (_, spans), gate in zip(reads, gates)
        ]

    def fetch_from(self, reads):
        """Single-source payload of each read, ``(src, line, spans)``: one poll per ``(src, line)``, then every load."""

        gates = self.wait_from([(src, line) for src, line, _ in reads])
        return [
            [self.load(src, dword, gate, n) for dword, n in spans]
            for (src, _, spans), gate in zip(reads, gates)
        ]


@flyc.jit
def peer_wait(accessor, locations):
    """Poll ``locations`` (``(src, index)`` pairs) until every tag matches."""

    peers = accessor._peers
    count = len(locations)
    deadline = peers.timeout_ticks
    stop_on_timeout = bool(getattr(peers, "stop_on_timeout", False))
    start = realtime()
    timed_out = fx.Int32(0)
    pairs = accessor._load_pairs(locations)
    if fx.const_expr(stop_on_timeout):
        while accessor._pending(pairs, count) & (timed_out == fx.Int32(0)):
            pairs = accessor._load_pairs(locations)
            if (realtime() - start > deadline) & accessor._pending(pairs, count):
                timed_out = fx.Int32(1)
    else:
        skip = peers.words[WorkerWord.ABORTED]
        while (
            accessor._pending(pairs, count)
            & (skip == fx.Int32(0))
            & (timed_out == fx.Int32(0))
        ):
            pairs = accessor._load_pairs(locations)
            if (realtime() - start > deadline) & accessor._pending(pairs, count):
                timed_out = fx.Int32(1)
    if timed_out != fx.Int32(0):
        handle_timeout(
            peers.sync,
            peers.mailbox,
            peers.words,
            ExitStatus.PEER_TIMEOUT,
            stop_on_timeout=stop_on_timeout,
        )
    return tuple(accessor._values(pairs, count))


def _peer_use(exchange, role, in_prologue, site, step):
    """Use number of an exchange's access: the tag is this plus one and the slot its parity."""

    if not exchange.layered:
        return _affine(0, (exchange.uses_per_step, step), (1, site.ordinal))
    if in_prologue:
        return _affine(0, (exchange.uses_per_step, step))
    shift = int(exchange.prologue_pushes) - int(role == "prev")
    return _affine(shift, (exchange.uses_per_step, step), (1, site.position))
