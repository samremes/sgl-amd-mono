# SPDX-License-Identifier: Apache-2.0
"""Host-side tape and layer specifications.

This module has no FlyDSL dependency.  A ``TapeSpec`` describes one persistent
kernel image: the runtime LDS pages every worker keeps, the global buffers the
phases exchange, the layer types, and the static ``schedule`` that orders them
in one token step.  ``check()`` validates the seams between phases along the
real layer sequence, including the loop-carried seam from one token step to
the next, and derives the LDS layout, the residency reservation, the
per-position layer ordinals, the emission plan and the kernel fingerprint.

The device sequencer consumes the derived result: it emits the declared
synchronisation before each phase and binds every buffer to an accessor chosen
by the buffer's scope.  Runtime worker counts are deliberately not part of the
spec, so the fingerprint does not change with the device size.

Schedule spelling (``parse_schedule``, ``format_schedule``, ``expand_schedule``)
lives in ``gfx950.blocks.schedule``.  Ordinals, runs, parity and seams stay here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Literal


def expand_schedule(schedule: Schedule) -> tuple[str, ...]:
    return tuple(
        name for pattern, repeat in schedule for _ in range(repeat) for name in pattern
    )


class LdsCapacityError(ValueError):
    """The tape's LDS requirement exceeds the CU's capacity."""

    def __init__(self, needed: int, available: int) -> None:
        self.needed = needed
        self.available = available
        super().__init__(f"tape needs {needed} LDS bytes but the CU has {available}")


class DType(str, Enum):
    """Element type of a page or buffer."""

    F32 = "f32"
    I32 = "i32"
    BF16 = "bf16"

    @property
    def nbytes(self) -> int:
        return 2 if self is DType.BF16 else 4


PEER_DTYPES = frozenset({DType.F32, DType.I32})
PEER_ALIGNMENT = 256
PEER_PAIR_BYTES = 8  # one (value, tag) pair per element
PEER_LINE_DWORDS = 256
"""Default payload dwords one flag covers in a ``lines`` exchange: one wave's 16-byte stores (1 KB)."""
PEER_ROW_ALIGNMENT = 64
"""Byte alignment of a source rank's row in a ``lines`` exchange: a line of a multiple of 16 dwords then starts on
a 64-byte fabric write, whatever the line count."""


class Scope(str, Enum):
    WORKER = "worker"
    """Written and read only by the owning worker; plain accesses, no sync."""

    DEVICE = "device"
    """Written by owners and read by other workers on any XCD.

    Accesses bypass the non-coherent per-XCD L2, and a grid sync must separate
    a cross-worker write from any read or overwrite of the same buffer.
    """

    PEER = "peer"
    """A tagged all-to-all exchange between the ranks of a tensor-parallel group.

    ``count`` is elements per rank; the host allocates every exchange of the
    spec in one symmetric allocation (``DerivedTape.peers``).  Each
    element carries the use's tag, so a read after a write needs no grid sync,
    but a grid sync must separate any read from the next write: the two
    mailbox slots are reused every second use.  See ``docs/multi-gpu.md``.
    """


class Sync(str, Enum):
    NONE = "none"
    WORKGROUP = "workgroup"
    GRID = "grid"


@dataclass(frozen=True)
class KernelEnvelope:
    """Launch and resource constraints shared by every layer type in the image.

    ``cu_lds_bytes`` is the device's per-CU LDS; with
    ``one_workgroup_per_cu`` the derived layout reserves enough LDS that a
    second workgroup cannot become resident on the same CU.  Occupancy is the
    resource dump after lowering.
    """

    threads_per_workgroup: int
    cu_lds_bytes: int
    wave_size: int = 64
    waves_per_eu: int | None = None
    one_workgroup_per_cu: bool = True

    def __post_init__(self) -> None:
        if (
            self.threads_per_workgroup <= 0
            or self.threads_per_workgroup % self.wave_size
        ):
            raise ValueError(
                "threads_per_workgroup must be a positive multiple of wave_size"
            )
        if self.cu_lds_bytes <= 0:
            raise ValueError("cu_lds_bytes must be positive")
        if self.waves_per_eu is not None and self.waves_per_eu <= 0:
            raise ValueError("waves_per_eu must be positive when specified")

    @property
    def waves_per_workgroup(self) -> int:
        return self.threads_per_workgroup // self.wave_size


@dataclass(frozen=True)
class Page:
    """One typed LDS array.

    Pages that share storage are named together on the layer, as
    ``LayerSpec.aliases``, not on the page.
    """

    name: str
    dtype: DType
    count: int
    alignment: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise TypeError(
                f"page {self.name!r} dtype must be a DType, got {self.dtype!r}"
            )
        if self.count <= 0:
            raise ValueError(f"page {self.name!r} must have a positive count")
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise ValueError(f"page {self.name!r} alignment must be a power of two")

    @property
    def nbytes(self) -> int:
        return self.count * self.dtype.nbytes


@dataclass(frozen=True)
class Buffer:
    """A global buffer exchanged between phases.

    A rotating buffer has two physical copies, ``buffer.cur`` and
    ``buffer.next``.  Every layer except the epilogue swaps the two at its exit.
    ``count`` is elements per copy, multiplied by the launch's worker count
    when ``per_worker`` is set.
    """

    name: str
    dtype: DType
    scope: Scope
    count: int
    rotating: bool = False
    per_worker: bool = False
    layered: bool = False
    """A ``PEER`` exchange shared by every layer type: each layer, and optionally the
    prologue, pushes it once, and the next layer or the epilogue reads that push
    as ``buffer.prev``.  Its uses are numbered by tape position."""
    lines: bool = False
    """A ``PEER`` exchange of packed i32 payload (no tag per element) with one flag per
    ``line_dwords`` dwords: the producer's wave drains its payload stores and then
    stores the use's tag into the line's flag, and a reader polls the flags it needs."""
    line_dwords: int = PEER_LINE_DWORDS
    """Payload dwords per flag of a ``lines`` exchange, a multiple of 4 (the payload format, e.g. the
    line codec of a model, decides it)."""

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise TypeError(
                f"buffer {self.name!r} dtype must be a DType, got {self.dtype!r}"
            )
        if self.layered and self.scope is not Scope.PEER:
            raise ValueError(f"layered buffer {self.name!r} must be a peer buffer")
        if self.line_dwords != PEER_LINE_DWORDS and not self.lines:
            raise ValueError(
                f"buffer {self.name!r} sets line_dwords but is not a lines buffer"
            )
        if self.lines:
            if self.scope is not Scope.PEER:
                raise ValueError(f"lines buffer {self.name!r} must be a peer buffer")
            if self.line_dwords <= 0 or self.line_dwords % 4:
                raise ValueError(
                    f"lines buffer {self.name!r} needs line_dwords a positive multiple of 4"
                )
            if self.dtype is not DType.I32 or self.count % self.line_dwords:
                raise ValueError(
                    f"lines buffer {self.name!r} must be i32 with a count that is a multiple of {self.line_dwords}"
                )
        if self.count <= 0:
            raise ValueError(f"buffer {self.name!r} must have a positive count")
        if self.rotating and self.scope is not Scope.DEVICE:
            raise ValueError(f"rotating buffer {self.name!r} must be device scope")
        if self.rotating and self.per_worker:
            raise ValueError(f"rotating buffer {self.name!r} cannot be per worker")
        if self.scope is Scope.PEER:
            if self.per_worker:
                raise ValueError(f"peer buffer {self.name!r} cannot be per worker")
            if self.dtype not in PEER_DTYPES:
                raise ValueError(
                    f"peer buffer {self.name!r} must be f32 or i32, got {self.dtype.value}"
                )

    @property
    def peer_row_bytes(self) -> int:
        """Bytes one source rank's row of one slot takes in a ``PEER`` allocation: tagged pairs, or
        packed payload followed by its line flags."""

        if self.lines:
            return _align_up(
                (self.count + self.count // self.line_dwords) * 4, PEER_ROW_ALIGNMENT
            )
        return self.count * PEER_PAIR_BYTES

    def elements(self, workers: int) -> int:
        copies = 2 if self.rotating else 1
        return copies * self.count * (workers if self.per_worker else 1)

    @property
    def cur(self) -> Slot:
        return self._slot("cur")

    @property
    def next(self) -> Slot:
        return self._slot("next")

    @property
    def prev(self) -> Slot:
        """The previous tape position's push of a layered exchange."""

        if not self.layered:
            raise ValueError(f"buffer {self.name!r} is not layered")
        return Slot(self, "prev")

    def _slot(self, role: str) -> Slot:
        if not self.rotating:
            raise ValueError(f"buffer {self.name!r} does not rotate")
        return Slot(self, role)


@dataclass(frozen=True)
class Slot:
    """``buffer.cur`` or ``buffer.next``: one copy of a rotating buffer; ``buffer.prev``:
    the previous position's push of a layered exchange."""

    buffer: Buffer
    role: Literal["cur", "next", "prev"]


Access = Buffer | Slot


def split(access: Access) -> tuple[Buffer, str]:
    """The buffer and its copy (``cur``, ``next``, or ``""`` for a plain buffer)."""

    return (access.buffer, access.role) if isinstance(access, Slot) else (access, "")


def access_label(access: Access) -> str:
    """``hidden.cur`` or ``state``, the spelling bodies and error messages use."""

    buffer, role = split(access)
    return f"{buffer.name}.{role}" if role else buffer.name


def access_attr(access: Access) -> str:
    """``hidden_cur`` or ``state``: the attribute a body finds the accessor under."""

    return access_label(access).replace(".", "_")


@dataclass(frozen=True)
class Phase:
    """One step of a layer: ``body`` is the module-level function the sequencer
    calls, behind ``sync_before``.

    ``reads`` and ``writes`` hold the ``Buffer`` objects (``buffer.cur`` or
    ``buffer.next`` when it rotates).  The fingerprint records the body as
    ``body_name``, so two bodies must not share a module and qualified name
    (no lambdas or factory closures).
    """

    name: str
    body: Callable[..., object]
    pages: tuple[Page, ...] = ()
    reads: tuple[Access, ...] = ()
    writes: tuple[Access, ...] = ()
    sync_before: Sync = Sync.GRID


def body_name(body) -> str:
    """``module.qualname`` of the function the author wrote; a FlyDSL ``@jit``
    wrapper keeps it as ``func`` (0.5+) or ``_original_func``."""

    func = getattr(body, "_original_func", None)
    if func is None:
        func = getattr(body, "func", body)
    return f"{func.__module__}.{func.__qualname__}"


@dataclass(frozen=True)
class LayerSpec:
    """One fused layer type: an ordered phase pipeline over its own LDS pages.

    ``aliases`` lists pages that share one LDS offset in this layer.  The
    layer's pages are the ones its phases name, plus the alias members, minus
    the tape's runtime pages.
    """

    name: str
    phases: tuple[Phase, ...]
    aliases: tuple[tuple[Page, ...], ...] = ()


Schedule = tuple[tuple[tuple[str, ...], int], ...]
"""Segments of ``(pattern, repeat)``: each pattern of layer-type names runs
``repeat`` times, and the segments run in order."""


@dataclass(frozen=True)
class Run:
    """Consecutive layers of one type inside a pattern; emitted as one copy.

    In iteration ``i`` of its segment, layer ``k`` of the run sits at tape
    position ``segment.start + i * len(pattern) + offset + k`` and has ordinal
    ``ordinal_base + i * ordinal_stride + k`` among the layers of its type.
    """

    layer: str
    offset: int
    length: int
    ordinal_base: int
    ordinal_stride: int


@dataclass(frozen=True)
class Segment:
    pattern: tuple[str, ...]
    repeat: int
    start: int
    runs: tuple[Run, ...]


@dataclass(frozen=True)
class PeerExchange:
    """Where and how often one ``PEER`` buffer is used."""

    offset: int
    """Byte offset in one rank's symmetric allocation."""
    owner: LayerSpec | None
    """The one entry (layer type, prologue or epilogue) that uses the buffer; ``None``
    for a layered buffer, which every layer type uses."""
    uses_per_step: int
    """Exchanges per token step: one per layer of the owning type, one for the
    prologue or the epilogue.  A layered buffer has one per tape position, and one
    more when the prologue pushes it."""
    layered: bool = False
    prologue_pushes: bool = False
    """Layered only: the prologue's push is use 0 of the step, the layer at position ``p``'s is ``p + 1``."""


@dataclass(frozen=True)
class DerivedTape:
    page_offsets: dict[str, dict[str, int]]
    runtime_page_offsets: dict[str, int]
    layer_region_offset: int
    layer_region_bytes: int
    residency_reservation_bytes: int
    lds_bytes: int
    grid_syncs: dict[str, int]
    """Grid syncs one layer of each type (and the prologue and epilogue) emits."""
    positions: tuple[tuple[str, int], ...]
    """(layer type, ordinal within that type) for every tape position."""
    layer_counts: dict[str, int]
    segments: tuple[Segment, ...]
    grid_syncs_per_step: int
    redundant_grid_syncs: tuple[str, ...]
    """``layer.phase`` grid syncs the declared dataflow does not need anywhere
    in the schedule.  Reported only: bodies may exchange data the spec does not
    declare, so the sequencer still emits every declared sync."""
    peers: dict[Buffer, PeerExchange]
    """Every ``PEER`` buffer, in the order of the symmetric allocation."""
    peer_bytes: int
    fingerprint: str

    @property
    def tape_len(self) -> int:
        return len(self.positions)

    @property
    def expected_copies(self) -> dict[str, int]:
        """Layer emissions per trace: one per run, plus prologue and epilogue."""

        copies = {name: 0 for name in self.layer_counts}
        for segment in self.segments:
            for run in segment.runs:
                copies[run.layer] += 1
        return copies

    def parity_terms(
        self, segment: int | None = None, run: int | None = None
    ) -> tuple[int, int, int]:
        """Parity of ``advances_done`` as ``(step, iteration, const)`` coefficients.

        ``advances_done`` counts advancing layers already run in the launch:
        ``step * (tape_len + 1)`` at the prologue, ``+ 1 + position`` at a tape
        layer, ``+ 1 + tape_len`` at the epilogue.  A tape layer's parity is
        ``(s * step + t * iteration + k + c) % 2`` for layer ``k`` of its run;
        the prologue is ``segment=None, run=None`` and the epilogue
        ``segment=len(segments)``.
        """

        step_term = (self.tape_len + 1) % 2
        if segment is None:
            return step_term, 0, 0
        if segment == len(self.segments):
            return step_term, 0, (1 + self.tape_len) % 2
        seg = self.segments[segment]
        return (
            step_term,
            len(seg.pattern) % 2,
            (1 + seg.start + seg.runs[run].offset) % 2,
        )


@dataclass(frozen=True)
class TapeSpec:
    """One persistent kernel image.

    Each token step runs ``prologue``, then the layers ``schedule`` orders
    (drawn from ``layer_types``), then ``epilogue``.  Every layer except the
    epilogue swaps every rotating buffer at its exit.  Every layer type must
    appear in the schedule.  ``buffers`` is derived from the phases, in
    first-use order.  ``ranks`` is the tensor-parallel group size, a trace-time
    constant that sizes the ``PEER`` exchanges.
    """

    name: str
    envelope: KernelEnvelope
    prologue: LayerSpec
    layer_types: tuple[LayerSpec, ...]
    epilogue: LayerSpec
    schedule: Schedule
    runtime_pages: tuple[Page, ...] = ()
    metadata: dict[str, int | float | bool | str] = field(default_factory=dict)
    ranks: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.ranks, int) or self.ranks < 1:
            raise ValueError(f"ranks {self.ranks!r} must be an integer >= 1")

    @property
    def entries(self) -> tuple[LayerSpec, ...]:
        return (self.prologue, *self.layer_types, self.epilogue)

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """Distinct buffers the phases read or write, in first-use order."""

        accesses = (
            access
            for layer in self.entries
            for phase in layer.phases
            for access in (*phase.reads, *phase.writes)
        )
        return tuple(dict.fromkeys(split(access)[0] for access in accesses))

    def layer_pages(self, layer: LayerSpec) -> tuple[Page, ...]:
        """This layer's LDS pages, in first-use order."""

        phase_pages = (
            page
            for phase in layer.phases
            for page in phase.pages
            if page not in self.runtime_pages
        )
        alias_pages = (page for group in layer.aliases for page in group)
        return tuple(dict.fromkeys((*phase_pages, *alias_pages)))

    def check(self, *, check_redundant: bool | None = None) -> DerivedTape:
        try:
            from . import spec_check
        except ImportError:
            spec_check = None

        if spec_check is not None:
            sequence, owners, redundant = spec_check.validate_spec(
                self, check_redundant=check_redundant
            )
        else:
            sequence = expand_schedule(self.schedule)
            owners = self._peer_owners()
            redundant = ()

        derived_layout = self._lds_layout()
        fingerprint = hashlib.sha256(
            json.dumps(
                asdict(self), sort_keys=True, separators=(",", ":"), default=body_name
            ).encode()
        ).hexdigest()[:16]
        grid_syncs = {
            layer.name: sum(p.sync_before is Sync.GRID for p in layer.phases)
            for layer in self.entries
        }
        segments, positions, counts = _plan(self.schedule)
        peers, peer_bytes = self._peer_layout(owners, counts)
        return DerivedTape(
            grid_syncs=grid_syncs,
            positions=positions,
            layer_counts=counts,
            segments=segments,
            grid_syncs_per_step=grid_syncs[self.prologue.name]
            + sum(grid_syncs[name] for name in sequence)
            + grid_syncs[self.epilogue.name],
            redundant_grid_syncs=redundant,
            peers=peers,
            peer_bytes=peer_bytes,
            fingerprint=fingerprint,
            **derived_layout,
        )

    def find_redundant_grid_syncs(self) -> tuple[str, ...]:
        """Dev-time diagnostic: grid syncs the declared dataflow does not require anywhere in the schedule."""

        from . import spec_check

        return spec_check.redundant_grid_syncs(self)

    def _peer_owners(self) -> dict[Buffer, LayerSpec | None]:
        """Fallback owner map when ``spec_check`` is absent (stripped standalone export)."""

        owners: dict[Buffer, LayerSpec | None] = {}
        for buffer in self.buffers:
            if buffer.scope is not Scope.PEER:
                continue
            if buffer.layered:
                owners[buffer] = None
                continue
            owner = next(
                layer
                for layer in self.entries
                for phase in layer.phases
                if any(
                    split(access)[0] == buffer
                    for access in (*phase.reads, *phase.writes)
                )
            )
            owners[buffer] = owner
        return owners

    def _peer_layout(
        self, owners: dict[Buffer, LayerSpec | None], layer_counts: dict[str, int]
    ):
        peers: dict[Buffer, PeerExchange] = {}
        end = 0
        for buffer, owner in owners.items():
            if owner is None:
                pushes = any(
                    split(a)[0] == buffer
                    for p in self.prologue.phases
                    for a in p.writes
                )
                uses = sum(layer_counts.values()) + int(pushes)
                peers[buffer] = PeerExchange(
                    end, None, uses, layered=True, prologue_pushes=pushes
                )
            else:
                peers[buffer] = PeerExchange(
                    end, owner, layer_counts.get(owner.name, 1)
                )
            end = _align_up(
                end + 2 * self.ranks * buffer.peer_row_bytes, PEER_ALIGNMENT
            )
        return peers, end

    def _lds_layout(self) -> dict:
        runtime_offsets, runtime_end = _layout(self.runtime_pages, (), 0)
        region_offset = _align_up(runtime_end, 16)
        page_offsets: dict[str, dict[str, int]] = {}
        region_bytes = 0
        for layer in self.entries:
            offsets, end = _layout(
                self.layer_pages(layer), layer.aliases, region_offset
            )
            page_offsets[layer.name] = offsets
            region_bytes = max(region_bytes, end - region_offset)
        used = region_offset + _align_up(region_bytes, 16)
        reservation = 0
        if self.envelope.one_workgroup_per_cu:
            needed = self.envelope.cu_lds_bytes // 2 + 16
            reservation = _align_up(max(0, needed - used), 16)
        lds_bytes = used + reservation
        if lds_bytes > self.envelope.cu_lds_bytes:
            raise LdsCapacityError(lds_bytes, self.envelope.cu_lds_bytes)
        return {
            "page_offsets": page_offsets,
            "runtime_page_offsets": runtime_offsets,
            "layer_region_offset": region_offset,
            "layer_region_bytes": _align_up(region_bytes, 16),
            "residency_reservation_bytes": reservation,
            "lds_bytes": lds_bytes,
        }


def _plan(schedule: Schedule):
    counts: dict[str, int] = {}
    positions = []
    segments = []
    start = 0
    for pattern, repeat in schedule:
        per_iteration: dict[str, int] = {}
        for name in pattern:
            per_iteration[name] = per_iteration.get(name, 0) + 1
        runs = []
        seen: dict[str, int] = {}
        offset = 0
        while offset < len(pattern):
            name = pattern[offset]
            length = 1
            while offset + length < len(pattern) and pattern[offset + length] == name:
                length += 1
            runs.append(
                Run(
                    layer=name,
                    offset=offset,
                    length=length,
                    ordinal_base=counts.get(name, 0) + seen.get(name, 0),
                    ordinal_stride=per_iteration[name],
                )
            )
            seen[name] = seen.get(name, 0) + length
            offset += length
        segments.append(
            Segment(pattern=pattern, repeat=repeat, start=start, runs=tuple(runs))
        )
        for _ in range(repeat):
            for name in pattern:
                positions.append((name, counts.get(name, 0)))
                counts[name] = counts.get(name, 0) + 1
        start += repeat * len(pattern)
    return tuple(segments), tuple(positions), counts


def page_groups(
    pages: Iterable[Page], aliases: tuple[tuple[Page, ...], ...]
) -> tuple[tuple[Page, ...], ...]:
    """Alias groups and single pages, in the order ``pages`` first mentions them."""

    owner = {page: group for group in aliases for page in group}
    ordered: list[tuple[Page, ...]] = []
    seen: set[tuple[Page, ...]] = set()
    for page in pages:
        group = owner.get(page, (page,))
        if group not in seen:
            seen.add(group)
            ordered.append(group)
    return tuple(ordered)


def _layout(
    pages: Iterable[Page], aliases: tuple[tuple[Page, ...], ...], start: int
) -> tuple[dict[str, int], int]:
    """Static offsets; pages in one alias group share an offset."""

    offset = start
    offsets: dict[str, int] = {}
    for group in page_groups(pages, aliases):
        alignment = max(page.alignment for page in group)
        size = max(page.nbytes for page in group)
        offset = _align_up(offset, alignment)
        for page in group:
            offsets[page.name] = offset
        offset += size
    return offsets, offset


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment
