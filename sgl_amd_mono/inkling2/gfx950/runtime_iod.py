# SPDX-License-Identifier: Apache-2.0
"""IOD-local sync calibration and in-phase flags (``IodFlags``, ``calibrate_iod``, ``in_phase_flags``)."""

from __future__ import annotations

import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from sgl_amd_mono.common.plan import kernel_sources

from . import runtime_core as _core
from .runtime_core import (
    AGENT,
    IOD_ALIGN_BYTES,
    IOD_AREA,
    IOD_CHUNK,
    IOD_FLAG_BASE,
    IOD_FLAG_WORDS,
    IOD_FLIP_WORD,
    IOD_SEL_WORD,
    IOD_SYNC,
    MONOTONIC,
    REALTIME_HZ,
    SYNC_ALLOC_WORDS,
    SYNC_WORD_STRIDE,
    TraceInvariant,
    ptr,
    read_xcd_id,
    realtime,
)

SOURCES = kernel_sources(__name__)


class _IodFlagsMeta(type):
    """Mirror ``IodFlags.words`` onto ``runtime_core._control_words`` without circular imports."""

    @property
    def words(cls):
        return _core._control_words

    @words.setter
    def words(cls, value):
        _core._control_words = value


class IodFlags(TraceInvariant, metaclass=_IodFlagsMeta):
    """``IOD_SYNC`` flag words ``[base, base + count)`` of the sync tensor as an i32 device buffer:
    ``store`` and ``atomic_add`` update both copies (non-returning), ``load`` reads the copy homed
    on this worker's IOD.  ``serve`` / ``serve_step`` binds the control words that hold the choice."""

    def __init__(self, sync, base, count):
        assert (
            IOD_SYNC
            and 0 <= base
            and base + count <= IOD_FLAG_WORDS
            and _core._control_words is not None
        )
        self._sync = sync
        self._base = base

    def _word(self, offset, copy):
        return (
            fx.Int32(IOD_FLAG_BASE + self._base)
            + fx.Int32(offset)
            + copy * fx.Int32(IOD_CHUNK)
        )

    def load(self, offset):
        copy = _core._control_words[IOD_SEL_WORD]
        return fx.generic_load(
            ptr(self._sync, self._word(offset, copy)),
            memory_order=MONOTONIC,
            syncscope=AGENT,
        )

    def store(self, offset, value):
        for copy in range(2):
            fx.generic_store(
                ptr(self._sync, self._word(offset, fx.Int32(copy))),
                fx.Int32(value),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )

    def atomic_add(self, offset, value):
        for copy in range(2):
            fx.atomic_add(
                ptr(self._sync, self._word(offset, fx.Int32(copy))),
                fx.Int32(value),
                syncscope=AGENT,
            )


def iod_flags(sync, base, count, fallback):
    """Flag words ``[base, base + count)``: IOD-local copies (``IodFlags``) with ``IOD_SYNC``,
    else ``fallback``, a device buffer holding the same words."""

    return IodFlags(sync, base, count) if IOD_SYNC else fallback


# --------------------------------------------------------------------------
# IOD calibration of the sync-word copies (``IOD_SYNC``)
# --------------------------------------------------------------------------

IOD_PROBE_GRID = (
    64  # workgroups of the probe: round-robin dispatch gives each XCD several
)
IOD_PROBE_ITERS = 48  # round trips per timed block
IOD_PROBE_ROUNDS = 4  # timed blocks per copy, alternating the copies
IOD_PROBE_ATTEMPTS = (
    3  # a disagreeing calibration (a rare noisy measurement) is retried
)
IOD_TICKET = (
    8  # probe ticket words: [0, 8) per-XCD ranks, 8 the start count, 9 a timeout
)


@flyc.jit
def _iod_poll(sync, index, target, start, limit):
    seen = fx.generic_load(ptr(sync, index), memory_order=MONOTONIC, syncscope=AGENT)
    while (seen < target) & (realtime() - start < limit):
        seen = fx.generic_load(
            ptr(sync, index), memory_order=MONOTONIC, syncscope=AGENT
        )
    return (seen < target).select(fx.Int32(1), fx.Int32(0))


_IOD_PROBE: dict = {}


def _iod_probe():
    """Two workgroups of XCD ``pick`` ping-pong agent-scope stores and polls on copy 0 and copy 1
    of chunk pair ``pair`` of a sync tensor's IOD area (the polled words are the chunks' words 0
    and ``SYNC_WORD_STRIDE``): the copy homed on the XCD's IOD has the shorter round trip."""

    keyed = (("sources", SOURCES),) + tuple(
        (k, repr(v)) for k, v in sorted(locals().items())
    )
    if "launch" in _IOD_PROBE:
        return _IOD_PROBE["launch"]

    @flyc.kernel(name="inkling2_iod_probe", known_block_size=[64, 1, 1])
    def probe(
        tickets: fx.Tensor,
        out: fx.Tensor,
        sync: fx.Tensor,
        pick: fx.Int32,
        pair: fx.Int32,
        limit: fx.Int64,
    ):
        _ = keyed
        if fx.thread_idx.x == fx.Int32(0):
            xcd = read_xcd_id()
            rank = fx.atomic_add(ptr(tickets, xcd), fx.Int32(1), syncscope=AGENT)
            fx.atomic_add(
                ptr(tickets, fx.Int32(IOD_TICKET)), fx.Int32(1), syncscope=AGENT
            )
            start = realtime()
            late = _iod_poll(
                tickets, fx.Int32(IOD_TICKET), fx.Int32(IOD_PROBE_GRID), start, limit
            )
            if (xcd == pick) & (rank < fx.Int32(2)) & (late == fx.Int32(0)):
                for j in fx.range_constexpr(2 * IOD_PROBE_ROUNDS):
                    first = fx.Int32(IOD_AREA + j % 2 * IOD_CHUNK) + pair * fx.Int32(
                        2 * IOD_CHUNK
                    )
                    mine = first + rank * fx.Int32(SYNC_WORD_STRIDE)
                    theirs = first + (fx.Int32(1) - rank) * fx.Int32(SYNC_WORD_STRIDE)
                    begin = realtime()
                    k = fx.Int32(0)
                    while (k < fx.Int32(IOD_PROBE_ITERS)) & (late == fx.Int32(0)):
                        n = fx.Int32(j // 2 * IOD_PROBE_ITERS + 1) + k
                        if rank == fx.Int32(0):
                            fx.generic_store(
                                ptr(sync, theirs),
                                n,
                                memory_order=MONOTONIC,
                                syncscope=AGENT,
                            )
                            late = _iod_poll(sync, mine, n, begin, limit)
                        else:
                            late = _iod_poll(sync, mine, n, begin, limit)
                            fx.generic_store(
                                ptr(sync, theirs),
                                n,
                                memory_order=MONOTONIC,
                                syncscope=AGENT,
                            )
                        k = k + fx.Int32(1)
                    if rank == fx.Int32(0):
                        fx.generic_store(
                            ptr(out, fx.Int32(j)),
                            realtime() - begin,
                            memory_order=MONOTONIC,
                        )
            if late != fx.Int32(0):
                fx.atomic_add(
                    ptr(tickets, fx.Int32(IOD_TICKET + 1)), fx.Int32(1), syncscope=AGENT
                )

    @flyc.jit
    def launch(
        tickets: fx.Tensor,
        out: fx.Tensor,
        sync: fx.Tensor,
        pick: fx.Int32,
        pair: fx.Int32,
        limit: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        probe(tickets, out, sync, pick, pair, limit).launch(
            grid=(IOD_PROBE_GRID, 1, 1), block=(64, 1, 1), stream=stream
        )

    _IOD_PROBE["launch"] = launch
    return launch


LAST_IOD_CALIBRATION: dict = {}
"""The latest ``calibrate_iod`` result (diagnostics)."""


def _measure_iod(sync: torch.Tensor) -> dict:
    """Probe every chunk pair of the IOD area from XCD 0 (IOD 0) and XCD 4 (IOD 1): each finds
    the other copy local, which also checks the XCD -> IOD split, and the pairs must agree."""

    pairs = (SYNC_ALLOC_WORDS - IOD_AREA) // (2 * IOD_CHUNK)
    launch = _iod_probe()
    tickets = torch.zeros(16, dtype=torch.int32, device=sync.device)
    out = torch.zeros(2 * IOD_PROBE_ROUNDS, dtype=torch.int64, device=sync.device)
    ticks = {}
    failed = False
    with torch.cuda.device(sync.device):
        for pair in range(pairs):
            for pick in (0, 4):
                sync.zero_()
                tickets.zero_()
                launch(
                    tickets,
                    out,
                    sync,
                    fx.Int32(pick),
                    fx.Int32(pair),
                    fx.Int64(REALTIME_HZ // 10),
                    stream=torch.cuda.current_stream(),
                )
                times = out.cpu().tolist()
                failed |= int(tickets[IOD_TICKET + 1].item()) != 0
                ticks[pick, pair] = (sum(times[0::2]), sum(times[1::2]))
    # per pair: copy 0 faster from IOD 0 and slower from IOD 1 means copy 0 is homed on IOD 0, flip 0
    flips = []
    consistent = not failed
    for pair in range(pairs):
        from0 = ticks[0, pair][0] - ticks[0, pair][1]
        from1 = ticks[4, pair][0] - ticks[4, pair][1]
        consistent &= (from0 < 0) != (from1 < 0)
        flips.append(int(from0 - from1 > 0))
    consistent &= len(set(flips)) == 1
    trips = IOD_PROBE_ROUNDS * IOD_PROBE_ITERS * pairs * REALTIME_HZ / 1e6
    return {
        "flip": flips[0] if consistent else 0,
        "pair_flips": flips,
        "consistent": consistent,
        "timed_out": failed,
        "local_rt_us": sum(min(t) for t in ticks.values()) / 2 / trips,
        "remote_rt_us": sum(max(t) for t in ticks.values()) / 2 / trips,
    }


def calibrate_iod(sync: torch.Tensor) -> dict:
    """Zero a sync tensor and store in ``IOD_FLIP_WORD`` which copy of its IOD area is homed on
    IOD 0.  A timeout or a disagreement that persists for ``IOD_PROBE_ATTEMPTS`` leaves flip 0
    (correct, maybe remote)."""

    assert (
        IOD_SYNC
        and sync.data_ptr() % IOD_ALIGN_BYTES == 0
        and sync.numel() == SYNC_ALLOC_WORDS
    )
    for attempt in range(IOD_PROBE_ATTEMPTS):
        result = _measure_iod(sync)
        result["attempts"] = attempt + 1
        if result["consistent"]:
            break
    else:
        print(
            f"inkling2: IOD calibration inconsistent {result}; using copy 0",
            file=sys.stderr,
        )
    sync.zero_()
    sync[IOD_FLIP_WORD] = result["flip"]
    torch.cuda.synchronize(sync.device)
    LAST_IOD_CALIBRATION.clear()
    LAST_IOD_CALIBRATION.update(result)
    return dict(result)


def in_phase_flags(sync: torch.Tensor) -> torch.Tensor:
    """Host view of both copies of the in-phase flags; empty without IOD-local sync."""

    return sync[IOD_FLAG_BASE : IOD_FLAG_BASE + 2 * IOD_CHUNK] if IOD_SYNC else sync[:0]
