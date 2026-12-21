# SPDX-License-Identifier: Apache-2.0
"""Step-mode device and host runtime core for the persistent kernels (gfx950, FlyDSL).

This module contains only what step-mode execution (``Program.serve_step`` and
``StepSession``) needs: worker startup, timeout-guarded grid sync, buffer
accessors, LDS storage derivation, and the schedule sequencer.

Optional subsystems live in sibling modules and are lazy-imported only when a
spec or session uses them:

* ``gfx950.runtime_peer`` — tensor-parallel ``Scope.PEER`` exchanges;
* ``gfx950.runtime_iod`` — ``IodFlags`` and IOD-local sync calibration;
* ``gfx950.runtime_persistent`` — multi-step ``Session``, ``HostMapped``, ``_request_loop``;
* ``gfx950.runtime_tools`` — phase tracing, ``probe``, ``record_compile``, ``outline``;
* ``gfx950.blocks.reduce`` — workgroup sum and argmax reductions.

``gfx950.runtime_core`` re-exports everything as a backward-compatible facade.
"""

import ctypes
import gc
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr.typing import T

from .blocks import mem
from .spec import (
    DerivedTape,
    DType,
    LayerSpec,
    Page,
    Scope,
    Sync,
    TapeSpec,
    access_attr,
    access_label,
    page_groups,
    split,
)
from .table import bind, launder

if TYPE_CHECKING:
    from .peer import PeerGroup
    from .runtime_peer import PeerBinding, PeerTable

AGENT = fx.rocdl.SyncScope.Agent
WORKGROUP = fx.rocdl.SyncScope.Workgroup
MONOTONIC = fx.AtomicOrdering.Monotonic

MAX_XCDS = 8  # HW_REG_XCC_ID is read as 3 bits
ARRIVE_STRIPES = 8  # MAX_XCDS * ARRIVE_STRIPES lanes poll: exactly wave 0
assert MAX_XCDS * ARRIVE_STRIPES == 64
SYNC_WORD_STRIDE = 64  # int32 words: one 256-byte line per contended word


class SyncWord(IntEnum):
    """Padded device-memory words shared by the whole grid."""

    START = 0
    ERROR = 1
    XCD_RANK_BASE = 2  # MAX_XCDS consecutive padded words


# Arrival counters after the rank tickets: worker ``xcd_rank`` of XCD ``x``
# adds to stripe ``x * ARRIVE_STRIPES + xcd_rank % ARRIVE_STRIPES``, so a
# line takes 4 of a die's 32 arrivals.
ARRIVE_BASE = int(SyncWord.XCD_RANK_BASE) + MAX_XCDS
# ``Program.serve_step`` only: the workers that have finished this launch, and the step number of the next
# launch.  The last worker out re-arms the ticket, rank and arrival words and advances the sequence.
STEP_EXIT = ARRIVE_BASE + MAX_XCDS * ARRIVE_STRIPES
STEP_SEQUENCE = STEP_EXIT + 1
SYNC_WORDS = STEP_SEQUENCE + 1
STEP_SEQUENCE_PERIOD = 1 << 30
"""The step sequence counts modulo this power of two: ``step`` stays non-negative, so ``% 2`` parity and
``step % n`` stay in range, and an even period keeps parity and exchange slots alternating across the wrap."""

# IOD-local sync words (compile-time knob ``SGLANG_AMD_MONO_INKLING2_IOD_SYNC``, on unless ``0``).
IOD_SYNC = os.environ.get("SGLANG_AMD_MONO_INKLING2_IOD_SYNC", "1") != "0"
IOD_CHUNK = 2048  # int32 words: 8 KiB
IOD_AREA = 8192  # int32 words: the start of the copies' chunks
IOD_FLIP_WORD = SYNC_WORDS * SYNC_WORD_STRIDE
IOD_FLAG_BASE = (
    IOD_AREA + 4 * IOD_CHUNK
)  # chunks 4 and 5: copies 0 and 1 of the flag words
IOD_FLAG_WORDS = IOD_CHUNK
IOD_FLAG_ROUTER = 0  # the MoE router arrival count: one word
IOD_FLAG_QSA = 64  # the QSA handshake flags: two words a row
assert IOD_FLIP_WORD + SYNC_WORD_STRIDE <= IOD_AREA
assert MAX_XCDS * ARRIVE_STRIPES * SYNC_WORD_STRIDE == 2 * IOD_CHUNK
SYNC_ALLOC_WORDS = (
    IOD_AREA + 6 * IOD_CHUNK if IOD_SYNC else SYNC_WORDS * SYNC_WORD_STRIDE
)
IOD_ALIGN_BYTES = (
    1 << 17
)  # the sync tensor's alignment: the copies' chunks stay in one 2 MiB page
assert 4 * SYNC_ALLOC_WORDS <= IOD_ALIGN_BYTES


class WorkerWord(IntEnum):
    """Per-worker control words in LDS."""

    WORKER = 0
    XCD = 1
    XCD_RANK = 2
    WORKERS = 3
    EPOCH = 4
    ABORTED = 5
    RUNNING = 6
    VERDICT = 7
    """The epilogue's stop decision for this step: an ``ExitStatus``, and
    ``RUNNING`` to continue.  Every worker must reach the same verdict."""
    XCD_COUNT_BASE = 8
    """``MAX_XCDS`` words: each XCD's resident worker count from startup."""
    XCD_WORKER = XCD_COUNT_BASE + MAX_XCDS
    """The phase-local XCD-round-robin slot (``WorkerCtx.xcd_worker``)."""
    IOD_PARITY = XCD_WORKER + 1
    """Ping-pong parity (0 or 1) for model-declared persistent IOD-local flags."""


IOD_SEL_WORD = int(WorkerWord.IOD_PARITY) + 1
"""With ``IOD_SYNC``: the sync-word copy homed on this worker's IOD."""

CONTROL_WORDS = IOD_SEL_WORD + (1 if IOD_SYNC else 0)
CONTROL = Page("control", DType.I32, CONTROL_WORDS)

MAILBOX_WORDS = 16  # padded so the header does not share a line with anything
_MAILBOX_STATUS = 1  # matches runtime_persistent.MailboxWord.STATUS


class ControlWord(IntEnum):
    """Host-to-device controls."""

    CANCEL = 0
    EOS = 1
    """The token id that stops a row when the row emits it; ``-1`` disables the stop. The engine
    sets it per launch (a request's EOS), so it must not be a compile-time constant."""


class ExitStatus(IntEnum):
    """Mailbox terminal states and first-error codes."""

    RUNNING = 0
    ALL_EOS = 1
    MAX_TOKENS = 2
    CANCELLED = 3
    RESIDENCY_TIMEOUT = -1
    GRID_SYNC_TIMEOUT = -2
    PEER_TIMEOUT = -3
    QSA_TIMEOUT = -4


REALTIME_HZ = 100_000_000  # s_memrealtime constant clock
WAVE_LANES = 64

# Control page of the kernel currently being traced; read by ``runtime_iod.IodFlags``.
_control_words = None


def _outline_enabled() -> bool:
    mod = sys.modules.get(f"{__package__}.runtime_tools")
    if mod is not None:
        return bool(mod.OUTLINE_LAYERS)
    return os.environ.get("SGLANG_AMD_MONO_INKLING2_OUTLINE", "0") == "1"


def _trace_wait_enabled() -> bool:
    mod = sys.modules.get(f"{__package__}.runtime_tools")
    if mod is not None:
        return bool(mod.TRACE_WAIT)
    return os.environ.get("SGLANG_AMD_MONO_INKLING2_TRACE_WAIT", "0") == "1"


def _trace_probes_count() -> int:
    mod = sys.modules.get(f"{__package__}.runtime_tools")
    if mod is not None:
        return int(mod.TRACE_PROBES)
    return int(os.environ.get("SGLANG_AMD_MONO_INKLING2_TRACE_PROBES", "0"))


# --------------------------------------------------------------------------
# Source hashing (cache-key soundness across split runtime submodules)
# --------------------------------------------------------------------------


def _defining_module_file(source) -> str:
    if isinstance(source, str):
        path = source
    elif hasattr(source, "__file__") and source.__file__:
        path = source.__file__
    else:
        func = getattr(source, "_original_func", None)
        if func is None:
            func = getattr(source, "func", source)
        mod = sys.modules.get(getattr(func, "__module__", ""))
        path = getattr(mod, "__file__", None) if mod is not None else None
        if not path:
            code = getattr(func, "__code__", None)
            candidate = getattr(code, "co_filename", None)
            if candidate and os.path.isfile(candidate):
                path = candidate
        if not path:
            raise ValueError(f"cannot locate defining module file for {source!r}")
    path = os.path.abspath(path)
    if os.path.basename(path) == "__init__.py":
        raise ValueError(
            f"refusing to hash package __init__ {path}; pass the defining submodule"
        )
    return path


def active_runtime_modules(
    *,
    has_peers: bool = False,
    iod: bool = IOD_SYNC,
    persistent: bool = False,
    tools: bool = False,
) -> tuple:
    """Return the active runtime submodules for cache-key hashing.

    Resolves sibling modules via ``__package__`` so standalone extracted bundles
    with rewritten package prefixes hash their own active submodules.
    """

    pkg = __package__
    mods = [sys.modules[__name__]]
    for sub in ("spec", "table"):
        m = sys.modules.get(f"{pkg}.{sub}")
        if m is not None and m not in mods:
            mods.append(m)
    mem_mod = sys.modules.get(f"{pkg}.blocks.mem")
    if mem_mod is not None and mem_mod not in mods:
        mods.append(mem_mod)

    optional: list[str] = []
    if has_peers:
        optional.append("runtime_peer")
    if iod:
        optional.append("runtime_iod")
    if persistent:
        optional.append("runtime_persistent")
    if (
        tools
        or _outline_enabled()
        or _trace_wait_enabled()
        or _trace_probes_count() > 0
    ):
        optional.append("runtime_tools")

    for sub in optional:
        full = f"{pkg}.{sub}"
        m = sys.modules.get(full)
        if m is None:
            try:
                m = __import__(full, fromlist=[sub])
            except ImportError:
                continue
        if m not in mods:
            mods.append(m)

    for sub in ("runtime_peer", "runtime_iod", "runtime_persistent", "runtime_tools"):
        m = sys.modules.get(f"{pkg}.{sub}")
        if m is not None and m not in mods:
            mods.append(m)
    return tuple(mods)


def source_key(*sources) -> str:
    """SHA-256 prefix over module files and active trace knobs.

    When called with no arguments, hashes ``active_runtime_modules()``.
    """

    if not sources:
        sources = active_runtime_modules()
    digest = hashlib.sha256()
    if IOD_SYNC:
        digest.update(b"iod-sync")
    if _trace_wait_enabled():
        digest.update(b"trace-wait")
    if probes := _trace_probes_count():
        digest.update(f"trace-probes-{probes}".encode())
    if _outline_enabled():
        digest.update(b"outline-layers")
    for path in sorted(
        {_defining_module_file(source) for source in sources if source is not None}
    ):
        with open(path, "rb") as module_file:
            data = module_file.read()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()[:16]


# --------------------------------------------------------------------------
# Host side
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceInfo:
    arch: str
    cu_count: int
    cu_lds_bytes: int


def detect_device() -> DeviceInfo:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":", 1)[0]
    if arch != "gfx950":
        raise RuntimeError(f"prototype targets gfx950, found {arch}")
    return DeviceInfo(
        arch, props.multi_processor_count, props.shared_memory_per_multiprocessor
    )


def _hip_runtime() -> ctypes.CDLL:
    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        paths = sorted(set(re.findall(r"(/\S*libamdhip64\.so\S*)", maps.read())))
    if not paths:
        raise RuntimeError("libamdhip64 is not loaded in this process")
    return ctypes.CDLL(paths[0])


TORCH_DTYPES = {
    DType.F32: torch.float32,
    DType.I32: torch.int32,
    DType.BF16: torch.bfloat16,
}
FX_DTYPES = {DType.F32: fx.Float32, DType.I32: fx.Int32, DType.BF16: fx.BFloat16}
"""A spec ``DType``'s torch and FlyDSL element types, shared by every model's launch plumbing."""


def _check_peers(spec: TapeSpec, peers: "PeerGroup | None") -> None:
    derived = spec.check()
    if not derived.peers:
        if peers is not None:
            raise ValueError("the spec has no peer buffers, so peers must be None")
        return
    if peers is None:
        raise ValueError(
            f"the spec has peer buffers {sorted(b.name for b in derived.peers)!r}; pass peers"
        )
    if peers.ranks != spec.ranks:
        raise ValueError(
            f"peer group has {peers.ranks} ranks but the spec has {spec.ranks}"
        )
    if peers.nbytes < derived.peer_bytes:
        raise ValueError(
            f"peer group holds {peers.nbytes} bytes but the spec needs {derived.peer_bytes}"
        )


def step_buffer_compatible(buffer, tensor, grid, device):
    """Whether a preallocated tensor can hold one non-peer step buffer."""

    return (
        isinstance(tensor, torch.Tensor)
        and tensor.numel() >= buffer.elements(grid)
        and tensor.dtype == TORCH_DTYPES[buffer.dtype]
        and tensor.device == device
        and tensor.is_contiguous()
    )


def _borrow_step_buffers(spec, buffers, grid, device):
    borrowed = {}
    for b in spec.buffers:
        if b.scope is Scope.PEER:
            continue
        tensor = buffers.get(b.name)
        if not step_buffer_compatible(b, tensor, grid, device):
            raise ValueError(
                f"preallocated step buffer {b.name} is missing, too small or incompatible"
            )
        borrowed[b.name] = tensor
    return borrowed


def prepare(launch, **arguments) -> None:
    """Compile ``launch`` for ``arguments`` and load its code object, without
    launching it.
    """

    previous = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(**arguments)
    finally:
        if previous is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = previous
    for artifact in launch._mem_cache.values():
        artifact._get_func_exe()
    # Unload any unreachable code objects from earlier builds now: Python GC running
    # inside a subsequent hipStreamBeginCapture window fails hipModuleUnload and
    # invalidates stream capture.
    gc.collect()


def new_sync(device) -> torch.Tensor:
    """A zeroed sync tensor; with ``IOD_SYNC`` aligned for the copies and calibrated."""

    if not IOD_SYNC:
        return torch.zeros(
            SYNC_WORDS * SYNC_WORD_STRIDE, dtype=torch.int32, device=device
        )
    from . import runtime_iod

    raw = torch.zeros(
        SYNC_ALLOC_WORDS + IOD_ALIGN_BYTES // 4, dtype=torch.int32, device=device
    )
    first = (-raw.data_ptr() % IOD_ALIGN_BYTES) // 4
    sync = raw[first : first + SYNC_ALLOC_WORDS]
    runtime_iod.calibrate_iod(sync)
    return sync


def reset_sync(sync: torch.Tensor) -> None:
    """Zero a sync tensor for another launch, keeping the IOD calibration."""

    if not IOD_SYNC:
        sync.zero_()
        return
    flip = sync[IOD_FLIP_WORD].clone()
    sync.zero_()
    sync[IOD_FLIP_WORD] = flip


class StepSession:
    """Host half of a series of ``Program.serve_step`` launches: runtime tensors that live as long as
    the series, in device memory only, so the launches can be captured in a graph and replayed.

    ``buffers`` are zeroed once and carry model state from one launch to the next, as the request loop
    carries it from one step to the next.  ``mailbox`` is a device tensor: only a first error's status
    lands there.  ``phase_ticks`` holds the last launch's trace.  With ``peers``, every rank must call
    ``reset`` before its first launch (and after any error): it is collective.
    Optional ``buffers`` borrows preallocated scratch/state instead of allocating
    it: every non-PEER spec buffer must have sufficient contiguous storage on
    this device with the declared dtype. Borrowed buffers are not zeroed here.
    """

    def __init__(
        self,
        spec: TapeSpec,
        *,
        grid: int,
        device="cuda",
        trace_phases: bool = False,
        peers: "PeerGroup | None" = None,
        buffers: dict[str, torch.Tensor] | None = None,
    ) -> None:
        _check_peers(spec, peers)
        self.spec = spec
        self.grid = grid
        self.peers = peers
        self.sync = new_sync(device)
        self.worker_map = torch.full((grid * 3,), -1, dtype=torch.int32, device=device)
        self.mailbox = torch.zeros(MAILBOX_WORDS, dtype=torch.int32, device=device)
        if trace_phases:
            from .runtime_tools import phase_trace_shape

            rows, slots = phase_trace_shape(spec)
            self.phase_ticks = torch.zeros(
                rows * slots, dtype=torch.int64, device=device
            )
        else:
            self.phase_ticks = None
        if buffers is None:
            self.buffers = {
                b.name: torch.zeros(
                    b.elements(grid), dtype=TORCH_DTYPES[b.dtype], device=device
                )
                for b in spec.buffers
                if b.scope is not Scope.PEER
            }
        else:
            self.buffers = _borrow_step_buffers(spec, buffers, grid, self.sync.device)

    def check_compatible(
        self,
        spec: TapeSpec,
        *,
        grid: int,
        peers: "PeerGroup | None",
        trace_phases: bool,
        device=None,
    ) -> None:
        """Validate borrowing this session for another tape without resetting it.

        Peer rank/capacity checks do not prove compatible peer offsets or line
        layouts between tapes; the caller must preserve those contracts.
        """

        _check_peers(spec, peers)
        if self.grid != grid or self.peers is not peers:
            raise ValueError("shared step session must use the same grid and PeerGroup")
        if device is not None and self.sync.device != torch.device(device):
            raise ValueError("shared step session must be on the launch device")
        _borrow_step_buffers(spec, self.buffers, grid, self.sync.device)
        if trace_phases:
            from .runtime_tools import phase_trace_shape

            rows, slots = phase_trace_shape(spec)
            tensor = self.phase_ticks
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.numel() < rows * slots
                or tensor.dtype != torch.int64
                or tensor.device != self.sync.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    "shared step phase_ticks is missing, too small or incompatible"
                )

    @property
    def sequence(self) -> int:
        """The next launch's ``step``: launches since the last ``reset``, modulo ``STEP_SEQUENCE_PERIOD``."""

        return int(self.sync[STEP_SEQUENCE * SYNC_WORD_STRIDE].item())

    @property
    def status(self) -> ExitStatus:
        """``RUNNING`` while no launch has recorded an error."""

        return ExitStatus(int(self.sync[SyncWord.ERROR * SYNC_WORD_STRIDE].item()))

    def check(self) -> None:
        """Raise if a launch recorded an error; the series must then ``reset`` before it continues."""

        if (status := self.status) != ExitStatus.RUNNING:
            raise RuntimeError(f"step launch failed: {status.name}")

    def close(self) -> None:
        pass

    def reset(self, sequence: int = 0) -> None:
        """Zero the sync words and the mailbox (and the peer mailboxes, collectively), and set the next
        launch's ``step`` to ``sequence``.  Model buffers keep their contents."""

        if not 0 <= sequence < STEP_SEQUENCE_PERIOD:
            raise ValueError(
                f"sequence {sequence} is outside [0, {STEP_SEQUENCE_PERIOD})"
            )
        torch.cuda.synchronize(self.sync.device)
        reset_sync(self.sync)
        self.sync[STEP_SEQUENCE * SYNC_WORD_STRIDE] = sequence
        self.mailbox.zero_()
        if self.peers is not None:
            self.peers.reset()


# --------------------------------------------------------------------------
# Device primitives
# --------------------------------------------------------------------------


def _sreg(asm: str, bits: int = 32):
    value = llvm_dialect.inline_asm(
        ir.IntegerType.get_signless(bits), [], asm, "=s", has_side_effects=True
    )
    return fx.Int64(value) if bits == 64 else fx.Int32(value)


def read_xcd_id():
    return _sreg("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 3)")


def read_hw_id():
    """HW_REG_HW_ID: bits [15:8] identify SE, SH and CU within the XCD."""

    return _sreg("s_getreg_b32 $0, hwreg(HW_REG_HW_ID)")


def realtime():
    return _sreg("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", bits=64)


def ptr(tensor, offset):
    return fx.get_iter(tensor) + offset


def sync_word(index, xcd=None):
    """Offset of a padded sync word; ``xcd`` selects one of the per-XCD words."""

    offset = fx.Int32(index * SYNC_WORD_STRIDE)
    if xcd is None:
        return offset
    return offset + xcd * fx.Int32(SYNC_WORD_STRIDE)


def iod_stripe_word(stripe, copy):
    """Word of copy ``copy`` of arrival stripe ``stripe`` (``IOD_SYNC`` layout)."""

    x = fx.Int32(stripe) * fx.Int32(SYNC_WORD_STRIDE)
    return (
        fx.Int32(IOD_AREA)
        + x
        + (x & fx.Int32(~(IOD_CHUNK - 1)))
        + fx.Int32(copy) * fx.Int32(IOD_CHUNK)
    )


def step_rearm_words() -> tuple[int, ...]:
    """The sync words a launch counts up from zero: the start ticket, the per-XCD ranks, every arrival
    stripe (both copies with ``IOD_SYNC``) and the step exit count.  ``serve_step``'s last worker out
    zeroes them.  ``ERROR``, the IOD calibration and the step sequence are kept; the IOD flag words
    are reset by the phases that use them."""

    stride = SYNC_WORD_STRIDE
    words = [
        SyncWord.START * stride,
        *((SyncWord.XCD_RANK_BASE + x) * stride for x in range(MAX_XCDS)),
    ]
    for stripe in range(MAX_XCDS * ARRIVE_STRIPES):
        if IOD_SYNC:
            x = stripe * stride
            words += [
                IOD_AREA + x + (x & ~(IOD_CHUNK - 1)) + copy * IOD_CHUNK
                for copy in range(2)
            ]
        else:
            words.append((ARRIVE_BASE + stripe) * stride)
    words.append(STEP_EXIT * stride)
    return tuple(words)


def system_store(tensor, offset, value):
    """Store into host-mapped memory, visible to host polling without a kernel exit."""

    fx.generic_store(ptr(tensor, offset), value, memory_order=MONOTONIC)


def system_load(tensor, offset, dtype=fx.Int32):
    return fx.generic_load(ptr(tensor, offset), dtype=dtype, memory_order=MONOTONIC)


def wait_stores():
    """Every thread waits for its own outstanding memory operations.

    A workgroup-scope release fence alone lowers to no vmcnt wait on gfx950,
    so it cannot order write-through stores before a grid arrival.  The fence
    keeps the compiler from moving memory operations across this point and the
    explicit wait makes them complete.
    """

    fx.memory_fence(syncscope=WORKGROUP, ordering=fx.AtomicOrdering.Release)
    fx.rocdl.s_waitcnt(vmcnt=0)


def release_l2():
    """An agent-scope release: writes back this XCD's dirty L2 lines and waits, so ``Accessor.vstore_cached``
    stores before it are visible to every XCD's agent-scope loads after the next grid sync."""

    fx.memory_fence(syncscope=AGENT, ordering=fx.AtomicOrdering.Release)
    fx.rocdl.s_waitcnt(vmcnt=0)


class TraceInvariant:
    """Handle that is never reassigned inside traced control flow.

    FlyDSL treats any local that is subscripted or has a method called inside a
    dynamic loop or branch as loop-carried.  These handles only reference
    values defined before the region, so they carry no IR values and rebuild as
    themselves.
    """

    def __extract_to_ir_values__(self):
        return []

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar):
        return exemplar


class Handles(TraceInvariant):
    """Attribute bundle of pages, accessors, tensors and trace-time constants."""

    def __init__(self, **items):
        self.__dict__.update(items)


@flyc.jit
def record_error(sync, mailbox, code):
    """The first error wins; later timeouts are consequences of it."""

    _, first = fx.atomic_cas(
        ptr(sync, sync_word(SyncWord.ERROR)),
        fx.Int32(0),
        fx.Int32(code),
        syncscope=AGENT,
    )
    if first:
        system_store(mailbox, _MAILBOX_STATUS, fx.Int32(code))


@flyc.jit
def fail_launch(sync, mailbox, code):
    """End a timed-out launch immediately: record ``code``, drain stores, then fault at 0x0.

    Matches SGLang's monokernel contract: a volatile store to the null page tears down the
    queue immediately so no aborted worker can execute unsynchronized phases on missing data,
    and address 0x0 distinguishes a deliberate wait timeout from an accidental memory fault.
    """

    record_error(sync, mailbox, code)
    wait_stores()
    fx.generic_store(
        fx.inttoptr(
            fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
            fx.Int64(0),
        ),
        fx.Int32(1),
        volatile=True,
    )


def handle_timeout(sync, mailbox, words, code, *, stop_on_timeout: bool = False):
    """Handle a timed-out wait: fail-stop at 0x0 when ``stop_on_timeout``, else mark ``ABORTED``."""

    if fx.const_expr(stop_on_timeout):
        fail_launch(sync, mailbox, code)
    else:
        if words is not None:
            words[WorkerWord.ABORTED] = fx.Int32(1)
        record_error(sync, mailbox, code)


def grid_timeout_ticks(timeout_ticks):
    """Intra-GPU wait deadline (1.25x ``timeout_ticks``) so peer waits time out first as ``PEER_TIMEOUT``."""

    return timeout_ticks + (timeout_ticks >> fx.Int64(2))


class Accessor(TraceInvariant):
    """A phase's view of one global buffer, bound by the sequencer.

    Device-scope accesses are agent-scope atomics, which bypass the per-XCD L2.
    ``coherent=False`` turns them into plain accesses; it exists only as the
    negative control that shows why the scope matters.

    Values are the buffer's dtype, except that bf16 storage is read and written
    as f32: loads widen and stores round to nearest even.  bf16 goes through
    buffer accesses with the same agent-scope cache policy.
    """

    def __init__(
        self, name, tensor, scope, dtype, *, writable, base=0, coherent=True, shift=None
    ):
        self.name = name
        self._tensor = tensor
        self._scope = scope
        self._dtype = dtype
        self._coherent = coherent
        self._device = scope is Scope.DEVICE and coherent
        self._elem = FX_DTYPES[dtype]
        self._widen = dtype is DType.BF16
        self._writable = writable
        self._base = base
        self._shift = shift

    def window(self, elems):
        """The same buffer from element ``elems`` (an Int64) on, for buffers past
        the i32 element range: offsets stay i32, the base moves in 64 bits."""

        shift = (
            fx.Int64(elems) if self._shift is None else self._shift + fx.Int64(elems)
        )
        return Accessor(
            self.name,
            self._tensor,
            self._scope,
            self._dtype,
            writable=self._writable,
            base=self._base,
            coherent=self._coherent,
            shift=shift,
        )

    def _address(self):
        address = mem.base_i64(self._tensor)
        if self._shift is None:
            return address
        return address + self._shift * fx.Int64(self._elem.width // 8)

    def _ptr(self, index):
        """A typed pointer to element ``index`` (of a tensor or a resolved view, or of an ``Int64`` byte base)."""

        if not isinstance(self._tensor, fx.Int64):
            return ptr(self._tensor, index)
        width = self._elem.width // 8
        address = self._tensor + fx.Int64(index) * fx.Int64(width)
        return fx.inttoptr(
            fx.PointerType.get(self._elem.ir_type, fx.AddressSpace.Global, width),
            address,
        )

    def address(self, offset):
        """The byte address of element ``offset``: a raw pointer for the DMA copy atoms."""

        return self._address() + fx.Int64(self._base + offset) * fx.Int64(
            self._elem.width // 8
        )

    def _check_writable(self):
        if not self._writable:
            raise PermissionError(f"phase did not declare a write of {self.name!r}")

    def load(self, offset, *, widen=True):
        """``widen=False`` returns bf16 storage as stored."""

        index = self._base + offset
        if self._widen:
            value = mem.load(self._address(), index, self._elem, 1, self._policy)
            return value.to(fx.Float32) if widen else value
        if self._shift is not None:
            return mem.load(self._address(), index, self._elem, 1, self._policy)
        if self._device:
            return fx.generic_load(
                self._ptr(index),
                dtype=self._elem,
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )
        if isinstance(self._tensor, fx.Int64):
            return mem.load(self._tensor, index, self._elem, 1, self._policy)
        return self._tensor[index]

    def store(self, offset, value):
        self._check_writable()
        index = self._base + offset
        if self._widen:
            mem.store(
                self._address(),
                index,
                fx.Float32(value).to(self._elem),
                self._elem,
                1,
                self._policy,
            )
        elif self._shift is not None:
            mem.store(
                self._address(), index, self._elem(value), self._elem, 1, self._policy
            )
        elif self._device:
            fx.generic_store(
                self._ptr(index), value, memory_order=MONOTONIC, syncscope=AGENT
            )
        elif isinstance(self._tensor, fx.Int64):
            mem.store(
                self._tensor, index, self._elem(value), self._elem, 1, self._policy
            )
        else:
            self._tensor[index] = value

    def store_as(self, offset, value, elem):
        """One ``elem`` at element ``offset`` of that type from the buffer's base (a byte of an i32 buffer), with the
        buffer's coherence."""

        self._check_writable()
        mem.store(self.address(0), offset, elem(value), elem, 1, self._policy)

    def atomic_add(self, offset, value):
        """Agent-scope atomic add on an i32 buffer; returns the old value."""

        self._check_writable()
        if self._shift is not None:
            raise NotImplementedError("atomic_add on a window")
        return fx.atomic_add(self._ptr(self._base + offset), value, syncscope=AGENT)

    @property
    def _policy(self):
        return mem.CachePolicy.AGENT if self._device else mem.CachePolicy.CACHED

    def _policy_with(self, extra):
        return self._policy if extra is None else self._policy | extra

    def vload(self, offset, n, *, widen=True, policy=None):
        """``n`` consecutive elements in one access, with the scalar path's coherence (a scalar for ``n == 1``,
        loaded as a buffer access so the compiler can issue it ahead of its use).

        ``widen=False`` returns bf16 storage as stored.  ``policy`` adds cache-policy bits (e.g.
        ``CachePolicy.NT``) to the coherence the buffer's scope needs."""

        value = mem.load(
            self._address(),
            self._base + offset,
            self._elem,
            n,
            self._policy_with(policy),
        )
        if n == 1:
            return value.to(fx.Float32) if self._widen and widen else value
        return (
            fx.Vector(value).to(fx.Float32)
            if self._widen and widen
            else fx.Vector(value)
        )

    def vstore(self, offset, value, n, *, policy=None):
        """``value`` is f32 (rounded for bf16 storage) or already the storage dtype; ``policy`` as in ``vload``."""

        self._check_writable()
        value = fx.Vector(value)
        if self._widen and value.dtype != self._elem:
            value = value.to(self._elem)
        mem.store(
            self._address(),
            self._base + offset,
            value,
            self._elem,
            n,
            self._policy_with(policy),
        )

    def vstore_cached(self, offset, value, n):
        """``vstore`` through this XCD's L2, whatever the buffer's scope: the stores complete at the L2 instead of
        crossing to memory one by one, so a load behind them (gfx950's ``vmcnt`` counts both) does not wait for
        the far side.  Other XCDs see them only after the writer's ``release_l2``."""

        self._check_writable()
        value = fx.Vector(value)
        if self._widen and value.dtype != self._elem:
            value = value.to(self._elem)
        mem.store(
            self._address(),
            self._base + offset,
            value,
            self._elem,
            n,
            mem.CachePolicy.CACHED,
        )


class WidePage(TraceInvariant):
    """A bf16 LDS page read and written as f32, like a bf16 ``Accessor``.

    ``vread``/``vwrite`` move bf16 vectors as stored; eight aligned elements
    become one ``ds_read_b128``/``ds_write_b128``."""

    def __init__(self, view):
        self.view = view

    @property
    def ptr(self):
        """The page's LDS pointer, for the DMA copy atoms."""
        return self.view.ptr

    def __getitem__(self, index):
        return self.view[index].to(fx.Float32)

    def __setitem__(self, index, value):
        self.view[index] = fx.Float32(value).to(fx.BFloat16)

    def vread(self, index, n):
        return fx.Vector.from_elements(
            [self.view[index + fx.Int32(e)] for e in range(n)], fx.BFloat16
        )

    def vwrite(self, index, value):
        value = fx.Vector(value)
        if value.dtype != fx.BFloat16:
            value = value.to(fx.BFloat16)
        for e in range(value.numel):
            self.view[index + fx.Int32(e)] = value[e]


@fx.struct
class WorkerCtx:
    """Traced identity shared by all phases; flattened into SSA values."""

    worker: fx.Int32
    workers: fx.Int32
    xcd_id: fx.Int32
    xcd_rank: fx.Int32
    # Phase-local XCD-round-robin slot; ``worker`` keeps persistent ownership.
    xcd_worker: fx.Int32
    tid: fx.Int32


def _choose(condition, true_value, false_value):
    if isinstance(condition, bool):
        return true_value if condition else false_value
    return condition.select(true_value, false_value)


def _xcd_round_robin_worker(counts, xcd, rank):
    """Compact round-robin index for an XCD/rank pair, including ragged XCD populations."""

    rank_base = 0
    xcd_base = 0
    for other, count in enumerate(counts):
        rank_base += _choose(rank < count, rank, count)
        xcd_base += _choose((other < xcd) & (rank < count), 1, 0)
    return rank_base + xcd_base


def _launder_v(value):
    """Pass an Int32 through a side-effecting ``v_mov_b32`` so LLVM cannot see through it."""

    return fx.Int32(
        llvm_dialect.inline_asm(
            ir.IntegerType.get_signless(32),
            [fx.Int32(value).ir_value()],
            "v_mov_b32 $0, $1",
            "=v,v",
            has_side_effects=True,
        )
    )


def _launder_tid(tid):
    """``tid`` that LICM cannot hoist out of the dynamic layer loops.

    Per-lane address math and lane masks derived from a loop-invariant ``tid`` are
    otherwise hoisted to the top of the step loop and spilled there.  The wave id
    (``tid // 64``) stays provably wave-uniform through the readfirstlane, so GEMV
    row descriptors are still formed in SGPRs.
    """

    t = _launder_v(tid)
    return (mem.readfirstlane(t) & fx.Int32(0xC0)) | (t & fx.Int32(0x3F))


def spread(ctx, waves: int):
    """This wave's first item of a phase of few independent items placed one wave a worker first: item ``i`` runs
    on the worker whose ``xcd_worker`` is ``i % workers`` (round-robin over the XCDs), wave ``i // workers``, so a
    worker's memory pipe queues one wave's loads where ``range(worker * waves + wave, ...)`` puts ``waves`` of them on
    a quarter of the workers, all on the first XCDs.  Loop ``range(spread(ctx, waves), items, ctx.workers * waves)``;
    the slot is wave-uniform."""

    wave = ctx.tid // fx.Int32(WAVE_LANES)
    return wave * ctx.workers + ctx.xcd_worker


def phase_ctx(ctx):
    """The context handed to one phase body: ``ctx`` with a per-phase laundered ``tid``."""

    return WorkerCtx(
        worker=ctx.worker,
        workers=ctx.workers,
        xcd_id=ctx.xcd_id,
        xcd_rank=ctx.xcd_rank,
        xcd_worker=ctx.xcd_worker,
        tid=_launder_tid(ctx.tid),
    )


@flyc.jit
def startup(
    words,
    sync,
    mailbox,
    worker_map,
    expected_workers,
    timeout_ticks,
    iod_parity=None,
    *,
    stop_on_timeout: bool = False,
):
    """Residency ticket, then XCD-contiguous worker ids.

    Every workgroup takes a per-XCD rank and a start ticket, then waits until
    ``expected_workers`` tickets exist.  A grid larger than the device can hold
    times out instead of deadlocking.
    """

    tid = fx.thread_idx.x
    if tid == fx.Int32(0):
        xcd = read_xcd_id()
        hw_id = read_hw_id()
        xcd_rank = fx.atomic_add(
            ptr(sync, sync_word(SyncWord.XCD_RANK_BASE, xcd)),
            fx.Int32(1),
            syncscope=AGENT,
        )
        fx.atomic_add(
            ptr(sync, sync_word(SyncWord.START)), fx.Int32(1), syncscope=AGENT
        )
        start = realtime()
        seen = fx.Int32(0)
        timed_out = fx.Int32(0)
        while (seen < expected_workers) & (timed_out == fx.Int32(0)):
            seen = fx.generic_load(
                ptr(sync, sync_word(SyncWord.START)),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )
            if realtime() - start > timeout_ticks:
                timed_out = fx.Int32(1)
        if fx.const_expr(stop_on_timeout):  # noqa: SIM102
            if timed_out != fx.Int32(0):
                fail_launch(sync, mailbox, ExitStatus.RESIDENCY_TIMEOUT)
        base = fx.Int32(0)
        counts = []
        for other in fx.range_constexpr(MAX_XCDS):
            count = fx.generic_load(
                ptr(sync, sync_word(SyncWord.XCD_RANK_BASE + other)),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )
            words[WorkerWord.XCD_COUNT_BASE + other] = count
            counts.append(count)
            if fx.Int32(other) < xcd:
                base = base + count
        xcd_worker = _xcd_round_robin_worker(counts, xcd, xcd_rank)
        if fx.const_expr(stop_on_timeout):
            worker = base + xcd_rank
            worker_map[worker * fx.Int32(3)] = xcd
            worker_map[worker * fx.Int32(3) + fx.Int32(1)] = xcd_rank
            worker_map[worker * fx.Int32(3) + fx.Int32(2)] = hw_id
        else:
            failed = timed_out != fx.Int32(0)
            worker = failed.select(fx.Int32(0), base + xcd_rank)
            if failed:
                record_error(sync, mailbox, ExitStatus.RESIDENCY_TIMEOUT)
            if timed_out == fx.Int32(0):
                worker_map[worker * fx.Int32(3)] = xcd
                worker_map[worker * fx.Int32(3) + fx.Int32(1)] = xcd_rank
                worker_map[worker * fx.Int32(3) + fx.Int32(2)] = hw_id
        words[WorkerWord.WORKER] = worker
        words[WorkerWord.XCD] = xcd
        words[WorkerWord.XCD_RANK] = xcd_rank
        words[WorkerWord.WORKERS] = expected_workers
        words[WorkerWord.XCD_WORKER] = xcd_worker
        if fx.const_expr(IOD_SYNC):
            flip = fx.generic_load(
                ptr(sync, fx.Int32(IOD_FLIP_WORD)),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )
            sel = ((xcd >> fx.Int32(2)) & fx.Int32(1)) ^ flip
            words[IOD_SEL_WORD] = sel
            if fx.const_expr(iod_parity is not None):
                words[WorkerWord.IOD_PARITY] = fx.generic_load(
                    ptr(
                        sync,
                        fx.Int32(IOD_FLAG_BASE + iod_parity)
                        + sel * fx.Int32(IOD_CHUNK),
                    ),
                    memory_order=MONOTONIC,
                    syncscope=AGENT,
                )
            else:
                words[WorkerWord.IOD_PARITY] = fx.Int32(0)
        else:
            words[WorkerWord.IOD_PARITY] = fx.Int32(0)
        words[WorkerWord.EPOCH] = fx.Int32(0)
        words[WorkerWord.ABORTED] = (
            fx.Int32(0) if fx.const_expr(stop_on_timeout) else timed_out
        )
        words[WorkerWord.RUNNING] = (
            fx.Int32(1) if fx.const_expr(stop_on_timeout) else (fx.Int32(1) - timed_out)
        )
        words[WorkerWord.VERDICT] = fx.Int32(ExitStatus.RUNNING)
    fx.barrier()
    return WorkerCtx(
        worker=words[WorkerWord.WORKER],
        workers=words[WorkerWord.WORKERS],
        xcd_id=words[WorkerWord.XCD],
        xcd_rank=words[WorkerWord.XCD_RANK],
        xcd_worker=words[WorkerWord.XCD_WORKER],
        tid=tid,
    )


@flyc.jit
def grid_sync(
    ctx, words, sync, mailbox, timeout_ticks, *, stop_on_timeout: bool = False
):
    """Grid sync: one arrival per worker on one of its XCD's stripe counters."""

    grid_arrive(ctx, words, sync, stop_on_timeout=stop_on_timeout)
    grid_wait(ctx, words, sync, mailbox, timeout_ticks, stop_on_timeout=stop_on_timeout)


@flyc.jit
def grid_arrive(ctx, words, sync, *, stop_on_timeout: bool = False):
    """First half of ``grid_sync``: drain this worker's stores, then arrive."""

    wait_stores()
    fx.barrier()
    stripes = fx.Int32(ARRIVE_STRIPES)
    if ctx.tid == fx.Int32(0):
        words[WorkerWord.EPOCH] = words[WorkerWord.EPOCH] + fx.Int32(1)
        stripe = ctx.xcd_id * stripes + ctx.xcd_rank % stripes
        if fx.const_expr(stop_on_timeout):
            if fx.const_expr(IOD_SYNC):
                for copy in fx.range_constexpr(2):
                    fx.atomic_add(
                        ptr(sync, iod_stripe_word(stripe, copy)),
                        fx.Int32(1),
                        syncscope=AGENT,
                    )
            else:
                fx.atomic_add(
                    ptr(sync, sync_word(ARRIVE_BASE, stripe)),
                    fx.Int32(1),
                    syncscope=AGENT,
                )
        else:
            if words[WorkerWord.ABORTED] == fx.Int32(0):
                if fx.const_expr(IOD_SYNC):
                    for copy in fx.range_constexpr(2):
                        fx.atomic_add(
                            ptr(sync, iod_stripe_word(stripe, copy)),
                            fx.Int32(1),
                            syncscope=AGENT,
                        )
                else:
                    fx.atomic_add(
                        ptr(sync, sync_word(ARRIVE_BASE, stripe)),
                        fx.Int32(1),
                        syncscope=AGENT,
                    )


@flyc.jit
def grid_wait(
    ctx, words, sync, mailbox, timeout_ticks, *, stop_on_timeout: bool = False
):
    """Second half of ``grid_sync``: wait until every worker has arrived."""

    stripes = fx.Int32(ARRIVE_STRIPES)
    wave0 = mem.readfirstlane(ctx.tid) < fx.Int32(MAX_XCDS * ARRIVE_STRIPES)
    do_wait = (
        wave0
        if fx.const_expr(stop_on_timeout)
        else (wave0 & (words[WorkerWord.ABORTED] == fx.Int32(0)))
    )
    if do_wait:
        stripe = ctx.tid % stripes
        xcd_count = words[WorkerWord.XCD_COUNT_BASE + ctx.tid // stripes]
        count = (xcd_count + stripes - fx.Int32(1) - stripe) // stripes
        expected = words[WorkerWord.EPOCH] * count
        if fx.const_expr(IOD_SYNC):
            slot = ptr(sync, iod_stripe_word(ctx.tid, words[IOD_SEL_WORD]))
        else:
            slot = ptr(sync, sync_word(ARRIVE_BASE, ctx.tid))
        start = realtime()
        ready = fx.Int32(0)
        timed_out = fx.Int32(0)
        while (ready == fx.Int32(0)) & (timed_out == fx.Int32(0)):
            seen = fx.generic_load(slot, memory_order=MONOTONIC, syncscope=AGENT)
            behind = fx.Int64(
                fx.rocdl.ballot(
                    T.i64, ((count > fx.Int32(0)) & (seen < expected)).ir_value()
                )
            )
            ready = (behind == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
            if realtime() - start > timeout_ticks:
                timed_out = fx.Int32(1)
        if timed_out != fx.Int32(0):
            handle_timeout(
                sync,
                mailbox,
                words,
                ExitStatus.GRID_SYNC_TIMEOUT,
                stop_on_timeout=stop_on_timeout,
            )
    fx.barrier()
    fx.memory_fence(syncscope=WORKGROUP, ordering=fx.AtomicOrdering.Acquire)


def step_sequence(sync):
    """``serve_step``: this launch's step number, read after startup and before this worker can finish."""

    word = fx.generic_load(
        ptr(sync, sync_word(STEP_SEQUENCE)), memory_order=MONOTONIC, syncscope=AGENT
    )
    return mem.readfirstlane(word)


@flyc.jit
def finish_step(ctx, sync):
    """``serve_step``'s exit: each worker drains its stores and counts itself out; the last one zeroes
    ``step_rearm_words`` and advances the sequence."""

    wait_stores()
    fx.barrier()
    if ctx.tid == fx.Int32(0):
        finished = fx.atomic_add(
            ptr(sync, sync_word(STEP_EXIT)), fx.Int32(1), syncscope=AGENT
        )
        if finished == ctx.workers - fx.Int32(1):
            for word in step_rearm_words():
                fx.generic_store(
                    ptr(sync, fx.Int32(word)),
                    fx.Int32(0),
                    memory_order=MONOTONIC,
                    syncscope=AGENT,
                )
            sequence = fx.generic_load(
                ptr(sync, sync_word(STEP_SEQUENCE)),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )
            fx.generic_store(
                ptr(sync, sync_word(STEP_SEQUENCE)),
                (sequence + fx.Int32(1)) & fx.Int32(STEP_SEQUENCE_PERIOD - 1),
                memory_order=MONOTONIC,
                syncscope=AGENT,
            )


# --------------------------------------------------------------------------
# Storage and sequencing derived from the TapeSpec
# --------------------------------------------------------------------------


def _array(page: Page):
    return fx.Array[FX_DTYPES[page.dtype], page.count, page.alignment]


def make_storage(spec: TapeSpec, derived: DerivedTape):
    """Build the one SharedAllocator struct the derived layout describes.

    Layer-type pages share one union region; aliased pages inside a layer share
    a nested union.  The residency reservation is an unused tail array.
    """

    def struct_of(name, pages, aliases):
        fields = {}
        for index, group in enumerate(page_groups(pages, aliases)):
            if len(group) == 1:
                fields[group[0].name] = _array(group[0])
            else:
                members = {page.name: _array(page) for page in group}
                fields[f"alias_{index}"] = fx.union(
                    type(f"{name}_{index}", (), {"__annotations__": members})
                )
        return fx.struct(type(name, (), {"__annotations__": fields}))

    layer_structs = {
        layer.name: struct_of(
            f"Pages_{layer.name}", spec.layer_pages(layer), layer.aliases
        )
        for layer in spec.entries
        if spec.layer_pages(layer)
    }
    fields = {page.name: _array(page) for page in spec.runtime_pages}
    if layer_structs:
        fields["layer_region"] = fx.union(
            type("LayerRegion", (), {"__annotations__": dict(layer_structs)})
        )
    if derived.residency_reservation_bytes:
        fields["residency_reservation"] = fx.Array[
            fx.Int32, derived.residency_reservation_bytes // 4, 16
        ]
    return fx.struct(type(f"Storage_{spec.name}", (), {"__annotations__": fields}))


def _peek(page: Page, field):
    view = field.peek()
    return WidePage(view) if page.dtype is DType.BF16 else view


def peek_pages(spec: TapeSpec, lds):
    """Peek every page once, before any dynamic control flow."""

    runtime = Handles(
        **{
            page.name: _peek(page, getattr(lds, page.name))
            for page in spec.runtime_pages
        }
    )
    layers = {}
    for layer in spec.entries:
        views = {}
        pages = spec.layer_pages(layer)
        if pages:
            region = getattr(lds.layer_region, layer.name)
            for index, group in enumerate(page_groups(pages, layer.aliases)):
                holder = (
                    region if len(group) == 1 else getattr(region, f"alias_{index}")
                )
                for page in group:
                    views[page.name] = _peek(page, getattr(holder, page.name))
        layers[layer.name] = views
    if hasattr(lds, "residency_reservation"):
        # Touch the reservation so it cannot be dropped as dead storage.
        lds.residency_reservation.peek()[0] = fx.Int32(0)
    return runtime, layers


@dataclass
class Site(TraceInvariant):
    """Where an emitted layer sits: type name, tape position, ordinal within its type.

    Bodies index per-type weights and per-layer state by ``ordinal``.  The
    prologue and epilogue have ordinal 0; the epilogue's position is the tape
    length.
    """

    name: str
    position: object
    ordinal: object


def _affine(const, *terms):
    """``const + sum(coeff * value)`` as an Int32, folding Python ints at trace time."""

    dynamic = None
    for coeff, value in terms:
        if isinstance(value, int):
            const += coeff * value
            continue
        term = value if coeff == 1 else value * fx.Int32(coeff)
        dynamic = term if dynamic is None else dynamic + term
    return fx.Int32(const) if dynamic is None else dynamic + fx.Int32(const)


def _parity(const, *values):
    """``(const + sum(values)) % 2``; a Python int when every value is static."""

    dynamic = None
    for value in values:
        if isinstance(value, int):
            const += value
            continue
        dynamic = value if dynamic is None else dynamic + value
    if dynamic is None:
        return const % 2
    return (dynamic + fx.Int32(const % 2)) % fx.Int32(2)


@dataclass(frozen=True)
class Preload:
    """Loads a phase body takes as ``prefetched``, issued earlier in the same layer: in the last phase before the
    consumer whose body is in ``during`` (the host), after the host's sync and before its body."""

    hook: object
    during: tuple


def preload_host(layer: LayerSpec, consumer: int, preload: Preload) -> int:
    """The nearest preceding phase in ``layer`` whose body may host ``preload``."""

    for index in range(consumer - 1, -1, -1):
        if layer.phases[index].body in preload.during:
            return index
    raise ValueError(
        f"layer {layer.name!r}: phase {layer.phases[consumer].name!r} has a Preload but no host phase before it"
    )


def _preload_plan(spec: TapeSpec, preloads: dict) -> dict:
    """``{layer name: {host index: [(consumer index, preload, reads)]}}`` for the ``Preload`` entries of a prefetch
    table; ``reads`` are the accesses the hook may load (``Preload``)."""

    plan = {}
    for layer in spec.entries:
        hosted = {}
        for k, phase in enumerate(layer.phases):
            preload = preloads.get(phase.body)
            if preload is None:
                continue
            host = preload_host(layer, k, preload)
            synced = [
                i for i in range(host + 1) if layer.phases[i].sync_before is Sync.GRID
            ]
            first = synced[-1] if synced else 0
            written = {
                split(access)[0]
                for i in range(first, k)
                for access in layer.phases[i].writes
            }
            reads = tuple(
                access
                for access in phase.reads
                if split(access)[0] not in written
                and (
                    split(access)[0].scope is Scope.WORKER
                    or (synced and split(access)[0].scope is Scope.DEVICE)
                )
            )
            hosted.setdefault(host, []).append((k, preload, reads))
        if hosted:
            plan[layer.name] = hosted
    return plan


class Program(TraceInvariant):
    """One kernel image: a checked ``TapeSpec``, its phase bodies and its LDS struct.

    Built on the host once per compile.  FlyDSL 0.5.3+ keys its disk cache on
    the emitted MLIR and the compiler toolchain; ``self.source_key`` and
    ``self.cache_key`` also hash all active runtime submodules and phase body
    sources for soundness across in-tree and extracted bundles.
    """

    def __init__(
        self,
        spec: TapeSpec,
        *sources,
        constants=None,
        prefetch=None,
        stop_on_timeout: bool = False,
    ):
        self.spec = spec
        self.derived = spec.check()
        self.prefetch = dict(prefetch or {})
        self.stop_on_timeout = bool(stop_on_timeout)
        if CONTROL not in spec.runtime_pages:
            raise ValueError(f"the spec must declare the runtime page {CONTROL!r}")
        preloads = {
            body: entry
            for body, entry in self.prefetch.items()
            if isinstance(entry, Preload)
        }
        self.preloads = _preload_plan(spec, preloads)
        self.storage = make_storage(spec, self.derived)
        iod_parities = {
            getattr(phase.body, "iod_parity", None)
            for layer in spec.entries
            for phase in layer.phases
        }
        iod_parities.discard(None)
        if len(iod_parities) > 1:
            raise ValueError(
                f"spec declares conflicting iod_parity words: {sorted(iod_parities)}"
            )
        self.iod_parity: int | None = next(iter(iod_parities), None)
        if self.iod_parity is not None and not (0 <= self.iod_parity < IOD_FLAG_WORDS):
            raise ValueError(
                f"iod_parity {self.iod_parity} out of range [0, {IOD_FLAG_WORDS})"
            )
        self.iod_reset: tuple[tuple[int, int], ...] = tuple(
            dict.fromkeys(
                entry
                for layer in spec.entries
                for phase in layer.phases
                for entry in getattr(phase.body, "iod_reset", ())
            )
        )
        for base, count in self.iod_reset:
            if not (0 <= base and count > 0 and base + count <= IOD_FLAG_WORDS):
                raise ValueError(
                    f"iod_reset range ({base}, {count}) out of range [0, {IOD_FLAG_WORDS})"
                )
        bodies = {phase.body for layer in spec.entries for phase in layer.phases}
        hooks = [
            entry.hook if isinstance(entry, Preload) else entry
            for entry in self.prefetch.values()
        ]
        hosts = [host for entry in preloads.values() for host in entry.during]
        runtime_mods = active_runtime_modules(
            has_peers=bool(self.derived.peers), iod=IOD_SYNC
        )
        self.source_key = source_key(*runtime_mods, *sources, *bodies, *hooks, *hosts)
        constants_key = hashlib.sha256(
            repr((constants, self.stop_on_timeout)).encode()
        ).hexdigest()[:16]
        self.cache_key = f"{self.derived.fingerprint}-{self.source_key}-{constants_key}"
        self.traced: dict[str, int] = {}

    @property
    def fingerprint(self) -> str:
        return self.derived.fingerprint

    @property
    def value_attrs(self) -> dict:
        envelope = self.spec.envelope
        threads = envelope.threads_per_workgroup
        attrs = {"rocdl.flat_work_group_size": f"{threads},{threads}"}
        if envelope.waves_per_eu is not None:
            attrs["rocdl.waves_per_eu"] = envelope.waves_per_eu
        return attrs

    def serve(
        self,
        rt,
        buffers: dict,
        *,
        seed,
        sync,
        worker_map,
        mailbox,
        step_ticks,
        expected_workers,
        timeout_ticks,
        coherent=True,
        step_body=None,
        phase_ticks=None,
        peers: "PeerBinding | None" = None,
        table=None,
    ):
        """Emit the occupancy: startup, the author's ``seed``, then the request loop."""

        from .runtime_persistent import _request_loop

        has_peers = bool(self.derived.peers)
        if (peers is not None) != has_peers:
            raise ValueError("serve takes peers exactly when the spec has PEER buffers")
        if has_peers and step_body is not None:
            raise ValueError(
                "PEER exchanges number their uses by (step, ordinal) and a custom step_body can emit a "
                "layer twice per step, which would reuse a tag; serve takes no step_body for a spec "
                "with PEER buffers"
            )
        ctx, sequencer = self._begin(
            rt,
            buffers,
            seed=seed,
            sync=sync,
            worker_map=worker_map,
            mailbox=mailbox,
            step_ticks=step_ticks,
            expected_workers=expected_workers,
            timeout_ticks=timeout_ticks,
            coherent=coherent,
            phase_ticks=phase_ticks,
            peers=peers,
            step_mode=False,
            table=table,
        )
        _request_loop(sequencer, ctx, rt, step_body or sequencer.emit_step)
        if step_body is None:
            self._check_traced()

    def serve_step(
        self,
        rt,
        buffers: dict,
        *,
        seed,
        sync,
        worker_map,
        mailbox,
        expected_workers,
        timeout_ticks,
        coherent=True,
        step_body=None,
        phase_ticks=None,
        peers: "PeerBinding | None" = None,
        table=None,
    ):
        """Emit one step per launch, for an engine that owns the step loop: startup, the author's
        ``seed``, one pass over the schedule, then the exit that re-arms the sync words."""

        if (peers is not None) != bool(self.derived.peers):
            raise ValueError(
                "serve_step takes peers exactly when the spec has PEER buffers"
            )
        if step_body is not None and peers is not None:
            raise ValueError(
                "serve_step takes no step_body for a spec with PEER buffers"
            )
        ctx, sequencer = self._begin(
            rt,
            buffers,
            seed=seed,
            sync=sync,
            worker_map=worker_map,
            mailbox=mailbox,
            step_ticks=None,
            expected_workers=expected_workers,
            timeout_ticks=timeout_ticks,
            coherent=coherent,
            phase_ticks=phase_ticks,
            peers=peers,
            step_mode=True,
            table=table,
        )
        if step_body is None:
            _single_step(sequencer, ctx, rt, step_sequence(sync))
        else:
            step_body(sequencer, ctx, rt, step_sequence(sync))
        finish_step(ctx, sync)
        self._check_traced()

    def _begin(
        self,
        rt,
        buffers,
        *,
        seed,
        sync,
        worker_map,
        mailbox,
        step_ticks,
        expected_workers,
        timeout_ticks,
        coherent,
        phase_ticks,
        peers,
        step_mode,
        table=None,
    ):
        """Startup, the seed and the sequencer that ``serve`` and ``serve_step`` share."""

        owned = {b.name for b in self.spec.buffers if b.scope is not Scope.PEER}
        if missing := sorted(owned - set(buffers)):
            raise ValueError(f"serve is missing spec buffers {missing!r}")
        lds = fx.SharedAllocator().allocate(self.storage)
        runtime_pages, layer_pages = peek_pages(self.spec, lds)
        words = runtime_pages.control
        if fx.const_expr(IOD_SYNC):
            global _control_words
            _control_words = words
        table_addr = (
            None
            if table is None
            else (table if isinstance(table, fx.Int64) else mem.base_i64(table))
        )
        seed_base = None if table_addr is None else launder(table_addr)
        grid_timeout = grid_timeout_ticks(timeout_ticks)
        ctx = startup(
            words,
            sync,
            mailbox,
            worker_map,
            expected_workers,
            grid_timeout,
            self.iod_parity,
            stop_on_timeout=self.stop_on_timeout,
        )
        seed(ctx, bind(rt, seed_base, Handles), runtime_pages)
        fx.barrier()
        peer_table = None
        if peers is not None:
            from .runtime_peer import PeerTable

            peer_table = PeerTable(
                peers,
                self.spec.ranks,
                words,
                sync,
                mailbox,
                timeout_ticks,
                stop_on_timeout=self.stop_on_timeout,
            )
        sequencer = Sequencer(
            program=self,
            buffers={name: buffers[name] for name in owned},
            runtime_pages=runtime_pages,
            layer_pages=layer_pages,
            words=words,
            sync=sync,
            mailbox=mailbox,
            step_ticks=step_ticks,
            timeout_ticks=grid_timeout,
            coherent=coherent,
            phase_ticks=phase_ticks,
            peers=peer_table,
            step_mode=step_mode,
            table=table_addr,
        )
        self.traced = {}
        return ctx, sequencer

    def _check_traced(self):
        expected = {
            self.spec.prologue.name: 1,
            **self.derived.expected_copies,
            self.spec.epilogue.name: 1,
        }
        if self.traced != expected:
            raise RuntimeError(
                f"traced layer copies {self.traced!r}, expected one per run {expected!r}"
            )


@dataclass
class Sequencer(TraceInvariant):
    """Everything emission needs, bundled once per kernel trace."""

    program: Program
    buffers: dict  # name -> tensor
    runtime_pages: Handles
    layer_pages: dict
    words: object
    sync: object
    mailbox: object
    step_ticks: object
    timeout_ticks: object
    coherent: bool = True
    phase_ticks: object = None
    peers: "PeerTable | None" = None
    step_mode: bool = False
    """``Program.serve_step``: ``step`` is a sequence across launches, so the phase trace uses row 0."""
    table: object = None

    def emit_step(self, ctx, rt, step):
        """Prologue, the schedule, epilogue."""

        spec, derived = self.program.spec, self.program.derived
        s, _, c = derived.parity_terms()
        self.emit_layer(
            spec.prologue,
            ctx,
            rt,
            site=Site(spec.prologue.name, fx.Int32(0), fx.Int32(0)),
            parity=_parity(c, step if s else 0),
            step=step,
            trace_row=fx.Int32(0),
        )
        for index, segment in enumerate(derived.segments):
            if segment.repeat == 1:
                self.emit_pattern(ctx, rt, step, index, 0)
            else:
                _emit_segment(self, ctx, rt, step, index)
        s, _, c = derived.parity_terms(len(derived.segments))
        self.emit_layer(
            spec.epilogue,
            ctx,
            rt,
            site=Site(spec.epilogue.name, fx.Int32(derived.tape_len), fx.Int32(0)),
            parity=_parity(c, step if s else 0),
            step=step,
            trace_row=fx.Int32(derived.tape_len + 1),
        )

    def emit_pattern(self, ctx, rt, step, index, iteration):
        for run_index, run in enumerate(self.program.derived.segments[index].runs):
            if run.length == 1:
                self.emit_run_layer(ctx, rt, step, index, run_index, iteration, 0)
            else:
                _emit_run(self, ctx, rt, step, index, run_index, iteration)

    def emit_run_layer(self, ctx, rt, step, index, run_index, iteration, k):
        derived = self.program.derived
        segment = derived.segments[index]
        run = segment.runs[run_index]
        s, t, c = derived.parity_terms(index, run_index)
        site = Site(
            run.layer,
            position=_affine(
                segment.start + run.offset, (len(segment.pattern), iteration), (1, k)
            ),
            ordinal=_affine(run.ordinal_base, (run.ordinal_stride, iteration), (1, k)),
        )
        parity = _parity(c, step if s else 0, iteration if t else 0, k)
        layer = next(
            layer for layer in self.program.spec.layer_types if layer.name == run.layer
        )
        self.emit_layer(
            layer,
            ctx,
            rt,
            site=site,
            parity=parity,
            step=step,
            trace_row=site.position + fx.Int32(1),
        )

    def emit_layer(
        self, layer: LayerSpec, ctx, rt, *, site, parity, step, trace_row=None
    ):
        """Emit one layer: declared syncs, then bodies with declared buffers only."""

        traced = self.program.traced
        copy = traced.get(layer.name, 0)
        traced[layer.name] = copy + 1
        emit = lambda: self._emit_phases(
            layer, ctx, rt, site=site, parity=parity, step=step, trace_row=trace_row
        )
        if not _outline_enabled():
            return emit()
        from .runtime_tools import outline

        inreg, count = outline(
            f"layer_{layer.name}_{copy}", emit, self.program.value_attrs
        )
        if os.environ.get("SGLANG_AMD_MONO_INKLING2_OUTLINE_DEBUG"):
            print(
                f"outlined layer_{layer.name}_{copy}: {count} arguments, {inreg} inreg",
                file=sys.stderr,
            )

    def _emit_phases(
        self, layer: LayerSpec, ctx, rt, *, site, parity, step, trace_row=None
    ):
        cur_slot = parity
        next_slot = 1 - parity if isinstance(parity, int) else fx.Int32(1) - parity
        traced = self.phase_ticks is not None and trace_row is not None
        tools = None
        rows = slots = 0
        if traced:
            from . import runtime_tools as tools

            rows, slots = tools.phase_trace_shape(self.program.spec)
        hosted = self.program.preloads.get(layer.name, {})
        carried = {}
        peer_mod = None
        for index, phase in enumerate(layer.phases):
            hook = self.program.prefetch.get(phase.body)
            if isinstance(hook, Preload):
                hook = None
            table_base = None if self.table is None else launder(self.table)
            phase_rt = bind(rt, table_base, Handles)
            extra = {}
            own = {}
            if getattr(hook, "worker_reads", False):
                own["bufs"] = Handles(
                    **{
                        access_attr(access): self._accessor(
                            access, phase, cur_slot, next_slot, table_base
                        )
                        for access in phase.reads
                        if split(access)[0].scope is Scope.WORKER
                    }
                )
            if getattr(hook, "pages", False):
                own["pages"] = self._pages(layer, phase)
            if traced:
                trace_step = fx.Int32(0) if self.step_mode else step
                slot = (trace_step * fx.Int32(rows) + trace_row) * fx.Int32(
                    slots
                ) + fx.Int32(index * tools.TRACE_STRIDE)
            if phase.sync_before is Sync.GRID:
                grid_arrive(
                    ctx,
                    self.words,
                    self.sync,
                    stop_on_timeout=self.program.stop_on_timeout,
                )
                arrived = realtime() if traced and tools.TRACE_WAIT else None
                if hook is not None:
                    extra["prefetched"] = hook(
                        ctx, phase_rt, site=site, step=step, **own
                    )
                grid_wait(
                    ctx,
                    self.words,
                    self.sync,
                    self.mailbox,
                    self.timeout_ticks,
                    stop_on_timeout=self.program.stop_on_timeout,
                )
                if arrived is not None:
                    tools._add_wait(
                        ctx, self.phase_ticks, slot + fx.Int32(1), realtime() - arrived
                    )
            elif phase.sync_before is Sync.WORKGROUP:
                fx.barrier()
            if hook is not None and not extra:
                extra["prefetched"] = hook(ctx, phase_rt, site=site, step=step, **own)
                if "pages" in own:
                    fx.barrier()  # the hook's LDS writes before the body's reads (``grid_wait`` ends in one)
            if traced:
                tools._stamp_phase(ctx, self.phase_ticks, slot)
            for consumer, preload, reads in hosted.get(index, ()):
                bufs = Handles(
                    **{
                        access_attr(access): self._accessor(
                            access, None, cur_slot, next_slot, table_base
                        )
                        for access in reads
                    }
                )
                carried[consumer] = preload.hook(
                    phase_ctx(ctx), phase_rt, site=site, step=step, bufs=bufs
                )
            if index in carried:
                extra["prefetched"] = carried.pop(index)
            bound = {}
            if self.peers is not None:
                self.peers.polled = False
            for access in (*phase.reads, *phase.writes):
                buffer, role = split(access)
                label = access_label(access)
                if buffer.scope is Scope.PEER:
                    if peer_mod is None:
                        from . import runtime_peer as peer_mod
                    exchange = self.program.derived.peers[buffer]
                    use = peer_mod._peer_use(
                        exchange, role, layer is self.program.spec.prologue, site, step
                    )
                    if buffer.lines:
                        bound[access_attr(access)] = peer_mod.PeerLines(
                            label,
                            self.peers,
                            exchange.offset,
                            buffer.count,
                            buffer.line_dwords,
                            use + fx.Int32(1),
                            use & fx.Int32(1),
                            access in phase.writes,
                            buffer.peer_row_bytes,
                        )
                        continue
                    bound[access_attr(access)] = peer_mod.PeerAccessor(
                        label,
                        self.peers,
                        exchange.offset,
                        buffer.count,
                        buffer.dtype,
                        tag=use + fx.Int32(1),
                        slot=use & fx.Int32(1),
                        writable=access in phase.writes,
                    )
                    continue
                bound[access_attr(access)] = self._accessor(
                    access, phase, cur_slot, next_slot, table_base
                )
            if traced and tools.TRACE_PROBES:
                tools._probe_site = (
                    ctx,
                    self.phase_ticks,
                    slot + fx.Int32(1 + int(tools.TRACE_WAIT)),
                )
            try:
                phase.body(
                    phase_ctx(ctx),
                    phase_rt,
                    self._pages(layer, phase),
                    Handles(**bound),
                    site=site,
                    step=step,
                    **extra,
                )
            finally:
                if traced:
                    tools._probe_site = None

    def _pages(self, layer: LayerSpec, phase):
        """The LDS pages ``phase`` of ``layer`` declares."""

        return Handles(
            **{
                page.name: self.layer_pages[layer.name][page.name]
                if page.name in self.layer_pages[layer.name]
                else getattr(self.runtime_pages, page.name)
                for page in phase.pages
            }
        )

    def _accessor(self, access, phase, cur_slot, next_slot, table_base=None):
        """The ``Accessor`` of a phase's access to a buffer that is not ``Scope.PEER`` (read-only without a phase)."""

        buffer, role = split(access)
        base = 0
        if role:
            slot = cur_slot if role == "cur" else next_slot
            base = (
                slot * buffer.count
                if isinstance(slot, int)
                else slot * fx.Int32(buffer.count)
            )
        tensor = self.buffers[buffer.name]
        return Accessor(
            access_label(access),
            bind(tensor, table_base, Handles),
            buffer.scope,
            buffer.dtype,
            writable=phase is not None and access in phase.writes,
            base=base,
            coherent=self.coherent,
        )


@flyc.jit
def _emit_segment(sequencer, ctx, rt, step, index):
    segment = sequencer.program.derived.segments[index]
    for iteration in range(fx.Int32(segment.repeat)):
        sequencer.emit_pattern(ctx, rt, step, index, fx.Int32(iteration))


@flyc.jit
def _emit_run(sequencer, ctx, rt, step, index, run_index, iteration):
    run = sequencer.program.derived.segments[index].runs[run_index]
    for k in range(fx.Int32(run.length)):
        sequencer.emit_run_layer(
            ctx, rt, step, index, run_index, iteration, fx.Int32(k)
        )


@flyc.jit
def _single_step(sequencer, ctx, rt, step):
    """``serve_step``'s step, skipped like the request loop when the residency ticket timed out."""

    if sequencer.words[WorkerWord.RUNNING] != fx.Int32(0):
        sequencer.emit_step(ctx, rt, step)
