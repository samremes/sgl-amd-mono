# SPDX-License-Identifier: Apache-2.0
"""Graph-stable step-mode session wrapper and host helpers for Inkling-2-Small."""

from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from ... import runtime_core as rtm
from ...blocks.exchange import LineCodec
from ...spec import Scope, TapeSpec
from . import attnres
from .engine import MAX_INDEX, Inkling2Engine, PointerTables, StateKind, WeightKind

if TYPE_CHECKING:
    from ...peer import PeerGroup


@dataclass
class Inkling2Session:
    """Thin graph-stable ``StepSession`` wrapper for Inkling-2-Small (zero checkpoint loaders)."""

    engine: Inkling2Engine
    launch: object | None
    spec: TapeSpec
    session: rtm.StepSession
    buffer_table: torch.Tensor
    wtab: torch.Tensor
    stab: torch.Tensor
    bound_buffers: dict[str, torch.Tensor]
    arguments: dict
    tables: list[PointerTables] = field(default_factory=list)
    _compiled: Any = field(default=None, init=False, repr=False)
    _compiled_params: tuple[str, ...] = field(default=(), init=False, repr=False)
    _compiled_source: Any = field(default=None, init=False, repr=False)

    @property
    def status(self) -> rtm.ExitStatus:
        return self.session.status

    @property
    def buffers(self) -> dict[str, torch.Tensor]:
        return self.bound_buffers

    _RESET_ZERO_BUFFERS = (
        "ink_ar_fmb",
        "ink_gemm_cnt",
        "ink_attn_cnt",
        "ink_attn_flags",
        "moe_router_cnt",
        "moe_down_cnt",
        "moe_exp_cnt",
        "moe_exp_ready",
    )

    def reset(self, sequence: int = 0) -> None:
        self.session.reset(sequence)
        for name in self._RESET_ZERO_BUFFERS:
            buf = self.bound_buffers.get(name)
            if buf is not None:
                buf.zero_()

    def bind(self, tables: PointerTables) -> None:
        if tables.wtab.shape != (len(WeightKind), MAX_INDEX) or tables.stab.shape != (
            len(StateKind),
            MAX_INDEX,
        ):
            raise ValueError("pointer tables have wrong shape")
        self.wtab.copy_(tables.wtab.reshape(-1))
        self.stab.copy_(tables.stab.reshape(-1))
        self.tables = [tables]

    def rebind_buffers(self, overrides: Mapping[str, torch.Tensor]) -> None:
        declared = tuple(b for b in self.spec.buffers if b.scope is not Scope.PEER)
        for name, tensor in overrides.items():
            self.bound_buffers[name] = tensor
        ptrs = []
        for b in declared:
            t = self.bound_buffers[b.name]
            if not t.is_contiguous() or t.numel() < b.elements(self.session.grid):
                raise ValueError(
                    f"buffer {b.name!r} must be contiguous with at least {b.elements(self.session.grid)} elements"
                )
            ptrs.append(t.data_ptr())
        self.buffer_table.copy_(
            torch.tensor(ptrs, dtype=torch.int64, device=self.buffer_table.device)
        )

    def update(self, inputs: Mapping[str, torch.Tensor]) -> None:
        for name, src in inputs.items():
            if name not in self.bound_buffers:
                continue
            dst = self.bound_buffers[name]
            dst[: src.numel()].copy_(src.reshape(-1))

    def prepare(self, stream=None) -> None:
        """Compile ``self.launch`` ahead of first call and cache a trace-free ``CompiledFunction``."""
        if self.launch is None:
            raise RuntimeError("Inkling2Session has no compiled launch")
        if self._compiled is not None and self._compiled_source is self.launch:
            return
        self.arguments["stream"] = (
            torch.cuda.current_stream(self.buffer_table.device)
            if stream is None
            else stream
        )
        fn = getattr(self.launch, "func", None)
        if fn is None or not hasattr(self.launch, "_mem_cache"):
            return
        import flydsl.compiler as flyc

        params = tuple(inspect.signature(fn).parameters)
        pos_args = tuple(self.arguments[name] for name in params)
        try:
            compiled = flyc.compile(self.launch, *pos_args, compile_only=True)
        except TypeError:
            rtm.prepare(self.launch, **self.arguments)
            return
        # Eagerly load the GPU code object and collect stale modules now so hipModuleLoad /
        # hipModuleUnload never run inside a subsequent CUDA graph capture window.
        keepalive = getattr(compiled, "_keepalive", None)
        if keepalive is not None and hasattr(keepalive, "_get_func_exe"):
            keepalive._get_func_exe()
        gc.collect()
        self._compiled = compiled
        self._compiled_params = params
        self._compiled_source = self.launch

    def run(self, stream=None) -> None:
        if self.launch is None:
            raise RuntimeError("Inkling2Session has no compiled launch")
        self.arguments["stream"] = (
            torch.cuda.current_stream(self.buffer_table.device)
            if stream is None
            else stream
        )
        if self._compiled is not None and self._compiled_source is self.launch:
            self._compiled(*(self.arguments[name] for name in self._compiled_params))
            return
        if (
            getattr(self.launch, "func", None) is not None
            and hasattr(self.launch, "_mem_cache")
            and not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
        ):
            self.prepare(stream=self.arguments["stream"])
            if self._compiled is not None and self._compiled_source is self.launch:
                self._compiled(
                    *(self.arguments[name] for name in self._compiled_params)
                )
                return
        self.launch(**self.arguments)


def check_xcd9_population(
    worker_map: torch.Tensor, *, xcd_cohorts: int = attnres.XCD_COHORT_XCDS
) -> tuple[int, ...] | None:
    """Validate per-XCD CTA population recorded in ``worker_map`` for ``xcd9_gram``."""
    if worker_map.numel() < 3:
        return None
    xcds = worker_map.view(-1, 3)[:, 0].detach().cpu()
    if int(xcds[0].item()) < 0:
        return None
    valid = xcds[xcds >= 0]
    if valid.numel() == 0:
        return None
    counts = tuple(int((valid == x).sum().item()) for x in range(xcd_cohorts))
    if min(counts) < attnres.XCD_COHORT_NC:
        raise RuntimeError(
            f"xcd9_gram AttnRes requires >= {attnres.XCD_COHORT_NC} resident CTAs on each of "
            f"{xcd_cohorts} XCDs, got per-XCD counts {counts}"
        )
    return counts


def _make_shared_step_session(
    spec: TapeSpec,
    shared_step: rtm.StepSession,
    *,
    grid: int,
    device: torch.device,
    trace_phases: bool,
    peers: PeerGroup | None,
    shared_buffers: Mapping[str, torch.Tensor] | None = None,
) -> rtm.StepSession:
    """Build a width-specific ``StepSession`` reusing ``shared_step``'s sync/calibration without re-probing IOD."""
    rtm._check_peers(spec, peers)
    if shared_step.grid != grid or shared_step.peers is not peers:
        raise ValueError("shared_step must use the same grid and PeerGroup")
    if shared_step.sync.device != device:
        raise ValueError("shared_step must reside on the same device")
    session = object.__new__(rtm.StepSession)
    session.spec = spec
    session.grid = grid
    session.peers = peers
    session.sync = shared_step.sync
    session.worker_map = shared_step.worker_map
    session.mailbox = shared_step.mailbox
    if trace_phases:
        from ...runtime_tools import phase_trace_shape

        rows, slots = phase_trace_shape(spec)
        session.phase_ticks = torch.zeros(
            rows * slots, dtype=torch.int64, device=device
        )
    else:
        session.phase_ticks = None
    if shared_buffers is not None:
        session.buffers = rtm._borrow_step_buffers(spec, shared_buffers, grid, device)
    else:
        session.buffers = {
            b.name: torch.zeros(
                b.elements(grid), dtype=rtm.TORCH_DTYPES[b.dtype], device=device
            )
            for b in spec.buffers
            if b.scope is not Scope.PEER
        }
    return session


def inkling2_session(
    engine: Inkling2Engine,
    *,
    grid: int,
    cu_lds_bytes: int = 163840,
    device="cuda",
    peers: PeerGroup | None = None,
    shared_step: rtm.StepSession | None = None,
    shared_buffers: Mapping[str, torch.Tensor] | None = None,
    rank: int | None = None,
    codec: LineCodec = LineCodec.BF16,
    ag_codec: LineCodec | None = None,
    two_shot: bool | None = None,
    peer_capacity_rows: int | None = None,
    peer_codec: LineCodec | None = None,
    peer_ag_codec: LineCodec | None = None,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    timeout_seconds: float = 20.0,
) -> Inkling2Session:
    """Allocate a fixed-address ``Inkling2Session`` without compiling the kernel yet."""
    from .model import make_tape_spec

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    spec, _ = make_tape_spec(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        ag_codec=ag_codec,
        two_shot=two_shot,
        peer_capacity_rows=peer_capacity_rows,
        peer_codec=peer_codec,
        peer_ag_codec=peer_ag_codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
    )
    uses_xcd9 = attnres.use_xcd9_gram(
        rows=engine.rows, hidden=engine.config.hidden_size, q=engine.q, num_queries=1
    )
    req_xcds = attnres.xcd9_cohorts(engine.rows)
    req_ctas = attnres.xcd9_ctas(engine.rows)
    if uses_xcd9 and grid < req_ctas:
        raise ValueError(
            f"xcd9_gram AttnRes requires grid >= {req_ctas} across {req_xcds} XCDs, got grid={grid}"
        )
    transport_peers = None if engine.config.tp == 1 else peers
    if shared_step is not None:
        if uses_xcd9:
            check_xcd9_population(shared_step.worker_map, xcd_cohorts=req_xcds)
        session = _make_shared_step_session(
            spec,
            shared_step,
            grid=grid,
            device=device,
            trace_phases=trace_phases,
            peers=transport_peers,
            shared_buffers=shared_buffers,
        )
    else:
        session = rtm.StepSession(
            spec,
            grid=grid,
            device=device,
            trace_phases=trace_phases,
            peers=transport_peers,
            buffers=shared_buffers,
        )
    declared = tuple(b for b in spec.buffers if b.scope is not Scope.PEER)
    bound = {b.name: session.buffers[b.name] for b in declared}
    buffer_table = torch.tensor(
        [bound[b.name].data_ptr() for b in declared], dtype=torch.int64, device=device
    )
    wtab = torch.zeros(len(WeightKind) * MAX_INDEX, dtype=torch.int64, device=device)
    stab = torch.zeros(len(StateKind) * MAX_INDEX, dtype=torch.int64, device=device)
    eff_rank = engine.rank if rank is None else rank
    dummy = buffer_table
    args = {
        "buffer_table": buffer_table,
        "wtab": wtab,
        "stab": stab,
        "sync": session.sync,
        "worker_map": session.worker_map,
        "mailbox": session.mailbox,
        "step_ticks": dummy,
        "phase_ticks": session.phase_ticks if trace_phases else dummy,
        "peer_table": session.peers.table if session.peers is not None else dummy,
        "max_steps": 1,
        "expected_workers": session.grid,
        "timeout_ticks": math.ceil(timeout_seconds * rtm.REALTIME_HZ),
        "rank": eff_rank,
        "grid": session.grid,
    }
    return Inkling2Session(
        engine=engine,
        launch=None,
        spec=spec,
        session=session,
        buffer_table=buffer_table,
        wtab=wtab,
        stab=stab,
        bound_buffers=bound,
        arguments=args,
    )


def prepare_inkling2(
    engine: Inkling2Engine,
    *,
    device="cuda",
    peers: PeerGroup | None = None,
    rank: int | None = None,
    grid: int | None = None,
    cu_lds_bytes: int | None = None,
    codec: LineCodec = LineCodec.BF16,
    ag_codec: LineCodec | None = None,
    two_shot: bool | None = None,
    peer_capacity_rows: int | None = None,
    peer_codec: LineCodec | None = None,
    peer_ag_codec: LineCodec | None = None,
    shared_buffers: Mapping[str, torch.Tensor] | None = None,
    embed_vocab_local: int | None = None,
    embed_vocab_offset: int | None = None,
    trace_phases: bool = False,
    coherent: bool = True,
    timeout_seconds: float = 20.0,
) -> Inkling2Session:
    """Build ``Inkling2Session`` and attach the compiled ``compile_inkling2`` launcher."""
    from .model import compile_inkling2

    if grid is None or cu_lds_bytes is None:
        info = rtm.detect_device()
        grid = info.cu_count if grid is None else grid
        cu_lds_bytes = info.cu_lds_bytes if cu_lds_bytes is None else cu_lds_bytes
    bundle = inkling2_session(
        engine,
        grid=grid,
        cu_lds_bytes=cu_lds_bytes,
        device=device,
        peers=peers,
        shared_buffers=shared_buffers,
        rank=rank,
        codec=codec,
        ag_codec=ag_codec,
        two_shot=two_shot,
        peer_capacity_rows=peer_capacity_rows,
        peer_codec=peer_codec,
        peer_ag_codec=peer_ag_codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
        trace_phases=trace_phases,
        timeout_seconds=timeout_seconds,
    )
    bundle.launch = compile_inkling2(
        engine,
        cu_lds_bytes=cu_lds_bytes,
        codec=codec,
        ag_codec=ag_codec,
        two_shot=two_shot,
        peer_capacity_rows=peer_capacity_rows,
        peer_codec=peer_codec,
        peer_ag_codec=peer_ag_codec,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
        trace_phases=trace_phases,
        coherent=coherent,
    )
    return bundle


__all__ = [
    "Inkling2Session",
    "check_xcd9_population",
    "inkling2_session",
    "prepare_inkling2",
]
