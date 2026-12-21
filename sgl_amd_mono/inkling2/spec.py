# SPDX-License-Identifier: Apache-2.0
"""SGLang ``MonoSpec`` and ``BuiltMonokernels`` runner for Inkling-2-Small in the monokernel.

Plugs directly into SGLang's native ``sglang.kernels.plugin_kernels.amd.spec`` contract
(RFC #43949) without depending on ``sgl-amd-mono``:

* Exports ``SPEC: MonoSpec`` (or ``None`` when SGLang is not installed; ``make_spec``
  builds a ``MonoSpec`` against any compatible spec module for testing).
* ``Inkling2MonoRunner`` pre-builds/compiles ``Inkling2Session``s per covered decode
  width sharing ONE ``PeerGroup`` (using SGLang's ``tp_group.cpu_group`` for HIP IPC
  handle exchange) and one rank-invariant compiled binary per width across all TP ranks.
* ``forward(plan, input_ids, positions, forward_batch, ...)`` stages inputs graph-safely,
  runs the whole-step decode kernel with ``head_mode="none"``, and passes the
  resulting ``ink_final_hidden`` directly to ``model.llm.logits_processor`` so SGLang
  handles vocab-parallel softcap logits and sampling seamlessly.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from sgl_amd_mono.inkling2.gfx950.blocks.exchange import LINE_DWORDS, LineCodec
from sgl_amd_mono.inkling2.gfx950.models.inkling2.config import Inkling2Config
from sgl_amd_mono.inkling2.gfx950.models.inkling2.engine import (
    Inkling2Engine,
    StateKind,
    build_tables,
)
from sgl_amd_mono.inkling2.gfx950.models.inkling2.model import use_two_shot_exchange
from sgl_amd_mono.inkling2.gfx950.spec import DType, Scope

from .binding import (
    BoundStates,
    BoundWeights,
    bind_states,
    bind_weights,
    extract_inkling2_config,
    infer_mxfp8_start_layer,
    state_signature,
)
from .gate import (
    DEFAULT_WIDTHS,
    RESIDENT_BLOCKS,
    SUPPORTED_ISA,
    SUPPORTED_SPEC_ALGORITHMS,
    SUPPORTED_TP_SIZES,
    SUPPORTED_VERIFY_Q,
    config_disable_reasons,
    model_disable_reasons,
    validate_dspark_taps,
)
from .inputs import DecodeInputStager, _resolve_req_to_token_pool

logger = logging.getLogger(__name__)

SPEC_NAME = "inkling2_gfx950"
WIDTHS = DEFAULT_WIDTHS
TP_SIZES = SUPPORTED_TP_SIZES

# Tolerance bounds for the whole-step decode hidden state against SGLang's standard path.
# Format required by SGLang Numerics: "<launch>.<output>.<metric>".
NUMERICS_BOUNDS = {
    "decode.hidden.cosine": 0.98,
    "decode.hidden.rel": 0.15,
}


# SGLang symbols read by this module (pinned by sgl-amd-mono's test_contract.py).
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MONOKERNEL_API_VERSION",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/runtime_context.py": (
        "get_device",
        "get_parallel",
        "get_schedule",
        "get_spec",
        "process_model_config",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/model_executor/runner_backend_utils/hicache_graph_events.py": (
        "wait_for_layer_loads",
    ),
    "srt/environ.py": ("envs",),
}


def _import_sglang_spec():
    for mod_name in (
        "sglang.kernels.plugin_kernels.amd.spec",
        "sglang.srt.monokernels.spec",
    ):
        try:
            return importlib.import_module(mod_name)
        except (ModuleNotFoundError, ImportError):
            pass
    return None


def _resolve_page_size(model_cfg: Any) -> int:
    """Resolve SGLang's KV page size from ``get_schedule().page_size`` first, then ``model_cfg`` / ``1``."""
    try:
        from sglang.srt.runtime_context import get_schedule

        ps = getattr(get_schedule(), "page_size", None)
        if ps is not None:
            return max(1, int(ps))
    except (ImportError, AttributeError, AssertionError, RuntimeError):
        pass
    ps = getattr(model_cfg, "page_size", None)
    return max(1, int(ps)) if ps is not None else 1


def _resolve_is_hybrid_swa(model_cfg: Any, config: Inkling2Config) -> bool:
    """Match SGLang ``ModelRunner.is_hybrid_swa`` (``ModelConfig.is_hybrid_swa`` -> ``SWAKVPool``)."""
    if hasattr(model_cfg, "is_hybrid_swa"):
        return bool(model_cfg.is_hybrid_swa)
    has_local = any(not config.is_global(i) for i in range(config.num_layers))
    has_global = any(config.is_global(i) for i in range(config.num_layers))
    if not (has_local and has_global):
        return False
    if getattr(model_cfg, "disable_hybrid_swa_memory", False):
        return False
    try:
        from sglang.srt.runtime_context import get_schedule

        if getattr(get_schedule(), "disable_hybrid_swa_memory", False):
            return False
    except (ImportError, AttributeError, AssertionError, RuntimeError):
        pass
    return True


def _resolve_sconv_window_dedup(model_cfg: Any, hf_config: Any) -> bool:
    """Match SGLang's ``MambaPool`` ``dedup_conv_window`` decision (False when ``disable_conv_window_dedup`` is set)."""
    for cfg in (
        model_cfg,
        getattr(model_cfg, "hf_config", None),
        hf_config,
        getattr(hf_config, "text_config", None),
    ):
        if cfg is None:
            continue
        params = getattr(cfg, "mamba2_cache_params", None)
        shape = getattr(params, "shape", None) if params is not None else None
        disable = (
            getattr(shape, "disable_conv_window_dedup", None)
            if shape is not None
            else None
        )
        if disable is not None:
            return not bool(disable)
    # Inkling ShortConv tuples are (K-1, dim), so SGLang's InklingConvStateShape disables dedup.
    return False


def _rank_invariant_embed_offset(
    bound_w: BoundWeights, config: Inkling2Config, rank: int
) -> int | None:
    """Return ``None`` when ``embed_vocab_offset`` follows the standard rank formula so all ranks share one binary."""
    expected = (
        rank * bound_w.embed_vocab_local
        if bound_w.embed_vocab_local < config.vocab_size
        else 0
    )
    return (
        None if bound_w.embed_vocab_offset == expected else bound_w.embed_vocab_offset
    )


def _default_kv_page_tokens(
    config: Inkling2Config, page_size: int, use_hnd: bool
) -> int:
    del config, use_hnd
    return max(1, int(page_size))


def _default_kv_table_width(context_len: int, kv_page_tokens: int) -> int:
    return max(1, math.ceil(context_len / max(1, kv_page_tokens)))


@dataclass(frozen=True)
class AllreducePolicy:
    """Resolved per-width RS/AG codecs, two-shot flags, and shared per-mode ``PeerGroup`` codecs."""

    rs_codecs: dict[int, LineCodec]
    ag_codecs: dict[int, LineCodec]
    two_shot: dict[int, bool]
    one_shot_peer_codec: LineCodec
    two_shot_peer_rs_codec: LineCodec
    two_shot_peer_ag_codec: LineCodec

    def peer_codecs(self, is_two_shot: bool) -> tuple[LineCodec, LineCodec]:
        if is_two_shot:
            return self.two_shot_peer_rs_codec, self.two_shot_peer_ag_codec
        return self.one_shot_peer_codec, self.one_shot_peer_codec


def resolve_width_allreduce(
    width: int,
    *,
    codec: LineCodec | str | None = None,
    config: Inkling2Config | None = None,
    two_shot: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[LineCodec, LineCodec, bool]:
    """Resolve ``(rs_codec, ag_codec, use_two_shot)`` for one decode width from ``codec`` or ``SGLANG_AMD_MONO_INKLING2_INKLING2_ALLREDUCE``.

    Supports:
    * ``"bf16"`` (default) / ``"auto"``: lossless ``1-shot BF16`` for ``w < 64``, lossless ``two_shot_bf16``
      for ``w >= 64`` (when ``tp >= 4`` and ``groups % tp == 0``).
    * ``"int4"``: ``two_shot_int4`` for ``w >= 64`` (``1-shot INT4`` for ``w < 64`` or when 2-shot unavailable).
    * ``"bf16_int4"`` (alias ``"mixed"``): ``BF16 RS + INT4 AG`` for ``w >= 64`` when 2-shot is active
      (lossless ``BF16`` otherwise).
    """
    use_2s = (
        use_two_shot_exchange(config, width, two_shot=two_shot)
        if config is not None
        else (bool(two_shot) if two_shot is not None else width >= 64)
    )
    if isinstance(codec, LineCodec):
        return codec, codec, use_2s
    env = os.environ if environ is None else environ
    raw = (
        codec
        if codec is not None
        else (
            env.get("SGLANG_AMD_MONO_INKLING2_INKLING2_ALLREDUCE")
            or env.get("SGLANG_AMD_MONO_INKLING2_ALLREDUCE")
            or "bf16"
        )
    )
    mode = str(raw).strip().lower()
    if mode in ("", "bf16", "auto", "two_shot_bf16"):
        return LineCodec.BF16, LineCodec.BF16, use_2s
    if mode in ("int4", "two_shot_int4"):
        return LineCodec.INT4, LineCodec.INT4, use_2s
    if mode in ("bf16_int4", "mixed"):
        if width >= 64 and use_2s:
            return LineCodec.BF16, LineCodec.INT4, True
        return LineCodec.BF16, LineCodec.BF16, use_2s
    if mode == "int4_wide":
        c = LineCodec.INT4 if width >= 64 else LineCodec.BF16
        return c, c, use_2s
    raise ValueError(
        f"unsupported Inkling-2 allreduce codec/policy {raw!r}; expected 'bf16', 'int4', 'bf16_int4', 'mixed', or 'auto'"
    )


def resolve_width_codec(
    width: int,
    *,
    codec: LineCodec | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> LineCodec:
    """Resolve the primary (RS) ``LineCodec`` for one decode width from ``codec`` or ``SGLANG_AMD_MONO_INKLING2_INKLING2_ALLREDUCE``."""
    return resolve_width_allreduce(width, codec=codec, environ=environ)[0]


def resolve_allreduce_policy(
    widths: tuple[int, ...] | list[int],
    *,
    codec: LineCodec | str | None = None,
    config: Inkling2Config | None = None,
    two_shot: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> AllreducePolicy:
    """Resolve per-width ``(rs_codec, ag_codec, two_shot)`` and shared ``PeerGroup`` codecs."""
    rs_codecs: dict[int, LineCodec] = {}
    ag_codecs: dict[int, LineCodec] = {}
    two_shot_map: dict[int, bool] = {}
    for w in widths:
        wi = int(w)
        rs, ag, use_2s = resolve_width_allreduce(
            wi, codec=codec, config=config, two_shot=two_shot, environ=environ
        )
        rs_codecs[wi] = rs
        ag_codecs[wi] = ag
        two_shot_map[wi] = use_2s

    one_shot_rs = [rs_codecs[w] for w, is_2s in two_shot_map.items() if not is_2s]
    two_shot_rs = [rs_codecs[w] for w, is_2s in two_shot_map.items() if is_2s]
    two_shot_ag = [ag_codecs[w] for w, is_2s in two_shot_map.items() if is_2s]
    return AllreducePolicy(
        rs_codecs=rs_codecs,
        ag_codecs=ag_codecs,
        two_shot=two_shot_map,
        one_shot_peer_codec=max(
            one_shot_rs, key=lambda c: LINE_DWORDS[c], default=LineCodec.BF16
        ),
        two_shot_peer_rs_codec=max(
            two_shot_rs, key=lambda c: LINE_DWORDS[c], default=LineCodec.BF16
        ),
        two_shot_peer_ag_codec=max(
            two_shot_ag, key=lambda c: LINE_DWORDS[c], default=LineCodec.BF16
        ),
    )


def peer_layout_key(derived: Any) -> tuple:
    """Exact physical ``PeerGroup`` mailbox layout key for a checked ``DerivedTape``.

    Two widths may share one ``PeerGroup`` (and ``StepSession`` sequence) iff their
    total peer allocation and every peer buffer's byte offset, payload dword count
    (which determines the flag offset), line width, row byte stride, and per-step use
    schedule are identical. Sharing across mismatched layouts aliases one width's
    BF16 payload words onto another width's ready flags.
    """
    peers = getattr(derived, "peers", None) or {}
    return (
        int(derived.peer_bytes),
        tuple(
            (
                buf.name,
                int(ex.offset),
                int(buf.count),
                int(buf.line_dwords),
                bool(buf.lines),
                buf.dtype.value,
                int(buf.peer_row_bytes),
                int(ex.uses_per_step),
                bool(ex.layered),
                bool(ex.prologue_pushes),
            )
            for buf, ex in peers.items()
        ),
    )


class Inkling2MonoRunner:
    """``BuiltMonokernels`` implementation executing Inkling-2-Small decode steps in the monokernel."""

    def __init__(
        self,
        *,
        model: Any,
        config: Inkling2Config,
        rank: int,
        bound_weights: BoundWeights,
        sessions: dict[int, Any],
        stagers: dict[int, DecodeInputStager],
        peers: Any = None,
        peer_groups: tuple[Any, ...] | list[Any] | None = None,
        peers_by_width: dict[int, Any] | None = None,
        kv_page_tokens: int = 1,
        kv_table_width: int = 64,
        tokens_per_request: int = 1,
        aux_taps: tuple[int, ...] = (),
        bound_states: BoundStates | None = None,
        codecs_by_width: dict[int, LineCodec] | None = None,
        ag_codecs_by_width: dict[int, LineCodec] | None = None,
        two_shot_by_width: dict[int, bool] | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.rank = int(rank)
        self.bound_weights = bound_weights
        self.sessions = sessions
        self.stagers = stagers
        groups: list[Any] = []
        seen_ids: set[int] = set()
        for pg in peer_groups or ():
            if pg is not None and id(pg) not in seen_ids:
                seen_ids.add(id(pg))
                groups.append(pg)
        if peers is not None and id(peers) not in seen_ids:
            seen_ids.add(id(peers))
            groups.insert(0, peers)
        self.peer_groups: tuple[Any, ...] = tuple(groups)
        self.peers_by_width: dict[int, Any] = (
            dict(peers_by_width) if peers_by_width is not None else {}
        )
        self.kv_page_tokens = int(kv_page_tokens)
        self.kv_table_width = int(kv_table_width)
        self.tokens_per_request = int(tokens_per_request)
        self.aux_taps = tuple(aux_taps)
        self.bound_states = bound_states
        self.codecs_by_width: dict[int, LineCodec] = (
            dict(codecs_by_width) if codecs_by_width is not None else {}
        )
        self.ag_codecs_by_width: dict[int, LineCodec] = (
            dict(ag_codecs_by_width)
            if ag_codecs_by_width is not None
            else dict(self.codecs_by_width)
        )
        self.two_shot_by_width: dict[int, bool] = (
            dict(two_shot_by_width) if two_shot_by_width is not None else {}
        )
        self._state_sig: dict[tuple[StateKind, int], tuple] | None = (
            state_signature(bound_states.states) if bound_states is not None else None
        )
        self._captured_state_sig: dict[tuple[StateKind, int], tuple] | None = None
        self._kv_pool: Any = None
        self._widths = tuple(sorted(sessions))

    @property
    def peers(self) -> Any:
        return self.peer_groups[0] if self.peer_groups else None

    @peers.setter
    def peers(self, value: Any) -> None:
        self.peer_groups = (value,) if value is not None else ()

    @property
    def widths(self) -> tuple[int, ...]:
        return self._widths

    def _resolve_kv_pool(self, forward_batch: Any = None, kv_pool: Any = None) -> Any:
        if kv_pool is not None:
            return kv_pool
        if forward_batch is not None:
            pool = getattr(forward_batch, "token_to_kv_pool", None)
            if pool is not None:
                return pool
        if self._kv_pool is not None:
            return self._kv_pool
        try:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            return get_token_to_kv_pool()
        except (ImportError, AttributeError, AssertionError, RuntimeError):
            return None

    def _verify_kv_pool_stable(self, kv_pool: Any) -> None:
        if self._state_sig is None:
            raise RuntimeError(
                "Inkling2MonoRunner.before_replay called before KV/ShortConv pools were bound"
            )
        for i in range(self.config.num_layers):
            for kind, getter in (
                (StateKind.KV_K_CACHE, "get_key_buffer"),
                (StateKind.KV_V_CACHE, "get_value_buffer"),
            ):
                key = (kind, i)
                expected = self._state_sig.get(key)
                if expected is None:
                    continue
                buf = getattr(kv_pool, getter)(i)
                actual = (
                    buf.data_ptr(),
                    buf.dtype,
                    tuple(buf.shape),
                    tuple(buf.stride()),
                )
                if actual != expected:
                    raise RuntimeError(
                        f"Inkling2MonoRunner {kind.name}[{i}] pointer/layout changed after binding; "
                        "KV pools must remain at fixed addresses under HiCache/CUDA graph replay"
                    )
        f2s_expected = self._state_sig.get((StateKind.KV_FULL_TO_SWA, 0))
        if f2s_expected is not None:
            f2s = getattr(kv_pool, "full_to_swa_index_mapping", None)
            actual = (
                None
                if not isinstance(f2s, torch.Tensor)
                else (f2s.data_ptr(), f2s.dtype, tuple(f2s.shape), tuple(f2s.stride()))
            )
            if actual != f2s_expected:
                raise RuntimeError(
                    "Inkling2MonoRunner KV_FULL_TO_SWA pointer/layout changed after binding"
                )

    def _wait_for_hicache_loads(self, kv_pool: Any = None) -> None:
        """Wait for any pending HiCache layer KV loads when not inside CUDA graph capture."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        pool = self._resolve_kv_pool(kv_pool=kv_pool)
        if pool is None:
            return
        counter = getattr(pool, "layer_transfer_counter", None)
        if counter is None or getattr(counter, "consumer_index", -1) < 0:
            return
        try:
            from sglang.srt.model_executor.runner_backend_utils.hicache_graph_events import (
                wait_for_layer_loads,
            )
        except (ImportError, ModuleNotFoundError):
            for layer in range(counter.num_layers):
                counter.wait_until(layer)
            return
        wait_for_layer_loads(pool)

    def before_replay(self, kv_pool: Any = None) -> None:
        """Verify fixed-address pool stability and wait for pending HiCache layer loads before graph replay."""
        pool = self._resolve_kv_pool(kv_pool=kv_pool)
        if pool is not None:
            self._verify_kv_pool_stable(pool)
        elif self._state_sig is None:
            raise RuntimeError(
                "Inkling2MonoRunner.before_replay called before KV/ShortConv pools were bound"
            )
        self._wait_for_hicache_loads(pool)

    def _ensure_states_bound(self, forward_batch: Any, attn_backend: Any) -> None:
        """Bind (or verify unchanged pointers for) SGLang's KV cache and ShortConv state pools.

        SGLang's ``install_monokernel_forward`` runs before KV cache sizing, so pools are
        bound lazily on the first eager/warmup forward before CUDA graph capture. Inside
        stream capture, pool addresses are already pinned and no host work runs.
        """
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            if self._state_sig is None:
                raise RuntimeError(
                    "Inkling2MonoRunner entered CUDA graph capture before KV/ShortConv pools were bound"
                )
            cap_pool = self._resolve_kv_pool(forward_batch=forward_batch)
            if cap_pool is not None:
                self._verify_kv_pool_stable(cap_pool)
            self._captured_state_sig = self._state_sig
            return

        kv_pool = getattr(forward_batch, "token_to_kv_pool", None)
        if kv_pool is None:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            kv_pool = get_token_to_kv_pool()

        req_pool = _resolve_req_to_token_pool(forward_batch, attn_backend)
        allocator = getattr(forward_batch, "token_to_kv_pool_allocator", None)
        if allocator is None and attn_backend is not None:
            allocator = getattr(attn_backend, "token_to_kv_pool_allocator", None)

        is_verify = self.tokens_per_request > 1
        new_states = bind_states(
            kv_pool,
            attn_backend,
            self.config,
            bind_verify_windows=is_verify,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
        )
        new_sig = state_signature(new_states.states)
        if new_sig == self._state_sig:
            self._kv_pool = kv_pool
            return
        if self._captured_state_sig is not None and new_sig != self._captured_state_sig:
            raise RuntimeError(
                "Inkling2MonoRunner KV/ShortConv pool addresses changed after CUDA graph capture; "
                "pools must remain at fixed addresses"
            )
        if (
            self._state_sig is not None
            and getattr(kv_pool, "layer_transfer_counter", None) is not None
        ):
            raise RuntimeError(
                "Inkling2MonoRunner KV/ShortConv pool addresses changed under HiCache; "
                "pools must remain at fixed addresses"
            )

        if new_states.kv_page_tokens != self.kv_page_tokens:
            raise RuntimeError(
                f"Inkling2MonoRunner was compiled for kv_page_tokens={self.kv_page_tokens}, "
                f"but SGLang allocated kv_page_tokens={new_states.kv_page_tokens}"
            )
        sample_engine = getattr(next(iter(self.sessions.values())), "engine", None)
        if sample_engine is not None:
            expected_hnd = not sample_engine.kv_layout_nhd
            if self.config.local_kv_heads > 1 and new_states.kv_is_hnd != expected_hnd:
                raise RuntimeError(
                    f"Inkling2MonoRunner was compiled for kv_layout_nhd={sample_engine.kv_layout_nhd}, "
                    f"but SGLang allocated kv_is_hnd={new_states.kv_is_hnd} "
                    f"with local_kv_heads={self.config.local_kv_heads}"
                )
            if new_states.kv_hybrid_swa != sample_engine.kv_hybrid_swa:
                raise RuntimeError(
                    f"Inkling2MonoRunner was compiled for kv_hybrid_swa={sample_engine.kv_hybrid_swa}, "
                    f"but SGLang allocated kv_hybrid_swa={new_states.kv_hybrid_swa}"
                )
            if (
                sample_engine.kv_direct_req_to_token
                and (StateKind.KV_REQ_TO_TOKEN, 0) not in new_states.states
            ):
                raise RuntimeError(
                    "Inkling2MonoRunner requires StateKind.KV_REQ_TO_TOKEN when "
                    "kv_direct_req_to_token=True, but req_to_token_pool could not be bound"
                )
            if (
                sample_engine.kv_hybrid_swa
                and (StateKind.KV_FULL_TO_SWA, 0) not in new_states.states
            ):
                raise RuntimeError(
                    "Inkling2MonoRunner requires StateKind.KV_FULL_TO_SWA when "
                    "kv_hybrid_swa=True, but full_to_swa_index_mapping could not be bound"
                )
            expected_sc_dtype = (
                torch.float32
                if sample_engine.sconv_state_dtype is DType.F32
                else torch.bfloat16
            )
            if new_states.sconv_time_first != sample_engine.sconv_time_first:
                raise RuntimeError(
                    f"Inkling2MonoRunner was compiled for sconv_time_first={sample_engine.sconv_time_first}, "
                    f"but SGLang allocated sconv_time_first={new_states.sconv_time_first}"
                )
            if new_states.sconv_dtype != expected_sc_dtype:
                raise RuntimeError(
                    f"Inkling2MonoRunner was compiled for sconv_state_dtype={expected_sc_dtype}, "
                    f"but SGLang allocated {new_states.sconv_dtype}"
                )
            if new_states.sconv_slots > sample_engine.sconv_slots:
                raise RuntimeError(
                    f"SGLang allocated {new_states.sconv_slots} ShortConv slots exceeding compiled "
                    f"sconv_slots={sample_engine.sconv_slots}"
                )
            if is_verify:
                if new_states.sconv_window_q != self.tokens_per_request:
                    raise RuntimeError(
                        f"SGLang allocated sconv_window_q={new_states.sconv_window_q}, "
                        f"expected {self.tokens_per_request}"
                    )
                if new_states.sconv_window_dedup != sample_engine.sconv_window_dedup:
                    raise RuntimeError(
                        f"Inkling2MonoRunner was compiled for sconv_window_dedup={sample_engine.sconv_window_dedup}, "
                        f"but SGLang allocated sconv_window_dedup={new_states.sconv_window_dedup}"
                    )
                max_reqs = max(w // self.tokens_per_request for w in self.sessions)
                if new_states.sconv_window_reqs < max_reqs:
                    raise RuntimeError(
                        f"SGLang allocated sconv_window_reqs={new_states.sconv_window_reqs} < {max_reqs}"
                    )

        device = next(iter(self.sessions.values())).wtab.device
        tables = build_tables(
            self.bound_weights.weights, new_states.states, device=device
        )
        for session in self.sessions.values():
            session.bind(tables)
        self.bound_states = new_states
        self._state_sig = new_sig
        self._kv_pool = kv_pool

    def _fallback_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        return type(self.model).forward(
            self.model,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )

    @torch.no_grad()
    def forward(
        self,
        plan: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run one routed decode or DSpark TARGET_VERIFY step in the monokernel."""
        key = plan.key
        rows = int(key.rows)
        expected_mode = "target_verify" if self.tokens_per_request > 1 else "decode"
        if (
            key.forward_mode != expected_mode
            or int(key.tokens_per_request) != self.tokens_per_request
            or input_embeds is not None
            or rows not in self.sessions
            or (
                hasattr(forward_batch, "contains_mm_inputs")
                and forward_batch.contains_mm_inputs()
            )
        ):
            return self._fallback_forward(
                input_ids, positions, forward_batch, input_embeds=input_embeds, **kwargs
            )

        attn_backend = getattr(forward_batch, "attn_backend", None)
        if attn_backend is None:
            from sglang.srt.model_executor.forward_context import get_attn_backend

            attn_backend = get_attn_backend()

        self._ensure_states_bound(forward_batch, attn_backend)
        self._wait_for_hicache_loads(self._resolve_kv_pool(forward_batch=forward_batch))

        session = self.sessions[rows]
        stager = self.stagers[rows]
        stager.stage(
            session.buffers,
            input_ids,
            positions,
            forward_batch,
            attn_backend=attn_backend,
        )
        session.run()

        H = self.config.hidden_size
        live_rows = int(input_ids.shape[0])
        hidden = session.buffers["ink_final_hidden"][: live_rows * H].view(live_rows, H)

        aux_hidden_states = None
        if self.aux_taps:
            k_taps = len(self.aux_taps)
            packed = session.buffers["ink_aux_taps"][: live_rows * k_taps * H].view(
                live_rows, k_taps * H
            )
            ext_buf = getattr(forward_batch, "aux_hidden_states_buffer", None)
            if isinstance(ext_buf, torch.Tensor) and tuple(ext_buf.shape) == (
                live_rows,
                k_taps * H,
            ):
                ext_buf.copy_(packed)
                aux_hidden_states = ext_buf
            else:
                aux_hidden_states = packed

        llm = self.model.llm
        return llm.logits_processor(
            input_ids,
            hidden,
            llm.lm_head,
            forward_batch,
            aux_hidden_states=aux_hidden_states,
        )

    def reset(self) -> None:
        """Reset all per-layout ``StepSession`` sync/peer state and per-width device flag buffers."""
        reset_sync_ids: set[int] = set()
        zeroed_buf_ids: set[int] = set()
        for sess in self.sessions.values():
            step_sess = getattr(sess, "session", None)
            sync_t = getattr(step_sess, "sync", None)
            if sync_t is not None and id(sync_t) in reset_sync_ids:
                # Shared sync/PeerGroup already reset; zero any unshared private device flags once.
                zero_names = getattr(sess, "_RESET_ZERO_BUFFERS", ())
                bufs = getattr(sess, "bound_buffers", None) or getattr(
                    sess, "buffers", {}
                )
                for name in zero_names:
                    buf = bufs.get(name)
                    if buf is not None and id(buf) not in zeroed_buf_ids:
                        buf.zero_()
                        zeroed_buf_ids.add(id(buf))
            else:
                if sync_t is not None:
                    reset_sync_ids.add(id(sync_t))
                if hasattr(sess, "reset"):
                    sess.reset()
                bufs = getattr(sess, "bound_buffers", None) or getattr(
                    sess, "buffers", {}
                )
                for name in getattr(sess, "_RESET_ZERO_BUFFERS", ()):
                    buf = bufs.get(name)
                    if buf is not None:
                        zeroed_buf_ids.add(id(buf))

    def close(self) -> None:
        """Release all HIP IPC ``PeerGroup`` allocations cleanly."""
        for pg in self.peer_groups:
            pg.close()
        self.peer_groups = ()
        self.peers_by_width = {}


MAX_STEP_DEADLINE_S = 150.0


def _resolve_deadline_s(
    deadline_s: float, *, max_deadline_s: float = MAX_STEP_DEADLINE_S
) -> float:
    """Resolve whole-step peer wait deadline: at least half ``watchdog_timeout`` (capped at ``max_deadline_s``).

    SGLang caps ``ctx.deadline_s`` at 60 s, which is short for a single whole-step launch when
    a transient host/disk/HiCache stall delays one rank; matching ``glm53``'s first-launch rule
    uses up to half the server watchdog while still tripping well before the watchdog fires.
    """
    base = float(deadline_s)
    try:
        from sglang.srt.runtime_context import get_device

        watchdog = getattr(get_device(), "watchdog_timeout", None)
        if watchdog is not None and float(watchdog) > 0:
            return min(max(base, 0.5 * float(watchdog)), float(max_deadline_s))
    except (ImportError, AttributeError, AssertionError, RuntimeError):
        pass
    return base


def _parallel_compile_order(
    widths: tuple[int, ...] | list[int], rank: int, tp: int
) -> list[int]:
    """Order widths so each TP rank compiles its own slowest widths first, then loads peers' cached widths.

    Sorting largest-first and assigning waves in snake order pairs the smallest Wave-2
    widths with the ranks that finish Wave 1 earliest, minimizing wall-clock cold compile
    time and lock contention across ranks.
    """
    ordered = sorted(widths, reverse=True)
    world = max(1, int(tp))
    r = int(rank) % world
    own = [
        w
        for i, w in enumerate(ordered)
        if ((i % world) if ((i // world) % 2 == 0) else (world - 1 - (i % world))) == r
    ]
    own_set = set(own)
    return own + [w for w in reversed(ordered) if w not in own_set]


def build_inkling2_runner(
    model: Any,
    hf_config: Any,
    ctx: Any,
    *,
    codec: LineCodec | str | None = None,
) -> Inkling2MonoRunner:
    """``MonoSpec.build`` entry point for Inkling-2-Small on gfx950 (decode & DSpark q in {4, 6, 8} verify)."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel, get_spec, process_model_config

    from sgl_amd_mono.inkling2.gfx950 import runtime_core as rtm
    from sgl_amd_mono.inkling2.gfx950.models.inkling2.model import (
        compile_inkling2,
        inkling2_session,
        make_tape_spec,
    )
    from sgl_amd_mono.inkling2.gfx950.peer import PeerGroup

    parallel = get_parallel()
    tp = int(parallel.tp_size)
    ep = int(getattr(parallel, "moe_ep_size", tp))
    rank = int(parallel.tp_rank)
    device = model.llm.embed_tokens.weight.device

    mxfp8_start = infer_mxfp8_start_layer(model)
    config = extract_inkling2_config(
        hf_config, tp=tp, ep=ep, mxfp8_start_layer=mxfp8_start
    )
    bound_w = bind_weights(model, config, rank, copies=ctx.copies)

    spec_cfg = get_spec()
    spec_algo = getattr(spec_cfg, "speculative_algorithm", None)
    is_spec = spec_algo is not None
    mtp_cfg = getattr(hf_config, "mtp_config", None)
    if is_spec:
        algo_up = str(spec_algo).strip().upper()
        if algo_up not in SUPPORTED_SPEC_ALGORITHMS:
            raise ValueError(
                f"{SPEC_NAME}: unsupported speculative_algorithm={spec_algo!r}; "
                f"supported values: {sorted(SUPPORTED_SPEC_ALGORITHMS)}"
            )
        raw_q = getattr(spec_cfg, "speculative_num_draft_tokens", None)
        if raw_q is None and mtp_cfg is not None:
            raw_q = (
                mtp_cfg.get("block_size")
                if isinstance(mtp_cfg, dict)
                else getattr(mtp_cfg, "block_size", None)
            )
        q = 8 if raw_q is None else int(raw_q)
        if q not in SUPPORTED_VERIFY_Q:
            raise ValueError(
                f"{SPEC_NAME}: unsupported DSpark verify q={q}; supported values: {sorted(SUPPORTED_VERIFY_Q)}"
            )
    else:
        q = 1

    llm = getattr(model, "llm", model)
    aux_taps: tuple[int, ...] = ()
    if is_spec:
        capture_aux = bool(getattr(model, "capture_aux_hidden_states", False))
        raw_taps = getattr(llm, "layers_to_capture", None)
        has_explicit_taps = capture_aux or bool(raw_taps)
        if not raw_taps and mtp_cfg is not None:
            mtp_taps = (
                mtp_cfg.get("target_layer_ids")
                if isinstance(mtp_cfg, dict)
                else getattr(mtp_cfg, "target_layer_ids", None)
            )
            if mtp_taps is not None:
                raw_taps = mtp_taps
                has_explicit_taps = True
        if has_explicit_taps:
            tap_err = validate_dspark_taps(raw_taps, config.num_layers)
            if tap_err is not None:
                raise ValueError(f"{SPEC_NAME}: {tap_err}")
            aux_taps = tuple(int(t) for t in raw_taps)

    model_cfg = process_model_config()
    page_size = _resolve_page_size(model_cfg)
    use_hnd = (
        bool(envs.SGLANG_USE_HND_KVCACHE.get())
        if hasattr(envs, "SGLANG_USE_HND_KVCACHE")
        else False
    )
    kv_layout_nhd = not use_hnd
    kv_page_tokens = _default_kv_page_tokens(config, page_size, use_hnd)
    kv_direct_req_to_token = True
    kv_table_width = 1
    kv_hybrid_swa = _resolve_is_hybrid_swa(model_cfg, config)
    sconv_window_dedup = _resolve_sconv_window_dedup(model_cfg, hf_config)
    embed_offset_arg = _rank_invariant_embed_offset(bound_w, config, rank)

    # Upper bound on ShortConv slots (covers large MambaPool allocations without recompilation).
    sconv_slots = max(65536, max(ctx.widths) * 64)
    sconv_weight_dt = (
        DType.F32 if bound_w.sconv_weight_dtype == torch.float32 else DType.BF16
    )

    widths = tuple(
        sorted({int(w) for w in ctx.widths if int(w) in WIDTHS and int(w) % q == 0})
    )
    if not widths:
        raise ValueError(
            f"{SPEC_NAME}: no supported width for q={q} in ctx.widths={tuple(ctx.widths)}"
        )

    info = rtm.detect_device()
    grid = info.cu_count
    cu_lds_bytes = info.cu_lds_bytes

    engines = {
        w: Inkling2Engine(
            config=config,
            requests=w // q,
            q=q,
            rank=rank,
            kv_page_tokens=kv_page_tokens,
            kv_table_width=kv_table_width,
            kv_layout_nhd=kv_layout_nhd,
            kv_direct_req_to_token=kv_direct_req_to_token,
            kv_hybrid_swa=kv_hybrid_swa,
            sconv_slots=sconv_slots,
            sconv_state_dtype=DType.BF16,
            sconv_weight_dtype=sconv_weight_dt,
            sconv_time_first=True,
            sconv_track_enabled=(q == 1),
            sconv_window_dedup=sconv_window_dedup,
            sconv_window_reqs=w // q,
            sconv_slot_zero_guard=True,
            fp4_gate_up_interleave=bound_w.fp4_gate_up_interleave,
            fp8_gate_up_interleave=bound_w.fp8_gate_up_interleave,
            head_mode="none",
            aux_taps=aux_taps,
            aux_tap_packed=bool(aux_taps),
            aux_tap_final_normed=bool(aux_taps),
        )
        for w in widths
    }

    # Share ONE PeerGroup and ONE StepSession per exchange mode (1-shot <=32 vs 2-shot >=64):
    # peer_capacity_rows = max(mode_widths) fixes peer offsets & flags identically within each group
    # (9.04 MiB + 18.07 MiB = 27.11 MiB/rank at TP8 BF16), and shared_buffers pools device scratch across all widths.
    codec_spec = (
        codec
        if codec is not None
        else getattr(ctx, "allreduce", getattr(ctx, "codec", None))
    )
    two_shot_spec = getattr(ctx, "two_shot", None)
    policy = resolve_allreduce_policy(
        widths, codec=codec_spec, config=config, two_shot=two_shot_spec
    )
    one_shot_widths = [w for w in widths if not policy.two_shot[w]]
    two_shot_widths = [w for w in widths if policy.two_shot[w]]
    cap_by_mode = {
        False: max(one_shot_widths) if one_shot_widths else max(widths),
        True: max(two_shot_widths) if two_shot_widths else max(widths),
    }
    mode_args: dict[int, dict[str, Any]] = {}
    for w in widths:
        is_2s = policy.two_shot[w]
        p_rs, p_ag = policy.peer_codecs(is_2s)
        mode_args[w] = {
            "codec": policy.rs_codecs[w],
            "ag_codec": policy.ag_codecs[w],
            "two_shot": is_2s,
            "peer_capacity_rows": cap_by_mode[is_2s],
            "peer_codec": p_rs,
            "peer_ag_codec": p_ag,
        }

    specs_by_w = {
        w: make_tape_spec(
            engines[w],
            cu_lds_bytes=cu_lds_bytes,
            embed_vocab_local=bound_w.embed_vocab_local,
            embed_vocab_offset=embed_offset_arg,
            **mode_args[w],
        )[0]
        for w in widths
    }
    derived_by_w = {w: specs_by_w[w].check() for w in widths}
    peer_groups_by_key: dict[tuple, Any] = {}
    peers_by_width: dict[int, Any] = {}
    layout_key_by_w: dict[int, tuple] = {}
    if tp > 1:
        for w in widths:
            lkey = peer_layout_key(derived_by_w[w])
            layout_key_by_w[w] = lkey
            if lkey not in peer_groups_by_key:
                pg = PeerGroup(
                    max(1, int(derived_by_w[w].peer_bytes)),
                    rank,
                    tp,
                    group=parallel.tp_group.cpu_group,
                    device=device,
                )
                pg.reset()
                peer_groups_by_key[lkey] = pg
            peers_by_width[w] = peer_groups_by_key[lkey]

    shared_buffers: dict[str, torch.Tensor] | None = None
    # Every buffer carrying monotonic step-keyed tags must stay private per StepSession:
    # 1-shot (<=48) and 2-shot (>=64) sessions advance independent STEP_SEQUENCE counters.
    per_session_flag_names = ("ink_attn_flags", "moe_exp_ready", "ink_ar_fmb")
    if all(hasattr(spec, "buffers") for spec in specs_by_w.values()):
        max_elems: dict[str, tuple[DType, int]] = {}
        for spec in specs_by_w.values():
            for b in spec.buffers:
                if b.scope is Scope.PEER:
                    continue
                elems = b.elements(grid)
                prev = max_elems.get(b.name)
                if prev is not None and prev[0] != b.dtype:
                    raise ValueError(
                        f"shared buffer {b.name!r} has mismatched dtypes across widths: {prev[0]} vs {b.dtype}"
                    )
                if prev is None or elems > prev[1]:
                    max_elems[b.name] = (b.dtype, elems)
        shared_buffers = {
            name: torch.zeros(elems, dtype=rtm.TORCH_DTYPES[dtype], device=device)
            for name, (dtype, elems) in max_elems.items()
            if name not in per_session_flag_names
        }

    sessions: dict[int, Any] = {}
    stagers: dict[int, DecodeInputStager] = {}
    weight_tables = build_tables(bound_w.weights, {}, device=device)
    shared_steps: dict[tuple, Any] = {}
    session_buffers_by_key: dict[tuple, dict[str, torch.Tensor]] = {}
    timeout_s = _resolve_deadline_s(float(ctx.deadline_s))
    stop_on_timeout = bool(getattr(ctx, "stop_on_timeout", True))

    for w in widths:
        lkey = layout_key_by_w.get(w, ("tp1",))
        sess_kw: dict[str, Any] = {
            "grid": grid,
            "cu_lds_bytes": cu_lds_bytes,
            "device": device,
            "peers": peers_by_width.get(w),
            "shared_step": shared_steps.get(lkey),
            "rank": rank,
            "embed_vocab_local": bound_w.embed_vocab_local,
            "embed_vocab_offset": embed_offset_arg,
            "timeout_seconds": timeout_s,
            **mode_args[w],
        }
        if shared_buffers is not None:
            if lkey not in session_buffers_by_key:
                buf_pool = dict(shared_buffers)
                for fname in per_session_flag_names:
                    if fname in max_elems:
                        dt, elems = max_elems[fname]
                        buf_pool[fname] = torch.zeros(
                            elems, dtype=rtm.TORCH_DTYPES[dt], device=device
                        )
                session_buffers_by_key[lkey] = buf_pool
            sess_kw["shared_buffers"] = session_buffers_by_key[lkey]
        sess = inkling2_session(engines[w], **sess_kw)
        if lkey not in shared_steps:
            shared_steps[lkey] = sess.session
        sess.bind(weight_tables)
        sessions[w] = sess
        stagers[w] = DecodeInputStager(
            width=w,
            kv_page_tokens=kv_page_tokens,
            kv_table_width=kv_table_width,
            device=device,
            tokens_per_request=q,
            direct_req_to_token=kv_direct_req_to_token,
        )

    for w in _parallel_compile_order(widths, rank, tp):
        sessions[w].launch = compile_inkling2(
            engines[w],
            cu_lds_bytes=cu_lds_bytes,
            embed_vocab_local=bound_w.embed_vocab_local,
            embed_vocab_offset=embed_offset_arg,
            stop_on_timeout=stop_on_timeout,
            **mode_args[w],
        )
        if hasattr(sessions[w], "prepare"):
            sessions[w].prepare()

    return Inkling2MonoRunner(
        model=model,
        config=config,
        rank=rank,
        bound_weights=bound_w,
        sessions=sessions,
        stagers=stagers,
        peer_groups=tuple(peer_groups_by_key.values()),
        peers_by_width=peers_by_width,
        kv_page_tokens=kv_page_tokens,
        kv_table_width=kv_table_width,
        tokens_per_request=q,
        aux_taps=aux_taps,
        codecs_by_width=policy.rs_codecs,
        ag_codecs_by_width=policy.ag_codecs,
        two_shot_by_width=policy.two_shot,
    )


def make_spec(spec_mod: Any | None = None):
    """Build the SGLang ``MonoSpec`` for Inkling-2-Small using ``spec_mod`` (or imported SGLang spec)."""
    mod = _import_sglang_spec() if spec_mod is None else spec_mod
    if mod is None:
        return None
    api_version = getattr(mod, "MONOKERNEL_API_VERSION", 1)
    features = {mod.Feature.EXPERT_PARALLEL}
    for feat_name in ("SPECULATIVE_DECODING", "EPLB", "KV_OFFLOAD"):
        feat = getattr(mod.Feature, feat_name, None)
        if feat is not None:
            features.add(feat)
    return mod.MonoSpec(
        name=SPEC_NAME,
        devices={
            SUPPORTED_ISA: mod.DeviceLimits(
                widths=WIDTHS,
                tp_sizes=TP_SIZES,
                resident_blocks=RESIDENT_BLOCKS,
            )
        },
        features=frozenset(features),
        requires=mod.Requirements(
            dtypes=frozenset({"bfloat16"}),
            server_args={
                "kv_cache_dtype": frozenset({"auto", "bfloat16"}),
            },
        ),
        numerics=mod.Numerics(mod.NumericsKind.TOLERANCE, NUMERICS_BOUNDS),
        config_disable_reasons=config_disable_reasons,
        model_disable_reasons=model_disable_reasons,
        build=build_inkling2_runner,
        api_version=api_version,
    )


SPEC = make_spec()

__all__ = [
    "NUMERICS_BOUNDS",
    "SPEC",
    "SPEC_NAME",
    "TP_SIZES",
    "WIDTHS",
    "AllreducePolicy",
    "Inkling2MonoRunner",
    "build_inkling2_runner",
    "make_spec",
    "peer_layout_key",
    "resolve_allreduce_policy",
    "resolve_width_allreduce",
    "resolve_width_codec",
]
