# SPDX-License-Identifier: Apache-2.0
"""Zero-copy tensor extraction and pointer-table binding for SGLang Inkling-2-Small.

All loaded model weights, KV cache pools, and ShortConv state pools remain owned
by SGLang. This module NEVER copies or requantizes the 48-layer MXFP4/MXFP8 MoE
weights, attention projections, or embeddings:

* Packed ``attn.qkvr.weight`` rows follow SGLang's exact ``Inkling2Attention.split_sizes``
  order ``[Q, K, V, R, gate, sink (, optional pad)]`` and are sliced as contiguous
  zero-copy views sharing the same underlying storage.
* Block AttnRes queries bind ``attn_res.attn_queries``, ``mlp_queries``, and
  ``output_query`` directly (the UNSCALED FP32 parameters, NOT ``_scaled_queries``)
  because the monokernel's ``attnres.py`` applies ``H**-0.5`` internally.
* Global layers keep separate ``q_input_norm``, ``k_input_norm``, ``v_input_norm``
  vectors in SGLang; only these 8 tiny ``[3, H]`` BF16 norm tables (~221 KiB total)
  are stacked for ``WeightKind.INPUT_NORM``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from sgl_amd_mono.inkling2.gfx950.models.inkling2.config import Inkling2Config
from sgl_amd_mono.inkling2.gfx950.models.inkling2.engine import (
    PointerTables,
    StateKind,
    WeightKind,
    build_tables,
)

# SGLang symbols read by this module (pinned by sgl-amd-mono's test_contract.py).
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_req_to_token_pool",),
}


class LayoutError(ValueError):
    """A loaded SGLang tensor, KV pool, or ShortConv pool does not match the monokernel's layout."""


# SGLang ``SconvType`` enum values (sglang/srt/models/inkling_common/sconv.py)
SCONV_K_FULL = 0
SCONV_V_FULL = 1
SCONV_K_LOCAL = 2
SCONV_V_LOCAL = 3
SCONV_ATTN = 4
SCONV_MLP = 5


def text_config_of(hf_config: Any) -> Any:
    """Return ``hf_config.text_config`` when nested (``Inkling2MMConfig``), else ``hf_config``."""
    return getattr(hf_config, "text_config", None) or hf_config


def infer_global_layer_period(
    num_layers: int, local_layer_ids: list[int] | tuple[int, ...] | set[int]
) -> int:
    """Infer ``global_layer_period`` from ``local_layer_ids`` and verify periodic pattern.

    Inkling-2-Small places global attention layers at ``(layer + 1) % period == 0``
    (e.g. layers ``5, 11, 17, 23, 29, 35, 41, 47`` for 48L with ``period = 6``).
    """
    local_set = set(local_layer_ids)
    global_ids = [i for i in range(num_layers) if i not in local_set]
    if not global_ids:
        return num_layers + 1
    period = global_ids[0] + 1
    expected = [i for i in range(num_layers) if (i + 1) % period == 0]
    if global_ids != expected:
        raise LayoutError(
            f"Inkling2 global layer indices {global_ids} do not follow a uniform "
            f"period (expected {expected} for period={period})"
        )
    return period


def infer_mxfp8_start_layer(model: Any, num_layers: int | None = None) -> int:
    """Infer the first MXFP8 MoE layer index from loaded ``layer.mlp.experts.w13_weight``.

    Returns ``num_layers`` for All-MXFP4, ``0`` for All-MXFP8, and ``40`` for standard
    Inkling-2-Small (L0..39 MXFP4 + L40..47 MXFP8).
    """
    llm = getattr(model, "llm", model)
    layers = getattr(llm, "layers", None)
    if layers is None:
        raise LayoutError("model has no llm.layers")
    n = len(layers) if num_layers is None else num_layers
    first_fp8: int | None = None
    for i in range(n):
        experts = layers[i].mlp.experts
        aiter_state = getattr(experts, "aiter_moe", None)
        w13 = (
            getattr(aiter_state, "w13", None)
            if aiter_state is not None
            else getattr(experts, "w13_weight", None)
        )
        if w13 is None:
            raise LayoutError(f"layer {i}: experts missing w13 weight")
        is_fp8 = w13.dtype == torch.float8_e4m3fn
        if is_fp8:
            if first_fp8 is None:
                first_fp8 = i
        elif first_fp8 is not None:
            raise LayoutError(
                f"layer {i}: MXFP4 expert appears after MXFP8 layer {first_fp8}; "
                "the monokernel requires a contiguous [0, mxfp8_start_layer) MXFP4 prefix"
            )
    return n if first_fp8 is None else first_fp8


def extract_inkling2_config(
    hf_config: Any,
    tp: int,
    ep: int,
    *,
    mxfp8_start_layer: int | None = None,
) -> Inkling2Config:
    """Build a validated ``Inkling2Config`` from SGLang's ``Inkling2MMConfig`` / ``Inkling2ModelConfig``."""
    text = text_config_of(hf_config)
    if tp <= 0 or ep <= 0 or tp % ep != 0:
        raise LayoutError(f"ep ({ep}) must be a positive divisor of tp ({tp})")
    moe_tp = tp // ep
    num_layers = int(text.num_hidden_layers)
    local_ids = list(getattr(text, "local_layer_ids", []))
    period = infer_global_layer_period(num_layers, local_ids)

    vocab_padded = int(getattr(text, "padded_vocab_size", text.vocab_size))
    vocab_unpadded = int(
        getattr(text, "unpadded_vocab_size", getattr(text, "vocab_size", vocab_padded))
    )
    n_experts = int(getattr(text, "n_routed_experts", getattr(text, "num_experts", 0)))
    inter = int(
        getattr(text, "intermediate_size", getattr(text, "moe_intermediate_size", 0))
    )
    sconv_k = int(
        getattr(text, "sconv_kernel_size", getattr(text, "conv_kernel_size", 4))
    )
    log_n_floor = getattr(text, "log_scaling_n_floor", None)
    if log_n_floor is None:
        raise LayoutError(
            "config.log_scaling_n_floor is None or missing (disabled log-scaling is unsupported; "
            "Inkling-2 monokernel requires a positive integer log_scaling_n_floor)"
        )

    if mxfp8_start_layer is None:
        # Default Inkling-2-Small split (L0..39 MXFP4, L40..47 MXFP8); overridden from loaded model in bind_weights.
        mxfp8_start_layer = min(40, num_layers)

    try:
        return Inkling2Config(
            hidden_size=int(text.hidden_size),
            num_layers=num_layers,
            n_layers_per_attn_res_block=int(text.n_layers_per_attn_res_block),
            global_layer_period=period,
            num_attention_heads=int(text.num_attention_heads),
            num_key_value_heads=int(text.num_key_value_heads),
            head_dim=int(text.head_dim),
            sliding_window_size=int(text.sliding_window_size),
            d_rel=int(text.d_rel),
            rel_extent=int(text.rel_extent),
            qk_l2_clip_threshold=float(text.qk_l2_clip_threshold),
            rel_l2_clip_threshold=float(text.rel_l2_clip_threshold),
            log_scaling_alpha=float(text.log_scaling_alpha),
            log_scaling_n_floor=int(log_n_floor),
            conv_kernel_size=sconv_k,
            sconv_kernel_size=sconv_k,
            num_experts=n_experts,
            top_k=int(text.num_experts_per_tok),
            moe_intermediate_size=inter,
            routed_scaling_factor=float(
                getattr(
                    text, "route_scale", getattr(text, "routed_scaling_factor", 8.0)
                )
            ),
            mlp_gate_softcap=float(text.mlp_gate_softcap),
            mlp_up_softcap=float(text.mlp_up_softcap),
            mxfp8_start_layer=int(mxfp8_start_layer),
            rms_norm_eps=float(text.rms_norm_eps),
            vocab_size=vocab_padded,
            unpadded_vocab_size=vocab_unpadded,
            final_logit_softcapping=float(text.final_logit_softcapping),
            tp=tp,
            ep=ep,
            moe_tp=moe_tp,
        )
    except ValueError as exc:
        raise LayoutError(str(exc)) from exc


def _check_tensor(
    tensor: Any,
    shape: tuple[int, ...] | None = None,
    dtypes: torch.dtype | tuple[torch.dtype, ...] = torch.bfloat16,
    *,
    name: str,
    contiguous: bool = True,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise LayoutError(f"{name}: expected torch.Tensor, got {type(tensor).__name__}")
    allowed = dtypes if isinstance(dtypes, tuple) else (dtypes,)
    if tensor.dtype not in allowed:
        raise LayoutError(f"{name}: expected dtype in {allowed}, got {tensor.dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise LayoutError(
            f"{name}: expected shape {tuple(shape)}, got {tuple(tensor.shape)}"
        )
    if contiguous and not tensor.is_contiguous():
        raise LayoutError(f"{name}: tensor must be contiguous")
    return tensor


def _slice_qkvr_zero_copy(
    attn: Any, config: Inkling2Config, layer_idx: int
) -> dict[WeightKind, torch.Tensor]:
    """Slice SGLang's packed ``attn.kvqr.weight`` (or legacy ``attn.qkvr.weight``) into 6 contiguous zero-copy views.

    SGLang ``Inkling2Attention`` currently packs ``attn.kvqr`` in row order
    ``[K (Hkv*D), V (Hkv*D), Q (Hq*D), R (Hq*d_rel), gate (Hq*D), sink (Hq), optional pad]``;
    older builds packed ``attn.qkvr`` in ``[Q, K, V, R, gate, sink, optional pad]`` order.
    """
    H = config.hidden_size
    n_q = config.local_q_heads * config.head_dim
    n_kv = config.local_kv_heads * config.head_dim
    n_r = config.local_q_heads * config.d_rel
    n_sink = config.local_q_heads

    kvqr = getattr(attn, "kvqr", None)
    qkvr = getattr(attn, "qkvr", None)
    if kvqr is not None:
        proj_mod = kvqr
        proj_name = "kvqr"
        expected_splits = (n_kv, n_kv, n_q, n_r, n_q, n_sink)
        kinds = (
            WeightKind.ATTN_K,
            WeightKind.ATTN_V,
            WeightKind.ATTN_Q,
            WeightKind.ATTN_R,
            WeightKind.ATTN_GATE,
            WeightKind.ATTN_SINK,
        )
    elif qkvr is not None:
        proj_mod = qkvr
        proj_name = "qkvr"
        expected_splits = (n_q, n_kv, n_kv, n_r, n_q, n_sink)
        kinds = (
            WeightKind.ATTN_Q,
            WeightKind.ATTN_K,
            WeightKind.ATTN_V,
            WeightKind.ATTN_R,
            WeightKind.ATTN_GATE,
            WeightKind.ATTN_SINK,
        )
    else:
        raise LayoutError(f"layer {layer_idx}: attn.kvqr (or attn.qkvr) missing")

    total_active = sum(expected_splits)
    w = _check_tensor(
        proj_mod.weight,
        dtypes=torch.bfloat16,
        name=f"layer[{layer_idx}].attn.{proj_name}.weight",
    )
    if w.ndim != 2 or w.shape[1] != H or w.shape[0] < total_active:
        raise LayoutError(
            f"layer {layer_idx}: attn.{proj_name}.weight has shape {tuple(w.shape)}, "
            f"expected [>={total_active}, {H}]"
        )
    split_sizes = getattr(attn, "split_sizes", None)
    if split_sizes is not None and tuple(split_sizes[:6]) != expected_splits:
        raise LayoutError(
            f"layer {layer_idx}: attn.split_sizes[:6] {tuple(split_sizes[:6])} != expected {expected_splits}"
        )

    base_storage = w.untyped_storage().data_ptr()
    out: dict[WeightKind, torch.Tensor] = {}
    offset = 0
    for kind, rows in zip(kinds, expected_splits, strict=True):
        view = w[offset : offset + rows]
        if (
            not view.is_contiguous()
            or view.untyped_storage().data_ptr() != base_storage
        ):
            raise LayoutError(
                f"layer {layer_idx}: {proj_name} slice for {kind.name} is not a contiguous zero-copy view"
            )
        out[kind] = view
        offset += rows
    return out


def _bind_expert_weights(
    experts: Any,
    config: Inkling2Config,
    layer_idx: int,
    *,
    is_mxfp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-copy ``(w13, w13_scale, w2, w2_scale)`` from SGLang ``#55901`` AITER experts."""
    aiter_state = getattr(experts, "aiter_moe", None)
    if aiter_state is None:
        raise LayoutError(
            f"layer {layer_idx}: experts.aiter_moe is missing; the monokernel requires SGLang PR #55901 "
            "AITER preshuffled MXFP4/MXFP8 experts (raw NVFP4 or Triton/fake-quant experts are unsupported)"
        )

    w13 = getattr(aiter_state, "w13", None)
    w2 = getattr(aiter_state, "w2", None)
    w13_scale = getattr(aiter_state, "w13_scale", None)
    w2_scale = getattr(aiter_state, "w2_scale", None)
    for attr_name, tensor in (
        ("w13", w13),
        ("w2", w2),
        ("w13_scale", w13_scale),
        ("w2_scale", w2_scale),
    ):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
            raise LayoutError(
                f"layer {layer_idx}: experts.aiter_moe.{attr_name} must be a contiguous tensor"
            )

    if not getattr(w13, "is_shuffled", False) or not getattr(w2, "is_shuffled", False):
        raise LayoutError(
            f"layer {layer_idx}: experts.aiter_moe weights must carry is_shuffled=True from SGLang #55901"
        )

    E_loc = config.local_experts
    H = config.hidden_size
    I_loc = config.local_inter_dim
    k_div = 1 if is_mxfp8 else 2

    if tuple(w13.shape) != (E_loc, 2 * I_loc, H // k_div):
        raise LayoutError(
            f"layer {layer_idx}: w13 shape {tuple(w13.shape)} != expected {(E_loc, 2 * I_loc, H // k_div)}"
        )
    if tuple(w2.shape) != (E_loc, H, I_loc // k_div):
        raise LayoutError(
            f"layer {layer_idx}: w2 shape {tuple(w2.shape)} != expected {(E_loc, H, I_loc // k_div)}"
        )
    if w13_scale.element_size() != 1 or w2_scale.element_size() != 1:
        raise LayoutError(
            f"layer {layer_idx}: E8M0 expert scales must be 1-byte tensors"
        )
    if w13_scale.dtype == torch.float8_e4m3fn or w2_scale.dtype == torch.float8_e4m3fn:
        raise LayoutError(
            f"layer {layer_idx}: expert scales are float8_e4m3fn (un-converted NVFP4); "
            "SGLang PR #55901 e8m0_shuffle requantization is required"
        )
    # Zero-copy guarantee: aiter_moe views must alias the underlying parameter storage
    # (also required so SGLang #55903 swap-only EPLB in-place refits update the monokernel's wtab targets).
    if (
        hasattr(experts, "w13_weight")
        and w13.data_ptr() != experts.w13_weight.data_ptr()
    ):
        raise LayoutError(
            f"layer {layer_idx}: aiter_moe.w13 does not alias experts.w13_weight"
        )
    if hasattr(experts, "w2_weight") and w2.data_ptr() != experts.w2_weight.data_ptr():
        raise LayoutError(
            f"layer {layer_idx}: aiter_moe.w2 does not alias experts.w2_weight"
        )
    if (
        hasattr(experts, "w13_scale")
        and isinstance(experts.w13_scale, torch.Tensor)
        and w13_scale.data_ptr() != experts.w13_scale.data_ptr()
    ):
        raise LayoutError(
            f"layer {layer_idx}: aiter_moe.w13_scale does not alias experts.w13_scale"
        )
    if (
        hasattr(experts, "w2_scale")
        and isinstance(experts.w2_scale, torch.Tensor)
        and w2_scale.data_ptr() != experts.w2_scale.data_ptr()
    ):
        raise LayoutError(
            f"layer {layer_idx}: aiter_moe.w2_scale does not alias experts.w2_scale"
        )

    return w13, w13_scale, w2, w2_scale


@dataclass(frozen=True)
class BoundWeights:
    """Zero-copy weight tensor map plus metadata for ``Inkling2Engine`` / ``make_tape_spec``."""

    weights: dict[tuple[WeightKind, int], torch.Tensor]
    copies: dict[tuple[Any, ...], torch.Tensor]
    embed_vocab_local: int
    embed_vocab_offset: int
    mxfp8_start_layer: int
    fp4_gate_up_interleave: bool = False
    fp8_gate_up_interleave: bool = False
    mxfp8_gate_modes: tuple[str, ...] = ()
    sconv_weight_dtype: torch.dtype = torch.bfloat16


@dataclass(frozen=True)
class BoundStates:
    """Zero-copy KV cache and ShortConv state tensor map plus detected pool geometry."""

    states: dict[tuple[StateKind, int], torch.Tensor]
    kv_page_tokens: int
    kv_pool_pages: int
    kv_is_hnd: bool
    sconv_slots: int
    sconv_time_first: bool
    sconv_dtype: torch.dtype
    sconv_window_reqs: int = 0
    sconv_window_q: int = 0
    sconv_window_dedup: bool = True
    kv_hybrid_swa: bool = False
    req_to_token_row_width: int = 0


def bind_weights(
    model: Any,
    config: Inkling2Config,
    rank: int = 0,
    *,
    copies: dict[tuple[Any, ...], torch.Tensor] | None = None,
) -> BoundWeights:
    """Bind all loaded weights of SGLang's ``Inkling2ForConditionalGeneration`` zero-copy.

    Only the 8 global-layer ``(q, k, v)`` input RMSNorm vectors (~221 KiB total) are
    stacked into ``[3, H]`` BF16 tensors and recorded in ``copies``. Every attention,
    embedding, ShortConv, AttnRes, router, and MXFP4/MXFP8 MoE weight is bound by raw
    pointer without copying.
    """
    llm = getattr(model, "llm", model)
    if llm is None:
        raise LayoutError(
            "model.llm is None (encoder-only Inkling2 worker is unsupported)"
        )

    H = config.hidden_size
    Hq = config.local_q_heads
    Hkv = config.local_kv_heads
    D = config.head_dim
    d_rel = config.d_rel
    rel_extent = config.rel_extent

    weights: dict[tuple[WeightKind, int], torch.Tensor] = {}
    out_copies: dict[tuple[Any, ...], torch.Tensor] = {} if copies is None else copies

    # Prologue & epilogue weights
    embed_mod = llm.embed_tokens
    embed_w = _check_tensor(
        embed_mod.weight, dtypes=torch.bfloat16, name="llm.embed_tokens.weight"
    )
    if embed_w.ndim != 2 or embed_w.shape[1] != H:
        raise LayoutError(
            f"llm.embed_tokens.weight shape {tuple(embed_w.shape)} incompatible with H={H}"
        )
    embed_vocab_local = int(embed_w.shape[0])
    shard_indices = getattr(embed_mod, "shard_indices", None)
    if shard_indices is not None and hasattr(shard_indices, "org_vocab_start_index"):
        embed_vocab_offset = int(shard_indices.org_vocab_start_index)
    elif embed_vocab_local < config.vocab_size:
        embed_vocab_offset = rank * embed_vocab_local
    else:
        embed_vocab_offset = 0

    weights[(WeightKind.EMBED, 0)] = embed_w
    weights[(WeightKind.EMBED_NORM, 0)] = _check_tensor(
        llm.embed_norm.weight, (H,), torch.bfloat16, name="llm.embed_norm.weight"
    )
    # Unscaled FP32 output_query (the monokernel's attnres.py multiplies by H**-0.5 internally).
    attn_res = llm.attn_res
    weights[(WeightKind.FINAL_AR_QUERY, 0)] = _check_tensor(
        attn_res.output_query, (H,), torch.float32, name="llm.attn_res.output_query"
    )
    weights[(WeightKind.FINAL_NORM, 0)] = _check_tensor(
        llm.norm.weight, (H,), torch.bfloat16, name="llm.norm.weight"
    )
    lm_head_w = _check_tensor(
        llm.lm_head.weight, dtypes=torch.bfloat16, name="llm.lm_head.weight"
    )
    if lm_head_w.ndim != 2 or lm_head_w.shape[1] != H:
        raise LayoutError(
            f"llm.lm_head.weight shape {tuple(lm_head_w.shape)} incompatible with H={H}"
        )
    weights[(WeightKind.LM_HEAD, 0)] = lm_head_w

    layers = llm.layers
    if len(layers) != config.num_layers:
        raise LayoutError(
            f"llm.layers has {len(layers)} layers, expected {config.num_layers}"
        )
    if len(attn_res.attn_queries) != config.num_layers - 1:
        raise LayoutError(
            f"llm.attn_res.attn_queries has {len(attn_res.attn_queries)} entries, expected {config.num_layers - 1}"
        )
    if len(attn_res.mlp_queries) != config.num_layers:
        raise LayoutError(
            f"llm.attn_res.mlp_queries has {len(attn_res.mlp_queries)} entries, expected {config.num_layers}"
        )

    mxfp8_start = infer_mxfp8_start_layer(model, config.num_layers)
    fp4_interleave_vals: set[bool] = set()
    fp8_interleave_vals: set[bool] = set()
    mxfp8_gate_modes: set[str] = set()
    sconv_weight_dtype: torch.dtype | None = None

    for i in range(config.num_layers):
        layer = layers[i]
        is_global = config.is_global(i)
        is_mxfp8 = i >= mxfp8_start

        if bool(getattr(layer, "is_local", not is_global)) == is_global:
            raise LayoutError(
                f"layer {i}: is_local={getattr(layer, 'is_local', None)} disagrees with config"
            )

        # Block AttnRes queries (UNSCALED FP32 parameters, never _scaled_queries)
        if i > 0:
            q_shape = (3, H) if is_global else (H,)
            weights[(WeightKind.AR_PRE_QUERY, i)] = _check_tensor(
                attn_res.attn_queries[i - 1],
                q_shape,
                torch.float32,
                name=f"attn_res.attn_queries[{i - 1}]",
            )
        weights[(WeightKind.AR_POST_QUERY, i)] = _check_tensor(
            attn_res.mlp_queries[i],
            (H,),
            torch.float32,
            name=f"attn_res.mlp_queries[{i}]",
        )

        # Input RMSNorm(s)
        if is_global:
            q_n = _check_tensor(
                layer.q_input_norm.weight,
                (H,),
                torch.bfloat16,
                name=f"layer[{i}].q_input_norm.weight",
            )
            k_n = _check_tensor(
                layer.k_input_norm.weight,
                (H,),
                torch.bfloat16,
                name=f"layer[{i}].k_input_norm.weight",
            )
            v_n = _check_tensor(
                layer.v_input_norm.weight,
                (H,),
                torch.bfloat16,
                name=f"layer[{i}].v_input_norm.weight",
            )
            stacked = torch.stack((q_n, k_n, v_n), dim=0).contiguous()
            out_copies[("input_norm", i)] = stacked
            weights[(WeightKind.INPUT_NORM, i)] = stacked
        else:
            weights[(WeightKind.INPUT_NORM, i)] = _check_tensor(
                layer.attn_norm.weight,
                (H,),
                torch.bfloat16,
                name=f"layer[{i}].attn_norm.weight",
            )
        weights[(WeightKind.POST_ATTN_NORM, i)] = _check_tensor(
            layer.mlp_norm.weight,
            (H,),
            torch.bfloat16,
            name=f"layer[{i}].mlp_norm.weight",
        )

        # Attention projections (zero-copy slices from packed qkvr + wo_ud)
        attn = layer.attn
        for kind, view in _slice_qkvr_zero_copy(attn, config, i).items():
            weights[(kind, i)] = view
        weights[(WeightKind.ATTN_O, i)] = _check_tensor(
            attn.wo_ud.weight,
            (H, Hq * D),
            torch.bfloat16,
            name=f"layer[{i}].attn.wo_ud.weight",
        )

        # L2Clip scales and RelBias projection
        weights[(WeightKind.Q_CLIP_SCALE, i)] = _check_tensor(
            attn.q_l2_clip.scale,
            (Hq, D),
            torch.bfloat16,
            name=f"layer[{i}].attn.q_l2_clip.scale",
        )
        weights[(WeightKind.R_CLIP_SCALE, i)] = _check_tensor(
            attn.rel_l2_clip.scale,
            (Hq, d_rel),
            torch.bfloat16,
            name=f"layer[{i}].attn.rel_l2_clip.scale",
        )
        weights[(WeightKind.REL_BIAS_PROJ, i)] = _check_tensor(
            attn.rel_logits_proj.proj,
            (d_rel, rel_extent),
            torch.bfloat16,
            name=f"layer[{i}].attn.rel_logits_proj.proj",
        )

        # ShortConv weights (zero-copy views; SGLang stores BF16 or FP32)
        sconv_dtypes = (torch.bfloat16, torch.float32)
        kv_ch = Hkv * D
        if is_global:
            k_w = _check_tensor(
                attn.k_sconv.static_w,
                (4, kv_ch),
                sconv_dtypes,
                name=f"layer[{i}].attn.k_sconv.static_w",
            )
            v_w = _check_tensor(
                attn.v_sconv.static_w,
                (4, kv_ch),
                sconv_dtypes,
                name=f"layer[{i}].attn.v_sconv.static_w",
            )
            k_dp = _check_tensor(
                attn.k_sconv.weight_proj,
                (Hkv * 4, H),
                torch.bfloat16,
                name=f"layer[{i}].attn.k_sconv.weight_proj",
            )
            v_dp = _check_tensor(
                attn.v_sconv.weight_proj,
                (Hkv * 4, H),
                torch.bfloat16,
                name=f"layer[{i}].attn.v_sconv.weight_proj",
            )
            weights[(WeightKind.K_SCONV_W, i)] = k_w
            weights[(WeightKind.V_SCONV_W, i)] = v_w
            weights[(WeightKind.K_SCONV_DYN_PROJ, i)] = k_dp
            weights[(WeightKind.V_SCONV_DYN_PROJ, i)] = v_dp
        else:
            k_w = _check_tensor(
                attn.k_sconv.weight,
                (kv_ch, 1, 4),
                sconv_dtypes,
                name=f"layer[{i}].attn.k_sconv.weight",
            )
            v_w = _check_tensor(
                attn.v_sconv.weight,
                (kv_ch, 1, 4),
                sconv_dtypes,
                name=f"layer[{i}].attn.v_sconv.weight",
            )
            weights[(WeightKind.K_SCONV_W, i)] = k_w.view(kv_ch, 4)
            weights[(WeightKind.V_SCONV_W, i)] = v_w.view(kv_ch, 4)

        attn_sc = _check_tensor(
            layer.attn_sconv.weight,
            (H, 1, 4),
            sconv_dtypes,
            name=f"layer[{i}].attn_sconv.weight",
        )
        mlp_sc = _check_tensor(
            layer.mlp_sconv.weight,
            (H, 1, 4),
            sconv_dtypes,
            name=f"layer[{i}].mlp_sconv.weight",
        )
        weights[(WeightKind.ATTN_SCONV_W, i)] = attn_sc.view(H, 4)
        weights[(WeightKind.MLP_SCONV_W, i)] = mlp_sc.view(H, 4)
        for sc_kind, sc_tensor in (
            (WeightKind.K_SCONV_W, k_w),
            (WeightKind.V_SCONV_W, v_w),
            (WeightKind.ATTN_SCONV_W, attn_sc),
            (WeightKind.MLP_SCONV_W, mlp_sc),
        ):
            if sconv_weight_dtype is None:
                sconv_weight_dtype = sc_tensor.dtype
            elif sc_tensor.dtype != sconv_weight_dtype:
                raise LayoutError(
                    f"{sc_kind.name}[{i}]: mixed ShortConv weight dtypes "
                    f"{sc_tensor.dtype} vs {sconv_weight_dtype}"
                )

        # MoE router + #55901 AITER preshuffled experts (zero-copy!)
        gate = layer.mlp.gate
        weights[(WeightKind.MOE_GATE, i)] = _check_tensor(
            gate.weight,
            (config.num_experts, H),
            torch.bfloat16,
            name=f"layer[{i}].mlp.gate.weight",
        )
        weights[(WeightKind.MOE_BIAS, i)] = _check_tensor(
            gate.bias,
            (config.num_experts,),
            torch.float32,
            name=f"layer[{i}].mlp.gate.bias",
        )
        w13, w13_s, w2, w2_s = _bind_expert_weights(
            layer.mlp.experts, config, i, is_mxfp8=is_mxfp8
        )
        weights[(WeightKind.MOE_W13, i)] = w13
        weights[(WeightKind.MOE_W13_SCALE, i)] = w13_s
        weights[(WeightKind.MOE_W2, i)] = w2
        weights[(WeightKind.MOE_W2_SCALE, i)] = w2_s
        aiter_moe = layer.mlp.experts.aiter_moe
        gm = getattr(aiter_moe, "gate_mode", None)
        gm_str = str(gm).lower() if gm is not None else ""
        is_interleaved = (
            ("interleave" in gm_str)
            or bool(getattr(w13, "gate_up_interleave", False))
            or bool(getattr(w13, "aiter_shuffle_is_guinterleave", False))
        )
        if is_mxfp8:
            fp8_interleave_vals.add(is_interleaved)
            if gm is not None:
                mxfp8_gate_modes.add(str(gm))
        else:
            fp4_interleave_vals.add(is_interleaved)

    if len(fp4_interleave_vals) > 1:
        raise LayoutError(
            "mixed separated and interleaved MXFP4 w13 layouts across layers"
        )
    if len(fp8_interleave_vals) > 1:
        raise LayoutError(
            "mixed separated and interleaved MXFP8 w13 layouts across layers"
        )

    return BoundWeights(
        weights=weights,
        copies=out_copies,
        embed_vocab_local=embed_vocab_local,
        embed_vocab_offset=embed_vocab_offset,
        mxfp8_start_layer=mxfp8_start,
        fp4_gate_up_interleave=next(iter(fp4_interleave_vals), False),
        fp8_gate_up_interleave=next(iter(fp8_interleave_vals), False),
        mxfp8_gate_modes=tuple(sorted(mxfp8_gate_modes)),
        sconv_weight_dtype=sconv_weight_dtype or torch.bfloat16,
    )


def _lookup_sconv_state(
    sconv_source: Any, *, layer_id: int, stream: int
) -> torch.Tensor:
    """Resolve one ``(layer_id, SconvType stream)`` conv-state tensor from SGLang's backend or MambaPool."""
    if hasattr(sconv_source, "sconv_state"):
        return sconv_source.sconv_state(layer_id=layer_id, stream=stream)
    short_conv = getattr(sconv_source, "short_conv_backend", None)
    if short_conv is not None and hasattr(short_conv, "sconv_state"):
        return short_conv.sconv_state(layer_id=layer_id, stream=stream)
    mamba_cache = getattr(sconv_source, "mamba_cache", sconv_source)
    conv = getattr(mamba_cache, "conv", None)
    if conv is not None:
        return conv[stream][layer_id]
    raise LayoutError(
        "cannot locate ShortConv state pool on attention backend or mamba_pool"
    )


def _lookup_sconv_window(
    sconv_source: Any, *, layer_id: int, stream: int
) -> torch.Tensor | None:
    """Resolve one ``(layer_id, SconvType stream)`` TARGET_VERIFY rollback window tensor."""
    if hasattr(sconv_source, "sconv_intermediate_window"):
        return sconv_source.sconv_intermediate_window(layer_id=layer_id, stream=stream)
    short_conv = getattr(sconv_source, "short_conv_backend", None)
    if short_conv is not None and hasattr(short_conv, "sconv_intermediate_window"):
        return short_conv.sconv_intermediate_window(layer_id=layer_id, stream=stream)
    mamba_cache = getattr(sconv_source, "mamba_cache", sconv_source)
    win = getattr(mamba_cache, "intermediate_conv_window", None)
    if win is not None:
        return win[stream][layer_id]
    return None


def _resolve_req_to_token_pool_for_binding(
    req_to_token_pool: Any, sconv_source: Any
) -> Any:
    """Resolve SGLang's ``ReqToTokenPool`` from explicit arg, ``sconv_source``, or ``forward_context``."""
    if req_to_token_pool is not None:
        return req_to_token_pool
    if sconv_source is not None:
        cand = getattr(sconv_source, "req_to_token_pool", None)
        if cand is not None:
            return cand
    try:
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool

        return get_req_to_token_pool()
    except (ImportError, AssertionError, RuntimeError):
        return None


def bind_states(
    token_to_kv_pool: Any,
    sconv_source: Any,
    config: Inkling2Config,
    *,
    bind_verify_windows: bool = False,
    req_to_token_pool: Any = None,
    token_to_kv_pool_allocator: Any = None,
) -> BoundStates:
    """Bind SGLang's BF16 KV cache pool, optional ``req_to_token`` / SWA LUT, and ShortConv pool zero-copy."""
    H = config.hidden_size
    Hkv = config.local_kv_heads
    D = config.head_dim
    states: dict[tuple[StateKind, int], torch.Tensor] = {}

    allocator = (
        token_to_kv_pool_allocator
        if token_to_kv_pool_allocator is not None
        else getattr(sconv_source, "token_to_kv_pool_allocator", None)
    )
    if (
        getattr(token_to_kv_pool, "swa_req_ring_size", None) is not None
        or getattr(token_to_kv_pool, "request_window", None) is not None
        or getattr(token_to_kv_pool, "_swa_req_ring", False)
        or getattr(token_to_kv_pool, "swa_req_ring", False)
        or getattr(allocator, "_swa_req_ring", False)
        or getattr(allocator, "swa_req_ring", False)
    ):
        raise LayoutError(
            "SWAKVPool per-request ring mode (_swa_req_ring / swa_req_ring_size / request_window) "
            "is unsupported by the monokernel; use standard paged SWAKVPool with full_to_swa_index_mapping"
        )

    full_sub = getattr(token_to_kv_pool, "full_kv_pool", None)
    swa_sub = getattr(token_to_kv_pool, "swa_kv_pool", None)
    base_page_size = int(getattr(token_to_kv_pool, "page_size", 1) or 1)
    full_page_size = int(getattr(full_sub, "page_size", None) or base_page_size)
    swa_sub_ps = getattr(swa_sub, "page_size", None)
    if swa_sub_ps is None:
        swa_sub_ps = getattr(token_to_kv_pool, "swa_page_size", None)
    if swa_sub_ps is not None and int(swa_sub_ps) != full_page_size:
        raise LayoutError(
            f"SWAKVPool has mismatched sub-pool page sizes: swa_page_size={int(swa_sub_ps)} "
            f"!= full_page_size={full_page_size}"
        )
    pool_page_size = full_page_size

    kv_page_tokens: int | None = None
    kv_is_hnd = False
    full_pool_pages: int | None = None
    swa_pool_pages: int | None = None

    for i in range(config.num_layers):
        k_buf = token_to_kv_pool.get_key_buffer(i)
        v_buf = token_to_kv_pool.get_value_buffer(i)
        for tag, buf in (("K", k_buf), ("V", v_buf)):
            _check_tensor(buf, dtypes=torch.bfloat16, name=f"kv_pool.{tag}[{i}]")
        if k_buf.shape != v_buf.shape or k_buf.stride() != v_buf.stride():
            raise LayoutError(
                f"layer {i}: K/V cache buffers differ in shape or stride: {k_buf.shape} vs {v_buf.shape}"
            )

        if k_buf.ndim == 4:
            # HND paged layout: [num_pages, Hkv, page_size, D]
            pages, hkv_s, pt, hd = k_buf.shape
            if hkv_s != Hkv or hd != D:
                raise LayoutError(
                    f"layer {i}: HND KV cache shape {tuple(k_buf.shape)} does not match Hkv={Hkv}, D={D}"
                )
            layer_pt, layer_pages, layer_hnd = int(pt), int(pages), True
        elif k_buf.ndim == 3:
            # NHD token-slot layout: [total_slots, Hkv, D] — supported at ANY page_size and ANY Hkv.
            total_slots, hkv_s, hd = k_buf.shape
            if hkv_s != Hkv or hd != D:
                raise LayoutError(
                    f"layer {i}: NHD KV cache shape {tuple(k_buf.shape)} does not match Hkv={Hkv}, D={D}"
                )
            if pool_page_size > 1 and total_slots % pool_page_size != 0:
                raise LayoutError(
                    f"layer {i}: NHD KV cache slot count {total_slots} is not divisible by page_size={pool_page_size}"
                )
            layer_pt = pool_page_size
            layer_pages = int(total_slots // pool_page_size)
            layer_hnd = False
        else:
            raise LayoutError(
                f"layer {i}: unsupported KV cache ndim={k_buf.ndim} (shape {tuple(k_buf.shape)})"
            )

        if kv_page_tokens is None:
            kv_page_tokens, kv_is_hnd = layer_pt, layer_hnd
        elif (layer_pt, layer_hnd) != (kv_page_tokens, kv_is_hnd):
            raise LayoutError(
                f"layer {i}: KV cache page_tokens/layout changed across layers: "
                f"({layer_pt}, hnd={layer_hnd}) != ({kv_page_tokens}, hnd={kv_is_hnd})"
            )

        if config.is_global(i):
            if full_pool_pages is None:
                full_pool_pages = layer_pages
            elif layer_pages != full_pool_pages:
                raise LayoutError(
                    f"layer {i}: global KV cache page count changed across global layers: "
                    f"{layer_pages} != {full_pool_pages}"
                )
        else:
            if swa_pool_pages is None:
                swa_pool_pages = layer_pages
            elif layer_pages != swa_pool_pages:
                raise LayoutError(
                    f"layer {i}: local SWA KV cache page count changed across local layers: "
                    f"{layer_pages} != {swa_pool_pages}"
                )

        states[(StateKind.KV_K_CACHE, i)] = k_buf
        states[(StateKind.KV_V_CACHE, i)] = v_buf

    full_to_swa = getattr(token_to_kv_pool, "full_to_swa_index_mapping", None)
    layers_mapping = getattr(token_to_kv_pool, "layers_mapping", None)
    capacities_differ = (
        full_pool_pages is not None
        and swa_pool_pages is not None
        and swa_pool_pages != full_pool_pages
    )
    kv_hybrid_swa = (
        (swa_sub is not None)
        or (layers_mapping is not None)
        or (full_to_swa is not None)
        or capacities_differ
    )
    if kv_hybrid_swa:
        if full_to_swa is None:
            raise LayoutError(
                "Hybrid SWAKVPool requires a registered contiguous int64 full_to_swa_index_mapping "
                "(got None; split local/global KV capacities cannot be indexed without full->SWA LUT)"
            )
        _check_tensor(
            full_to_swa,
            dtypes=torch.int64,
            name="kv_pool.full_to_swa_index_mapping",
            contiguous=True,
        )
        if full_to_swa.ndim != 1 or full_to_swa.numel() == 0:
            raise LayoutError(
                f"kv_pool.full_to_swa_index_mapping must be non-empty 1D, got shape {tuple(full_to_swa.shape)}"
            )
        states[(StateKind.KV_FULL_TO_SWA, 0)] = full_to_swa

    kv_pool_pages = (
        full_pool_pages if full_pool_pages is not None else (swa_pool_pages or 0)
    )

    # Optional zero-copy ReqToTokenPool binding (for kv_direct_req_to_token=True)
    req_pool = _resolve_req_to_token_pool_for_binding(req_to_token_pool, sconv_source)
    req_to_token_row_width = 0
    if req_pool is not None:
        req_to_token = getattr(req_pool, "req_to_token", None)
        if req_to_token is None:
            if req_to_token_pool is not None:
                raise LayoutError("req_to_token_pool.req_to_token is missing")
        else:
            _check_tensor(
                req_to_token,
                dtypes=torch.int32,
                name="req_to_token_pool.req_to_token",
                contiguous=True,
            )
            if req_to_token.ndim != 2 or req_to_token.numel() == 0:
                raise LayoutError(
                    f"req_to_token_pool.req_to_token must be non-empty 2D, got shape {tuple(req_to_token.shape)}"
                )
            states[(StateKind.KV_REQ_TO_TOKEN, 0)] = req_to_token
            req_to_token_row_width = int(req_to_token.shape[1])

    # ShortConv states across all 4 streams per layer
    sconv_slots: int | None = None
    sconv_time_first: bool | None = None
    sconv_dtype: torch.dtype | None = None
    kv_ch = Hkv * D

    for i in range(config.num_layers):
        is_global = config.is_global(i)
        stream_specs = (
            (
                StateKind.K_SCONV_STATE,
                SCONV_K_FULL if is_global else SCONV_K_LOCAL,
                kv_ch,
            ),
            (
                StateKind.V_SCONV_STATE,
                SCONV_V_FULL if is_global else SCONV_V_LOCAL,
                kv_ch,
            ),
            (StateKind.ATTN_SCONV_STATE, SCONV_ATTN, H),
            (StateKind.MLP_SCONV_STATE, SCONV_MLP, H),
        )
        for kind, stream_id, channels in stream_specs:
            st = _lookup_sconv_state(sconv_source, layer_id=i, stream=stream_id)
            _check_tensor(
                st, dtypes=(torch.bfloat16, torch.float32), name=f"{kind.name}[{i}]"
            )
            if st.ndim != 3:
                raise LayoutError(
                    f"{kind.name}[{i}]: expected 3D conv state, got {tuple(st.shape)}"
                )
            slots_i = int(st.shape[0])
            if tuple(st.shape[1:]) == (3, channels):
                time_first = True  # SGLang MambaPool native [slots, W-1, D]
            elif tuple(st.shape[1:]) == (channels, 3):
                time_first = False  # channel-first [slots, D, W-1]
            else:
                raise LayoutError(
                    f"{kind.name}[{i}]: expected [slots, 3, {channels}] or [slots, {channels}, 3], "
                    f"got {tuple(st.shape)}"
                )
            if sconv_slots is None:
                sconv_slots, sconv_time_first, sconv_dtype = (
                    slots_i,
                    time_first,
                    st.dtype,
                )
            else:
                if slots_i != sconv_slots:
                    raise LayoutError(
                        f"{kind.name}[{i}]: slot count {slots_i} != {sconv_slots}"
                    )
                if time_first != sconv_time_first:
                    raise LayoutError(
                        f"{kind.name}[{i}]: mixed time-first and channel-first ShortConv layouts"
                    )
                if st.dtype != sconv_dtype:
                    raise LayoutError(
                        f"{kind.name}[{i}]: mixed ShortConv dtypes {st.dtype} vs {sconv_dtype}"
                    )
            states[(kind, i)] = st

    sconv_win_reqs = 0
    sconv_win_q = 0
    sconv_win_dedup = True
    if bind_verify_windows:
        win_reqs_seen: int | None = None
        win_q_seen: int | None = None
        win_dedup_seen: bool | None = None
        for i in range(config.num_layers):
            is_global = config.is_global(i)
            win_specs = (
                (
                    StateKind.K_SCONV_WINDOW,
                    SCONV_K_FULL if is_global else SCONV_K_LOCAL,
                    kv_ch,
                ),
                (
                    StateKind.V_SCONV_WINDOW,
                    SCONV_V_FULL if is_global else SCONV_V_LOCAL,
                    kv_ch,
                ),
                (StateKind.ATTN_SCONV_WINDOW, SCONV_ATTN, H),
                (StateKind.MLP_SCONV_WINDOW, SCONV_MLP, H),
            )
            for kind, stream_id, channels in win_specs:
                win = _lookup_sconv_window(sconv_source, layer_id=i, stream=stream_id)
                if win is None:
                    raise LayoutError(
                        f"{kind.name}[{i}]: sconv_intermediate_window is unavailable"
                    )
                _check_tensor(
                    win,
                    dtypes=(sconv_dtype or torch.bfloat16,),
                    name=f"{kind.name}[{i}]",
                    contiguous=False,
                )
                if win.ndim != 4 or tuple(win.shape[2:]) != (3, channels):
                    raise LayoutError(
                        f"{kind.name}[{i}]: expected [max_reqs, q, 3, {channels}], got {tuple(win.shape)}"
                    )
                reqs_i, q_i = int(win.shape[0]), int(win.shape[1])
                s0, s1, s2, s3 = win.stride()
                if s3 != 1 or s2 != channels:
                    raise LayoutError(
                        f"{kind.name}[{i}]: unsupported conv window inner strides {(s2, s3)} for channels={channels}"
                    )
                if s1 == channels and s0 == (q_i + 2) * channels:
                    dedup_i = True
                elif s1 == 3 * channels and s0 == q_i * 3 * channels:
                    dedup_i = False
                else:
                    raise LayoutError(
                        f"{kind.name}[{i}]: unsupported conv window strides {tuple(win.stride())} "
                        f"for shape {tuple(win.shape)}"
                    )
                if win_reqs_seen is None:
                    win_reqs_seen, win_q_seen, win_dedup_seen = reqs_i, q_i, dedup_i
                elif (reqs_i, q_i, dedup_i) != (
                    win_reqs_seen,
                    win_q_seen,
                    win_dedup_seen,
                ):
                    raise LayoutError(
                        f"{kind.name}[{i}]: inconsistent conv window geometry across layers/streams"
                    )
                states[(kind, i)] = win
        sconv_win_reqs = win_reqs_seen or 0
        sconv_win_q = win_q_seen or 0
        sconv_win_dedup = bool(win_dedup_seen)

    return BoundStates(
        states=states,
        kv_page_tokens=kv_page_tokens or 1,
        kv_pool_pages=kv_pool_pages or 0,
        kv_is_hnd=kv_is_hnd,
        sconv_slots=sconv_slots or 0,
        sconv_time_first=bool(sconv_time_first),
        sconv_dtype=sconv_dtype or torch.bfloat16,
        sconv_window_reqs=sconv_win_reqs,
        sconv_window_q=sconv_win_q,
        sconv_window_dedup=sconv_win_dedup,
        kv_hybrid_swa=kv_hybrid_swa,
        req_to_token_row_width=req_to_token_row_width,
    )


def state_signature(
    states: Mapping[tuple[StateKind, int], torch.Tensor],
) -> dict[tuple[StateKind, int], tuple]:
    """Snapshot data pointers, dtypes, shapes, and strides for zero-overhead pool rebind detection."""
    return {
        key: (
            tensor.data_ptr(),
            tensor.dtype,
            tuple(tensor.shape),
            tuple(tensor.stride()),
        )
        for key, tensor in states.items()
    }


def bind_model_tables(
    model: Any,
    model_runner: Any,
    config: Inkling2Config,
    rank: int = 0,
    *,
    device=None,
    copies: dict[tuple[Any, ...], torch.Tensor] | None = None,
) -> tuple[PointerTables, BoundWeights, BoundStates | None]:
    """Bind SGLang model weights (and KV/ShortConv pools when present) into monokernel ``PointerTables``.

    Zero copies for all model weights, KV cache tensors, and ShortConv state tensors.
    When ``model_runner`` is ``None`` or pools are not yet allocated (e.g., during
    ``MonoSpec.build`` before KV cache sizing), returns ``BoundStates = None`` with
    an empty state table to be populated lazily once pools are ready.
    """
    bound_w = bind_weights(model, config, rank, copies=copies)
    bound_s: BoundStates | None = None
    if model_runner is not None:
        kv_pool = getattr(model_runner, "token_to_kv_pool", None)
        sconv_src = (
            getattr(model_runner, "attn_backend", None)
            or getattr(model_runner, "mamba_pool", None)
            or getattr(model_runner, "state_pool", None)
        )
        if kv_pool is not None and sconv_src is not None:
            bound_s = bind_states(
                kv_pool,
                sconv_src,
                config,
                req_to_token_pool=getattr(model_runner, "req_to_token_pool", None),
                token_to_kv_pool_allocator=getattr(
                    model_runner, "token_to_kv_pool_allocator", None
                ),
            )

    tables = build_tables(
        bound_w.weights, bound_s.states if bound_s is not None else {}, device=device
    )
    return tables, bound_w, bound_s


__all__ = [
    "SCONV_ATTN",
    "SCONV_K_FULL",
    "SCONV_K_LOCAL",
    "SCONV_MLP",
    "SCONV_V_FULL",
    "SCONV_V_LOCAL",
    "BoundStates",
    "BoundWeights",
    "LayoutError",
    "bind_model_tables",
    "bind_states",
    "bind_weights",
    "extract_inkling2_config",
    "infer_global_layer_period",
    "infer_mxfp8_start_layer",
    "state_signature",
    "text_config_of",
]
