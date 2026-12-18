# SPDX-License-Identifier: Apache-2.0
"""Config and model eligibility gating for the SGLang Inkling-2-Small plugin.

Pure-Python checks matching SGLang's ``MonoSpec.config_disable_reasons`` and
``MonoSpec.model_disable_reasons`` contracts. Never requires a live GPU.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Mapping
from typing import Any

import torch

from .binding import (
    LayoutError,
    extract_inkling2_config,
    infer_mxfp8_start_layer,
    text_config_of,
)

SUPPORTED_ISA = "gfx950"
RESIDENT_BLOCKS = 256
SUPPORTED_TP_SIZES = (1, 2, 4, 8)
DEFAULT_WIDTHS = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
SUPPORTED_SPEC_ALGORITHMS = frozenset({"DSPARK"})
SUPPORTED_VERIFY_Q = frozenset({4, 6, 8})
SUPPORTED_KV_DTYPES = frozenset({"auto", "bfloat16", "bf16"})
SUPPORTED_DTYPES = frozenset({"auto", "bfloat16", "bf16"})
SAFE_QUICK_REDUCE_VALUES = frozenset({"", "none", "int4"})


def _norm_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.").lower()
    return str(value).strip().lower()


def _has_flydsl() -> bool:
    return importlib.util.find_spec("flydsl") is not None


def _mtp_field(hf_config: Any, key: str) -> Any:
    mtp_cfg = getattr(hf_config, "mtp_config", None)
    if mtp_cfg is None:
        return None
    return (
        mtp_cfg.get(key) if isinstance(mtp_cfg, dict) else getattr(mtp_cfg, key, None)
    )


def validate_dspark_taps(taps: Any, num_layers: int) -> str | None:
    """Validate DSpark target tap layer indices against the monokernel's Inkling2 contract.

    the monokernel captures aux taps at layers ``1..num_layers`` (visit ``0`` is never
    written by L0 embed), so valid taps are non-empty, sorted, unique, in
    ``[1, num_layers]``, and ending with ``num_layers`` (post-final-norm hidden state).
    Returns an error reason string when invalid, else ``None``.
    """
    try:
        vals = [int(t) for t in (taps or ())]
    except (TypeError, ValueError):
        return f"invalid DSpark layers_to_capture={taps!r}; expected sequence of integer layer indices"
    if not vals or vals != sorted(set(vals)) or vals[0] < 1 or vals[-1] != num_layers:
        return (
            f"invalid DSpark layers_to_capture={vals!r}; expected non-empty sorted unique "
            f"layer indices in [1, {num_layers}] ending with {num_layers} (visit 0 is unsupported)"
        )
    return None


def config_disable_reasons(
    cfg: Any,
    hf_config: Any,
    *,
    isa: str | None = None,
    cu_count: int | None = None,
    environ: Mapping[str, str] | None = None,
    check_flydsl: bool = True,
) -> list[str]:
    """Validate SGLang server configuration and Inkling-2 HF config before model load."""
    reasons: list[str] = []
    env = os.environ if environ is None else environ
    text = text_config_of(hf_config)

    if isa is not None and isa != SUPPORTED_ISA:
        reasons.append(f"Inkling-2 monokernel requires {SUPPORTED_ISA}, got {isa!r}")
    if cu_count is not None and cu_count < RESIDENT_BLOCKS:
        reasons.append(
            f"Inkling-2 monokernel requires at least {RESIDENT_BLOCKS} CUs, got {cu_count}"
        )

    # Parallelism: tp in (1, 2, 4, 8) and pure EP (ep_size == tp_size, moe_tp == 1)
    tp_size = getattr(cfg, "tp_size", 1) or 1
    ep_size = getattr(cfg, "ep_size", None)
    if ep_size is None:
        ep_size = 1
    if tp_size not in SUPPORTED_TP_SIZES:
        reasons.append(f"tp_size={tp_size} is not in supported {SUPPORTED_TP_SIZES}")
    if ep_size != tp_size:
        reasons.append(
            f"Inkling-2-Small requires pure expert parallelism with ep_size == tp_size "
            f"(moe_tp=1), got tp_size={tp_size}, ep_size={ep_size}"
        )
    moe_tp_size = getattr(cfg, "moe_tp_size", None)
    if moe_tp_size is not None and moe_tp_size != 1:
        reasons.append(
            f"moe_tp_size={moe_tp_size} is unsupported; Inkling-2 requires moe_tp=1 (ep_size == tp_size)"
        )

    # Dtype & KV cache dtype
    dtype = _norm_str(getattr(cfg, "dtype", "bfloat16"))
    if dtype and dtype not in SUPPORTED_DTYPES:
        reasons.append(
            f"dtype={dtype!r} is unsupported; Inkling-2 monokernel requires bfloat16"
        )

    kv_dtype = _norm_str(getattr(cfg, "kv_cache_dtype", "auto"))
    if kv_dtype and kv_dtype not in SUPPORTED_KV_DTYPES:
        reasons.append(
            f"kv_cache_dtype={kv_dtype!r} is unsupported; Inkling-2 monokernel currently supports BF16 KV cache only"
        )

    # Deterministic / on-policy mode: MXFP4/MXFP8 monokernel is TOLERANCE, not BITWISE
    if getattr(cfg, "enable_deterministic_inference", False):
        reasons.append(
            "--enable-deterministic-inference requires BITWISE numerics; Inkling-2 monokernel is TOLERANCE"
        )
    if getattr(cfg, "rl_on_policy_target", False):
        reasons.append(
            "--rl-on-policy-target requires BITWISE numerics; Inkling-2 monokernel is TOLERANCE"
        )

    # Quick-reduce quantization: ROCm images often export INT8 globally, which degrades Inkling-2 prefill/fallback.
    # monokernel decode uses PeerLines (lossless 1-shot/2-shot BF16 by default; optional int4 / bf16_int4 / auto via
    # SGLANG_AMD_MONO_INKLING2_INKLING2_ALLREDUCE), never ROCm QuickReduce on routed steps, so INT4 prefill is safe.
    qr = _norm_str(env.get("ROCM_QUICK_REDUCE_QUANTIZATION", ""))
    if qr not in SAFE_QUICK_REDUCE_VALUES:
        reasons.append(
            f"ROCM_QUICK_REDUCE_QUANTIZATION={env.get('ROCM_QUICK_REDUCE_QUANTIZATION')!r} uses unsupported "
            "all-reduce quantization; set ROCM_QUICK_REDUCE_QUANTIZATION=NONE or INT4 for Inkling-2-Small"
        )

    # KV offload: HiCache (enable_hierarchical_cache=True) is supported via wait_for_layer_loads;
    # other offload backends remain untested with the monokernel's fixed-address pools.
    for attr, flag in (
        ("enable_lmcache", "--enable-lmcache"),
        ("enable_flexkv", "--enable-flexkv"),
        (
            "disaggregation_decode_enable_offload_kvcache",
            "--disaggregation-decode-enable-offload-kvcache",
        ),
    ):
        if getattr(cfg, attr, False):
            reasons.append(
                f"{flag} is unsupported; Inkling-2 monokernel supports HiCache (--enable-hierarchical-cache) only for KV offload"
            )

    # Swap-only EPLB (SGLang #55903): moves experts and permutes gate.weight/bias in place at fixed addresses
    # with 1:1 physical=logical slots. Redundant experts or generic EPLB manager are unsupported.
    if getattr(cfg, "enable_eplb", False):
        redundant = getattr(cfg, "ep_num_redundant_experts", 0) or 0
        if redundant != 0:
            reasons.append(
                f"ep_num_redundant_experts={redundant} is unsupported with --enable-eplb; "
                "Inkling-2 monokernel supports swap-only EPLB (ep_num_redundant_experts=0)"
            )
        if ep_size < 2:
            reasons.append(
                f"--enable-eplb requires at least 2 EP ranks, got ep_size={ep_size}"
            )
        if not getattr(cfg, "eplb_by_model", False):
            reasons.append(
                "--enable-eplb requires Inkling-2's swap-only in-place placement (eplb_by_model=True); "
                "generic EPLB manager is unsupported"
            )

    # Scattered sconv is incompatible with Inkling-2's full-width ShortConv state contract
    if getattr(cfg, "enable_scattered_sconv", False):
        reasons.append(
            "enable_scattered_sconv is unsupported; Inkling-2 requires full-width ShortConv states"
        )

    # Speculative decoding: DSpark target_verify at q in {4, 6, 8} (covers reqs = 1, 2, 4, 8, 16, 32)
    spec_algo = getattr(cfg, "speculative_algorithm", None)
    if spec_algo is not None:
        algo_up = str(spec_algo).strip().upper()
        if algo_up not in SUPPORTED_SPEC_ALGORITHMS:
            reasons.append(
                f"speculative_algorithm={spec_algo!r} is unsupported; "
                f"Inkling-2 monokernel supports {sorted(SUPPORTED_SPEC_ALGORITHMS)}"
            )
        else:
            q_draft = getattr(cfg, "speculative_num_draft_tokens", None)
            if q_draft is None:
                q_draft = _mtp_field(hf_config, "block_size")
            if q_draft is not None and int(q_draft) not in SUPPORTED_VERIFY_Q:
                reasons.append(
                    f"speculative_num_draft_tokens={q_draft} is unsupported; "
                    f"Inkling-2 monokernel target_verify supports {sorted(SUPPORTED_VERIFY_Q)}"
                )
            raw_taps = _mtp_field(hf_config, "target_layer_ids")
            if raw_taps is not None:
                num_layers = int(getattr(text, "num_hidden_layers", 0))
                tap_err = validate_dspark_taps(raw_taps, num_layers)
                if tap_err is not None:
                    reasons.append(f"mtp_config.target_layer_ids: {tap_err}")

    # Non-loop Inkling-2-Small geometry checks
    if getattr(text, "loop_config", None) is not None:
        reasons.append(
            "looped Inkling-2 checkpoints (loop_config != None) are not yet supported by the monokernel"
        )
    archs = list(getattr(hf_config, "architectures", None) or ())
    if "Inkling2LoopForConditionalGeneration" in archs:
        reasons.append(
            "Inkling2LoopForConditionalGeneration (looped model) is not yet supported by the monokernel"
        )

    # Architecture invariants assumed by Inkling-2 monokernel kernels
    for attr, want in (
        ("pre_norm_pre_affine", False),
        ("final_norm_pre_affine", False),
        ("use_value_norm_no_gamma", True),
        ("attn_res_normalize_values", True),
        ("use_embed_norm", True),
        ("use_sconv", True),
        ("q_bias", False),
        ("o_bias", False),
        ("n_shared_experts", 0),
        ("use_gate_bias", True),
        ("gate_activation", "sigmoid"),
    ):
        val = getattr(text, attr, want)
        if val != want:
            reasons.append(
                f"config.{attr}={val!r} is unsupported; Inkling-2 monokernel requires {want!r}"
            )

    if getattr(text, "head_dim", 128) != 128:
        reasons.append(
            f"config.head_dim={getattr(text, 'head_dim', None)!r}; Inkling-2 monokernel requires 128"
        )
    if getattr(text, "d_rel", 16) != 16:
        reasons.append(
            f"config.d_rel={getattr(text, 'd_rel', None)!r}; Inkling-2 monokernel requires 16"
        )
    if getattr(text, "log_scaling_n_floor", None) is None:
        reasons.append(
            "config.log_scaling_n_floor is None or missing (disabled log-scaling is unsupported; "
            "Inkling-2 monokernel requires a positive integer log_scaling_n_floor)"
        )

    # SWA geometry must match global head geometry and rel_extent
    for swa_attr, global_attr in (
        ("swa_num_attention_heads", "num_attention_heads"),
        ("swa_num_key_value_heads", "num_key_value_heads"),
        ("swa_head_dim", "head_dim"),
    ):
        swa_val = getattr(text, swa_attr, None)
        glob_val = getattr(text, global_attr, None)
        if swa_val is not None and glob_val is not None and swa_val != glob_val:
            reasons.append(
                f"config.{swa_attr}={swa_val!r} != config.{global_attr}={glob_val!r}"
            )

    # Validate complete Inkling2Config geometry when tp/ep are valid
    if tp_size in SUPPORTED_TP_SIZES and ep_size == tp_size:
        try:
            extract_inkling2_config(hf_config, tp=tp_size, ep=ep_size)
        except (LayoutError, AttributeError, TypeError, ValueError) as exc:
            reasons.append(f"invalid Inkling2Config geometry: {exc}")

    if check_flydsl and not _has_flydsl():
        reasons.append("FlyDSL is not importable in this Python environment")

    return reasons


def expert_layout_reasons(
    experts: Any, layer_idx: int, *, expect_mxfp8: bool | None = None
) -> list[str]:
    """Verify one layer's ``Inkling2Experts`` is already in SGLang ``#55901`` AITER preshuffled MX layout."""
    reasons: list[str] = []
    aiter_state = getattr(experts, "aiter_moe", None)
    if aiter_state is None:
        w13_scale = getattr(experts, "w13_scale", None)
        w13_weight = getattr(experts, "w13_weight", None)
        if (
            isinstance(w13_scale, torch.Tensor)
            and w13_scale.dtype == torch.float8_e4m3fn
        ):
            reasons.append(
                f"layer {layer_idx}: un-converted NVFP4 experts (float8_e4m3fn scales, no experts.aiter_moe); "
                "the monokernel requires SGLang PR #55901 AITER MXFP4 (16, 16) + e8m0_shuffle load conversion "
                "(enable SGLANG_USE_AITER=1 on a build with SGLang #55901)"
            )
        elif (
            isinstance(w13_weight, torch.Tensor) and w13_weight.dtype == torch.bfloat16
        ):
            reasons.append(
                f"layer {layer_idx}: BF16/Triton experts (no experts.aiter_moe); "
                "the monokernel requires SGLang PR #55901 AITER preshuffled MXFP4/MXFP8 experts"
            )
        else:
            reasons.append(
                f"layer {layer_idx}: experts are not prepared with SGLang PR #55901 AITER layout "
                "(missing experts.aiter_moe); fake-quant/Triton/un-converted NVFP4 experts are unsupported"
            )
        return reasons

    w13 = getattr(aiter_state, "w13", None)
    w2 = getattr(aiter_state, "w2", None)
    w13_s = getattr(aiter_state, "w13_scale", None)
    w2_s = getattr(aiter_state, "w2_scale", None)
    for name, tensor in (
        ("w13", w13),
        ("w2", w2),
        ("w13_scale", w13_s),
        ("w2_scale", w2_s),
    ):
        if not isinstance(tensor, torch.Tensor):
            reasons.append(
                f"layer {layer_idx}: experts.aiter_moe.{name} is missing or not a tensor"
            )
        elif not tensor.is_contiguous():
            reasons.append(
                f"layer {layer_idx}: experts.aiter_moe.{name} is not contiguous"
            )
    if reasons:
        return reasons

    if not getattr(w13, "is_shuffled", False) or not getattr(w2, "is_shuffled", False):
        reasons.append(
            f"layer {layer_idx}: experts.aiter_moe weights are not marked is_shuffled=True "
            "(expected SGLang PR #55901 AITER (16, 16) preshuffle)"
        )
    if w13_s.dtype == torch.float8_e4m3fn or w2_s.dtype == torch.float8_e4m3fn:
        reasons.append(
            f"layer {layer_idx}: experts.aiter_moe scales are float8_e4m3fn (NVFP4) instead of "
            "SGLang PR #55901 e8m0_shuffle 1-byte E8M0 scales"
        )
    elif w13_s.element_size() != 1 or w2_s.element_size() != 1:
        reasons.append(
            f"layer {layer_idx}: experts.aiter_moe scales must be 1-byte E8M0 tensors"
        )

    is_fp8 = w13.dtype == torch.float8_e4m3fn
    if expect_mxfp8 is not None and is_fp8 != expect_mxfp8:
        kind = "MXFP8" if expect_mxfp8 else "MXFP4"
        reasons.append(
            f"layer {layer_idx}: expected {kind} expert weight, got dtype {w13.dtype}"
        )

    if not is_fp8 and w13.element_size() != 1:
        reasons.append(
            f"layer {layer_idx}: MXFP4 w13 must be packed 1-byte fp4x2/uint8, got {w13.dtype}"
        )
    if getattr(experts, "tp_size", 1) != 1:
        reasons.append(
            f"layer {layer_idx}: experts.tp_size={experts.tp_size} != 1 (the monokernel requires pure EP)"
        )
    return reasons


def model_disable_reasons(
    model: Any, hf_config: Any, copies: dict | None = None
) -> list[str]:
    """Validate a loaded SGLang ``Inkling2ForConditionalGeneration`` module before build."""
    del copies
    reasons: list[str] = []
    text = text_config_of(hf_config)

    if getattr(model, "encoder_only", False) or getattr(model, "llm", None) is None:
        return ["encoder-only Inkling-2 worker has no llm module"]

    llm = model.llm
    layers = getattr(llm, "layers", None)
    num_layers = int(getattr(text, "num_hidden_layers", 0))
    if layers is None or len(layers) != num_layers:
        reasons.append(
            f"llm.layers has {0 if layers is None else len(layers)} layers, expected {num_layers}"
        )
        return reasons

    if getattr(model, "capture_aux_hidden_states", False):
        tap_err = validate_dspark_taps(
            getattr(llm, "layers_to_capture", ()), num_layers
        )
        if tap_err is not None:
            reasons.append(tap_err)
    else:
        raw_taps = _mtp_field(hf_config, "target_layer_ids")
        if raw_taps is not None:
            tap_err = validate_dspark_taps(raw_taps, num_layers)
            if tap_err is not None:
                reasons.append(f"mtp_config.target_layer_ids: {tap_err}")

    # Check global weights (embed, embed_norm, attn_res, norm, lm_head)
    for attr_path, obj, expected_dtype in (
        (
            "llm.embed_tokens.weight",
            getattr(getattr(llm, "embed_tokens", None), "weight", None),
            torch.bfloat16,
        ),
        (
            "llm.embed_norm.weight",
            getattr(getattr(llm, "embed_norm", None), "weight", None),
            torch.bfloat16,
        ),
        (
            "llm.norm.weight",
            getattr(getattr(llm, "norm", None), "weight", None),
            torch.bfloat16,
        ),
        (
            "llm.lm_head.weight",
            getattr(getattr(llm, "lm_head", None), "weight", None),
            torch.bfloat16,
        ),
    ):
        if (
            not isinstance(obj, torch.Tensor)
            or obj.dtype != expected_dtype
            or not obj.is_contiguous()
        ):
            reasons.append(f"{attr_path} must be a contiguous {expected_dtype} tensor")

    attn_res = getattr(llm, "attn_res", None)
    if attn_res is None:
        reasons.append("llm.attn_res is missing")
    else:
        out_q = getattr(attn_res, "output_query", None)
        if (
            not isinstance(out_q, torch.Tensor)
            or out_q.dtype != torch.float32
            or not out_q.is_contiguous()
        ):
            reasons.append(
                "llm.attn_res.output_query must be a contiguous float32 tensor"
            )
        if len(getattr(attn_res, "attn_queries", ())) != num_layers - 1:
            reasons.append("llm.attn_res.attn_queries length mismatch")
        if len(getattr(attn_res, "mlp_queries", ())) != num_layers:
            reasons.append("llm.attn_res.mlp_queries length mismatch")

    # Infer TP/EP from layer 0
    layer0 = layers[0]
    tp = int(getattr(layer0.attn, "tp_size", 1))
    ep = int(getattr(layer0.mlp.experts, "ep_size", 1))
    if tp not in SUPPORTED_TP_SIZES:
        reasons.append(f"loaded layer0.attn.tp_size={tp} not in {SUPPORTED_TP_SIZES}")
    if ep != tp:
        reasons.append(f"loaded layer0 ep_size={ep} != tp_size={tp}; pure EP required")

    try:
        mxfp8_start = infer_mxfp8_start_layer(model, num_layers)
    except LayoutError as exc:
        reasons.append(str(exc))
        mxfp8_start = num_layers

    # Per-layer checks (packed qkvr, wo_ud, clips, rel_bias, ShortConv, #55901 AITER experts)
    for i, layer in enumerate(layers):
        attn = getattr(layer, "attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is None or mlp is None:
            reasons.append(f"layer {i}: missing attn or mlp submodule")
            continue
        proj = getattr(attn, "kvqr", None)
        proj_name = "kvqr"
        if proj is None:
            proj = getattr(attn, "qkvr", None)
            proj_name = "qkvr"
        if getattr(proj, "bias", None) is not None:
            reasons.append(f"layer {i}: attn.{proj_name}.bias is unsupported")
        if getattr(getattr(attn, "wo_ud", None), "bias", None) is not None:
            reasons.append(f"layer {i}: attn.wo_ud.bias is unsupported")
        if getattr(proj, "weight", None) is None:
            reasons.append(
                f"layer {i}: attn.kvqr.weight (or attn.qkvr.weight) is missing"
            )
        if getattr(getattr(attn, "wo_ud", None), "weight", None) is None:
            reasons.append(f"layer {i}: attn.wo_ud.weight is missing")
        if getattr(getattr(attn, "q_l2_clip", None), "scale", None) is None:
            reasons.append(f"layer {i}: attn.q_l2_clip.scale is missing")
        if getattr(getattr(attn, "rel_l2_clip", None), "scale", None) is None:
            reasons.append(f"layer {i}: attn.rel_l2_clip.scale is missing")
        if getattr(getattr(attn, "rel_logits_proj", None), "proj", None) is None:
            reasons.append(f"layer {i}: attn.rel_logits_proj.proj is missing")
        if getattr(getattr(mlp, "gate", None), "bias", None) is None:
            reasons.append(f"layer {i}: mlp.gate.bias is missing")
        reasons.extend(
            expert_layout_reasons(mlp.experts, i, expect_mxfp8=i >= mxfp8_start)
        )
        if len(reasons) >= 16:
            reasons.append("... (truncated additional per-layer refusal reasons)")
            break

    return reasons


__all__ = [
    "DEFAULT_WIDTHS",
    "RESIDENT_BLOCKS",
    "SAFE_QUICK_REDUCE_VALUES",
    "SUPPORTED_DTYPES",
    "SUPPORTED_ISA",
    "SUPPORTED_KV_DTYPES",
    "SUPPORTED_SPEC_ALGORITHMS",
    "SUPPORTED_TP_SIZES",
    "SUPPORTED_VERIFY_Q",
    "config_disable_reasons",
    "expert_layout_reasons",
    "model_disable_reasons",
    "validate_dspark_taps",
]
