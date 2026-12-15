# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Inkling-2-Small gfx950 monokernel spec."""

from types import SimpleNamespace

import pytest

import sgl_amd_mono
from sgl_amd_mono.inkling2 import gate
from sgl_amd_mono.inkling2 import spec as inkling2


def _load_registry():
    for mod_name in (
        "sglang.kernels.plugin_kernels.amd.spec",
        "sglang.srt.monokernels.spec",
    ):
        try:
            return __import__(mod_name, fromlist=["find_spec"])
        except Exception:
            continue
    return None


def _valid_text_config():
    return SimpleNamespace(
        hidden_size=4608,
        num_hidden_layers=48,
        n_layers_per_attn_res_block=6,
        local_layer_ids=[i for i in range(48) if (i + 1) % 6 != 0],
        num_attention_heads=48,
        num_key_value_heads=8,
        swa_num_attention_heads=48,
        swa_num_key_value_heads=8,
        head_dim=128,
        swa_head_dim=128,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=128000,
        sconv_kernel_size=4,
        n_routed_experts=384,
        n_shared_experts=0,
        num_experts_per_tok=8,
        intermediate_size=2304,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        rms_norm_eps=1e-6,
        vocab_size=200058,
        unpadded_vocab_size=200058,
        padded_vocab_size=201024,
        final_logit_softcapping=30.0,
        pre_norm_pre_affine=False,
        final_norm_pre_affine=False,
        use_value_norm_no_gamma=True,
        attn_res_normalize_values=True,
        use_embed_norm=True,
        use_sconv=True,
        q_bias=False,
        o_bias=False,
        use_gate_bias=True,
        gate_activation="sigmoid",
        loop_config=None,
    )


def test_plugin_registers_inkling2_spec():
    assert (
        sgl_amd_mono.SPECS[("Inkling2ForConditionalGeneration", None)]
        == "sgl_amd_mono.inkling2.spec:SPEC"
    )
    registry = _load_registry()
    if registry is None:
        pytest.skip("full sglang package not importable in this environment")
    sgl_amd_mono.register_specs()
    arch = ["Inkling2ForConditionalGeneration"]
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=arch, isa="gfx950"
    )
    assert found is inkling2.SPEC, why
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=arch, isa="gfx942"
    )
    assert found is None and "gfx942" in why


def test_inkling2_spec_metadata():
    assert inkling2.SPEC_NAME == "inkling2_gfx950"
    assert inkling2.WIDTHS == (1, 2, 4, 8, 16, 32)
    if _load_registry() is not None:
        assert inkling2.SPEC is not None
        assert inkling2.SPEC.name == "inkling2_gfx950"
        assert inkling2.SPEC.widths == (1, 2, 4, 8, 16, 32)


def test_inkling2_gate_accepts_tp8_ep8_and_refuses_invalid_config():
    hf_cfg = SimpleNamespace(
        text_config=_valid_text_config(),
        architectures=["Inkling2ForConditionalGeneration"],
    )
    valid_cfg = SimpleNamespace(
        tp_size=8,
        ep_size=8,
        moe_tp_size=1,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        quantization="quark",
        enable_deterministic_inference=False,
        speculative_algorithm=None,
        enable_eplb=False,
        ep_num_redundant_experts=0,
    )
    reasons = gate.config_disable_reasons(
        valid_cfg,
        hf_cfg,
        isa="gfx950",
        cu_count=256,
        environ={"ROCM_QUICK_REDUCE_QUANTIZATION": "NONE"},
        check_flydsl=False,
    )
    assert reasons == []

    bad_cfg = SimpleNamespace(**{**valid_cfg.__dict__, "ep_size": 1, "moe_tp_size": 8})
    bad = gate.config_disable_reasons(
        bad_cfg,
        hf_cfg,
        isa="gfx950",
        cu_count=256,
        environ={"ROCM_QUICK_REDUCE_QUANTIZATION": "NONE"},
        check_flydsl=False,
    )
    assert bad
