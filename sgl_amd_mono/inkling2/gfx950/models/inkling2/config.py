# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Small model geometry and parallelism configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Inkling2Config:
    """Architecture and sharding parameters for Inkling-2-Small (and mini test presets).

    Defaults match ``thinkingmachines/Inkling-2-Small`` (48L, H=4608, 5:1 SWA-1024/Global
    GQA 48Q/8KV d=128, RelBias d_rel=16 rel_extent=1024, W=4 static/dynamic ShortConv,
    8x6L normalized-V 1Q/3Q Block AttnRes, 384 routed experts top-8 I=2304 Situv2(4, 25),
    L0..39 MXFP4 + L40..47 MXFP8, untied vocab 201024 with softcap 30.0).
    """

    hidden_size: int = 4608
    num_layers: int = 48
    n_layers_per_attn_res_block: int = 6
    global_layer_period: int = 6

    # Attention (no RoPE; RelBias + L2Clip + global LogScale + sink + sigmoid gate)
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    qk_l2_clip_threshold: float = 16.0 * math.sqrt(2.0)
    rel_l2_clip_threshold: float = 8.0
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192

    # Width-4 ShortConv (attn_sconv, mlp_sconv, k_sconv, v_sconv)
    conv_kernel_size: int = 4
    sconv_kernel_size: int = 4

    # MoE (0 shared experts; EP8 = 48 experts/GPU at full size)
    num_experts: int = 384
    top_k: int = 8
    moe_intermediate_size: int = 2304
    routed_scaling_factor: float = 8.0
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    mxfp8_start_layer: int = 40
    """Layers ``[0, mxfp8_start_layer)`` use MXFP4; layers ``>= mxfp8_start_layer`` use MXFP8.
    Set ``0`` for All-MXFP8, or ``num_layers`` for All-MXFP4."""

    # Norms & vocabulary
    rms_norm_eps: float = 1e-6
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0

    # Parallelism grid (world = tp; EP x moe_tp == tp for MoE co-design with GrandMoE)
    tp: int = 8
    ep: int = 8
    moe_tp: int = 1

    def __post_init__(self) -> None:
        pos_ints = (
            "hidden_size",
            "num_layers",
            "n_layers_per_attn_res_block",
            "global_layer_period",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "sliding_window_size",
            "d_rel",
            "rel_extent",
            "log_scaling_n_floor",
            "conv_kernel_size",
            "sconv_kernel_size",
            "num_experts",
            "top_k",
            "moe_intermediate_size",
            "vocab_size",
            "unpadded_vocab_size",
            "tp",
            "ep",
            "moe_tp",
        )
        for name in pos_ints:
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.hidden_size % 128 != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be a multiple of 128"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.tp not in (1, 2, 4, 8):
            raise ValueError(f"tp must be in (1, 2, 4, 8), got {self.tp}")
        if self.ep * self.moe_tp != self.tp:
            raise ValueError(
                f"ep ({self.ep}) * moe_tp ({self.moe_tp}) must equal tp ({self.tp})"
            )
        if (
            self.num_attention_heads % self.tp != 0
            or self.num_key_value_heads % self.tp != 0
        ):
            raise ValueError(
                f"attention heads ({self.num_attention_heads}Q/{self.num_key_value_heads}KV) "
                f"must be divisible by tp ({self.tp})"
            )
        if self.num_experts % self.ep != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by ep ({self.ep})"
            )
        if self.moe_intermediate_size % self.moe_tp != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.moe_intermediate_size}) must be divisible by moe_tp ({self.moe_tp})"
            )
        if self.local_inter_dim % 32 != 0:
            raise ValueError(
                f"local_inter_dim ({self.local_inter_dim}) must be a multiple of 32"
            )
        if self.top_k > self.num_experts:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})"
            )
        if not 0 <= self.mxfp8_start_layer <= self.num_layers:
            raise ValueError(
                f"mxfp8_start_layer ({self.mxfp8_start_layer}) must be in [0, {self.num_layers}]"
            )
        if self.unpadded_vocab_size > self.vocab_size:
            raise ValueError("unpadded_vocab_size cannot exceed vocab_size")
        if self.conv_kernel_size != 4 or self.sconv_kernel_size != 4:
            raise ValueError(
                "Inkling-2 ShortConv kernels require conv_kernel_size == sconv_kernel_size == 4"
            )
        if self.max_attnres_sources > 9:
            raise ValueError(
                f"max_attnres_sources ({self.max_attnres_sources}) exceeds single-read limit 9"
            )
        for fname in (
            "qk_l2_clip_threshold",
            "rel_l2_clip_threshold",
            "log_scaling_alpha",
            "routed_scaling_factor",
            "mlp_gate_softcap",
            "mlp_up_softcap",
            "rms_norm_eps",
            "final_logit_softcapping",
        ):
            val = getattr(self, fname)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{fname} must be finite and positive, got {val!r}")

    @property
    def num_blocks(self) -> int:
        return math.ceil(self.num_layers / self.n_layers_per_attn_res_block)

    @property
    def max_attnres_sources(self) -> int:
        """Completed blocks + 1 running partial state."""
        return self.num_blocks + 1

    @property
    def local_q_heads(self) -> int:
        return self.num_attention_heads // self.tp

    @property
    def local_kv_heads(self) -> int:
        return self.num_key_value_heads // self.tp

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def local_experts(self) -> int:
        return self.num_experts // self.ep

    @property
    def local_inter_dim(self) -> int:
        return self.moe_intermediate_size // self.moe_tp

    @property
    def attn_scale(self) -> float:
        return self.head_dim**-0.5

    @property
    def attnres_scale(self) -> float:
        return self.hidden_size**-0.5

    def is_global(self, layer: int) -> bool:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of [0, {self.num_layers})")
        return (layer + 1) % self.global_layer_period == 0

    def is_block_boundary(self, layer: int) -> bool:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of [0, {self.num_layers})")
        return layer % self.n_layers_per_attn_res_block == 0

    def is_mxfp8_layer(self, layer: int) -> bool:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of [0, {self.num_layers})")
        return layer >= self.mxfp8_start_layer

    def attnres_pre_blocks(self, layer: int) -> int:
        """Number of completed blocks in ``block_states`` before layer ``layer`` attention.

        Because block boundaries commit between attention and MLP on ``layer % S == 0``,
        layer 0 sees 0 blocks, layers 1..S see 1 block, ..., layers (k-1)*S+1..k*S see k blocks.
        """
        return (
            layer + self.n_layers_per_attn_res_block - 1
        ) // self.n_layers_per_attn_res_block

    def attnres_post_blocks(self, layer: int) -> int:
        """Number of completed blocks in ``block_states`` before layer ``layer`` MLP."""
        return (layer // self.n_layers_per_attn_res_block) + 1

    def layer_types(self) -> tuple[str, ...]:
        return tuple(
            "full_attention" if self.is_global(i) else "hybrid_sliding"
            for i in range(self.num_layers)
        )

    def dspark_tap_layers(self) -> tuple[int, ...]:
        """DSpark target tap ordinals: global boundaries except the last replaced by final output (48)."""
        taps = list(
            range(
                self.global_layer_period - 1, self.num_layers, self.global_layer_period
            )
        )
        if taps:
            taps[-1] = self.num_layers
        else:
            taps = [self.num_layers]
        return tuple(taps)

    @classmethod
    def inkling2_small(
        cls,
        *,
        tp: int = 8,
        ep: int | None = None,
        moe_tp: int = 1,
        all_mxfp8: bool = False,
    ) -> Inkling2Config:
        ep_eff = tp // moe_tp if ep is None else ep
        return cls(
            tp=tp, ep=ep_eff, moe_tp=moe_tp, mxfp8_start_layer=0 if all_mxfp8 else 40
        )

    @classmethod
    def mini(
        cls,
        *,
        tp: int = 1,
        ep: int | None = None,
        moe_tp: int = 1,
        hidden_size: int = 512,
        num_layers: int = 6,
    ) -> Inkling2Config:
        """Fast 1-GPU/unit-test preset exercising local SWA, global GQA, block boundary, MXFP4, and MXFP8."""
        ep_eff = tp // moe_tp if ep is None else ep
        kv_heads = max(1, tp)
        q_heads = 6 * kv_heads
        return cls(
            hidden_size=hidden_size,
            num_layers=num_layers,
            n_layers_per_attn_res_block=3,
            global_layer_period=3,
            num_attention_heads=q_heads,
            num_key_value_heads=kv_heads,
            head_dim=128,
            sliding_window_size=64,
            d_rel=16,
            rel_extent=64,
            log_scaling_n_floor=32,
            num_experts=max(16, 4 * ep_eff),
            top_k=4,
            moe_intermediate_size=256 * moe_tp,
            mxfp8_start_layer=max(1, num_layers - 2),
            vocab_size=256 * tp,
            unpadded_vocab_size=250 * tp,
            tp=tp,
            ep=ep_eff,
            moe_tp=moe_tp,
        )


PRESETS = {
    "inkling2_small": Inkling2Config.inkling2_small,
    "inkling2_small_mxfp8": lambda **kw: Inkling2Config.inkling2_small(
        all_mxfp8=True, **kw
    ),
    "inkling2_mini": Inkling2Config.mini,
}
