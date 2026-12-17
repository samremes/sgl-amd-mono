# SPDX-License-Identifier: Apache-2.0
"""Lightweight weight storage format descriptors (zero PyTorch / FlyDSL dependency).

A ``Format`` says how one weight matrix is stored: the element type, which
elements share a scale (``block`` rows x columns, ``None`` for one scale per
tensor) and the scale's type.  Host-side ``quantize`` / ``dequantize`` helpers
live in ``gfx950.formats``, which re-exports everything defined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_EMAX = 2
E8M0_ONE = 0x7F


class Element(str, Enum):
    """A stored weight or scale type."""

    BF16 = "bf16"
    """As an element, the value itself; as a scale, dequantized value = element * scale."""
    FP8_E4M3 = "fp8_e4m3"
    """OCP."""
    FP4_E2M1 = "fp4_e2m1"
    """OCP, two per byte in row-major order with the even column in the low nibble, so the
    last dimension is ``cols / 2`` bytes."""
    E8M0 = "e8m0"
    """A uint8 scale of 2 ** (byte - 127)."""
    FP32 = "fp32"
    """An fp32 scale (per-output-channel PTPC FP8)."""


class Layout(str, Enum):
    ROWS = "rows"
    """Row-major ``[rows, cols]``."""
    SHUFFLE_16X16 = "shuffle_16x16"
    """The 16x16 preshuffle that AITER's fused MoE consumes (``shuffle_weight(layout=(16, 16))``).  For fp8 the
    scales are not reordered.  For MXFP4 the packed bytes are shuffled the same way and the E8M0 scales take
    AITER's ``e8m0_shuffle`` layout (``shuffle_scale_e8m0``)."""
    ROWS_SCALE_T = "rows_scale_t"
    """Row-major data with the block scales stored transposed, ``[..., cols / 32, rows]``: the scale of row ``r``,
    group ``g`` is at ``g * rows + r``.  MXFP4 only.  vLLM keeps an online-MXFP4 linear this way when it does not
    shuffle it for AITER's ASM GEMM (``weight_scale.T.contiguous()``, AITER's Triton FP4 GEMM layout)."""


@dataclass(frozen=True)
class Format:
    name: str
    element: Element
    """``BF16``, ``FP8_E4M3`` or ``FP4_E2M1``."""
    block: tuple[int, int] | None = None
    """Rows x columns sharing one scale; ``None`` with a scale is one per tensor."""
    scale: Element | None = None
    """``BF16`` or ``E8M0``."""
    layout: Layout = Layout.ROWS

    def __post_init__(self):
        if not isinstance(self.element, Element) or not isinstance(self.layout, Layout):
            raise TypeError(
                f"{self.name}: element must be an Element and layout a Layout"
            )
        if self.scale is not None and not isinstance(self.scale, Element):
            raise TypeError(f"{self.name}: scale must be an Element")
        if self.layout is not Layout.ROWS:
            mxfp4 = (
                self.element is Element.FP4_E2M1
                and self.block == (1, 32)
                and self.scale is Element.E8M0
            )
            if self.layout is Layout.ROWS_SCALE_T and not mxfp4:
                raise ValueError(
                    f"{self.name}: layout {self.layout.value} is defined for MXFP4 only"
                )
            if self.element is not Element.FP8_E4M3 and not mxfp4:
                raise ValueError(
                    f"{self.name}: layout {self.layout.value} is defined for fp8_e4m3 and MXFP4 only"
                )

    @property
    def scaled(self) -> bool:
        return self.scale is not None

    @property
    def per_channel(self) -> bool:
        """One scale per output row (``block == (1, 0)``, whole row shares a scale)."""

        return self.block == (1, 0)


BF16 = Format("bf16", Element.BF16)
FP8_BLOCK128 = Format("fp8_block128", Element.FP8_E4M3, (128, 128), Element.BF16)
FP8_BLOCK128_SHUFFLED = Format(
    "fp8_block128_shuffle16",
    Element.FP8_E4M3,
    (128, 128),
    Element.BF16,
    layout=Layout.SHUFFLE_16X16,
)
FP8_TENSOR = Format("fp8_tensor", Element.FP8_E4M3, None, Element.BF16)
FP8_CHANNEL = Format("fp8_channel", Element.FP8_E4M3, (1, 0), Element.FP32)
"""Row-major E4M3 weights with one fp32 scale per output row (PTPC FP8)."""
FP8_CHANNEL_SHUFFLED = Format(
    "fp8_channel_shuffle16",
    Element.FP8_E4M3,
    (1, 0),
    Element.FP32,
    layout=Layout.SHUFFLE_16X16,
)
"""16x16 AITER-preshuffled E4M3 weights with one fp32 scale per output row (vLLM PTPC FP8 on ROCm)."""
FP8_BLOCK32_E8M0 = Format("fp8_block32_e8m0", Element.FP8_E4M3, (32, 32), Element.E8M0)
"""DeepSeek-V4's dense weights (``weight_block_size [32, 32]``, ``scale_fmt ue8m0``): the scale of a block is the
smallest power of two that keeps its amax within the e4m3 range."""
MXFP4 = Format("mxfp4", Element.FP4_E2M1, (1, 32), Element.E8M0)
"""The checkpoint layout: row-major packed bytes, one scale byte per 32 columns of a row."""
MXFP4_SHUFFLED = Format(
    "mxfp4_shuffle16",
    Element.FP4_E2M1,
    (1, 32),
    Element.E8M0,
    layout=Layout.SHUFFLE_16X16,
)
"""The layout the fused MoE keeps resident and the decode kernels read: the packed bytes in AITER's 16x16 tile
order and the scales in its ``e8m0_shuffle`` order."""
MXFP4_SCALE_T = Format(
    "mxfp4_scale_t", Element.FP4_E2M1, (1, 32), Element.E8M0, layout=Layout.ROWS_SCALE_T
)
"""vLLM's unshuffled online-MXFP4 linear: row-major packed bytes, scales ``[cols / 32, rows]``."""


def scale_groups(cols: int) -> int:
    """Scale bytes a row of a shuffled MXFP4 matrix stores for ``cols`` logical columns: one per 32, in whole
    tiles of 8 (the pad is the E8M0 code of 1.0)."""

    return -(-(cols // 32) // 8) * 8


def scale_shape(fmt: Format, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Scale tensor shape for a ``[..., rows, cols]`` weight."""

    if fmt.block is None:
        return (1,)
    rows, cols = shape[-2:]
    if fmt.per_channel:
        return (*shape[:-2], rows, 1)
    br, bc = fmt.block
    if rows % br or cols % bc:
        raise ValueError(
            f"{fmt.name}: shape {shape} is not a multiple of block {fmt.block}"
        )
    if fmt.element is Element.FP4_E2M1 and fmt.layout is Layout.SHUFFLE_16X16:
        return (*shape[:-2], rows, scale_groups(cols))
    if fmt.layout is Layout.ROWS_SCALE_T:
        return (*shape[:-2], cols // bc, rows // br)
    return (*shape[:-2], rows // br, cols // bc)
