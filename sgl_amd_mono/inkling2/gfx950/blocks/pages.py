# SPDX-License-Identifier: Apache-2.0
"""Shared LDS page recipes.  The ``Page`` class stays in ``gfx950.spec``."""

from typing import NamedTuple

from ..runtime_core import CONTROL  # noqa: F401
from ..spec import DType, Page


class WaveScratch(NamedTuple):
    """The three runtime pages a block reduction uses."""

    sum: Page
    arg_val: Page
    arg_idx: Page


def wave_scratch_pages(waves: int) -> WaveScratch:
    return WaveScratch(
        Page("sum_scratch", DType.F32, waves),
        Page("arg_val", DType.F32, waves),
        Page("arg_idx", DType.I32, waves),
    )
