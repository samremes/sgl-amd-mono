# SPDX-License-Identifier: Apache-2.0
"""Graph-safe (zero host sync) per-step input staging for Inkling-2 monokernel-Small on SGLang.

Stages SGLang's ``ForwardBatch`` decode tensors into the fixed-address device buffers
owned by an ``Inkling2Session``:

* ``input_ids``: ``[width]`` int32 (padded rows set to ``0``)
* ``ink_positions``: ``[width]`` int32 (padded rows set to ``-1``)
* ``ink_kv_table``: ``[width, kv_table_width]`` int32 (physical KV page indices)
* ``ink_sconv_slot``: ``[width]`` int32 (physical ShortConv state slots; padded rows ``-1``)

Every operation is stream-ordered device tensor arithmetic with static shapes fixed by
``width`` — no ``.item()``, no device-to-host synchronization, and no dynamic branches
on GPU values, making it safe inside HIP/CUDA graph capture and replay.
"""

from __future__ import annotations

from typing import Any

import torch

# SGLang symbols read by this module (pinned by sgl-amd-mono's test_contract.py).
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_req_to_token_pool",),
}


def _resolve_req_to_token_pool(forward_batch: Any, attn_backend: Any) -> Any:
    """Resolve SGLang's ``ReqToTokenPool`` from ``forward_batch``, ``attn_backend``, or ``forward_context``."""
    req_pool = getattr(forward_batch, "req_to_token_pool", None)
    if req_pool is not None:
        return req_pool
    if attn_backend is not None:
        req_pool = getattr(attn_backend, "req_to_token_pool", None)
        if req_pool is not None:
            return req_pool
    try:
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool

        return get_req_to_token_pool()
    except (ImportError, AssertionError, RuntimeError):
        return None


def _resolve_sconv_slots(
    forward_batch: Any,
    attn_backend: Any,
    safe_req_indices: torch.Tensor,
    live: int,
) -> torch.Tensor:
    """Resolve the ``[live]`` physical ShortConv slot indices for this decode step.

    Priority order (all graph-safe, zero host sync):
    1. ``attn_backend.conv_state_metadata(0, forward_batch).cache_indices`` (SGLang's
       ``InklingShortConvAttnBackend`` fills this inside ``init_forward_metadata_in_graph``).
    2. ``attn_backend.short_conv_backend.forward_metadata.mamba_cache_indices``.
    3. ``forward_batch.mamba_cache_indices`` (when set directly on the batch).
    4. ``req_to_token_pool.req_index_to_mamba_index_mapping[safe_req_indices]``.
    """
    if attn_backend is not None:
        if hasattr(attn_backend, "conv_state_metadata"):
            meta = attn_backend.conv_state_metadata(0, forward_batch)
            cache_indices = getattr(meta, "cache_indices", None)
            if isinstance(cache_indices, torch.Tensor):
                return cache_indices[:live].to(torch.int32)
        scb = getattr(attn_backend, "short_conv_backend", attn_backend)
        fmeta = getattr(scb, "forward_metadata", None)
        mamba_idx = getattr(fmeta, "mamba_cache_indices", None)
        if isinstance(mamba_idx, torch.Tensor):
            return mamba_idx[:live].to(torch.int32)

    direct = getattr(forward_batch, "mamba_cache_indices", None)
    if isinstance(direct, torch.Tensor):
        return direct[:live].to(torch.int32)

    req_pool = _resolve_req_to_token_pool(forward_batch, attn_backend)
    mapping = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
    if isinstance(mapping, torch.Tensor):
        return mapping.index_select(0, safe_req_indices).to(torch.int32)

    raise ValueError(
        "cannot resolve ShortConv state slot indices: neither attn_backend.conv_state_metadata "
        "nor req_to_token_pool.req_index_to_mamba_index_mapping is available"
    )


def _resolve_sconv_track(
    forward_batch: Any,
    attn_backend: Any,
    live: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Resolve optional radix-cache decode tracking ``(track_mask, track_cache_indices)``."""
    track_mask = getattr(forward_batch, "mamba_track_mask", None)
    if not isinstance(track_mask, torch.Tensor):
        return None, None
    track_idx = None
    if attn_backend is not None and hasattr(attn_backend, "conv_state_metadata"):
        meta = attn_backend.conv_state_metadata(0, forward_batch)
        cand = getattr(meta, "track_cache_indices", None)
        if isinstance(cand, torch.Tensor):
            track_idx = cand
    if track_idx is None:
        cand = getattr(forward_batch, "mamba_track_indices", None)
        if isinstance(cand, torch.Tensor):
            track_idx = cand
    if track_idx is None:
        return None, None
    return track_mask[:live].to(torch.bool), track_idx[:live].to(torch.int32)


class DecodeInputStager:
    """Reusable graph-safe stager with pre-allocated scalar sentinels for one decode width."""

    def __init__(
        self,
        *,
        width: int,
        kv_page_tokens: int,
        kv_table_width: int,
        device: torch.device | str,
        tokens_per_request: int = 1,
        pad_req_index: int = 0,
        pad_sconv_slot: int | None = 0,
        direct_req_to_token: bool = False,
    ) -> None:
        if width < 1 or kv_page_tokens < 1 or kv_table_width < 1:
            raise ValueError(
                "width, kv_page_tokens, and kv_table_width must be positive"
            )
        if tokens_per_request < 1 or width % tokens_per_request != 0:
            raise ValueError(
                f"width ({width}) must be a positive multiple of tokens_per_request ({tokens_per_request})"
            )
        self.width = int(width)
        self.tokens_per_request = int(tokens_per_request)
        self.requests = self.width // self.tokens_per_request
        self.kv_page_tokens = int(kv_page_tokens)
        self.kv_table_width = int(kv_table_width)
        self.device = torch.device(device)
        self.pad_req_index = int(pad_req_index)
        self.pad_sconv_slot = None if pad_sconv_slot is None else int(pad_sconv_slot)
        self.direct_req_to_token = bool(direct_req_to_token)
        # Pre-allocated 0-d device scalars avoid allocations during graph capture.
        self._zero_i32 = torch.zeros((), dtype=torch.int32, device=self.device)
        self._neg_one_i32 = torch.full((), -1, dtype=torch.int32, device=self.device)
        self._zero_i64 = torch.zeros((), dtype=torch.int64, device=self.device)
        self._row_width_i32 = torch.zeros((), dtype=torch.int32, device=self.device)
        self._cached_row_width: int | None = None

    def stage(
        self,
        buffers: dict[str, torch.Tensor],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        *,
        attn_backend: Any = None,
    ) -> None:
        """Stage one decode or TARGET_VERIFY step into ``buffers`` in place without host sync.

        When ``tokens_per_request == 1`` (decode), ``live_reqs == live_rows``.
        When ``tokens_per_request > 1`` (TARGET_VERIFY), ``live_rows == live_reqs * q``:
        ``input_ids`` and ``ink_positions`` are staged per token row, while ``ink_kv_table``
        and ``ink_sconv_slot`` are staged per request (``[requests + 1]`` when
        ``direct_req_to_token=True``, else ``[requests, kv_table_width]``).
        """
        width = self.width
        q = self.tokens_per_request
        max_reqs = self.requests
        live_rows = int(input_ids.shape[0])
        if live_rows > width:
            raise ValueError(
                f"step has {live_rows} rows, exceeding staged width {width}"
            )
        if live_rows % q != 0:
            raise ValueError(
                f"step has {live_rows} rows, not divisible by tokens_per_request={q}"
            )
        if positions.shape[0] < live_rows:
            raise ValueError(
                f"positions has {positions.shape[0]} rows, expected at least {live_rows}"
            )
        live_reqs = live_rows // q

        dst_ids = buffers["input_ids"]
        dst_pos = buffers["ink_positions"]
        dst_sconv = buffers["ink_sconv_slot"]

        rpi_raw = forward_batch.req_pool_indices[:live_reqs]
        rpi_i64 = rpi_raw.to(torch.int64)
        pos_i32 = positions[:live_rows].to(torch.int32)
        ids_i32 = input_ids[:live_rows].to(torch.int32)

        req_active = rpi_i64 != self.pad_req_index
        seq_lens = getattr(forward_batch, "seq_lens", None)
        if isinstance(seq_lens, torch.Tensor) and seq_lens.shape[0] >= live_reqs:
            req_active = req_active & (seq_lens[:live_reqs] > 0)

        if q == 1:
            req_active = req_active & (pos_i32 >= 0)
            tok_active = req_active
        else:
            tok_active = req_active.repeat_interleave(q) & (pos_i32 >= 0)

        safe_rpi = torch.where(req_active, rpi_i64, self._zero_i64)

        # 1. input_ids & ink_positions (per token row)
        dst_ids[:live_rows].copy_(torch.where(tok_active, ids_i32, self._zero_i32))
        dst_pos[:live_rows].copy_(torch.where(tok_active, pos_i32, self._neg_one_i32))
        if live_rows < width:
            dst_ids[live_rows:width].zero_()
            dst_pos[live_rows:width].fill_(-1)

        # 2. ink_kv_table: direct req_pool_idx + row_width (zero-copy) OR legacy page-table gather
        req_pool = _resolve_req_to_token_pool(forward_batch, attn_backend)
        if req_pool is None or getattr(req_pool, "req_to_token", None) is None:
            raise ValueError(
                "cannot resolve req_to_token_pool.req_to_token from forward_batch, attn_backend, or forward_context"
            )
        req_to_token = req_pool.req_to_token
        if req_to_token.ndim != 2:
            raise ValueError(
                f"req_to_token must be 2D, got shape {tuple(req_to_token.shape)}"
            )

        if self.direct_req_to_token:
            dst_kv = buffers["ink_kv_table"].reshape(-1)
            if dst_kv.numel() < max_reqs + 1:
                raise ValueError(
                    f"ink_kv_table has {dst_kv.numel()} elements, expected at least {max_reqs + 1} "
                    "for direct_req_to_token=True"
                )
            row_width = int(req_to_token.shape[1])
            if self._cached_row_width != row_width:
                self._row_width_i32.fill_(row_width)
                self._cached_row_width = row_width
            dst_kv[:live_reqs].copy_(safe_rpi.to(torch.int32))
            if live_reqs < max_reqs:
                dst_kv[live_reqs:max_reqs].zero_()
            dst_kv[max_reqs].copy_(self._row_width_i32)
        else:
            dst_kv_flat = buffers["ink_kv_table"].reshape(-1)
            need_kv = max_reqs * self.kv_table_width
            if dst_kv_flat.numel() < need_kv:
                raise ValueError(
                    f"ink_kv_table has {dst_kv_flat.numel()} elements, expected at least {need_kv} "
                    "for direct_req_to_token=False"
                )
            dst_kv = dst_kv_flat[:need_kv].view(max_reqs, self.kv_table_width)
            pt = self.kv_page_tokens
            max_avail_pages = (req_to_token.shape[1] + pt - 1) // pt
            cols = min(self.kv_table_width, max_avail_pages)
            if cols > 0:
                if pt == 1:
                    sampled = req_to_token[:, :cols]
                    gathered = sampled.index_select(0, safe_rpi).to(torch.int32)
                else:
                    sampled = req_to_token[:, 0 : cols * pt : pt]
                    gathered = torch.div(
                        sampled.index_select(0, safe_rpi).to(torch.int32),
                        pt,
                        rounding_mode="floor",
                    )
                dst_kv[:live_reqs, :cols].copy_(
                    torch.where(req_active.unsqueeze(1), gathered, self._zero_i32)
                )
            if cols < self.kv_table_width:
                dst_kv[:live_reqs, cols:].zero_()
            if live_reqs < max_reqs:
                dst_kv[live_reqs:max_reqs, :].zero_()

        # 3. ink_sconv_slot: physical ShortConv slots per request (-1 for padded/reserved)
        sconv_slots = _resolve_sconv_slots(
            forward_batch, attn_backend, safe_rpi, live_reqs
        )
        sconv_valid = req_active & (sconv_slots >= 0)
        if self.pad_sconv_slot is not None:
            sconv_valid = sconv_valid & (sconv_slots != self.pad_sconv_slot)
        dst_sconv[:live_reqs].copy_(
            torch.where(sconv_valid, sconv_slots, self._neg_one_i32)
        )
        if live_reqs < max_reqs:
            dst_sconv[live_reqs:max_reqs].fill_(-1)

        # 4. Optional radix-cache decode tracking (decode q == 1 only)
        dst_track = buffers.get("ink_sconv_track_slot")
        if dst_track is not None:
            track_mask, track_idx = _resolve_sconv_track(
                forward_batch, attn_backend, live_reqs
            )
            if track_mask is not None and track_idx is not None:
                track_valid = sconv_valid & track_mask & (track_idx >= 0)
                if self.pad_sconv_slot is not None:
                    track_valid = track_valid & (track_idx != self.pad_sconv_slot)
                dst_track[:live_reqs].copy_(
                    torch.where(track_valid, track_idx, self._neg_one_i32)
                )
            else:
                dst_track[:live_reqs].fill_(-1)
            if live_reqs < max_reqs:
                dst_track[live_reqs:max_reqs].fill_(-1)


def stage_decode_inputs(
    buffers: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    *,
    width: int,
    kv_page_tokens: int,
    kv_table_width: int,
    attn_backend: Any = None,
    pad_req_index: int = 0,
    direct_req_to_token: bool = False,
) -> None:
    """Stateless convenience wrapper around ``DecodeInputStager`` (prefer reusing an instance in graphs)."""
    stager = DecodeInputStager(
        width=width,
        kv_page_tokens=kv_page_tokens,
        kv_table_width=kv_table_width,
        device=buffers["input_ids"].device,
        pad_req_index=pad_req_index,
        direct_req_to_token=direct_req_to_token,
    )
    stager.stage(
        buffers, input_ids, positions, forward_batch, attn_backend=attn_backend
    )


__all__ = ["DecodeInputStager", "stage_decode_inputs"]
