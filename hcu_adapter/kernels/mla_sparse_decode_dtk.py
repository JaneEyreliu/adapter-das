# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native sparse decode over vLLM's page-flat 584-byte fp8_ds_mla caches.

Only selectors/Q-head padding are materialized. KV bytes stay in place; no KV
BF16 gather and no numerical reference implementation are used in production.
"""
from __future__ import annotations

import torch

from hcu_adapter.infra.hcu_env import enabled
from hcu_adapter.infra.kill_switch import op_disabled


SUPPORTED_ARCHES = frozenset({'gfx936', 'gfx938'})


def _step_cache(q):
    """Reuse versioned inputs only within one eager forward and stream.

    A warmup or a different graph can share the same forward context and
    static input addresses. Each capture must record its own selector and
    plan construction so that replay reads the current device values.
    """
    if op_disabled('vllm_mla_step_hoist'):
        return None
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if not is_forward_context_available():
            return None
        ctx = get_forward_context()
    except Exception:
        return None
    stream = None
    if q.is_cuda:
        if q.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(q.device)
    cache = getattr(ctx, '_hcu_mla_decode_step_cache', None)
    if cache is None or cache.get('stream') != stream:
        cache = {'stream': stream, 'sel': {}, 'plan': {}, 'refs': []}
        try:
            setattr(ctx, '_hcu_mla_decode_step_cache', cache)
        except (AttributeError, TypeError):
            return None
    return cache


def _tensor_id_key(tensors, extra_fields):
    key = []
    for t in tensors:
        if t is None:
            key.append(None)
        else:
            if isinstance(t, torch.Tensor) and torch.is_inference(t):
                # Inference tensors have no version counter; avoid its exception.
                return None
            try:
                version = t._version
            except RuntimeError:
                # Strong references prevent address reuse, not in-place writes.
                # Inference tensors need an explicit generation before reuse.
                return None
            key.append((id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride()), version))
    return tuple(key) + extra_fields


def _supported_device(q):
    return (q.device.type == 'cuda' and torch.version.hip is not None
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(':')[0]
            in SUPPORTED_ARCHES)


def _cache_supported(cache, q):
    # Page pitch may carry interleaved layers/padding: accept any outer stride
    # that still covers a dense page, and pass it through to the vendor.
    return (isinstance(cache, torch.Tensor) and cache.ndim == 3
            and cache.shape[0] > 0 and cache.shape[1] in (32, 64, 128)
            and cache.shape[2] == 584 and cache.dtype == torch.uint8
            and not cache.is_neg() and cache.device == q.device and cache.stride(2) == 1
            and cache.stride(1) == 584
            and cache.stride(0) >= cache.shape[1] * 584)


def _selectors_supported(dense, lengths, flat, indptr, q):
    rows = q.shape[0]
    if flat is not None or indptr is not None:
        # v0.33 core allocates CSR capacity = rows * maximum row width, even
        # when indptr[-1] is smaller. This host-known capacity bounds repacking.
        return (flat is not None and indptr is not None and flat.ndim == 1
                and indptr.shape == (rows + 1,) and flat.numel() % rows == 0
                and flat.dtype == indptr.dtype == torch.int32
                and flat.device == indptr.device == q.device)
    return (dense is not None and dense.ndim in (2, 3)
            and dense.shape[0] == rows and (dense.ndim == 2 or dense.shape[1] == 1)
            and dense.dtype == torch.int32 and dense.device == q.device
            and lengths is not None and lengths.shape == (rows,)
            and lengths.dtype == torch.int32 and lengths.device == q.device)


# Bound per-row work and retain the existing implementation for larger widths.
# This selects an implementation only; _selectors_supported is unchanged.
_SELECTORS_FUSED_MAX_WIDTH = 4096
_FUSED_SELECTORS_ENV = "HCU_TRITON_FUSED_SELECTORS"


def _selectors(dense, lengths, flat, indptr, rows, num_slots):
    source = flat if flat is not None else dense
    if (source.is_cuda and source.numel() // rows <= _SELECTORS_FUSED_MAX_WIDTH
            and enabled(_FUSED_SELECTORS_ENV)):
        from .mla_selectors_triton import selectors

        return selectors(dense, lengths, flat, indptr, rows, num_slots)
    return _selectors_eager(dense, lengths, flat, indptr, rows, num_slots)


def _selectors_eager(dense, lengths, flat, indptr, rows, num_slots):
    """CSR to padded dense, then compact invalid slots before vendor lengths.

    Keep duplicates and the metadata's logical order. Sorting by physical slot
    changes the vendor's reduction order when equivalent KV uses new pages.
    """
    if flat is not None:
        width = flat.numel() // rows
        columns = torch.arange(width, device=flat.device)
        offsets = indptr[:-1, None].long() + columns[None, :]
        live = columns[None, :] < (indptr[1:] - indptr[:-1])[:, None]
        if flat.numel():
            dense = flat[offsets.clamp(0, flat.numel() - 1)]
            live = live & (offsets >= 0) & (offsets < flat.numel())
        else:
            dense = torch.empty((rows, 0), dtype=torch.int32, device=flat.device)
    else:
        dense = dense.reshape(rows, -1)
        width = dense.shape[1]
        columns = torch.arange(width, device=dense.device)
        live = columns[None, :] < lengths[:, None]
    valid = live & (dense >= 0) & (dense < num_slots)
    counts = valid.sum(-1, dtype=torch.int32)
    order = (~valid).to(torch.int32).argsort(dim=-1, stable=True)
    compact = dense.masked_fill(~valid, -1).gather(-1, order)
    padded_width = max(64, (width + 63) // 64 * 64)
    padded = torch.full((rows, 1, padded_width), -1, dtype=torch.int32, device=dense.device)
    padded[:, 0, :width] = compact
    return padded, counts


def try_decode(*, q, kv_cache, swa_k_cache, swa_only, topk_indices, topk_lens,
               swa_indices, swa_lens, swa_ragged_indices, swa_ragged_indptr,
               topk_ragged_indices, topk_ragged_indptr, attn_sink, scale,
               head_dim, nope_head_dim, rope_head_dim, output,
               extra_cache_nan_free=False, adaptive_splits=False,
               inv_rope_positions=None, inv_rope_cos_sin_cache=None,
               output_mxfp8=None, provider, metadata_factory, epilogue):
    """Return rotated-row count on selection, or None before any output write.

    BF16 output owes the caller its inverse-RoPE (return 0). MXFP8 delegates
    inverse-RoPE/quantization to the original core epilogue (return every row).
    Eager calls can reuse plan tensors for unchanged versioned counts. Every
    invocation gets its own metadata wrapper. Graphs build their own plans.
    """
    if ((head_dim, nope_head_dim, rope_head_dim) != (512, 448, 64)
            or q.ndim != 3 or not 0 < q.shape[1] <= 128 or q.shape[0] == 0
            or q.shape[-1] != 512 or q.dtype != torch.bfloat16 or q.stride(-1) != 1
            or adaptive_splits or not _supported_device(q)):
        return None
    rows, heads, _ = q.shape
    if not _cache_supported(swa_k_cache, q):
        return None
    if not _selectors_supported(swa_indices, swa_lens, swa_ragged_indices, swa_ragged_indptr, q):
        return None
    if not swa_only and (not _cache_supported(kv_cache, q) or not _selectors_supported(
            topk_indices, topk_lens, topk_ragged_indices, topk_ragged_indptr, q)):
        return None
    if attn_sink is not None and (attn_sink.ndim != 1 or attn_sink.numel() < heads
            or attn_sink.dtype != torch.float32 or attn_sink.device != q.device):
        return None
    if output_mxfp8 is not None:
        if (output is not None or not isinstance(output_mxfp8, tuple) or len(output_mxfp8) != 2
                or inv_rope_positions is None or inv_rope_cos_sin_cache is None):
            return None
        data, scales = output_mxfp8
        # The packed epilogue consumes raw storage and cannot apply view bits.
        if (data.is_neg() or scales.is_neg() or inv_rope_positions.is_neg()
                or inv_rope_cos_sin_cache.is_neg()
                or data.shape != (rows, heads * 512) or scales.shape != (rows, heads * 16)
                or data.dtype != torch.float8_e4m3fn or scales.dtype != torch.uint8
                or data.device != q.device or scales.device != q.device
                or data.stride(-1) != 1 or scales.stride(-1) != 1
                or inv_rope_positions.shape != (rows,)
                or inv_rope_positions.dtype not in (torch.int32, torch.int64)
                or inv_rope_positions.device != q.device
                or inv_rope_cos_sin_cache.ndim != 2 or inv_rope_cos_sin_cache.shape[-1] != 64
                or inv_rope_cos_sin_cache.dtype != torch.float32
                or inv_rope_cos_sin_cache.device != q.device):
            return None
    elif (output is None or output.shape != q.shape or output.dtype != torch.bfloat16
          or output.device != q.device or output.stride(-1) != 1):
        return None

    step_cache = _step_cache(q)
    main_slots = swa_k_cache.shape[0] * swa_k_cache.shape[1]
    extra_slots = 0 if swa_only else kv_cache.shape[0] * kv_cache.shape[1]
    main_t = (swa_indices, swa_lens, swa_ragged_indices, swa_ragged_indptr)
    extra_t = (topk_indices, topk_lens, topk_ragged_indices, topk_ragged_indptr)
    main_key = _tensor_id_key(main_t, (rows, main_slots)) if step_cache is not None else None
    extra_key = (_tensor_id_key(extra_t, (rows, extra_slots))
                 if (step_cache is not None and not swa_only) else None)

    cached_main = (step_cache['sel'].get(main_key)
                   if step_cache is not None and main_key is not None else None)
    cached_extra = (step_cache['sel'].get(extra_key)
                    if (step_cache is not None and extra_key is not None and not swa_only) else None)

    if cached_main is not None and (swa_only or cached_extra is not None):
        main_ids, main_lens = cached_main
        extra_ids, extra_lens = (None, None) if swa_only else cached_extra
    elif cached_main is not None and not swa_only:
        # SWA selectors already computed once this step; compact only the new TopK bank.
        main_ids, main_lens = cached_main
        extra_ids, extra_lens = _selectors(topk_indices, topk_lens, topk_ragged_indices,
            topk_ragged_indptr, rows, extra_slots)
        if extra_key is not None:
            step_cache['sel'][extra_key] = (extra_ids, extra_lens)
            step_cache['refs'].append(extra_t)
    else:
        paired = None
        if not swa_only and cached_extra is None and enabled(_FUSED_SELECTORS_ENV):
            from .mla_selector_pair_triton import try_selector_banks
            paired = try_selector_banks(main_t, extra_t, rows, main_slots, extra_slots)
        if paired is not None:
            (main_ids, main_lens), (extra_ids, extra_lens) = paired
        else:
            main_ids, main_lens = _selectors(swa_indices, swa_lens, swa_ragged_indices,
                swa_ragged_indptr, rows, main_slots)
            if swa_only:
                extra_ids, extra_lens = None, None
            elif cached_extra is not None:
                extra_ids, extra_lens = cached_extra
            else:
                extra_ids, extra_lens = _selectors(topk_indices, topk_lens, topk_ragged_indices,
                    topk_ragged_indptr, rows, extra_slots)
        if step_cache is not None:
            if main_key is not None:
                step_cache['sel'][main_key] = (main_ids, main_lens)
                step_cache['refs'].append(main_t)
            if not swa_only and extra_key is not None and cached_extra is None:
                step_cache['sel'][extra_key] = (extra_ids, extra_lens)
                step_cache['refs'].append(extra_t)
    # DTK D512 native decode consumes H64/H128. Pad queries/sinks only, so TP
    # slices (H4/H8/H16/...) use the same packed cache without any KV gather.
    native_heads = 64 if heads <= 64 else 128
    from .mla_decode_io_triton import native_query_and_sink, try_mask_copy
    queries, sink = native_query_and_sink(q, attn_sink, native_heads)
    from .mla_native_plan_triton import prepare_native_plan
    main_width = main_ids.shape[-1]
    extra_width = 0 if extra_ids is None else extra_ids.shape[-1]
    cache_blocks = (swa_k_cache.shape[1], 0 if swa_only else kv_cache.shape[1])
    metadata = None
    plan_key = None
    if step_cache is not None:
        plan_key = _tensor_id_key(
            (main_lens, extra_lens),
            (native_heads, main_width, extra_width, cache_blocks, id(provider), id(metadata_factory)))
        cached_plan = step_cache['plan'].get(plan_key) if plan_key is not None else None
        if cached_plan is not None:
            metadata = metadata_factory()[0]
            metadata.tile_scheduler_metadata, metadata.num_splits = cached_plan
    if metadata is None:
        metadata = prepare_native_plan(main_lens, extra_lens, native_heads,
            main_width, extra_width, provider, metadata_factory, cache_blocks)
        if (step_cache is not None and plan_key is not None
                and isinstance(getattr(metadata, 'tile_scheduler_metadata', None), torch.Tensor)
                and isinstance(getattr(metadata, 'num_splits', None), torch.Tensor)):
            step_cache['plan'][plan_key] = (metadata.tile_scheduler_metadata, metadata.num_splits)
            step_cache['refs'].append((main_lens, extra_lens, provider, metadata_factory))
    result, _ = provider(q=queries, k_cache=swa_k_cache.unsqueeze(-2),
        block_table=None, cache_seqlens=None, head_dim_v=512,
        tile_scheduler_metadata=metadata, softmax_scale=scale,
        causal=False, is_fp8_kvcache=True, indices=main_ids,
        topk_length=main_lens, attn_sink=sink,
        extra_k_cache=None if swa_only else kv_cache.unsqueeze(-2),
        extra_indices_in_kvcache=extra_ids, extra_topk_length=extra_lens)
    result = result[:, 0, :heads]
    if output_mxfp8 is None:
        from .mla_decode_rope_triton import try_mask_copy_rope
        if try_mask_copy_rope(result, output, main_lens, extra_lens,
                              inv_rope_positions, inv_rope_cos_sin_cache):
            return rows
    if output_mxfp8 is None and try_mask_copy(result, output, main_lens, extra_lens):
        return 0
    nonempty = main_lens > 0 if swa_only else main_lens + extra_lens > 0
    result = torch.where(nonempty[:, None, None], result, 0.)
    if output_mxfp8 is not None:
        epilogue(result, inv_rope_positions, inv_rope_cos_sin_cache, rope_head_dim,
                 output_mxfp8[0], output_mxfp8[1])
        return rows
    output.copy_(result)
    return 0
