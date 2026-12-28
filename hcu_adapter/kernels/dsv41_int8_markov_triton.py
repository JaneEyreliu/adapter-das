# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused Draft INT8 Markov Head (K=256, V=129280) + BaseAdd + Online ArgMax for gfx938.

Eliminates the per-step [M, V] BF16 HBM round-trips for bias projection,
base-logit addition, and ArgMax, and fuses the next-step embedding gather plus
symmetric dynamic per-token INT8 quantization into the tiny tile-merge launch.
Preserves exact unfused BF16 rounding and left-tie-break / NaN ArgMax parity.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _embed_quant_int8_kernel(
    token_ids_ptr, w1_ptr, q_out_ptr, s_out_ptr,
    token_ids_stride,
    R: tl.constexpr,
):
    row = tl.program_id(0)
    tok = tl.load(token_ids_ptr + row.to(tl.int64) * token_ids_stride).to(tl.int64)
    k = tl.arange(0, R)
    x = tl.load(w1_ptr + tok * R + k).to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    scale = absmax / 127.0
    inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
    q = libdevice.nearbyint(x * inv)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * R + k, q)
    tl.store(s_out_ptr + row, scale)


@triton.jit
def _int8_markov_gemm_argmax_tile(
    q_ptr, w2_ptr, sq_ptr, sw2_ptr, base_ptr,
    tile_max_ptr, tile_idx_ptr,
    M, V, K, base_row_stride, num_tiles,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BASE: tl.constexpr, SCALES_FIRST: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < V

    a_ptrs = q_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
    w_ptrs = w2_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None].to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    sa = tl.load(sq_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    sw = tl.load(sw2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    # The hipBLASLt channel epilogue combines FP32 scales first. Core
    # Triton scales the accumulator twice. A BF16 tie can depend on this.
    if SCALES_FIRST:
        scaled = acc.to(tl.float32) * (sa[:, None] * sw[None, :])
    else:
        scaled = acc.to(tl.float32) * sa[:, None] * sw[None, :]
    bias = scaled.to(tl.bfloat16).to(tl.float32)
    if HAS_BASE:
        base = tl.load(
            base_ptr + offs_m[:, None].to(tl.int64) * base_row_stride + offs_n[None, :].to(tl.int64),
            mask=mask_m[:, None] & mask_n[None, :], other=0.0,
        ).to(tl.float32)
        logits = (base + bias).to(tl.bfloat16).to(tl.float32)
    else:
        logits = bias

    valid = mask_n[None, :]
    cols = tl.broadcast_to(offs_n[None, :], (BM, BN))
    is_nan = valid & (logits != logits)
    nan_id = tl.min(tl.where(is_nan, cols, 2147483647), axis=1)
    clean = tl.where(valid & (~is_nan), logits, -float("inf"))
    vmax = tl.max(clean, axis=1)
    vidx = tl.min(tl.where(valid & (clean == vmax[:, None]), cols, 2147483647), axis=1)
    has_nan = nan_id != 2147483647
    vmax = tl.where(has_nan, float("nan"), vmax)
    vidx = tl.where(has_nan, nan_id, vidx)

    out_off = offs_m * num_tiles + pid_n
    tl.store(tile_max_ptr + out_off, vmax, mask=mask_m)
    tl.store(tile_idx_ptr + out_off, vidx, mask=mask_m)


@triton.jit
def _markov_merge_and_quant_next(
    tile_max_ptr, tile_idx_ptr, w1_ptr,
    out_tok_ptr, out_tok_stride,
    next_q_ptr, next_s_ptr,
    num_tiles: tl.constexpr, NT_POW2: tl.constexpr, R: tl.constexpr,
    GATHER_NEXT: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.arange(0, NT_POW2)
    valid = t < num_tiles
    vals = tl.load(tile_max_ptr + row * num_tiles + t, mask=valid, other=-float("inf"))
    ids = tl.load(tile_idx_ptr + row * num_tiles + t, mask=valid, other=2147483647)

    is_nan = valid & (vals != vals)
    nan_id = tl.min(tl.where(is_nan, ids, 2147483647), axis=0)
    clean = tl.where(valid & (~is_nan), vals, -float("inf"))
    vmax = tl.max(clean, axis=0)
    vidx = tl.min(tl.where(valid & (clean == vmax), ids, 2147483647), axis=0)
    best = tl.where(nan_id != 2147483647, nan_id, vidx).to(tl.int64)

    tl.store(out_tok_ptr + row.to(tl.int64) * out_tok_stride, best)
    if GATHER_NEXT:
        k = tl.arange(0, R)
        x = tl.load(w1_ptr + best * R + k).to(tl.float32)
        absmax = tl.max(tl.abs(x), axis=0)
        scale = absmax / 127.0
        inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
        q = libdevice.nearbyint(x * inv)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(next_q_ptr + row * R + k, q)
        tl.store(next_s_ptr + row, scale)


def supports_int8_markov(device: torch.device) -> bool:
    return device.type == "cuda" and _supported_device(device.index)


@torch.inference_mode()
def fused_int8_markov_greedy(
    w1: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    scales_first: bool = False,
) -> torch.Tensor:
    """Run sequential greedy INT8 Markov drafting with fused GEMM + BaseAdd + ArgMax.

    Args:
        w1: [V, 256] BF16 contiguous Markov input embedding table.
        w2_q: [V, 256] INT8 contiguous Markov bias projection weight.
        w2_s: [V, 1] or [V] FP32 contiguous channel weight scales.
        base_logits: [M, n_spec, V] BF16 base draft logits (last dim contiguous).
        anchor_ids: [M] INT32/INT64 anchor token IDs.
        out: Optional [M, n_spec] INT64 destination buffer.
        scales_first: Match the gfx938 hipBLASLt channel epilogue.
    """
    if (
        not all(isinstance(t, torch.Tensor) for t in (w1, w2_q, w2_s, base_logits, anchor_ids))
        or w2_q.ndim != 2
        or base_logits.ndim != 3
        or base_logits.dtype != torch.bfloat16
        or not base_logits.is_cuda
        or base_logits.stride(2) != 1
        or w1.dtype != torch.bfloat16
        or w2_q.dtype != torch.int8
        or w2_s.dtype != torch.float32
        or not (w1.is_contiguous() and w2_q.is_contiguous() and w2_s.is_contiguous())
        or w1.device != base_logits.device
        or w2_q.device != base_logits.device
        or w2_s.device != base_logits.device
        or anchor_ids.device != base_logits.device
    ):
        raise ValueError("Unsupported inputs for fused_int8_markov_greedy")
    m, n_spec, v = base_logits.shape
    k = w2_q.shape[1]
    if (
        not (1 <= m <= 64 and n_spec >= 1 and 1 <= v <= 262144 and k == 256)
        or w1.shape != (v, k)
        or w2_q.shape != (v, k)
        or w2_s.numel() != v
        or anchor_ids.shape != (m,)
        or anchor_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid shapes/dtypes for fused_int8_markov_greedy")

    if out is None:
        out = torch.empty((m, n_spec), device=base_logits.device, dtype=torch.int64)
    if (
        not isinstance(out, torch.Tensor)
        or out.shape != (m, n_spec)
        or out.dtype != torch.int64
        or out.device != base_logits.device
        or out.stride(1) != 1
        or (m > 1 and out.stride(0) < n_spec)
    ):
        raise ValueError("Invalid output tensor for fused_int8_markov_greedy")

    with torch.cuda.device(base_logits.device):
        return _greedy(w1, w2_q, w2_s, base_logits, anchor_ids, out, scales_first)


def _greedy(w1, w2_q, w2_s, base_logits, anchor_ids, out, scales_first):
    m, n_spec, v = base_logits.shape
    k = w2_q.shape[1]
    # Triton loads and stores physical values. resolve_neg() is a no-op for
    # ordinary tensors, including non-contiguous anchors and padded logits.
    w1 = w1.resolve_neg()
    w2_q = w2_q.resolve_neg()
    w2_s = w2_s.resolve_neg()
    base_logits = base_logits.resolve_neg()
    anchor_ids = anchor_ids.resolve_neg()
    dest = torch.empty_like(out) if out.is_neg() else out

    bm = 16 if m <= 16 else 32
    bn, bk, num_stages = (128, 128, 1) if m == 1 else (128, 64, 2)
    num_tiles = triton.cdiv(v, bn)
    nt_pow2 = triton.next_power_of_2(num_tiles)
    grid_m = triton.cdiv(m, bm)

    q_buf = torch.empty((m, k), device=base_logits.device, dtype=torch.int8)
    s_buf = torch.empty((m,), device=base_logits.device, dtype=torch.float32)
    tile_max = torch.empty((m, num_tiles), device=base_logits.device, dtype=torch.float32)
    tile_idx = torch.empty((m, num_tiles), device=base_logits.device, dtype=torch.int32)

    _embed_quant_int8_kernel[(m,)](
        anchor_ids, w1, q_buf, s_buf, anchor_ids.stride(0), R=k, num_warps=4, num_stages=1,
    )
    for step in range(n_spec):
        _int8_markov_gemm_argmax_tile[(num_tiles, grid_m)](
            q_buf, w2_q, s_buf, w2_s, base_logits[:, step],
            tile_max, tile_idx,
            m, v, k, base_logits.stride(0), num_tiles,
            BM=bm, BN=bn, BK=bk, HAS_BASE=True, SCALES_FIRST=scales_first,
            num_warps=4, num_stages=num_stages,
            matrix_instr_nonkdim=16,
        )
        _markov_merge_and_quant_next[(m,)](
            tile_max, tile_idx, w1,
            dest[:, step], dest.stride(0),
            q_buf, s_buf,
            num_tiles=num_tiles, NT_POW2=nt_pow2, R=k,
            GATHER_NEXT=(step < n_spec - 1),
            num_warps=4, num_stages=1,
        )
    if dest is not out:
        out.copy_(dest)
    return out


@torch.inference_mode()
def fused_int8_markov_argmax(
    q_embed: torch.Tensor,
    w2_q: torch.Tensor,
    s_embed: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    base_logits: torch.Tensor | None = None,
    scales_first: bool = False,
) -> torch.Tensor:
    """Single-step INT8 Markov argmax with optional base logits.

    Like fused_int8_markov_greedy, use Core Triton order by default and
    scales_first=True for the gfx938 hipBLASLt channel epilogue.
    """
    if (
        not (
            isinstance(q_embed, torch.Tensor)
            and isinstance(w2_q, torch.Tensor)
            and isinstance(s_embed, torch.Tensor)
            and isinstance(w2_s, torch.Tensor)
        )
        or q_embed.ndim != 2
        or w2_q.ndim != 2
        or not (q_embed.is_cuda and w2_q.is_cuda and s_embed.is_cuda and w2_s.is_cuda)
        or w2_q.device != q_embed.device
        or s_embed.device != q_embed.device
        or w2_s.device != q_embed.device
        or q_embed.dtype != torch.int8
        or w2_q.dtype != torch.int8
        or s_embed.dtype != torch.float32
        or w2_s.dtype != torch.float32
        or not (
            q_embed.is_contiguous()
            and w2_q.is_contiguous()
            and s_embed.is_contiguous()
            and w2_s.is_contiguous()
        )
    ):
        raise ValueError("Unsupported inputs for fused_int8_markov_argmax")
    m, k = q_embed.shape
    v = w2_q.shape[0]
    if (
        not (1 <= m <= 64 and k == 256 and w2_q.shape == (v, k) and 1 <= v <= 262144)
        or s_embed.shape not in ((m,), (m, 1))
        or w2_s.shape not in ((v,), (v, 1))
    ):
        raise ValueError("Invalid shapes for fused_int8_markov_argmax")
    if base_logits is not None and (
        not isinstance(base_logits, torch.Tensor)
        or not base_logits.is_cuda
        or base_logits.device != q_embed.device
        or base_logits.dtype != torch.bfloat16
        or base_logits.ndim != 2
        or base_logits.shape != (m, v)
        or base_logits.stride(1) != 1
    ):
        raise ValueError("Invalid base_logits for fused_int8_markov_argmax")

    with torch.cuda.device(q_embed.device):
        return _argmax(q_embed, w2_q, s_embed, w2_s, base_logits, scales_first)


def _argmax(q_embed, w2_q, s_embed, w2_s, base_logits, scales_first):
    m, k = q_embed.shape
    v = w2_q.shape[0]
    q_embed = q_embed.resolve_neg()
    w2_q = w2_q.resolve_neg()
    s_embed = s_embed.resolve_neg()
    w2_s = w2_s.resolve_neg()
    if base_logits is not None:
        base_logits = base_logits.resolve_neg()

    bm = 16 if m <= 16 else 32
    bn, bk, num_stages = (128, 128, 1) if m == 1 else (128, 64, 2)
    num_tiles = triton.cdiv(v, bn)
    nt_pow2 = triton.next_power_of_2(num_tiles)
    grid_m = triton.cdiv(m, bm)

    tile_max = torch.empty((m, num_tiles), device=q_embed.device, dtype=torch.float32)
    tile_idx = torch.empty((m, num_tiles), device=q_embed.device, dtype=torch.int32)
    out = torch.empty((m,), device=q_embed.device, dtype=torch.int64)
    has_base = base_logits is not None
    base_ptr = base_logits if has_base else q_embed
    base_stride = base_logits.stride(0) if has_base else 0
    _int8_markov_gemm_argmax_tile[(num_tiles, grid_m)](
        q_embed, w2_q, s_embed, w2_s, base_ptr,
        tile_max, tile_idx,
        m, v, k, base_stride, num_tiles,
        BM=bm, BN=bn, BK=bk, HAS_BASE=has_base, SCALES_FIRST=scales_first,
        num_warps=4, num_stages=num_stages,
        matrix_instr_nonkdim=16,
    )
    _markov_merge_and_quant_next[(m,)](
        tile_max, tile_idx, q_embed,
        out, 1, q_embed, s_embed,
        num_tiles=num_tiles, NT_POW2=nt_pow2, R=k,
        GATHER_NEXT=False, num_warps=4, num_stages=1,
    )
    return out
