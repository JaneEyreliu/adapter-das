# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Triton dense MLA E5M2 cache I/O for DTK ROCm builds."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_latents(
    NoPE, RoPE, Cache, Slots, Scale,
    nope_row: tl.constexpr, nope_col: tl.constexpr,
    rope_row: tl.constexpr, rope_col: tl.constexpr, slot_stride: tl.constexpr,
    cache_page: tl.constexpr, cache_row: tl.constexpr, cache_col: tl.constexpr,
    page_size: tl.constexpr, nope_dim: tl.constexpr, rope_dim: tl.constexpr,
    block_width: tl.constexpr, skip_scale: tl.constexpr,
):
    token = tl.program_id(0)
    index = tl.arange(0, block_width)
    slot = tl.load(Slots + token * slot_stride).to(tl.int64)
    valid = slot >= 0
    nope = index < nope_dim
    rope = (index >= nope_dim) & (index < nope_dim + rope_dim)
    first = tl.load(NoPE + token * nope_row + index * nope_col,
                    mask=valid & nope, other=0).to(tl.float32)
    second = tl.load(RoPE + token * rope_row + (index - nope_dim) * rope_col,
                     mask=valid & rope, other=0).to(tl.float32)
    value = tl.where(nope, first, second)
    if not skip_scale:
        value = value / tl.load(Scale)
    value = tl.clamp(value, -57344.0, 57344.0)
    dest = (slot // page_size) * cache_page + (slot % page_size) * cache_row
    tl.store(Cache + dest + index * cache_col,
             value.to(tl.float8e5, fp_downcast_rounding="rtne"),
             mask=valid & (nope | rope))


@triton.jit
def _gather_latents(
    Cache, Output, Blocks, CuLens, TokenToSeq, Starts, Scale,
    cache_page: tl.constexpr, cache_row: tl.constexpr, cache_col: tl.constexpr,
    output_row: tl.constexpr, output_col: tl.constexpr,
    table_row: tl.constexpr, table_col: tl.constexpr,
    page_size: tl.constexpr, head_dim: tl.constexpr,
    block_width: tl.constexpr, has_starts: tl.constexpr,
):
    token = tl.program_id(0)
    index = tl.arange(0, block_width)
    req = tl.load(TokenToSeq + token)
    pos = token - tl.load(CuLens + req)
    if has_starts:
        pos += tl.load(Starts + req)
    page = tl.load(Blocks + req * table_row + (pos // page_size) * table_col)
    src = page.to(tl.int64) * cache_page + (pos % page_size) * cache_row
    bits = tl.load(Cache + src + index * cache_col,
                   mask=index < head_dim, other=0)
    value = bits.to(tl.float8e5, bitcast=True).to(tl.float32)
    tl.store(Output + token * output_row + index * output_col,
             value * tl.load(Scale), mask=index < head_dim)


def store_dense_e5m2(kv_c, k_pe, cache, slots, scale, skip_scale=False):
    if slots.numel() == 0 or cache.numel() == 0:
        return
    k_pe = k_pe.squeeze(1)
    slots = slots.flatten()
    cache = cache.view(torch.float8_e5m2)
    _store_latents[(slots.numel(),)](
        kv_c, k_pe, cache, slots, scale,
        *kv_c.stride(), *k_pe.stride(), slots.stride(0), *cache.stride(),
        cache.size(1), kv_c.size(1), k_pe.size(1),
        triton.next_power_of_2(cache.size(2)), skip_scale,
    )


def gather_dense_e5m2(cache, output, block_table, cu_seq_lens,
                     token_to_seq, num_tokens, scale, seq_starts=None):
    if num_tokens == 0:
        return
    cache = cache.view(torch.uint8)
    _gather_latents[(num_tokens,)](
        cache, output, block_table, cu_seq_lens, token_to_seq, seq_starts, scale,
        *cache.stride(), *output.stride(), *block_table.stride(),
        cache.size(1), output.size(1), triton.next_power_of_2(output.size(1)),
        seq_starts is not None,
    )
