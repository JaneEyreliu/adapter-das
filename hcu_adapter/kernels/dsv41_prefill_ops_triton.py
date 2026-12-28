# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Optional gfx938 kernels for the DSV4.1 prefill indexer."""

import torch
import triton
import triton.language as tl

from hcu_adapter.infra import hcu_env

from .indexer_topk_post_triton import _supported_device


@triton.jit(do_not_specialize=["n", "table_stride", "nr", "nc"])
def _physical_slots(seq, offsets, table, slots, n, table_stride, nr, nc,
                    PAGE: tl.constexpr, BLOCK: tl.constexpr):
    # Metadata validity is guaranteed by Core's prefill chunk builder.
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = row < n
    req = tl.load(seq + row, live, other=0).to(tl.int64)
    known = live & (req >= 0) & (req < nr)
    base = tl.load(offsets + req, known, other=0).to(tl.int64)
    local = row - base
    ok = known & (local >= 0) & (local // PAGE < nc)
    tl.device_assert((~live) | ok, "invalid physical slot")
    page = tl.load(table + req * table_stride + local // PAGE, ok, other=0)
    tl.store(slots + row, page.to(tl.int64) * PAGE + local % PAGE, live)


def slots_for_prefill(chunk, device, page_records):
    """Map validated Core metadata to physical slots, or decline unsupported layouts."""
    if not hcu_env.vllm_custom_ops_allowed():
        return None
    seq, offsets, table = chunk.token_to_seq, chunk.cu_seq_lens, chunk.block_table
    n = chunk.total_seq_lens
    if (torch.version.hip is None or device.type != "cuda"
            or not isinstance(n, int) or not 1 <= n <= 3 * 1024**2
            or page_records not in (16, 32, 64, 128)
            or seq.ndim != 1 or seq.numel() < n or not seq.is_contiguous()
            or offsets.ndim != 1 or not offsets.is_contiguous()
            or table.ndim != 2 or table.stride(1) != 1 or table.stride(0) < table.shape[1]
            or table.shape[0] < 1 or table.shape[1] < 1 or offsets.numel() < 1
            or any(x.device != device or x.dtype not in (torch.int32, torch.int64)
                   or x.is_neg() for x in (seq, offsets, table))
            or not _supported_device(device.index)):
        return None
    with torch.cuda.device(device):
        out = torch.empty((n,), dtype=torch.int64, device=device)
        _physical_slots[(triton.cdiv(n, 256),)](
            seq, offsets, table, out, n, table.stride(0), min(offsets.numel(), table.shape[0]),
            table.shape[1], page_records, 256,
            num_warps=4, num_stages=1)
    return out


@triton.jit
def _prefill_rope(Q, CS, Out, HEADS: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    pair = tl.arange(0, HEADS * 64)
    head = pair // 64
    lane = pair % 64
    index = (token * 32 + group * HEADS + head) * 128 + 2 * lane
    e = tl.load(Q + index).to(tl.float32)
    o = tl.load(Q + index + 1).to(tl.float32)
    c = tl.load(CS + token * 64 + (lane % 32)).to(tl.float32)
    s = tl.load(CS + token * 64 + 32 + (lane % 32)).to(tl.float32)
    even = tl.where(lane >= 32, e * c - o * s, e)
    odd = tl.where(lane >= 32, o * c + e * s, o)
    tl.store(Out + index, even.to(tl.bfloat16))
    tl.store(Out + index + 1, odd.to(tl.bfloat16))


def rotate_prefill(q, positions, rope):
    """Rotate the final 64 dimensions of a contiguous BF16 prefill query."""
    if not hcu_env.vllm_custom_ops_allowed():
        return None
    if (torch.version.hip is None or not q.is_cuda or q.ndim != 3
            or q.dtype != torch.bfloat16
            or q.shape[1:] != (32, 128) or not 128 <= q.shape[0] <= 32768
            or positions.shape != (q.shape[0],) or positions.dtype not in (torch.int32, torch.int64)
            or rope.ndim != 2 or rope.shape[1] != 64 or rope.shape[0] < 1
            or rope.dtype not in (torch.bfloat16, torch.float32)
            or any(t.device != q.device or not t.is_contiguous() or t.is_neg()
                   for t in (q, positions, rope))
            or not _supported_device(q.device.index)):
        return None
    with torch.cuda.device(q.device):
        out = torch.empty_like(q)
        # Preserve two separately rounded FP32 products before add/sub.
        _prefill_rope[(q.shape[0], 4)](
            q, rope.index_select(0, positions.long()), out, 8, num_warps=4, num_stages=1,
            enable_fp_fusion=False)
    return out
