# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Restore the multiblock torch Top512 ordering after native candidate selection."""
import torch
import triton
import triton.language as tl

from hcu_adapter.infra import hcu_env

from .indexer_topk_lightop import _radix_key, select_topk_candidates
from .indexer_topk_post_triton import finish_topk


@triton.jit(do_not_specialize=['row_stride'])
def _order_wide_top512(logits, candidates, lengths, output, row_stride):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 1024)
    idx = tl.load(candidates + row * 1024 + lane)
    end = tl.load(lengths + row)
    valid = (idx >= 0) & (idx < end)
    value = tl.load(logits + row * row_stride + idx, valid, other=-float('inf'))
    valid &= value != -float('inf')
    # For a tied boundary torch's multiblock gather emits lower source indices first.
    pair = (_radix_key(value).to(tl.uint64) << 32) | (0xffffffff - idx.to(tl.uint32)).to(tl.uint64)
    ordered = tl.sort(tl.where(valid, pair, 0), descending=True)
    keys = (ordered >> 32).to(tl.uint32)
    source = (0xffffffff - ordered.to(tl.uint32)).to(tl.int32)
    cutoff = tl.max(tl.where(lane == 511, keys, 0))
    last = tl.max(tl.where(lane == 1023, keys, 0))
    strict = (keys > cutoff) & (lane < 512)
    src64 = source.to(tl.uint32).to(tl.uint64)
    group = tl.where(strict, src64, tl.where((lane < 512) & (ordered != 0),
                                             (1 << 32) | src64, 0xffffffffffffffff))
    grouped = tl.sort(group)
    zero_cutoff = (cutoff == 0x80000000) | (cutoff == 0x7fffffff)
    truncated_ties = (cutoff == last) & (last != 0)
    strict_count = tl.sum(strict.to(tl.int32), axis=0)
    # The fallback scans own their output lanes, including across waves.
    direct_count = tl.where(zero_cutoff, 0, tl.where(truncated_ties, strict_count, 512))
    tl.store(output + row * 512 + lane,
             tl.where(grouped == 0xffffffffffffffff, -1, grouped.to(tl.int32)), lane < direct_count)
    if zero_cutoff:
        # Native selection coalesces signed zero. Count the original radix keys
        # to recover torch's boundary, including positive zero, exactly.
        nonnegative = 0
        positive = 0
        strict_write = 0
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            nonnegative += tl.sum(((col < end) & (key >= 0x80000000)).to(tl.int32), axis=0)
            positive += tl.sum(((col < end) & (key > 0x80000000)).to(tl.int32), axis=0)
        cutoff = tl.where(nonnegative >= 512, 0x80000000, 0x7fffffff).to(tl.uint32)
        strict_total = tl.where(cutoff == 0x80000000, positive, nonnegative)
        eq_write = strict_total
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            bigger = (col < end) & (key > cutoff)
            equal = (col < end) & (key == cutoff)
            pos = strict_write + tl.cumsum(bigger.to(tl.int32), axis=0) - 1
            tie_pos = eq_write + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, bigger & (pos < 512))
            tl.store(output + row * 512 + tie_pos, col, equal & (tie_pos < 512))
            strict_write += tl.sum(bigger.to(tl.int32), axis=0)
            eq_write += tl.sum(equal.to(tl.int32), axis=0)
    elif truncated_ties:
        # More than 1024 entries may span the cut. The native subset contains
        # every strict winner; fetch the first ties directly from the original row.
        next_pos = strict_count
        start = 0
        while (next_pos < 512) & (start < end):
            col = start + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            equal = (col < end) & (key == cutoff)
            pos = next_pos + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, equal & (pos < 512))
            next_pos += tl.sum(equal.to(tl.int32), axis=0)
            start += 1024


@triton.jit(do_not_specialize=["pitch"])
def _values512(X, Idx, Values, pitch):
    row = tl.program_id(0).to(tl.int64)
    k = row * 512 + tl.arange(0, 512)
    col = tl.load(Idx + k)
    score = tl.load(X + row * pitch + col, col >= 0, other=-float("inf"))
    tl.store(Values + k, score)


@triton.jit
def _emit512(Values, Idx, Perm, Starts, Ends, Out):
    row = tl.program_id(0).to(tl.int64)
    k = row * 512 + tl.arange(0, 512)
    idx = tl.load(Idx + row * 512 + tl.load(Perm + k)).to(tl.int32)
    invalid = tl.load(Values + k) == -float("inf")
    start = tl.load(Starts + row)
    if tl.load(Ends + row) - start <= 512:
        idx = tl.sort(tl.where(invalid, 0x7fffffff, idx), descending=False)
        invalid = idx == 0x7fffffff
    tl.store(Out + k, tl.where(invalid, -1, idx - start))


def select_wide_prefill_topk(logits, starts, lengths, out, *, bounded=True):
    import os

    if logits.ndim != 2 or not logits.is_cuda:
        return False
    rows, width = logits.shape
    if (rows < 2 or not 32768 < width < 2**31 or out.shape != (rows, 512)
            or out.dtype != torch.int32 or out.device != logits.device or out.is_neg()
            or lengths.shape != (rows,) or lengths.dtype != torch.int32
            or lengths.device != logits.device or not lengths.is_contiguous()
            or lengths.is_neg()):
        return False
    with torch.cuda.device(logits.device):
        # Native ragged TopK trusts these device lengths. Use absolute candidates
        # here and translate against starts exactly once during output.
        scan_lengths = (lengths.clamp(0, width) if bounded
                        else torch.full((rows,), width, dtype=torch.int32, device=logits.device))
        # LightOp need not prefer low column IDs at a tied cutoff. Over-select
        # so a tie spanning the entire candidate set can be repaired from logits.
        candidates = select_topk_candidates(logits, starts, lengths, 1024, valid_lengths=scan_lengths)
        if candidates is None:
            return False
        idx = torch.empty((rows, 512), dtype=torch.int64, device=logits.device)
        _order_wide_top512[(rows,)](logits, candidates, scan_lengths, idx, logits.stride(0), num_warps=8)
        # Keep direct writes within the original large, bounded prefill path.
        direct = (bounded and rows >= 128 and out.is_contiguous()
                  and os.getenv("HCU_DSV41_PREFILL_TOP512") == "1"
                  and hcu_env.vllm_custom_ops_allowed())
        if direct:
            # The selector validated contiguous int32 metadata. A row may
            # otherwise overwrite another program's start or end before it loads.
            begin = out.data_ptr()
            end = begin + out.nbytes
            for meta in (starts, lengths):
                addr = meta.data_ptr()
                if addr < end and begin < addr + meta.nbytes:
                    direct = False
                    break
        if direct:
            values = logits.new_empty((rows, 512))
            _values512[(rows,)](logits, idx, values, logits.stride(0), num_warps=4)
        else:
            values = logits.gather(1, idx.clamp_min(0)).masked_fill_(idx < 0, -float('inf'))
        # Both paths must use the same sort and tie handling.
        scores, permutation = values.sort(dim=1, descending=True, stable=True)
        if direct:
            _emit512[(rows,)](scores, idx, permutation, starts, lengths, out, num_warps=4)
            return True
        result = finish_topk(scores, idx.gather(1, permutation), starts, lengths, 512, width)
        if result is None:
            return False
        out.copy_(result)
        return True
