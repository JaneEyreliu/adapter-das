# SPDX-License-Identifier: Apache-2.0
"""Read and write live FP4 prefill candidate blocks on gfx938."""
import torch
import triton
import triton.language as tl

from .indexer_topk_lightop import select_topk_candidates
from .indexer_topk_post_triton import _supported_device


@triton.jit
def _sort_blocks(candidates, ordered, width: tl.constexpr, stride: tl.constexpr,
                 blocks: tl.constexpr, block_size: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, blocks)
    block = tl.load(candidates + row * stride + col)
    # The upstream mask maps overflow blocks to a single final score.
    edge = tl.cdiv(width, block_size)
    block = tl.where(block < 0, 2147483647, tl.minimum(block, edge))
    tl.store(ordered + row * blocks + col, tl.sort(block))


@triton.jit
def _pack_candidates(logits, ordered, lengths, scores, row_stride: tl.constexpr,
                     width: tl.constexpr, blocks: tl.constexpr, block_size: tl.constexpr,
                     tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    bank = col // block_size
    block = tl.load(ordered + row * blocks + bank)
    previous = tl.load(ordered + row * blocks + bank - 1, bank > 0, other=-1)
    edge = tl.cdiv(width, block_size)
    token = block.to(tl.int64) * block_size + col % block_size
    # The last real block already contains the edge when both are present.
    edge_only = (block == edge) & (previous < edge - 1) & (col % block_size == 0)
    token = tl.where(edge_only, width - 1, token)
    valid = (block != previous) & (token < width) & (token < tl.load(lengths + row))
    score = tl.load(logits + row * row_stride + token, valid, other=-float('inf'))
    tl.store(scores + row * (blocks * block_size) + col, score)


@triton.jit
def _restore_indices(ordered, values, indices, lengths, output, stride: tl.constexpr,
                     width: tl.constexpr, blocks: tl.constexpr, block_size: tl.constexpr,
                     k: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, k)
    idx = tl.load(indices + row * k + lane)
    value = tl.load(values + row * k + lane)
    block = tl.load(ordered + row * blocks + idx // block_size)
    token = tl.minimum(block.to(tl.int64) * block_size + idx % block_size, width - 1).to(tl.int32)
    if tl.load(lengths + row) <= k:
        token = tl.sort(tl.where(value == -float('inf'), 2147483647, token))
        token = tl.where(token == 2147483647, -1, token)
    else:
        token = tl.where(value == -float('inf'), -1, token)
    tl.store(output + row * stride + lane, token)


def select_masked_prefill_topk(logits, lengths, candidates, output, block_size):
    """Return False for layouts outside the checked wide-score prefill path."""
    if logits.ndim != 2:
        return False
    rows, width = logits.shape
    # Short batches can select a different tied-score ordering in torch.topk.
    if (rows < 128 or block_size != 8 or width <= 32768 or logits.dtype != torch.float32
            or not logits.is_cuda or logits.stride(1) != 1
            or candidates.shape != (rows, 2048) or candidates.dtype != torch.int32
            or candidates.stride(1) != 1 or output.shape != (rows, 512)
            or output.stride(1) != 1 or output.dtype != torch.int32
            or lengths.shape != (rows,) or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
            or any(t.device != logits.device for t in (candidates, output, lengths))
            or not _supported_device(logits.device.index)):
        return False
    blocks = candidates.shape[1]
    ordered = torch.empty((rows, blocks), dtype=torch.int32, device=logits.device)
    _sort_blocks[(rows,)](candidates, ordered, width, candidates.stride(0),
                          blocks, block_size, num_warps=8)
    scores = logits.new_empty((rows, blocks * block_size))
    _pack_candidates[(rows, scores.shape[1] // 512)](
        logits, ordered, lengths, scores, logits.stride(0), width, blocks, block_size, 512)
    values, indices = scores.topk(output.shape[1], dim=1)
    _restore_indices[(rows,)](ordered, values, indices, lengths, output, output.stride(0),
                              width, blocks, block_size, output.shape[1])
    return True


@triton.jit
def _prefill_block_scores(
    logits, lengths, scores, upper, out,
    row_stride, out_stride, width, nblocks, pitch,
    write_all: tl.constexpr, tile: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    block = group * tile + tl.arange(0, tile)
    length = tl.minimum(tl.maximum(tl.load(lengths + row), 0), width)
    valid_blocks = tl.cdiv(length, 8)
    token = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    values = tl.load(logits + row * row_stride + token, token < length,
                     other=-float('inf'))
    nan = values != values
    best = tl.max(tl.where(nan, -float('inf'), values), axis=1)
    best = tl.where(tl.sum(nan.to(tl.int32), axis=1) != 0, float('nan'), best)
    best = tl.where((valid_blocks > 0) & (block == valid_blocks - 1),
                    float('inf'), best)
    if write_all:
        # Every block fits in the bank. Retain all scored blocks, with the
        # same newest-block pin and -inf handling as Core.
        selected = tl.where(best != -float('inf'), block, -1)
        tl.store(out + row * out_stride + block, selected, block < 2048)
    else:
        tl.store(scores + row * pitch + block, best, block < nblocks)
        if group == 0:
            tl.store(upper + row, valid_blocks)


@triton.jit
def _store_prefill_blocks(scores, upper, indices, out, pitch, out_stride):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 256) + tl.program_id(1) * 256
    block = tl.load(indices + row * 2048 + lane)
    valid = (block >= 0) & (block < tl.load(upper + row))
    score = tl.load(scores + row * pitch + block, valid, other=-float('inf'))
    tl.store(out + row * out_stride + lane, tl.where(score != -float('inf'), block, -1))


def write_prefill_candidate_blocks(logits, lengths, output, block_size):
    """Write a request-local block bank using causal prefixes and native Top2048."""
    if logits.ndim != 2 or torch.version.hip is None:
        return False
    rows, width = logits.shape
    if (rows == 0 or width <= 0 or block_size != 8 or logits.dtype != torch.float32
            or not logits.is_cuda or logits.stride(1) != 1
            or output.shape != (rows, 2048) or output.dtype != torch.int32
            or output.stride(1) != 1 or lengths.shape != (rows,) or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
            or any(t.device != logits.device or t.is_neg() for t in (output, lengths))
            or logits.is_neg() or not _supported_device(logits.device.index)):
        return False
    blocks = triton.cdiv(width, block_size)
    if blocks <= output.shape[1]:
        _prefill_block_scores[(rows, 8)](
            logits, lengths, output, lengths, output,
            logits.stride(0), output.stride(0), width, blocks, 0, True, 256)
        return True
    # Native LightOp needs aligned score rows. The unscored tail is excluded
    # by the device-side upper bounds.
    pitch = triton.cdiv(blocks, 4) * 4
    scores = logits.new_empty((rows, pitch))
    upper = torch.empty_like(lengths)
    _prefill_block_scores[(rows, triton.cdiv(blocks, 256))](
        logits, lengths, scores, upper, output,
        logits.stride(0), output.stride(0), width, blocks, pitch, False, 256)
    indices = select_topk_candidates(scores, upper, upper, 2048, valid_lengths=upper)
    if indices is None:
        return False
    _store_prefill_blocks[(rows, 8)](scores, upper, indices, output, pitch, output.stride(0))
    return True
