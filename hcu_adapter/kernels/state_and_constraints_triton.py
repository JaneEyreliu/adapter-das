# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Triton implementations of the pinned state_and_constraints contracts."""

import torch
import triton
import triton.language as tl

@triton.jit
def _apply_token_bitmask(LOGITS, MASK, ROW_MASK, LOGIT_STRIDE: tl.constexpr, MASK_STRIDE: tl.constexpr,
                         WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(ROW_MASK + row) == 0:
        return
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(MASK + row * MASK_STRIDE + col // 32, col < WIDTH, other=0).to(tl.uint32)
    old = tl.load(LOGITS + row * LOGIT_STRIDE + col, col < WIDTH, other=0.0)
    new = tl.where((bits & (1 << (col % 32))) != 0, old, -float('inf'))
    tl.store(LOGITS + row * LOGIT_STRIDE + col, new, col < WIDTH)


def apply_token_bitmask(logits, bitmask_gpu, row_mask, vocab_size):
    rows = logits.shape[0]
    if not rows or not vocab_size:
        return
    with torch.cuda.device(logits.device):
        _apply_token_bitmask[(rows, triton.cdiv(vocab_size, 512))](
            logits, bitmask_gpu, row_mask, logits.stride(0), bitmask_gpu.stride(0), vocab_size, 512)
