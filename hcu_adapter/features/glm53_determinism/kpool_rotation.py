# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run the K writer's 128-point transform on each query head independently."""

import torch
import triton
import triton.language as tl
from sglang.srt.layers.attention.dsa.kpool_fp8_index import _hadamard128


@triton.jit
def _rotate_kernel(src, dst):
    offset = tl.program_id(0).to(tl.int64) * 128 + tl.arange(0, 128)
    x = tl.load(src + offset).to(tl.float32)
    tl.store(dst + offset, _hadamard128(x))


def rotate(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    if x.numel():
        _rotate_kernel[(x.numel() // 128,)](x, out, num_warps=1)
    return out
