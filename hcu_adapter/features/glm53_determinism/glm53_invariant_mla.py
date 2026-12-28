# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fixed FP32 reduction tiles for unquantized KPool projections on HIP."""

import triton
import triton.language as tl


@triton.jit
def _bmm_fp32(
    lhs, rhs, output, m, n, k, ab, am, ak, bb, bk, bn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tile, batch = tl.program_id(0), tl.program_id(1)
    n_tiles = tl.cdiv(n, BN)
    row = (tile // n_tiles) * BM + tl.arange(0, BM)
    col = (tile % n_tiles) * BN + tl.arange(0, BN)
    red = tl.arange(0, BK)
    a = lhs + batch.to(tl.int64) * ab + row[:, None] * am + red[None, :] * ak
    b = rhs + batch.to(tl.int64) * bb + red[:, None] * bk + col[None, :] * bn
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(k, BK)):
        valid_k = red + block * BK < k
        left = tl.load(a + block * BK * ak, (row[:, None] < m) & valid_k[None, :], 0)
        right = tl.load(b + block * BK * bk, valid_k[:, None] & (col[None, :] < n), 0)
        acc = tl.dot(left, right, acc, input_precision="ieee")
    dst = output + batch.to(tl.int64) * m * n + row[:, None] * n + col[None, :]
    tl.store(dst, acc, (row[:, None] < m) & (col[None, :] < n))


def fp32_bmm(lhs, rhs):
    """FP32 scores and value contraction without batch-dependent splitting."""
    batch, m, k = lhs.shape
    n = rhs.shape[-1]
    output = lhs.new_empty((batch, m, n))
    _bmm_fp32[(triton.cdiv(m, 16) * triton.cdiv(n, 32), batch)](
        lhs, rhs, output, m, n, k, *lhs.stride(), *rhs.stride(),
        BM=16, BN=32, BK=16, num_warps=4, num_stages=1,
    )
    return output
