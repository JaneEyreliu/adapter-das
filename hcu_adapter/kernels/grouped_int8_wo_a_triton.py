# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 WO-A with token-major output.

Attention has already applied inverse RoPE. Each token/group retains its
own symmetric activation scale; integer weights and channel scales are used
without dequantizing the checkpoint into another weight representation.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_grouped_wo_a(
    X, Q, S, M: tl.constexpr, G: tl.constexpr, K: tl.constexpr,
    ROW_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    group, row = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + row * ROW_STRIDE + group * K + k, k < K, other=0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    scale = tl.div_rn(maximum, 127.)
    inverse = tl.where(maximum == 0., 0., tl.div_rn(127., maximum))
    value = x * inverse
    lower = tl.floor(value)
    fraction = value - lower
    increment = (fraction > .5) | ((fraction == .5) & ((lower.to(tl.int32) & 1) != 0))
    rounded = lower + increment.to(tl.float32)
    code = tl.minimum(tl.maximum(rounded, -128.), 127.).to(tl.int8)
    tl.store(Q + (group * M + row) * K + k, code, k < K)
    tl.store(S + group * M + row, scale)


@triton.jit
def _grouped_int8_wo_a_mm(
    Q, S, W, WS, Y, M: tl.constexpr, G: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    group = tl.program_id(0)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + kk
        a = tl.load(Q + (group * M + rows[:, None]) * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0)
        b = tl.load(W + k[:, None] * WK + (group * N + cols[None, :]) * WN,
                    (k[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
    sx = tl.load(S + group * M + rows, rows < M, other=0.)
    sw = tl.load(WS + group * N + cols, cols < N, other=0.)
    y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    tl.store(Y + rows[:, None] * (G * N) + group * N + cols[None, :],
             y, (rows[:, None] < M) & (cols[None, :] < N))


def supported(x, weight, weight_scale, groups, rank):
    """Metadata-only gate; other layouts keep the consumer's native path."""
    if (x.ndim != 3 or x.dtype != torch.bfloat16 or not x.is_cuda
            or groups < 1 or rank < 1 or x.shape[1] * x.shape[2] % groups):
        return False
    width = x.shape[1] * x.shape[2] // groups
    return (
        0 < width <= 8192
        and x.stride(2) == 1 and x.stride(1) == x.shape[2]
        and x.stride(0) >= groups * width
        and x.shape[0] * x.stride(0) < 2**31
        and x.shape[0] * groups * rank < 2**31
        and weight.device == x.device and weight.dtype == torch.int8
        and weight.shape == (width, groups * rank)
        and weight.numel() < 2**31
        and weight.stride() == (1, width)
        and weight_scale.device == x.device and weight_scale.dtype == torch.float32
        and weight_scale.numel() == groups * rank and weight_scale.is_contiguous()
    )


def _apply(x, weight, weight_scale, groups, rank, *, config=None):
    """Project strided BF16 [M, H, D] to contiguous BF16 [M, G*R].

    The caller supplies only the live heads (H*D == G*K). Stride across
    tokens may include padding. This entry point does not perform WO-B.
    """
    rows, heads, dim = x.shape
    width = heads * dim // groups
    codes = torch.empty((groups, rows, width), dtype=torch.int8, device=x.device)
    scales = torch.empty((groups, rows), dtype=torch.float32, device=x.device)
    output = torch.empty((rows, groups * rank), dtype=x.dtype, device=x.device)
    if rows:
        _quantize_grouped_wo_a[(groups, rows)](
            x, codes, scales, rows, groups, width, x.stride(0),
            triton.next_power_of_2(width), num_warps=4, enable_fp_fusion=False,
        )
        # Reuse weights across enough rows as M grows, while keeping the
        # reduction tile within the gfx938 shared-memory budget. These ranges
        # cover tails and graph-padding sizes; they do not select exact batches.
        if config is None:
            if rows <= 16:
                config = (16, 64, 256, 4)
            elif rows <= 32:
                config = (32, 64, 256, 4)
            elif rows <= 64:
                config = (64, 64, 256, 4)
            elif rows <= 128:
                config = (128, 128, 256, 8)
            elif rows <= 384:
                config = (128, 128, 128, 8)
            else:
                config = (256, 256, 128, 16)
        bm, bn, bk, warps = config
        _grouped_int8_wo_a_mm[(groups, triton.cdiv(rows, bm), triton.cdiv(rank, bn))](
            codes, scales, weight, weight_scale, output, rows, groups, rank, width,
            weight.stride(0), weight.stride(1), bm, bn, bk,
            num_warps=warps, num_stages=2, enable_fp_fusion=False,
        )
    return output


@torch.library.custom_op("hcu::grouped_int8_wo_a", mutates_args=())
def grouped_int8_wo_a(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    groups: int, rank: int,
) -> torch.Tensor:
    """Opaque, graph-safe two-launch projection for admitted BF16/INT8 inputs."""
    if not supported(x, weight, weight_scale, groups, rank):
        raise ValueError("Unsupported grouped INT8 WO-A layout")
    with torch.cuda.device(x.device):
        return _apply(x, weight, weight_scale, groups, rank)


@grouped_int8_wo_a.register_fake
def _fake(x, weight, weight_scale, groups, rank):
    return x.new_empty((x.shape[0], groups * rank))
