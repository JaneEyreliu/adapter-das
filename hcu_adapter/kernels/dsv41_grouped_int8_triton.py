# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 output projection for gfx938."""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _fast_in_quant_int8(x_ptr, xq_ptr, scale_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row_id.to(tl.int64) * N + cols).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = libdevice.nearbyint(x_q).to(tl.int8)
    tl.store(xq_ptr + row_id.to(tl.int64) * N + cols, x_q)
    tl.store(scale_ptr + row_id, scale_x)


@triton.jit
def _grouped_int8_decode_sk1(
    codes, weight, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    mask_m = m < rows
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + k[None, :].to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + k[:, None].to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(width // bk):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, mask=mask_m, other=0.0).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs[:, None] * ws[None, :]).to(tl.bfloat16)
    tl.store(
        out + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64),
        v, mask=mask_m[:, None],
    )


@triton.jit
def _grouped_int8_splitk_s1(
    codes, weight, partial, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, split_k: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    group = tl.program_id(1)
    pid_k = tl.program_id(2)
    num_n = rank // bn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    k_tiles = width // bk
    t_start = (pid_k * k_tiles) // split_k
    t_end = ((pid_k + 1) * k_tiles) // split_k

    m = pid_m * bm + tl.arange(0, bm)
    n = pid_n * bn + tl.arange(0, bn)
    k = tl.arange(0, bk)
    mask_m = m < rows

    base_k = t_start * bk
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + (base_k + k[None, :]).to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + (base_k + k[:, None]).to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(t_start, t_end):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk

    out_cols = groups * rank
    p_base = pid_k.to(tl.int64) * rows * out_cols
    p_ptrs = partial + p_base + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64)
    tl.store(p_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _grouped_int8_splitk_s2_bf16(
    partial, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr, block_n: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    group = tl.program_id(2)
    n = pid_n * block_n + tl.arange(0, block_n)
    out_cols = groups * rank
    stride_s = tl.full((), 1, tl.int64) * rows * out_cols
    base = (row.to(tl.int64) * groups + group) * rank + n.to(tl.int64)
    acc = tl.zeros((block_n,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + group).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16)
    tl.store(out + base, v)


@triton.jit
def _grouped_int8_splitk_s2_quant(
    partial, row_scale, channel_scale, z_q, z_s, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr,
):
    row = tl.program_id(0)
    OUT_COLS: tl.constexpr = groups * rank
    cols = tl.arange(0, OUT_COLS)
    grp = cols // rank

    stride_s = tl.full((), 1, tl.int64) * rows * OUT_COLS
    base = row.to(tl.int64) * OUT_COLS + cols.to(tl.int64)
    acc = tl.zeros((OUT_COLS,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + grp).to(tl.float32)
    ws = tl.load(channel_scale + cols).to(tl.float32)
    # Match unfused BF16 WO-A output followed by symmetric dynamic per-token INT8 quant.
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.abs(v), axis=0)
    scale = absmax / 127.0
    inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
    q = libdevice.nearbyint(v * inv)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(z_q + base, q)
    tl.store(z_s + row, scale)


@triton.jit
def _grouped_int8(codes, weight, row_scale, channel_scale, out, rows,
                  pitch: tl.constexpr, groups: tl.constexpr, rank: tl.constexpr,
                  width: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    a = codes + (m[:, None] * groups + group) * pitch + k[None, :]
    b = weight + (group * rank + n[None, :]) * width + k[:, None]
    acc = tl.full((bm, bn), 0, tl.int32)
    for tile in range(tl.cdiv(width, bk)):
        live_k = (width % bk == 0) | (tile * bk + k < width)
        live_n = (rank % bn == 0) | (n < rank)
        av = tl.load(a, (m[:, None] < rows) & live_k[None, :], other=0)
        bv = tl.load(b, live_k[:, None] & live_n[None, :], other=0)
        acc = tl.dot(av, bv, acc)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, m < rows, other=0)
    ws = tl.load(channel_scale + group * rank + n, (rank % bn == 0) | (n < rank), other=0)
    v = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(out + (m[:, None] * groups + group) * rank + n[None, :], v,
             (m[:, None] < rows) & ((rank % bn == 0) | (n < rank))[None, :])


@lru_cache(maxsize=1)
def _quantizer():
    try:
        from lightop._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8
    except ImportError:
        return None
    if (not isinstance(_per_token_quant_int8, triton.runtime.JITFunction)
            or _per_token_quant_int8.arg_names != ['x_ptr', 'xq_ptr', 'scale_ptr', 'stride_x',
                                                   'stride_xq', 'N', 'BLOCK']):
        return None
    return _per_token_quant_int8


def supports_grouped_projection(device):
    return device.type == 'cuda' and _supported_device(device.index)


def _quantize_wo_a(x, quantize, pitch):
    # A 4096-row PCP8 step has 32768 independent reductions. Two
    # wavefronts per row reduce cross-wave synchronization on gfx938.
    rows = x.shape[0]
    codes = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    scales = torch.empty(rows * 8, dtype=torch.float32, device=x.device)
    quantize[(rows * 8,)](x, codes, scales, 4096, pitch, 4096, 4096,
                          num_warps=2 if rows == 4096 else 8, num_stages=1)
    return codes, scales


def _logical_inputs(x, weight, scale):
    # A contiguous negative view still exposes the unnegated data pointer.
    return x.resolve_neg(), weight.resolve_neg(), scale.resolve_neg()


def try_grouped_projection(x, weight, scale):
    if (not x.is_cuda or x.ndim != 3 or x.shape[1:] != (8, 4096)
            or not 128 <= x.shape[0] <= 16384 or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or weight.shape != (8192, 4096)
            or weight.dtype != torch.int8 or not weight.is_contiguous()
            or scale.shape != (8192, 1) or scale.dtype != torch.float32 or not scale.is_contiguous()
            or x.device != weight.device or x.device != scale.device
            or not _supported_device(x.device.index)):
        return None
    quantize = _quantizer()
    if quantize is None:
        return None
    with torch.cuda.device(x.device):
        return _prefill_projection(x, weight, scale, quantize)


def _prefill_projection(x, weight, scale, quantize):
    x, weight, scale = _logical_inputs(x, weight, scale)
    rows = x.shape[0]
    # The 64-byte pad breaks the 32 KiB row stride on full prefill batches.
    pitch = 4160 if rows >= 2048 else 4096
    codes, scales = _quantize_wo_a(x, quantize, pitch)
    out = x.new_empty((rows, 8, 1024))
    # For exactly one 128-row block, a narrower output tile increases
    # parallelism and the longer reduction tile reduces loop iterations.
    # A padded 257-row replay also benefits from the narrower output tile.
    bn, bk = (128, 128) if rows in (128, 257) else (256, 64)
    _grouped_int8[(triton.cdiv(rows, 128), triton.cdiv(1024, bn), 8)](
        codes, weight, scales, scale, out, rows, pitch, 8, 1024, 4096, 128, bn, bk,
        num_warps=8, matrix_instr_nonkdim=16)
    return out


def _decode_wo_a_eligible(x, weight, scale):
    return (
        x.is_cuda
        and x.ndim == 3
        and x.shape[1:] == (8, 4096)
        and 1 <= x.shape[0] <= 48
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.shape == (8192, 4096)
        and weight.dtype == torch.int8
        and weight.is_contiguous()
        and scale.shape in ((8192, 1), (8192,))
        and scale.dtype == torch.float32
        and scale.is_contiguous()
        and x.device == weight.device == scale.device
        and _supported_device(x.device.index)
    )


def grouped_projection_quantized(x, weight, scale):
    """Fused WO-A grouped INT8 projection + per-token dynamic INT8 output quant.

    Returns ``(z_q [M, 8192] int8, z_s [M, 1] fp32)`` bit-identical to running
    ``grouped_projection(x, weight, scale).flatten(1)`` followed by symmetric
    dynamic per-token INT8 quantization, eliminating the intermediate BF16 HBM
    round-trip and separate WO-B activation quantization launch. Returns None
    when inputs fall outside the verified gfx938 decode contract.
    """
    if not _decode_wo_a_eligible(x, weight, scale):
        return None
    with torch.cuda.device(x.device):
        return _quantized_projection(x, weight, scale)


def _quantized_projection(x, weight, scale):
    x, weight, scale = _logical_inputs(x, weight, scale)
    rows = x.shape[0]
    bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
    codes = torch.empty((rows * 8, 4096), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows * 8,), dtype=torch.float32, device=x.device)
    _fast_in_quant_int8[(rows * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
    split_k, bn, bk = 2, 128, 256
    partial = torch.empty((split_k, rows, 8192), dtype=torch.int32, device=x.device)
    _grouped_int8_splitk_s1[(triton.cdiv(rows, bm) * (1024 // bn), 8, split_k)](
        codes, weight, partial, rows, 8, 1024, 4096, bm, bn, bk, split_k,
        num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
    )
    z_q = torch.empty((rows, 8192), dtype=torch.int8, device=x.device)
    z_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _grouped_int8_splitk_s2_quant[(rows,)](
        partial, scales, scale, z_q, z_s, rows, 8, 1024, split_k,
        num_warps=8, num_stages=1,
    )
    return z_q, z_s


def grouped_projection(x, weight, scale):
    # Triton reads the active device and stream when it launches a kernel.
    with torch.cuda.device(x.device):
        return _grouped_projection(x, weight, scale)


def _grouped_projection(x, weight, scale):
    from lightop.quant import per_token_quant_int8

    x, weight, scale = _logical_inputs(x, weight, scale)
    rows, groups, width = x.shape
    rank = weight.shape[0] // groups
    if _decode_wo_a_eligible(x, weight, scale):
        bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
        codes = torch.empty((rows * 8, 4096), dtype=torch.int8, device=x.device)
        scales = torch.empty((rows * 8,), dtype=torch.float32, device=x.device)
        _fast_in_quant_int8[(rows * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
        result = x.new_empty((rows, 8, 1024))
        if rows <= 16:
            split_k, bn, bk = 2, 128, 256
            partial = torch.empty((split_k, rows, 8192), dtype=torch.int32, device=x.device)
            _grouped_int8_splitk_s1[(triton.cdiv(rows, bm) * (1024 // bn), 8, split_k)](
                codes, weight, partial, rows, 8, 1024, 4096, bm, bn, bk, split_k,
                num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
            )
            _grouped_int8_splitk_s2_bf16[(rows, 1024 // 256, 8)](
                partial, scales, scale, result, rows, 8, 1024, split_k, 256,
                num_warps=4, num_stages=1,
            )
        else:
            _grouped_int8_decode_sk1[(triton.cdiv(rows, bm), 1024 // 64, 8)](
                codes, weight, scales, scale, result, rows, 8, 1024, 4096, bm, 64, 256,
                num_warps=4, num_stages=2, matrix_instr_nonkdim=16,
            )
        return result
    result = x.new_empty((rows, groups, rank))
    if rows:
        quantize = None
        if (x.shape == (4096, 8, 4096) and rank == 1024 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and supports_grouped_projection(x.device)):
            quantize = _quantizer()
        if quantize is None:
            codes, scales = per_token_quant_int8(x.reshape(rows * groups, width).contiguous())
        else:
            codes, scales = _quantize_wo_a(x, quantize, width)
        # A full 32K-token PCP8 prefill step supplies 4096 rows per rank.
        # Wider tiles reuse activations across more output channels on gfx938.
        if rows >= 512 and (groups, rank, width) == (8, 1024, 4096) and _supported_device(x.device.index):
            bm, bn, bk, warps = 128, 256, 64, 8
        elif (rows, groups, rank, width) == (257, 8, 1024, 4096) and _supported_device(x.device.index):
            # Bounded replay has only three row tiles. A shorter reduction
            # tile retains INT32 accumulation and is faster on gfx938.
            bm, bn, bk, warps = 128, 128, 128, 8
        elif width >= 256 and rank >= 64 and _supported_device(x.device.index):
            # Decode and its padded verification rows benefit from a longer
            # integer reduction tile. Grow the row tile with the workload so
            # weights are reused instead of reloaded for every 32-row block.
            # This changes scheduling only; quantization and scale order stay
            # identical, including masked row/channel/reduction tails.
            bm = min(128, max(16, triton.next_power_of_2(rows)))
            bn = 64 if bm <= 64 else 128
            processors = torch.cuda.get_device_properties(x.device).multi_processor_count
            while (bm > 16 and
                   groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                bm //= 2
                if bm <= 64:
                    bn = 64
            bk = min(256, max(64, triton.next_power_of_2(width) // 16))
            if (bk == 64 or
                    groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                # Few independent groups/channels cannot fill the device with
                # wide tiles. Short reductions also favor the smaller row tile.
                bm, bn, bk, warps = 32, 64, 64, 4
            else:
                warps = 4 if bm <= 64 else 8
        else:
            bm, bn, bk, warps = 32, 64, 64, 4
        _grouped_int8[(triton.cdiv(rows, bm), triton.cdiv(rank, bn), groups)](
            codes, weight, scales, scale, result, rows, width, groups, rank, width, bm, bn, bk,
            num_warps=warps)
    return result
