# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Triton BF16xBF16->FP32 GEMM for DeepSeek-V4.1 compressor projection.

Replaces rocBLAS BSS MT128x128x32 (GSU1, ~81-95 us on gfx938) on
(M, 5120) @ (N, 5120)^T -> FP32 (N in {512, 1024}, M <= 256) with a
two-stage Split-K Triton GEMM (~13.8-16.3 us at M=30, 5.0-5.9x).
The fixed reduction order is independent of the batch size within this
contract. Floating-point results can still differ from native torch.mm.
The separate prefill API (256 < M <= 32768) prefers an optional prebuilt
hipBLASLt binding with a single-stage Triton fallback. Neither promises the
fixed reduction order of bf16_to_fp32_mm.
"""
from functools import lru_cache
import os
import threading

import torch
import triton
import triton.language as tl


# Also used by the Plugin to distinguish older, batch-dependent providers.
# Changing the partition at M=65/129 could change the same token's Top-K.
SPLIT_K = 8


@triton.jit
def _bf16_fp32_splitk_kernel(
    A_ptr, B_ptr, P_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_bk, stride_bn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + (k_start + offs_k[None, :])
    b_ptrs = B_ptr + (k_start + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, k_per_split, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    p_ptrs = P_ptr + (pid_k.to(tl.int64) * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _splitk_reduce_fp32_kernel(
    P_ptr, C_ptr, M, N: tl.constexpr, SPLIT_K: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(P_ptr + (k * M + pid_m) * N + offs_n)
    tl.store(C_ptr + pid_m * N + offs_n, acc)


@triton.jit
def _bf16_fp32_prefill_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_bk, stride_bn, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = N // BN
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = pid_m.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=m_mask[:, None])


def _batch_invariant_enabled():
    try:
        import vllm.envs as envs
        if getattr(envs, 'VLLM_BATCH_INVARIANT', False):
            return True
    except ImportError:
        pass
    raw = os.getenv('VLLM_BATCH_INVARIANT', '0').strip().lower()
    return raw not in ('', '0', 'false', 'no', 'off')


def supported(x, weight):
    """Legacy fixed eight-way Split-K admission, including FP4 and CSA2."""
    return _supported(x, weight, 0, 256)


def prefill_supported(x, weight):
    """Explicit opt-in for a different accumulation order on long prefills."""
    return _supported(x, weight, 256, 32768)


def _supported(x, weight, lower, upper):
    if (_batch_invariant_enabled()
            or not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor)
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')
            or x.ndim != 2 or weight.ndim != 2
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_cuda or weight.device != x.device
            or x.is_neg() or weight.is_neg()
            or not x.is_contiguous() or not weight.is_contiguous()
            or not lower < x.shape[0] <= upper
            or x.shape[1] != 5120 or weight.shape[1] != 5120
            or weight.shape[0] not in (512, 1024)):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (torch.version.hip is not None
            and props.gcnArchName.split(':')[0] == 'gfx938')


@lru_cache(maxsize=1)
def _load_hipblaslt_module():
    # The extension owns one handle per host thread. All imports share that
    # binding, so pin it to one device even if a thread changes devices.
    device_index = torch.cuda.current_device()
    try:
        import hcu_tra173_bf16_fp32_lt as binding
    except ModuleNotFoundError as exc:
        if exc.name != 'hcu_tra173_bf16_fp32_lt':
            raise
        return None
    return device_index, binding


def _hipblaslt_module(_init_lock=threading.Lock()):
    # Serialize both cache lookup and publication. Two concurrent lru_cache
    # misses could otherwise each return a different first device.
    with _init_lock:
        return _load_hipblaslt_module()


def _prefill_hipblaslt(x, weight):
    if os.getenv('VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT', '1').strip().lower() in ('0', 'off', 'false', 'no'):
        return None
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return None
    device_index = x.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if device_index != torch.cuda.current_device():
        return None
    provider = _hipblaslt_module()
    if provider is None or provider[0] != device_index:
        return None
    if x.is_neg() or weight.is_neg():
        return None
    result = provider[1].linear_bf16_fp32(x, weight)
    if result is None or result is NotImplemented:
        return None
    if (not isinstance(result, torch.Tensor) or result.device != x.device
            or result.dtype != torch.float32 or result.shape != (x.shape[0], weight.shape[0])):
        raise RuntimeError('hipBLASLt compressor ABI mismatch: expected an FP32 tensor '
                           'of shape (M, N) on the input device')
    return result


def bf16_to_fp32_mm(x, weight):
    """Compute ``torch.mm(x, weight.T, out_dtype=torch.float32)`` with FP32 accumulation."""
    if not supported(x, weight):
        raise ValueError('Unsupported compressor BF16->FP32 GEMM contract')
    m, k = x.shape
    n = weight.shape[0]
    # Triton launches on the current device, independently of the allocation device.
    with torch.cuda.device(x.device):
        bm, bn, bk = 32, 64, 64
        part = torch.empty((SPLIT_K, m, n), dtype=torch.float32, device=x.device)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _bf16_fp32_splitk_kernel[(triton.cdiv(m, bm), n // bn, SPLIT_K)](
            x, weight, part, m, n, k,
            x.stride(0), 1, weight.stride(0),
            BM=bm, BN=bn, BK=bk, SPLIT_K=SPLIT_K,
            num_warps=4, matrix_instr_nonkdim=16,
        )
        _splitk_reduce_fp32_kernel[(m, n // 128)](
            part, out, m, n, SPLIT_K=SPLIT_K, BN=128, num_warps=2,
        )
        return out


def prefill_bf16_to_fp32_mm(x, weight):
    """Project a large prefill with hipBLASLt or single-stage Triton."""
    if not prefill_supported(x, weight):
        raise ValueError('Unsupported prefill compressor BF16->FP32 GEMM contract')
    m, k = x.shape
    n = weight.shape[0]
    with torch.cuda.device(x.device):
        result = _prefill_hipblaslt(x, weight)
        if result is not None:
            return result
        bm, bn, bk, group_m = 128, 128, 64, 8
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _bf16_fp32_prefill_kernel[(triton.cdiv(m, bm) * (n // bn),)](
            x, weight, out, m, n, k,
            x.stride(0), 1, weight.stride(0), out.stride(0),
            BM=bm, BN=bn, BK=bk, GROUP_SIZE_M=group_m,
            num_warps=8, num_stages=2, matrix_instr_nonkdim=16,
        )
        return out
