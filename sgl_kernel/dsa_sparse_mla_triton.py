# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fixed split-K sparse MQA for DSA. PAGE=0 selects flat token indices."""

import math

import torch

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.glm53_launch import hcu_plugin_active

from .compat import HAS_TRITON

# Block b always belongs to split b % KV_SPLITS, even for a wider padded table.
# At 2048 tokens each split handles two blocks (128 CTAs for 8 rows, H=8).
KV_SPLITS = 16
BLOCK_H = 16
BLOCK_N = 64
_WORKSPACE_FLOATS = 16 * 1024 * 1024  # 64 MiB for FP32 partials and LSE


def _enabled():
    mode, _ = hcu_env.resolve("HCU_DSA_SPARSE_TRITON")
    if mode != "1":
        return mode == "force"
    if hcu_env.resolve("HCU_FA_IMPL")[0] == "emu":
        return False
    return not hcu_plugin_active()


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _effective_length(Lengths, t, sl, limit):
        if Lengths is not None:
            length = tl.load(Lengths + t * sl).to(tl.int64)
            length = tl.where(length > limit, limit, length)
            return tl.where(length < 0, 0, length)
        return limit

    @triton.jit
    def _addresses(KV, row, n, hi, pool_size, sp, st, sj, PAGE: tl.constexpr):
        n = n.to(tl.int64)
        valid = n < hi
        if PAGE:
            page = tl.load(row + (n // PAGE) * sj, valid, 0).to(tl.int64)
            page = tl.where(page < 0, 0, page)
            valid = valid & (page < pool_size)
            offset = tl.where(valid, page, 0) * sp + (n % PAGE).to(tl.int64) * st
        else:
            idx = tl.load(row + n * sj, valid, 0).to(tl.int64)
            valid = valid & (idx >= 0) & (idx < pool_size)
            offset = tl.where(valid, idx, 0) * st
        return KV + offset, valid

    @triton.jit
    def _update(acc, p0, p1, alpha, k0, k1, m0, m1, v_scale):
        d = tl.arange(0, 128)
        v0 = tl.load(k0[:, None] + d[None, :], m0[:, None], 0).to(tl.float32)
        acc = tl.dot(p0, v0 * v_scale, acc * alpha[:, None], input_precision="ieee")
        v1 = tl.load(k1[:, None] + d[None, :], m1[:, None], 0).to(tl.float32)
        return tl.dot(p1, v1 * v_scale, acc, input_precision="ieee")

    @triton.jit
    def _store_tiles(dst, valid, norm, acc0, acc1, acc2, acc3):
        tl.store(dst, acc0 * norm[:, None], valid[:, None])
        tl.store(dst + 128, acc1 * norm[:, None], valid[:, None])
        tl.store(dst + 256, acc2 * norm[:, None], valid[:, None])
        tl.store(dst + 384, acc3 * norm[:, None], valid[:, None])

    # A contiguous table's row stride is its width. Neither its value nor
    # divisibility (including the special case 1) should select a new binary.
    @triton.jit(
        do_not_specialize=["limit", "si", "sj", "sl"],
        do_not_specialize_on_alignment=["limit", "si", "sj", "sl", "Table", "Lengths"],
    )
    def _dsa_sparse_mqa_kernel(
        Q, KV, Table, Lengths, Descale, PartAcc, PartLSE, PartMax, scale, v_scale, pool_size,
        limit: tl.int64, si: tl.int64, sj: tl.int64, sl: tl.int64,
        sq: tl.constexpr, sh: tl.constexpr, sp: tl.constexpr, st: tl.constexpr,
        H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, KV_SPLITS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        h_valid = h < H
        split = tl.program_id(2)
        part = (t * KV_SPLITS + split) * H + h
        hi = _effective_length(Lengths, t, sl, limit)
        first = split * BLOCK_N
        if first >= hi:
            tl.store(PartLSE + part, float("-inf"), h_valid)
            return

        q = Q + t * sq + h * sh
        if Descale is not None:
            v_scale = tl.load(Descale).to(tl.float32)
        elif v_scale is None:
            v_scale = 1.0
        m = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        den = tl.zeros((BLOCK_H,), tl.float32)
        acc0 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc1 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc2 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc3 = tl.zeros((BLOCK_H, 128), tl.float32)
        STEP: tl.constexpr = 64 if D == 576 else 128
        for start in tl.range(first, hi, KV_SPLITS * BLOCK_N, disable_licm=True, num_stages=1):
            # DTK 3.6 cannot reshape a pointer vector. Address both halves
            # directly and normalize them together as one 64-token block.
            n = start + tl.arange(0, BLOCK_N // 2)
            row = Table + t * si
            k0, mask0 = _addresses(KV, row, n, hi, pool_size, sp, st, sj, PAGE)
            k1, mask1 = _addresses(KV, row, n + BLOCK_N // 2, hi, pool_size, sp, st, sj, PAGE)
            s0 = tl.zeros((BLOCK_H, BLOCK_N // 2), tl.float32)
            s1 = tl.zeros((BLOCK_H, BLOCK_N // 2), tl.float32)
            # Reuse each query tile across both halves. Keep the last RoPE
            # tile in the same loop so DTK cannot hoist it into registers.
            for col in tl.range(0, D, STEP, loop_unroll_factor=1, num_stages=1):
                d = col + tl.arange(0, STEP)
                a = tl.load(q[:, None] + d[None, :], h_valid[:, None], 0).to(tl.float32)
                if PAGE:
                    a = a * scale
                b0 = tl.load(k0[:, None] + d[None, :], mask0[:, None], 0).to(tl.float32)
                s0 = tl.dot(a, tl.trans(b0 * v_scale), s0, input_precision="ieee")
                b1 = tl.load(k1[:, None] + d[None, :], mask1[:, None], 0).to(tl.float32)
                s1 = tl.dot(a, tl.trans(b1 * v_scale), s1, input_precision="ieee")
            if not PAGE:
                s0 = s0 * scale
                s1 = s1 * scale
            s0 = tl.where(mask0[None, :], s0, float("-inf"))
            s1 = tl.where(mask1[None, :], s1, float("-inf"))
            m_new = tl.maximum(m, tl.maximum(tl.max(s0, axis=1), tl.max(s1, axis=1)))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m - m_safe)
            p0 = tl.exp(s0 - m_safe[:, None])
            p1 = tl.exp(s1 - m_safe[:, None])
            den = den * alpha + tl.sum(p0, axis=1) + tl.sum(p1, axis=1)
            m = m_new
            acc0 = _update(acc0, p0, p1, alpha, k0, k1, mask0, mask1, v_scale)
            acc1 = _update(acc1, p0, p1, alpha, k0 + 128, k1 + 128, mask0, mask1, v_scale)
            acc2 = _update(acc2, p0, p1, alpha, k0 + 256, k1 + 256, mask0, mask1, v_scale)
            acc3 = _update(acc3, p0, p1, alpha, k0 + 384, k1 + 384, mask0, mask1, v_scale)

        # Only real keys contribute here. The sink is a single virtual key
        # for the entire row and belongs after the split reduction.
        if PartMax is not None:
            tl.store(PartMax + part, m, h_valid)
        tl.store(PartLSE + part, m + tl.log(den), h_valid)
        norm = 1.0 / tl.where(den > 0, den, 1.0)
        dst = PartAcc + part[:, None] * 512 + tl.arange(0, 128)[None, :]
        _store_tiles(dst, h_valid, norm, acc0, acc1, acc2, acc3)

    @triton.jit(
        do_not_specialize=["limit", "sl"],
        do_not_specialize_on_alignment=["limit", "sl", "Lengths"],
    )
    def _dsa_sparse_mqa_merge_kernel(
        PartAcc, PartLSE, PartMax, Lengths, Sink, Out, LSE, MaxLogits, log_scale: tl.constexpr,
        limit: tl.int64, sl: tl.int64,
        so: tl.constexpr, soh: tl.constexpr, H: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, KV_SPLITS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        h_valid = h < H
        hi = _effective_length(Lengths, t, sl, limit)
        # Active splits are exactly the prefix with s * BLOCK_N < hi. Never
        # read the uninitialized PartAcc of an empty split, even on replay.
        end = tl.where(hi < KV_SPLITS * BLOCK_N, hi, KV_SPLITS * BLOCK_N)
        maximum = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        m = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        den = tl.zeros((BLOCK_H,), tl.float32)
        acc0 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc1 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc2 = tl.zeros((BLOCK_H, 128), tl.float32)
        acc3 = tl.zeros((BLOCK_H, 128), tl.float32)
        for first in tl.range(0, end, BLOCK_N, loop_unroll_factor=1, num_stages=1):
            s = first // BLOCK_N
            part = (t * KV_SPLITS + s) * H + h
            if PartMax is not None:
                maximum = tl.maximum(maximum, tl.load(PartMax + part, h_valid, float("-inf")))
            local = tl.load(PartLSE + part, h_valid, float("-inf"))
            m_new = tl.maximum(m, local)
            safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m - safe)
            beta = tl.exp(local - safe)
            den = den * alpha + beta
            m = m_new
            src = PartAcc + part[:, None] * 512 + tl.arange(0, 128)[None, :]
            acc0 = acc0 * alpha[:, None] + tl.load(src, h_valid[:, None], 0) * beta[:, None]
            acc1 = acc1 * alpha[:, None] + tl.load(src + 128, h_valid[:, None], 0) * beta[:, None]
            acc2 = acc2 * alpha[:, None] + tl.load(src + 256, h_valid[:, None], 0) * beta[:, None]
            acc3 = acc3 * alpha[:, None] + tl.load(src + 384, h_valid[:, None], 0) * beta[:, None]

        lse = m + tl.log(den)
        norm = 1.0 / tl.where(den > 0, den, 1.0)
        # SGLang's FlashMLA statistics exclude the sink. The local two-output
        # API instead reports the denominator used for the final output.
        if MaxLogits is not None:
            tl.store(MaxLogits + t * H + h, maximum * log_scale, h_valid)
            tl.store(LSE + t * H + h, lse * log_scale, h_valid)
        if Sink is not None:
            sink = tl.load(Sink + h, h_valid, float("-inf")).to(tl.float32)
            real_lse = lse
            high = tl.maximum(real_lse, sink)
            safe = tl.where(high == float("-inf"), 0.0, high)
            lse = safe + tl.log(tl.exp(real_lse - safe) + tl.exp(sink - safe))
            lse = tl.where(sink == float("inf"), sink, lse)
            safe_lse = tl.where(den > 0, lse, 0.0)
            norm = norm * tl.exp(real_lse - safe_lse)
        if MaxLogits is None:
            tl.store(LSE + t * H + h, lse, h_valid)
        dst = Out + t * so + h[:, None] * soh + tl.arange(0, 128)[None, :]
        _store_tiles(dst, h_valid, norm, acc0, acc1, acc2, acc3)


def _compatible(q, kv, table, lengths, scale):
    ints = (torch.int32, torch.int64)
    return (
        q.ndim == 3 and q.numel() > 0 and q.dtype in (torch.float16, torch.bfloat16)
        and kv.dtype == q.dtype and kv.shape[-2:] == (1, q.shape[-1])
        and q.stride(-1) == kv.stride(-1) == 1
        and table.ndim == 2 and table.shape[0] == q.shape[0] and table.dtype in ints
        and kv.device == table.device == q.device and isinstance(scale, (float, int))
        and (lengths is None or (lengths.device == q.device and lengths.dtype in ints
                                and lengths.numel() == q.shape[0]))
    )


def _launch(q, kv, table, lengths, scale, *, page=0, sink=None, descale=None, out=None,
            use_legacy=None):
    rows, heads, dim = q.shape
    # Reuse the same scratch buffers on this stream. Only the row origin
    # moves between launches, never the split assignment or reduction order.
    partial_width = 514 if use_legacy is not None else 513
    batch = min(rows, _WORKSPACE_FLOATS // (KV_SPLITS * heads * partial_width))
    if not batch:
        return None
    if out is not None and batch < rows:
        # An earlier batch must not overwrite the inputs of a later batch.
        for src in (q, kv, table, lengths, descale, sink):
            if torch.is_tensor(src) and torch._C._overlaps(out, src):
                return None
    if lengths is not None:
        lengths = lengths.reshape(-1)
    factor = None
    if descale is not None and not torch.is_tensor(descale):
        factor, descale = float(descale), None
    if out is None:
        out = torch.empty((rows, heads, 512), device=q.device, dtype=q.dtype)
    lse = torch.empty((rows, heads), device=q.device, dtype=torch.float32)
    part_acc = torch.empty((batch, KV_SPLITS, heads, 512), device=q.device, dtype=torch.float32)
    part_lse = torch.empty((batch, KV_SPLITS, heads), device=q.device, dtype=torch.float32)
    maximum = part_max = None
    if use_legacy is not None:
        maximum = torch.empty_like(lse)
        part_max = torch.empty_like(part_lse)
    log_scale = math.log2(math.e) if use_legacy else 1.0
    limit = table.shape[1] * page if page else table.shape[1]
    sl = lengths.stride(0) if lengths is not None else 0
    config = {"H": heads, "BLOCK_H": BLOCK_H, "BLOCK_N": BLOCK_N, "KV_SPLITS": KV_SPLITS,
                  "num_warps": 4, "num_stages": 1}
    with torch.cuda.device(q.device):
        for start in range(0, rows, batch):
            count = min(rows - start, batch)
            grid = (count, triton.cdiv(heads, BLOCK_H))
            q_rows, table_rows, lens, dst, stats, maxima = q, table, lengths, out, lse, maximum
            if batch < rows:
                block = slice(start, start + count)
                q_rows, table_rows = q[block], table[block]
                lens = None if lengths is None else lengths[block]
                dst, stats = out[block], lse[block]
                if maximum is not None:
                    maxima = maximum[block]
            _dsa_sparse_mqa_kernel[(*grid, KV_SPLITS)](
                q_rows, kv, table_rows, lens, descale, part_acc, part_lse, part_max, float(scale), factor,
                kv.shape[0], limit, *table.stride(), sl, q.stride(0), q.stride(1),
                kv.stride(0), kv.stride(-3), D=dim, PAGE=page, **config,
            )
            _dsa_sparse_mqa_merge_kernel[grid](
                part_acc, part_lse, part_max, lens, sink, dst, stats, maxima, log_scale, limit, sl,
                out.stride(0), out.stride(-2), **config,
            )
    if maximum is not None:
        return out, maximum, lse
    return out, lse


def _available(q):
    return HAS_TRITON and torch.version.hip is not None and q.is_cuda and _enabled()


def _non_overlapping(out):
    # Accept padded and transposed layouts only when each successive stride
    # clears the complete span of the faster dimensions.
    if out.is_contiguous():
        return True
    span = 1
    for stride, size in sorted(zip(out.stride(), out.shape)):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def try_paged(q, kv, table, lengths, scale, descale, cu_q, max_q, out):
    """Return None outside the single-query contract. Never read KV lengths on host."""
    if not _available(q) or kv is None or table is None or lengths is None:
        return None
    if q.ndim == 4 and q.shape[1] == 1:
        q = q[:, 0]
    scale = 512 ** -0.5 if scale is None else scale
    if (kv.ndim != 4 or kv.shape[1] <= 0 or q.ndim != 3 or q.shape[-1] != 512
            or not _compatible(q, kv, table, lengths, scale)):
        return None
    if max_q is not None and (not isinstance(max_q, int) or max_q != 1):
        return None
    if cu_q is not None:
        if cu_q.shape != (q.shape[0] + 1,) or cu_q.dtype not in (torch.int32, torch.int64):
            return None
        # When max_q=1, M packed tokens in M windows prove unit steps. For
        # ambiguous eager layouts also rule out empty + multi-token windows.
        if max_q is None:
            if q.is_cuda and torch.cuda.is_current_stream_capturing():
                return None
            if not torch.equal(cu_q, torch.arange(cu_q.numel(), device=cu_q.device)):
                return None
    if torch.is_tensor(descale):
        if descale.numel() != 1 or descale.device != q.device:
            return None
    elif descale is not None and not isinstance(descale, (float, int)):
        return None
    if out is not None and (
        out.shape not in (q.shape, (q.shape[0], 1, *q.shape[1:]))
        or out.device != q.device or out.dtype != q.dtype or out.stride(-1) != 1
        or not _non_overlapping(out)
    ):
        return None
    return _launch(q, kv, table, lengths, scale, page=kv.shape[1], descale=descale, out=out)


def try_sparse(q, kv, indices, scale, d_v, sink, lengths, *, use_legacy=None):
    if not _available(q) or d_v != 512 or q.shape[-1] not in (512, 576):
        return None
    if indices.ndim == 3 and indices.shape[1] == 1:
        indices = indices[:, 0]
    if kv.ndim == 4 and kv.stride(0) == kv.shape[1] * kv.stride(1):
        kv = kv.flatten(0, 1)
    if kv.ndim != 3 or not _compatible(q, kv, indices, lengths, scale):
        return None
    if sink is not None:
        if sink.numel() != q.shape[1] or sink.device != q.device:
            return None
        sink = sink.contiguous()
    return _launch(q, kv, indices, lengths, scale, sink=sink, use_legacy=use_legacy)
