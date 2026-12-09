# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""flash_mla_sparse_fwd emu numerical parity test (DSA decode sparse path).

Builds a reference: for each query row pick topk token ids, gather from a
paged pool, scalar FP64 attention with a separate virtual sink key,
and compare against `sgl_kernel.flash_mla_sparse.flash_mla_sparse_fwd`.
Also exercises -1 tail padding, topk_length clipping, and attn_sink.

Run: python tests/kernels/test_flash_mla_sparse.py
"""

import math
import sys

import torch

def _reference(q, kv_flat, idx, sm_scale, d_v, sink=None, topk_length=None):
    """Independent scalar dot products and an explicit zero-valued sink key."""
    s_q, H, d_qk = q.shape
    outs = torch.empty(s_q, H, d_v, dtype=torch.float64)
    lses = torch.empty(s_q, H, dtype=torch.float64)
    for t in range(s_q):
        limit = idx.shape[1] if topk_length is None else int(topk_length[t])
        # Retain duplicate selectors: they represent distinct softmax entries.
        keys = [kv_flat[int(token), 0].double().tolist()
                for token in idx[t, :limit] if int(token) >= 0]
        for head in range(H):
            query = q[t, head].double().tolist()
            logits = [math.fsum(a * b for a, b in zip(query, key)) * sm_scale
                      for key in keys]
            values = [key[:d_v] for key in keys]
            if sink is not None and math.isfinite(float(sink[head])):
                logits.append(float(sink[head]))
                values.append([0.0] * d_v)
            maximum = max(logits)
            weights = [math.exp(value - maximum) for value in logits]
            denominator = math.fsum(weights)
            lses[t, head] = maximum + math.log(denominator)
            outs[t, head] = torch.tensor([
                math.fsum(weight * value[channel]
                          for weight, value in zip(weights, values)) / denominator
                for channel in range(d_v)
            ], dtype=torch.float64)
    return outs, lses


def _metric(o, ref):
    """Dual metric per test-suite.md: cos (layout bugs destroy it) + maxrel."""
    of, rf = o.double().flatten(), ref.double().flatten()
    denom = of.norm() * rf.norm()
    cos = (of @ rf / denom).item() if denom > 0 else 0.0
    scale = rf.abs().max().item() or 1.0
    maxrel = ((of - rf).abs() / scale).max().item()
    return cos, maxrel


def main():
    from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd

    dev = torch.device("cpu")  # pure-torch emu: identical math on CPU
    generator = torch.Generator().manual_seed(7)
    s_q, H, d_qk, d_v = 8, 3, 576, 512
    pool_tokens, topk = 300, 16
    kv = torch.randn(pool_tokens, 1, d_qk, dtype=torch.bfloat16, generator=generator)
    q = torch.randn(s_q, H, d_qk, dtype=torch.bfloat16, generator=generator)

    # random distinct indices; last two rows get -1 tails
    idx = torch.stack(
        [torch.randperm(pool_tokens, generator=generator)[:topk] for _ in range(s_q)]
    ).to(torch.int32)
    idx[-1, 8:] = -1
    idx[-2, 12:] = -1
    topk_length = torch.tensor([topk] * (s_q - 2) + [8, 12], dtype=torch.int32)

    scale = d_qk**-0.5
    sink = torch.randn(H, generator=generator) * 1e-3

    fails = 0
    for label, sink_on, tkl in (
        ("plain", None, None),
        ("sink", sink.clone(), None),
        ("sink-sentinel", torch.full((H,), -1e30), None),
        ("tailpad", None, topk_length.clone()),
        ("sink+tailpad", sink.clone(), topk_length.clone()),
    ):
        o, lse, _ = flash_mla_sparse_fwd(
            q=q.to(dev),
            kv=kv.to(dev),
            indices=idx.to(dev),
            sm_scale=scale,
            d_v=d_v,
            attn_sink=sink_on,
            topk_length=tkl,
        )
        ref, reference_lse = _reference(q, kv, idx, scale, d_v, sink_on, tkl)
        cos, maxrel = _metric(o, ref)
        lse_ok = torch.allclose(lse.double(), reference_lse, rtol=2e-6, atol=2e-6)
        ok = cos >= 0.9999 and maxrel <= 5e-2 and lse_ok
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(
            f"[{status}] {label}: cos={cos:.6f} maxrel={maxrel:.2e} lse={lse_ok}"
        )
    print(f"flash_mla_sparse emu: {'5/5 PASS' if fails == 0 else f'{5-fails}/5 PASS'}")
    return 1 if fails else 0


def test_sparse_emu_contract():
    """CPU numerical contract; not evidence of HCU kernel execution."""
    assert main() == 0


def test_sparse_duplicate_selectors_and_virtual_sink():
    """Selectors are a multiset; padding and selector order preserve semantics."""
    from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd

    q = torch.zeros(2, 2, 2, dtype=torch.bfloat16)
    kv = torch.tensor([[[2.0, 4.0]], [[6.0, 8.0]], [[100.0, -100.0]]],
                      dtype=torch.bfloat16)
    # The second row changes order. A valid but clipped selector must not count.
    idx = torch.tensor([[0, 1, 0, -1, 2], [0, 0, 1, -1, 2]], dtype=torch.int32)
    lengths = torch.tensor([3, 4], dtype=torch.int32)
    sink = torch.tensor([0.0, -torch.inf])
    expected = torch.tensor([[[2.5, 4.0], [10 / 3, 16 / 3]]] * 2,
                            dtype=torch.float64)
    expected_lse = torch.tensor([[math.log(4), math.log(3)]] * 2,
                                dtype=torch.float64)
    reference, reference_lse = _reference(q, kv, idx, 0.5, 2, sink, lengths)
    torch.testing.assert_close(reference, expected, rtol=0, atol=1e-15)
    torch.testing.assert_close(reference_lse, expected_lse, rtol=0, atol=1e-15)
    output, lse, _ = flash_mla_sparse_fwd(q, kv, idx, 0.5, 2, sink, lengths)
    torch.testing.assert_close(output, expected.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(lse.double(), expected_lse, rtol=2e-6, atol=2e-6)


def test_sparse_rope_channels_score_without_becoming_values():
    """Non-value query channels and the explicit scale affect softmax weights."""
    from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd

    q = torch.tensor([[[0.0, 2.0]]], dtype=torch.bfloat16)
    kv = torch.tensor([[[2.0, 1.0]], [[6.0, -1.0]]], dtype=torch.bfloat16)
    idx = torch.tensor([[0, 1]], dtype=torch.int32)
    sink = torch.tensor([0.0])
    denominator = math.exp(1) + math.exp(-1) + 1
    expected = (2 * math.exp(1) + 6 * math.exp(-1)) / denominator
    reference, reference_lse = _reference(q, kv, idx, 0.5, 1, sink)
    assert math.isclose(float(reference[0, 0, 0]), expected, rel_tol=1e-15)
    output, lse, _ = flash_mla_sparse_fwd(q, kv, idx, 0.5, 1, sink)
    torch.testing.assert_close(output, reference.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(lse.double(), reference_lse, rtol=2e-6, atol=2e-6)


def test_sparse_emu_row_chunks_match_single_pass():
    """HCU_FLASHMLA_SPARSE_CHUNK_MB row split: bitwise equal to one pass."""
    import sgl_kernel.flash_mla_sparse as fms

    s_q, H, d_qk, d_v, pool_tokens, topk = 37, 4, 576, 512, 200, 32
    kv = torch.randn(pool_tokens, 1, d_qk, dtype=torch.bfloat16)
    q = torch.randn(s_q, H, d_qk, dtype=torch.bfloat16)
    idx = torch.stack(
        [torch.randperm(pool_tokens)[:topk] for _ in range(s_q)]
    ).to(torch.int32)
    idx[5, 20:] = -1
    tkl = torch.full((s_q,), topk, dtype=torch.int32)
    tkl[7] = 9
    sink = torch.randn(H) * 1e-3
    saved = fms._CHUNK_MB
    try:
        outs = []
        for budget in (1 << 20, 1):  # one pass vs ~3 rows per chunk
            fms._CHUNK_MB = budget
            outs.append(fms.flash_mla_sparse_fwd(
                q=q, kv=kv, indices=idx, sm_scale=d_qk**-0.5, d_v=d_v,
                attn_sink=sink, topk_length=tkl))
    finally:
        fms._CHUNK_MB = saved
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


def test_sparse_emu_empty_rows():
    """s_q == 0 (idle DP rank / empty extend) returns empty o/lse."""
    from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd

    o, lse, _ = flash_mla_sparse_fwd(
        q=torch.empty(0, 4, 576, dtype=torch.bfloat16),
        kv=torch.randn(64, 1, 576, dtype=torch.bfloat16),
        indices=torch.empty(0, 1, 16, dtype=torch.int32),
        sm_scale=576**-0.5, d_v=512)
    assert o.shape == (0, 4, 512) and o.dtype == torch.bfloat16
    assert lse.shape == (0, 4) and lse.dtype == torch.float32


def _pack_v32_fp8_cache(nope_fp8, scales_fp32, rope_bf16=None):
    parts = [
        nope_fp8.view(torch.uint8),
        scales_fp32.contiguous().view(torch.uint8),
    ]
    if rope_bf16 is not None:
        parts.append(rope_bf16.contiguous().view(torch.uint8))
    return torch.cat(parts, dim=-1)


def _v32_sparse_decode_ref(
    q, nope_fp8, scales_fp32, rope_bf16, indices, head_dim_v, scale, topk_length=None, attn_sink=None
):
    bs, seqlen, heads, _ = q.shape
    k_nope = (nope_fp8.float().reshape(*nope_fp8.shape[:-1], 4, 128) * scales_fp32[..., None]).flatten(-2)
    k_full = torch.cat([k_nope, rope_bf16.float()], dim=-1) if rope_bf16 is not None else k_nope
    k_flat = k_full.reshape(-1, k_full.shape[-1])
    outs, lses = [], []
    for b in range(bs):
        b_outs, b_lses = [], []
        for s in range(seqlen):
            idx = indices[b, s].long()
            valid = idx >= 0
            if topk_length is not None:
                valid = valid & (torch.arange(idx.numel()) < int(topk_length[b]))
            safe = torch.where(valid, idx, 0)
            k = k_flat[safe]
            logits = torch.matmul(q[b, s].float(), k.transpose(0, 1)) * scale
            logits = logits.masked_fill(~valid[None, :], float("-inf"))
            real_lse = torch.logsumexp(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1) if valid.any() else torch.zeros_like(logits)
            lse = real_lse
            if attn_sink is not None:
                sink = attn_sink.reshape(-1).float()
                if sink.numel() == 1:
                    sink = sink.expand(heads)
                lse = torch.logaddexp(real_lse, sink)
                probs = probs * torch.exp(real_lse - lse)[:, None]
            b_outs.append(torch.matmul(probs, k[:, :head_dim_v]).to(q.dtype))
            b_lses.append(lse)
        outs.append(torch.stack(b_outs, dim=0))
        lses.append(torch.stack(b_lses, dim=1))
    return torch.stack(outs, dim=0), torch.stack(lses, dim=0)


def test_fp8_v32_auto_infer_and_rope_tail():
    from sgl_kernel.flash_mla import flash_mla_with_kvcache

    g = torch.Generator().manual_seed(7)
    pages, page_size = 3, 16
    bs, seqlen, heads, nope_dim, rope_dim, d_v = 2, 1, 8, 512, 64, 512
    nope_fp8 = torch.randn(pages, page_size, 1, nope_dim, generator=g).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, page_size, 1, 4, generator=g) * 0.5 + 0.1
    rope = torch.randn(pages, page_size, 1, rope_dim, generator=g).to(torch.bfloat16)
    k_cache = _pack_v32_fp8_cache(nope_fp8, scales, rope)
    assert k_cache.shape[-1] == 656

    q = torch.randn(bs, seqlen, heads, nope_dim + rope_dim, generator=g).to(torch.bfloat16)
    indices = torch.tensor([[[0, 5, 17, 31, -1, -1]], [[2, 19, 40, -1, -1, -1]]], dtype=torch.int32)
    scale = (nope_dim + rope_dim) ** -0.5

    out, lse = flash_mla_with_kvcache(
        q=q, k_cache=k_cache, block_table=None, cache_seqlens=None,
        head_dim_v=d_v, softmax_scale=scale, indices=indices, kv_format=None,
    )
    ref_out, ref_lse = _v32_sparse_decode_ref(q, nope_fp8, scales, rope, indices, d_v, scale)
    assert out.shape == (bs, seqlen, heads, d_v) and lse.shape == (bs, heads, seqlen)
    assert (out.float() - ref_out.float()).abs().max().item() < 2e-2
    assert (lse - ref_lse).abs().max().item() < 1e-4


def test_fp8_v32_attn_sink_scalar_and_per_head():
    from sgl_kernel.flash_mla import flash_mla_with_kvcache

    g = torch.Generator().manual_seed(11)
    pages, page_size = 2, 16
    bs, seqlen, heads, nope_dim, rope_dim, d_v = 2, 1, 8, 512, 64, 512
    nope_fp8 = torch.randn(pages, page_size, 1, nope_dim, generator=g).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, page_size, 1, 4, generator=g) * 0.5 + 0.1
    rope = torch.randn(pages, page_size, 1, rope_dim, generator=g).to(torch.bfloat16)
    k_cache = _pack_v32_fp8_cache(nope_fp8, scales, rope)

    q = torch.randn(bs, seqlen, heads, nope_dim + rope_dim, generator=g).to(torch.bfloat16)
    indices = torch.tensor([[[1, 3, 7, 15]], [[0, 4, 8, -1]]], dtype=torch.int32)
    topk_length = torch.tensor([3, 4], dtype=torch.int32)
    scale = (nope_dim + rope_dim) ** -0.5

    for sink_shape in ((1,), (heads,)):
        sink = torch.randn(*sink_shape, generator=g, dtype=torch.bfloat16) * 2.0
        out, lse = flash_mla_with_kvcache(
            q=q, k_cache=k_cache, block_table=None, cache_seqlens=None,
            head_dim_v=d_v, softmax_scale=scale, indices=indices,
            topk_length=topk_length, attn_sink=sink,
        )
        ref_out, ref_lse = _v32_sparse_decode_ref(
            q, nope_fp8, scales, rope, indices, d_v, scale,
            topk_length=topk_length, attn_sink=sink,
        )
        assert (out.float() - ref_out.float()).abs().max().item() < 2e-2
        assert (lse - ref_lse).abs().max().item() < 1e-4


def test_fp8_v32_no_rope_auto_infer_and_validation():
    from sgl_kernel.flash_mla import flash_mla_with_kvcache
    from sgl_kernel.flash_mla_fp8_emu import sparse_decode

    g = torch.Generator().manual_seed(13)
    pages, page_size = 2, 8
    bs, seqlen, heads, nope_dim, d_v = 1, 1, 4, 512, 512
    nope_fp8 = torch.randn(pages, page_size, 1, nope_dim, generator=g).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, page_size, 1, 4, generator=g) * 0.5 + 0.1
    k_cache = _pack_v32_fp8_cache(nope_fp8, scales, rope_bf16=None)
    assert k_cache.shape[-1] == 528

    q = torch.randn(bs, seqlen, heads, nope_dim, generator=g).to(torch.bfloat16)
    indices = torch.tensor([[[0, 2, 5, -1]]], dtype=torch.int32)
    scale = nope_dim ** -0.5

    out, lse = flash_mla_with_kvcache(
        q=q, k_cache=k_cache, block_table=None, cache_seqlens=None,
        head_dim_v=d_v, softmax_scale=scale, indices=indices,
    )
    ref_out, ref_lse = _v32_sparse_decode_ref(q, nope_fp8, scales, None, indices, d_v, scale)
    assert (out.float() - ref_out.float()).abs().max().item() < 2e-2
    assert (lse - ref_lse).abs().max().item() < 1e-4

    try:
        sparse_decode(q, k_cache, indices, d_v, scale, None, "V32_NO_ROPE", attn_sink=torch.zeros(3))
        raise AssertionError("expected ValueError for mismatched sink width")
    except ValueError as exc:
        assert "sink width" in str(exc)

    try:
        flash_mla_with_kvcache(
            q=q, k_cache=k_cache, block_table=None, cache_seqlens=None,
            head_dim_v=d_v, softmax_scale=scale, indices=indices,
            descale_q=torch.ones(1),
        )
        raise AssertionError("expected NotImplementedError for descale_q")
    except NotImplementedError:
        pass

if __name__ == "__main__":
    sys.exit(main())
