# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sparse FlashMLA forward for the DSA backends.

This local entry returns (output, lse, None) for Triton and Torch. SGLang
1.0 imports its own interface, bound by the mla_kv bridge to the same Triton
implementation with (output, max_logits, lse) statistics.
ops.sglang_mla_sparse=dtk selects the supported native SGLang DTK path:

Contract (flashmla v3 sparse):
- q:        (s_q, H, d_qk) bf16 — one query row per token
- kv:       (pages * page_size, h_kv=1, d_qk) bf16 paged (compressed) pool
- indices:  (s_q, h_kv=1, topk) int32 — token ids INTO the flat kv axis;
            tail padding is -1 and masked out
- sm_scale, d_v (v width < d_qk: the rope channels score but no value),
  attn_sink (per-head zero-valued virtual-key logit), topk_length
            (per-row valid width; rows shorter than topk mask the tail)
- returns   (o [s_q, H, d_v], lse [s_q, H], ?) — third slot ignored upstream

Math is the emu contract everywhere else in this repo: fp32
gather + scores + softmax + p@v, cast back to q dtype.
"""

import torch

__all__ = ["flash_mla_sparse_fwd"]

_CHUNK_MB = None


def _chunk_mb():
    """Per-chunk fp32 working-set budget (MiB) for the row-split emu."""
    global _CHUNK_MB
    if _CHUNK_MB is None:
        try:
            from hcu_adapter.infra import hcu_env

            _CHUNK_MB = max(1, int(hcu_env.resolve("HCU_FLASHMLA_SPARSE_CHUNK_MB")[0]))
        except Exception:
            _CHUNK_MB = 512
    return _CHUNK_MB


def flash_mla_sparse_fwd(
    q,
    kv,
    indices,
    sm_scale: float,
    d_v: int,
    attn_sink=None,
    topk_length=None,
    **_ignored,
):
    if q.dim() != 3:
        raise ValueError(f"flash_mla_sparse (HCU emu): q must be (s_q, H, d), got {q.shape}")
    from hcu_adapter.infra import hcu_config

    backend = hcu_config.load()["ops"].get("sglang_mla_sparse")
    if backend == "dtk":
        from hcu_adapter.kernels.sglang_flashmla_dtk import (
            sparse_fwd,
            supports_sparse,
        )

        if supports_sparse(q, kv, indices, d_v, attn_sink, topk_length):
            return sparse_fwd(q, kv, indices, sm_scale, d_v, topk_length)
    elif backend is None:
        from .dsa_sparse_mla_triton import try_sparse

        result = try_sparse(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
        if result is not None:
            return result[0], result[1], None
    s_q, heads, d_qk = q.shape
    kv_flat = kv.reshape(-1, kv.shape[-2], kv.shape[-1])  # [T_kv, h_kv, d_qk]
    if kv_flat.shape[1] != 1:
        raise ValueError(
            f"flash_mla_sparse (HCU emu): h_kv={kv_flat.shape[1]} unsupported (1 only)"
        )
    if s_q == 0:
        return (
            q.new_empty(0, heads, d_v),
            torch.empty(0, heads, dtype=torch.float32, device=q.device),
            None,
        )
    if not kv_flat.shape[0] or not indices.numel():
        lse = q.new_full((s_q, heads), -torch.inf, dtype=torch.float32)
        if attn_sink is not None:
            lse.copy_(attn_sink.reshape(1, heads))
        return q.new_zeros((s_q, heads, d_v)), lse, None
    idx_all = indices.reshape(s_q, -1)
    topk = idx_all.shape[1]
    tl_all = topk_length.reshape(-1) if topk_length is not None else None
    sink = attn_sink.reshape(1, -1).to(torch.float32) if attn_sink is not None else None

    # The fp32 working set is gather [rows, topk, d_qk] + scores/probs
    # [rows, H, topk]; doing all s_q rows at once OOMs on long chunks
    # (34 GiB @ 8k-token prefill) and during prefill-graph capture. Rows are
    # independent, so split along s_q under a fixed budget.
    per_row = 4 * topk * (d_qk + 3 * heads)
    rows = max(1, min(s_q, (_chunk_mb() << 20) // max(per_row, 1)))
    o = q.new_empty(s_q, heads, d_v)
    lse = torch.empty(s_q, heads, dtype=torch.float32, device=q.device)
    kv0 = kv_flat[:, 0, :]  # token dim is index 0
    ar = torch.arange(topk, device=q.device)[None, :] if tl_all is not None else None
    for s in range(0, s_q, rows):
        e = min(s + rows, s_q)
        idx = idx_all[s:e].to(torch.int64)  # [r, topk]
        valid = (idx >= 0) & (idx < kv_flat.shape[0])
        if tl_all is not None:
            # rows with fewer valid selectors mask the tail as well
            valid &= ar < tl_all[s:e].reshape(-1, 1).to(torch.int64)
        # gather: [r, topk, d_qk] - per-query selected keys/values
        k = kv0[idx.clamp(0, kv_flat.shape[0] - 1)].float().masked_fill_(~valid[..., None], 0)
        scores = torch.einsum("thd,tkd->thk", q[s:e].to(torch.float32), k) * sm_scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        real_lse = torch.logsumexp(scores, dim=-1)  # [r, heads]
        empty = torch.isneginf(real_lse)
        probs = torch.softmax(scores.masked_fill(empty[..., None], 0), dim=-1)  # [r, heads, topk]
        if sink is not None:
            lse_c = torch.logaddexp(real_lse, sink)
            probs = probs * torch.exp(real_lse - lse_c.masked_fill(empty, 0)).unsqueeze(-1)
        else:
            lse_c = real_lse
        probs.masked_fill_(empty[..., None], 0)
        o[s:e] = torch.einsum("thk,tkd->thd", probs, k[..., :d_v]).to(q.dtype)
        lse[s:e] = lse_c
    return o, lse, None
