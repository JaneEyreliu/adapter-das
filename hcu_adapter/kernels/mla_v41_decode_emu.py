# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unfused DeepInfer decode over V4.1 528/288-byte paged caches."""

import inspect

import torch

from .mla_attention_emu import _dequant_main_cache_rows

_V41_WIDTHS = (288, 528)


def sparse_decode(q, k_cache, indices, head_dim_v, softmax_scale, attn_sink=None,
                  topk_length=None, extra_k_cache=None, extra_indices=None,
                  extra_topk_length=None):
    if q.ndim != 4 or indices.ndim != 3:
        raise ValueError("V4.1 sparse decode expects q[B,S,H,D] and indices[B,S,K]")
    batch, seqlen, heads, dim = q.shape
    if batch == 0 or seqlen == 0:
        return (
            q.new_zeros((batch, seqlen, heads, head_dim_v)),
            torch.full((batch, heads, seqlen), -torch.inf, device=q.device),
        )

    def gather(cache, idx, length):
        loc = idx.reshape(batch * seqlen, -1).long()
        valid = (loc >= 0) & (loc < cache.shape[0] * cache.shape[1])
        if length is not None:
            lengths = length.reshape(-1).long()
            if lengths.numel() == 1:
                lengths = lengths.expand(batch * seqlen)
            valid = valid & (torch.arange(loc.shape[-1], device=loc.device)[None, :] < lengths[:, None])
        rows = torch.where(valid, loc, 0)
        kv = torch.nan_to_num(_dequant_main_cache_rows(cache, rows), nan=0.0)
        return kv, valid

    kv, valid = gather(k_cache, indices, topk_length)
    if extra_k_cache is not None:
        extra_kv, extra_valid = gather(extra_k_cache, extra_indices, extra_topk_length)
        kv = torch.cat((kv, extra_kv), 1)
        valid = torch.cat((valid, extra_valid), 1)
    queries = q.float().reshape(batch * seqlen, heads, dim)
    scale = dim ** -0.5 if softmax_scale is None else softmax_scale
    scores = torch.bmm(queries, kv.transpose(1, 2)) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    lonely = lse == float("-inf")
    weights = torch.exp(scores - lse.unsqueeze(-1))
    weights = weights.masked_fill(lonely.unsqueeze(-1), 0.0)
    out = torch.bmm(weights, kv[..., :head_dim_v])
    if attn_sink is not None:
        sink = attn_sink.reshape(-1).float()
        out = out * (1.0 / (1.0 + torch.exp(sink[None, :] - lse))).unsqueeze(-1)
    out = out.masked_fill(lonely.unsqueeze(-1), 0.0).to(q.dtype)
    lse = lse.masked_fill(lonely, float("inf"))
    # lse is flat [B*S, H] (memory order b, s, h); the FlashMLA contract is [B, H, S].
    return (
        out.view(batch, seqlen, heads, head_dim_v),
        lse.view(batch, seqlen, heads).transpose(1, 2).contiguous(),
    )


def wrap_flash_mla_with_kvcache(original):
    signature = inspect.signature(original)
    parameters = signature.parameters
    has_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
    accepted = {name for name, param in parameters.items()
                if param.kind != inspect.Parameter.VAR_KEYWORD}

    def wrapped(*args, **kwargs):
        call_kwargs = kwargs if has_var_kwargs else {
            key: value for key, value in kwargs.items() if key in accepted
        }
        bound = signature.bind_partial(*args, **call_kwargs)
        values = dict(bound.arguments)
        extra = values.pop("kwargs", None) if has_var_kwargs else None
        if extra:
            values.update(extra)
        cache = values.get("k_cache")
        if cache is not None and cache.shape[-1] in _V41_WIDTHS:
            return sparse_decode(
                values["q"],
                cache,
                values["indices"],
                values["head_dim_v"],
                values.get("softmax_scale"),
                attn_sink=values.get("attn_sink"),
                topk_length=values.get("topk_length"),
                extra_k_cache=values.get("extra_k_cache"),
                extra_indices=values.get("extra_indices_in_kvcache"),
                extra_topk_length=values.get("extra_topk_length"),
            )
        return original(*args, **call_kwargs)

    wrapped._hcu_v41_decode = True
    wrapped.__wrapped__ = original
    wrapped.__signature__ = signature
    return wrapped
