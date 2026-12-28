# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""torch-native DSA top-k functions for sgl_kernel stub (HCU).

sglang's DSA indexer defaults to the sgl-kernel topk backend; only
fast_topk_transform_fused / fast_topk_transform_ragged_fused /
fast_topk_v2 are missing on the HIP build. These torch equivalents keep the
same contract (values in [-inf-masked windows]; -1 padding for short rows;
paged transform gathers the page_size=1 table).
"""

from functools import wraps

import torch

# Set once by the fixed HIP bridge, after plugin ownership is resolved.
_ordered = False
_TEMP_BYTES = 512 * 1024 * 1024


def _chunk_rows(width, k, element_size):
    """Budget explicit temporaries, excluding the input and final output."""
    # One shared int32 column vector. Reserve two bool masks, masked scores
    # and a full value/index sort pair (stable argsort or a topk sort path).
    value_bytes = max(4, element_size)
    per_col = 2 + value_bytes + (value_bytes + 8)
    # Selected values/indices, int32 locals, and room for either reordering
    # or page lookup (int64 addresses, gathered slots and validity masks).
    per_pick = value_bytes + 8 + 4 + 32
    per_row = width * per_col + min(width, k) * per_pick + 64  # row metadata
    return max(1, (_TEMP_BYTES - width * 4) // per_row)


def _select_local(score, lengths, starts, cols, k):
    starts = starts.to(dtype=torch.int32, device=score.device)[:, None]
    lengths = lengths.to(dtype=torch.int32, device=score.device)[:, None]
    invalid = cols < starts
    invalid.logical_or_(cols >= starts + lengths)
    masked = score.masked_fill(invalid, float("-inf"))
    del invalid

    if _ordered:
        # Break ties by column, then emit selected columns in logical order.
        width = score.shape[1]
        idx = torch.argsort(masked, descending=True, stable=True)[:, :k]
        padding = masked.gather(1, idx) == float("-inf")
        idx = idx.masked_fill(padding, width).sort(dim=1).values
        padding = idx == width
    else:
        values, idx = torch.topk(masked, k, dim=-1)
        padding = values == float("-inf")
    return idx.to(torch.int32).sub_(starts).masked_fill_(padding, -1)


def _page_indices(local, table, cu_seqlens_q, r0):
    r1 = r0 + local.shape[0]
    safe = local.clamp_min(0).long()
    # Packed requests can have zero queries even when requests == rows.
    # Search with global query IDs, without expanding the entire page table.
    if cu_seqlens_q is not None and table.shape[0] == cu_seqlens_q.numel() - 1:
        rows = torch.arange(r0, r1, device=local.device, dtype=cu_seqlens_q.dtype)
        requests = torch.searchsorted(cu_seqlens_q[1:], rows, right=True)[:, None]
        valid = (local >= 0) & (local < table.shape[1]) & (requests < table.shape[0])
        requests.clamp_max_(table.shape[0] - 1)
        safe.clamp_max_(table.shape[1] - 1)
        gathered = table[requests, safe]
    else:
        valid = local >= 0
        gathered = table[r0:r1].gather(1, safe)
    return torch.where(valid, gathered.to(torch.int32), -1)


def _topk_local_indices(
    score, lengths, topk, row_starts=None, *, page_table=None, cu_seqlens_q=None, offsets=None,
):
    """Select within [start, start + length), mapping each block before release."""
    batch, width = score.shape
    out = score.new_full((batch, topk), -1, dtype=torch.int32)
    k = min(topk, width)
    if batch == 0 or k == 0 or (page_table is not None and page_table.numel() == 0):
        return out

    lengths = lengths.expand(batch)
    if row_starts is None:
        row_starts = score.new_zeros(1, dtype=torch.int32)
    starts = row_starts.expand(batch)
    if offsets is not None:
        offsets = offsets.reshape(-1, 1).expand(batch, 1)
    cols = torch.arange(width, dtype=torch.int32, device=score.device)
    chunk_rows = _chunk_rows(width, k, score.element_size())
    for r0 in range(0, batch, chunk_rows):
        rows = slice(r0, r0 + chunk_rows)
        local = _select_local(score[rows], lengths[rows], starts[rows], cols, k)
        if page_table is not None:
            local = _page_indices(local, page_table, cu_seqlens_q, r0)
        elif offsets is not None:
            local = torch.where(local < 0, -1, local + offsets[rows].to(torch.int32))
        out[rows, :k] = local
        del local
    return out


def fast_topk_transform_fused(
    score,
    lengths,
    page_table_size_1,
    cu_seqlens_q=None,
    topk=2048,
    row_starts=None,
):
    """Top-k + page-table transform (page_size=1 table gather)."""
    return _topk_local_indices(
        score, lengths, topk, row_starts,
        page_table=page_table_size_1, cu_seqlens_q=cu_seqlens_q,
    )


def fast_topk_transform_ragged_fused(score, lengths, topk_indices_offset, topk=2048, row_starts=None):
    """Top-k + ragged-KV base offset transform (extend path)."""
    return _topk_local_indices(score, lengths, topk, row_starts, offsets=topk_indices_offset)


def fast_topk_v2(score, lengths, topk, row_starts=None):
    """Plain top-k returning local-column indices int32 [B, topk]."""
    return _topk_local_indices(score, lengths, topk, row_starts)


def fast_topk_transform_fused_ragged(*args, **kwargs):  # legacy alias safety
    return fast_topk_transform_ragged_fused(*args, **kwargs)


def install():
    import sgl_kernel

    sgl_kernel.fast_topk_transform_fused = fast_topk_transform_fused
    sgl_kernel.fast_topk_transform_ragged_fused = fast_topk_transform_ragged_fused
    sgl_kernel.fast_topk_v2 = fast_topk_v2


def install_ordered_short_kpool():
    global _ordered
    if torch.version.hip is None:
        return

    from hcu_adapter.infra.glm53_launch import hcu_plugin_active

    if hcu_plugin_active():
        return

    # 替代档: 直接替换 KPool 调用方在函数内导入的 JIT 入口。
    from sglang.kernels.ops.attention.dsa import kpool_topk_transform
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import dsa_indexer_kpool, kpool_fp8_index

    from hcu_adapter.features.glm53_determinism import kpool_indexer, kpool_topk
    from hcu_adapter.infra import registry

    IndexerKPool = dsa_indexer_kpool.IndexerKPool
    original = IndexerKPool._full_topk_for_short_sequence
    if getattr(original, "_hcu_ordered_short_kpool", False):
        return

    @wraps(original)
    def ordered_short_topk(self, metadata, device):
        if envs.SGLANG_DSA_FUSE_TOPK.get() and not getattr(metadata, "force_unfused_topk", False):
            return original(self, metadata, device)

        # This path skips logits because every logical token fits in the
        # selection budget. Match the native selector's sequence order.
        lengths = metadata.get_seqlens_expanded()
        k = self.index_topk
        out = torch.full(
            (len(lengths), k + self.index_kpool - 1), -1, dtype=torch.int32, device=device
        )
        columns = torch.arange(k, dtype=torch.int32, device=device)
        # Only the comparison mask needs per-row storage on this path.
        chunk_rows = max(1, (_TEMP_BYTES - columns.nbytes) // max(1, k))
        for r0 in range(0, len(lengths), chunk_rows):
            rows = slice(r0, r0 + chunk_rows)
            out[rows, :k].copy_(columns).masked_fill_(columns >= lengths[rows, None], -1)
        return out

    ordered_short_topk._hcu_ordered_short_kpool = True
    # kpool_fp8_index imports this exact symbol inside the transform on each
    # call, even when SGLANG_DSA_FUSE_TOPK disables physical address mapping.
    ordered = kpool_topk.fast_kpool_topk_transform_fused
    with registry.registration_transaction():
        registry.register(
            "dsa_short_topk", ordered_short_topk,
            target=f"{IndexerKPool.__module__}:IndexerKPool._full_topk_for_short_sequence",
            mechanism=registry.MECH_SEAM,
            detail="Emit the complete short kpool context in logical token order on HIP",
        )
        registry.register(
            "dsa_kpool_topk", ordered,
            target=f"{kpool_topk_transform.__name__}:fast_kpool_topk_transform_fused",
            mechanism=registry.MECH_REBIND,
            detail="Select KPool groups by unique score/position keys and emit logical order",
        )
        kpool_indexer.install(dsa_indexer_kpool)
    IndexerKPool._full_topk_for_short_sequence = ordered_short_topk
    kpool_topk_transform.fast_kpool_topk_transform_fused = ordered
    # A CUDA-compatibility probe can enable the v2 fast path ahead of
    # this transform. Limit the opt-out to ordered KPool, never global Top-K.
    kpool_fp8_index._kpool_topk_v2_enabled = lambda: False
    _ordered = True
