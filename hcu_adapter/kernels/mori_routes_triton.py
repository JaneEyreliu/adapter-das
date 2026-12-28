# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_routes_kernel(
    ids, total, local_ids, stats, first,
    ROWS: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
    BINS: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    received = tl.load(total)
    if pid == 0:
        tl.store(stats, received)
    valid_slots = tl.minimum(received, ROWS) * TOP_K
    if pid * BLOCK < valid_slots:
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < valid_slots
        global_id = tl.load(ids + offsets, mask=valid, other=-1)
        owned = (global_id >= first) & (global_id < first + EXPERTS)
        local_id = tl.where(owned, global_id - first, -1).to(tl.int32)
        tl.store(local_ids + offsets, local_id, mask=valid)
        bins = tl.arange(0, BINS)
        counts = tl.histogram(tl.where(owned, local_id, EXPERTS), BINS)
        tl.atomic_add(stats + 1 + bins, counts, mask=(bins < EXPERTS) & (counts > 0), sem="relaxed")


def prefill_routes(ids, total, first, experts):
    """Return local IDs for the valid prefix and [received, *expert_counts] on device."""
    if ids.ndim != 2 or total.numel() != 1 or first < 0 or experts < 1:
        raise ValueError("Mori requires a rank-local expert range, 2D IDs and one receive count")
    if ids.dtype != torch.int32 or total.dtype != torch.int32 or ids.device != total.device:
        raise TypeError("Mori receive IDs and count must be int32 on the same device")
    local_ids = torch.empty(ids.shape, dtype=torch.int64, device=ids.device)
    stats = torch.zeros(experts + 1, dtype=torch.int32, device=ids.device)
    block = 256
    _prefill_routes_kernel[(max(1, triton.cdiv(ids.numel(), block)),)](
        ids.contiguous(), total, local_ids, stats, first,
        ROWS=ids.shape[0], TOP_K=ids.shape[1], EXPERTS=experts,
        BINS=max(64, triton.next_power_of_2(experts + 1)), BLOCK=block, num_warps=1,
    )
    return local_ids, stats
