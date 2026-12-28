# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Torch/emu implementations of the pinned mtp contracts."""

import torch

def dflash_input_store(hidden, out):
    if hidden.shape[1] == 1:
        out.copy_(hidden[:, 0])
    else:
        out.copy_(hidden.float().mean(dim=1))


def confidence_head(hidden, markov, weight, out, temperature):
    features = torch.cat((hidden, markov), dim=-1) if markov is not None else hidden
    logits = features.float() @ weight.float()
    out.copy_(torch.sigmoid((logits / temperature).clamp(-60., 60.)))


def copy_decode_input(*args, has_driver_inputs, has_emitted_stop_token=False):
    if len(args) != 30:
        raise ValueError("MTP decode copy requires three groups of ten tensors")
    src, padding, dst = args[:10], args[10:20], args[20:]
    del has_emitted_stop_token
    n = src[0].shape[0]
    for i in range(10 if has_driver_inputs else 1):
        tail = dst[i].shape[0] - n
        if tail < 0 or tail > padding[i].shape[0]:
            raise ValueError("MTP source/padding cannot fill the destination")
        if src[i] is None:
            dst[i][:n].zero_()
        else:
            dst[i][:n].copy_(src[i])
        dst[i][n:].copy_(padding[i][:tail])


def schedule_by_confidence(remap, previous, cumulative, seqlens_q, cu_seqlens_q, total_q, n_seq):
    _, steps = cumulative.shape
    if n_seq:
        remap_live = remap[:n_seq]
        # Explicit FP32 serial products match the pinned CUDA kernel; cumprod may
        # use a different internal precision and flip a near-equal ranking.
        safe = remap_live.clamp(min=0).long()
        if previous.shape[0]:
            gathered = previous.index_select(0, safe)
            gathered = torch.where((remap_live != -1)[:, None], gathered, 0.)
        else:
            torch._assert_async((remap_live == -1).all(), "MTP remap references an empty prior batch")
            gathered = torch.zeros_like(cumulative)
        acc = torch.ones(n_seq, dtype=torch.float32, device=remap.device)
        for j in range(steps):
            acc = acc * gathered[:, j]
            cumulative[:, j].copy_(acc)
        order = torch.argsort(cumulative.flatten(), descending=True, stable=True)
        ranks = torch.empty(n_seq * steps, dtype=torch.int32, device=remap.device)
        ranks.scatter_(0, order, torch.arange(n_seq * steps, dtype=torch.int32, device=remap.device))
        seqlens_q[:n_seq].copy_(1 + (ranks.view(n_seq, steps) < total_q - n_seq).sum(dim=1))
    torch.cumsum(seqlens_q, dim=0, dtype=torch.int32, out=cu_seqlens_q)


def dflash_get_input(slots, positions, first, last, valid_token_mask, gate_force_random,
                     new_slots, new_positions, input_ids, valid_mask_out, force_random_out,
                     kv_index, kv_len, window_size, *,
                     swa_block_size, has_valid_token_mask, has_gate_force_random):
    n, steps = new_slots.shape
    if not n:
        return
    if not slots.numel():
        raise ValueError("DFlash source needs a padding token even when every request is padding")
    valid = first >= 0
    idx = first.clamp(min=0).long()
    base_position = positions.index_select(0, idx)
    base_slot = slots.index_select(0, idx) - base_position % swa_block_size
    accepted = base_position + last
    draft_position = accepted[:, None] + 1 + torch.arange(steps, device=positions.device)
    new_positions.copy_(torch.where(valid[:, None], draft_position, 0))
    new_slots.copy_(torch.where(valid[:, None], draft_position % swa_block_size + base_slot[:, None], -1))
    input_ids.zero_()
    if has_valid_token_mask:
        req_valid = valid & valid_token_mask.index_select(0, idx)
        valid_mask_out.copy_(req_valid[:, None].expand_as(valid_mask_out))
    if has_gate_force_random:
        req_force = valid & gate_force_random.index_select(0, idx)
        force_random_out.copy_(req_force[:, None].expand_as(force_random_out))
    cols = torch.arange(kv_index.shape[1], device=positions.device)
    logical = accepted[:, None] - (window_size - 1) + cols
    values = torch.where(valid[:, None] & (cols < kv_len) & (logical >= 0),
                         logical % swa_block_size + base_slot[:, None], -1)
    kv_index[:n * steps].copy_(values[:, None, :].expand(n, steps, -1).reshape(n * steps, -1))
