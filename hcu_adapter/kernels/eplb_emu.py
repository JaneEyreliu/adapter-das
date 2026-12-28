# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Device-only EPLB schedule and step-update kernels.

Anchors: deepinfer tilelang_ops/{cuda/eplb_schedule,update_eplb_step}.py @53934847.
Zero host sync (update_eplb_step runs inside decode CUDA graph capture).
"""

import torch

_STEP_TILE = 256


def eplb_replicate_gain(tokens, counts_f32, tie_offsets, gain_partial):
    num_steps, num_layers, num_experts = tokens.shape
    step_chunks = gain_partial.shape[1]
    gain_partial.zero_()
    if num_steps == 0:
        return
    device = tokens.device
    e_idx = torch.arange(num_experts, device=device, dtype=torch.int64)
    layer_idx = torch.arange(num_layers, device=device, dtype=torch.int64)
    gains_chunks, e1_chunks = [], []
    for s0 in range(0, num_steps, _STEP_TILE):
        t_slice = tokens[s0:s0 + _STEP_TILE]
        scores = (t_slice + tie_offsets) / counts_f32
        m1 = scores.amax(dim=-1)
        e1 = torch.where(scores == m1.unsqueeze(-1), e_idx, num_experts).amin(dim=-1)
        is_e1 = e_idx == e1.unsqueeze(-1)
        m2 = scores.masked_fill(is_e1, float("-inf")).amax(dim=-1)
        t_e1 = t_slice.gather(-1, e1.unsqueeze(-1)).squeeze(-1)
        c_e1 = counts_f32[layer_idx[None, :], e1]
        added = t_e1 / (c_e1 + 1.0)
        gains_chunks.append(m1 - torch.maximum(m2, added))
        e1_chunks.append(e1)
    gain = torch.cat(gains_chunks, dim=0) if len(gains_chunks) > 1 else gains_chunks[0]
    e1_all = torch.cat(e1_chunks, dim=0) if len(e1_chunks) > 1 else e1_chunks[0]

    chunk_size = (num_steps + step_chunks - 1) // step_chunks
    chunks = torch.arange(step_chunks, device=device, dtype=torch.int64)
    for offset in range(chunk_size):
        steps = chunks * chunk_size + offset
        valid = steps < num_steps
        safe_steps = steps.clamp_max(num_steps - 1)
        g_slice = torch.where(valid[:, None], gain[safe_steps], 0.0).T.unsqueeze(-1)
        e_slice = e1_all[safe_steps].T.unsqueeze(-1)
        gain_partial.scatter_add_(2, e_slice, g_slice)


def eplb_replicate_apply(gain_partial, physical_to_logical_map, logical_to_physical_map,
                         logical_count, counts_f32, round_index):
    num_layers, _, num_experts = gain_partial.shape
    device = gain_partial.device
    gains = gain_partial.sum(dim=1)
    best = gains.amax(dim=-1, keepdim=True)
    e_idx = torch.arange(num_experts, device=device, dtype=torch.int64)
    winner = torch.where(gains == best, e_idx, num_experts).amin(dim=-1)
    physical_index = num_experts + int(round_index)
    layers = torch.arange(num_layers, device=device, dtype=torch.int64)
    old_count = logical_count[layers, winner].long()
    physical_to_logical_map[:, physical_index] = winner.to(torch.int32)
    logical_to_physical_map[layers, winner, old_count] = physical_index
    new_count = old_count.to(torch.int32) + 1
    logical_count[layers, winner] = new_count
    counts_f32[layers, winner] = new_count.to(torch.float32)


def eplb_batch_greedy_score(vectors, expert_order, loads, peaks, occupancy, scores, job_index):
    num_layers = vectors.shape[0]
    num_ranks = occupancy.shape[1]
    capacity = expert_order.shape[1] // num_ranks
    layers = torch.arange(num_layers, device=vectors.device, dtype=torch.int64)
    experts = expert_order[:, job_index].long()
    vec = vectors[layers, experts]
    cand = torch.maximum(loads + vec.unsqueeze(1), peaks.unsqueeze(1))
    scores.copy_(cand.sum(dim=-1).masked_fill(occupancy >= capacity, float("inf")))


def eplb_batch_greedy_place(vectors, physical_order, expert_order, loads, peaks, occupancy,
                            scores, indices, job_index):
    num_layers, num_ranks = scores.shape
    capacity = physical_order.shape[1] // num_ranks
    device = vectors.device
    layers = torch.arange(num_layers, device=device, dtype=torch.int64)
    r_idx = torch.arange(num_ranks, device=device, dtype=torch.int64)
    min_score = scores.amin(dim=-1, keepdim=True)
    selected_rank = torch.where(scores == min_score, r_idx, num_ranks).amin(dim=-1)
    occupied = occupancy[layers, selected_rank].long()
    indices[layers, selected_rank * capacity + occupied] = physical_order[:, job_index]
    occupancy[layers, selected_rank] = occupied.to(torch.int32) + 1
    vec = vectors[layers, expert_order[:, job_index].long()]
    rank_mask = torch.zeros_like(scores).scatter_(1, selected_rank[:, None], 1.0)
    loads.addcmul_(rank_mask.unsqueeze(-1), vec.unsqueeze(1))
    torch.maximum(peaks, loads[layers, selected_rank], out=peaks)


def update_eplb_step(expert_count, expert_count_window, expert_count_window_index,
                     local_tokens_per_step, load_balance_stat_index, *, update_window):
    if update_window:
        expert_count_window.index_copy_(0, expert_count_window_index, expert_count.unsqueeze(0))
        expert_count_window_index.add_(1).remainder_(expert_count_window.shape[0])
    tokens_per_layer = expert_count.sum(dim=-1, dtype=torch.int64).unsqueeze(0)
    local_tokens_per_step.index_copy_(0, load_balance_stat_index, tokens_per_layer)
    load_balance_stat_index.add_(1).remainder_(local_tokens_per_step.shape[0])
    expert_count.zero_()
