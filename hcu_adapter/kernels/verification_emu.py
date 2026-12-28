# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sampler verification kernels for the pinned tilelang_ops sampler/sum_smaller_probs contracts.

Anchors: deepinfer tilelang_ops/{prepare_verification_input,sampler,sum_smaller_probs}.py
@53934847. Device-only (no host reads / syncs under forward guard and graph capture).
"""

import torch

DRAFT_POS_HASH_MUL = 10000019  # tilelang_ops/common.py @53934847


def prepare_verification_input(
    src_sample_positions, src_temperatures, src_top_ps, src_top_ks, src_seq_seeds,
    src_first_token_positions, src_seqlens_q, src_mtp_info_read_rows, src_golden_output,
    src_stop_token_ids,
    dst_sample_positions, dst_temperatures, dst_top_ps, dst_top_ks, dst_seq_seeds,
    dst_first_token_positions, dst_seqlens_q, dst_mtp_info_read_rows, dst_golden_output,
    dst_stop_token_ids,
    row_to_req, is_verify, src_so_mask_gpu, dst_so_mask,
    *, has_speculative, has_golden,
):
    req_cnt = src_first_token_positions.shape[0]
    total_q = src_mtp_info_read_rows.shape[0] if has_speculative else req_cnt
    dst_sample_positions.zero_()
    dst_seq_seeds.zero_()
    dst_temperatures.fill_(1.0)
    dst_top_ps.fill_(1.0)
    dst_top_ks.fill_(-1)
    row_to_req.fill_(-1)
    is_verify.zero_()
    dst_so_mask.zero_()
    dst_golden_output.fill_(-1)
    if req_cnt == 0 or total_q == 0:
        dst_first_token_positions.zero_()
        dst_seqlens_q.zero_()
        if has_speculative:
            dst_mtp_info_read_rows.zero_()
            dst_stop_token_ids.fill_(-1)
        return

    rows = torch.arange(total_q, dtype=torch.int32, device=src_seqlens_q.device)
    cu_q = src_seqlens_q.cumsum(0, dtype=torch.int32)
    r2r = torch.searchsorted(cu_q, rows, right=True).clamp(0, req_cnt - 1).to(torch.int32)
    req = r2r.long()
    local_step = rows - src_first_token_positions[req]
    dst_sample_positions[:total_q].copy_(src_sample_positions[req] + local_step * DRAFT_POS_HASH_MUL)
    dst_seq_seeds[:total_q].copy_(src_seq_seeds[req])
    dst_temperatures[:total_q].copy_(src_temperatures[req])
    dst_top_ps[:total_q].copy_(src_top_ps[req])
    dst_top_ks[:total_q].copy_(src_top_ks[req])
    row_to_req[:total_q].copy_(r2r)
    is_verify[:total_q].copy_(local_step != (src_seqlens_q[req] - 1))
    dst_so_mask[:total_q].copy_(src_so_mask_gpu[:total_q])
    dst_first_token_positions[:req_cnt].copy_(src_first_token_positions)
    dst_first_token_positions[req_cnt:].fill_(total_q)
    dst_seqlens_q[:req_cnt].copy_(src_seqlens_q)
    dst_seqlens_q[req_cnt:].zero_()
    if has_golden and src_golden_output is not None:
        dst_golden_output[:total_q].copy_(src_golden_output[:total_q])
    if has_speculative:
        dst_mtp_info_read_rows.zero_()
        dst_mtp_info_read_rows[:total_q].copy_(src_mtp_info_read_rows[:total_q])
        dst_stop_token_ids[:req_cnt].copy_(src_stop_token_ids)
        dst_stop_token_ids[req_cnt:].fill_(-1)


def map_lookup(key, value, query, out, *, by_key):
    """by_key: value whose key == query (-inf if none); else value[row, query] (OOB -> -inf / -1)."""
    q = query[:, 0]
    if by_key:
        hit = key == q[:, None]
        result = torch.where(hit, value, float("-inf")).amax(dim=-1)
    else:
        width = value.shape[-1]
        in_bounds = (q >= 0) & (q < width)
        picked = value.gather(1, torch.where(in_bounds, q, 0).long()[:, None])[:, 0]
        result = torch.where(in_bounds, picked, float("-inf") if value.dtype.is_floating_point else -1)
    out[:, 0].copy_(result)


def remap_draft_topk(draft_topk_index, draft_topk_logprobs, draft_token_ids_pool, target_topk_index, read_rows,
                     aligned_logprobs, draft_local_ids, identity_rows, outside_mass):
    """Draft top-k logprobs re-expressed in the target top-k order (-inf where absent)."""
    rows = read_rows.long()
    draft_idx = draft_topk_index.index_select(0, rows)
    draft_lp = draft_topk_logprobs.index_select(0, rows)
    draft_ids = draft_token_ids_pool.index_select(0, rows)
    sorted_idx, order = torch.sort(draft_idx, dim=1, stable=True)
    target = target_topk_index.contiguous()
    pos = torch.searchsorted(sorted_idx, target).clamp(max=draft_idx.shape[1] - 1)
    hit = sorted_idx.gather(1, pos) == target
    lp = draft_lp.gather(1, order.gather(1, pos))
    aligned = torch.where(hit, lp, float("-inf"))
    aligned_logprobs.copy_(aligned)
    match = target == draft_ids[:, None]
    draft_local_ids.copy_(torch.where(match.any(1), match.to(torch.uint8).argmax(1), -1))
    identity_rows.copy_(torch.arange(target.shape[0], dtype=torch.int32, device=target.device))
    draft_fixed = torch.floor(draft_lp.exp() * (1 << 31)).to(torch.int64).clamp_max((1 << 31) - 1).sum(-1)
    aligned_fixed = torch.floor(aligned.exp() * (1 << 31)).to(torch.int64).clamp_max((1 << 31) - 1).sum(-1)
    outside_mass.copy_((draft_fixed - aligned_fixed).clamp_min(0).to(torch.uint32))


def get_accept_result(raw_accept, golden, draft_token_ids_pool, read_rows, candidate_token_ids, is_verify, ftp,
                      row_to_req, confidence_pool, token_ids_out, accept_out, is_final_out,
                      predicted_accept_rates_gpu, *, num_steps=0, has_confidence=False):
    accept = raw_accept
    tokens = candidate_token_ids
    draft = draft_token_ids_pool.index_select(0, read_rows.long())
    use_golden = golden != -1
    accept = torch.where(use_golden, golden == draft, accept)
    tokens = torch.where(use_golden, golden, tokens)
    blocked = ~(is_verify & accept)
    prefix = torch.cat([blocked.new_zeros(1, dtype=torch.int32), blocked.cumsum(0, dtype=torch.int32)])
    req_cnt = ftp.numel()
    active = row_to_req >= 0
    safe_req = row_to_req.clamp(0, max(req_cnt - 1, 0)).long()
    alive = active & (prefix[:-1] == prefix[ftp[safe_req].long()])
    token_ids_out.copy_(tokens)
    accept_out.copy_(alive & is_verify & accept)
    is_final_out.copy_(alive & blocked)
    if has_confidence and confidence_pool is not None and predicted_accept_rates_gpu is not None:
        q = raw_accept.numel()
        rows = torch.arange(q, dtype=torch.int32, device=ftp.device)
        valid = is_verify & active
        pos = (rows - ftp[safe_req]).clamp(0, num_steps - 1).long()
        conf = confidence_pool.index_select(0, read_rows.clamp(0, max(confidence_pool.numel() - 1, 0)).long())
        flat_idx = safe_req * num_steps + pos
        rates_buf = confidence_pool.new_ones((req_cnt * num_steps + 1,))
        rates_buf.scatter_(0, torch.where(valid, flat_idx, req_cnt * num_steps), conf)
        rates = rates_buf[:-1].view(req_cnt, num_steps)
        prefix_rates = torch.where(valid, rates.cumprod(dim=1)[safe_req, pos], 0.0)
        pred_sum = confidence_pool.new_zeros(num_steps + 1).scatter_add_(
            0, torch.where(valid, pos, num_steps), prefix_rates)[:num_steps]
        counts = confidence_pool.new_zeros(num_steps + 1).scatter_add_(
            0, torch.where(valid, pos, num_steps), valid.to(confidence_pool.dtype))[:num_steps]
        predicted_accept_rates_gpu.copy_(pred_sum / counts.clamp_min(1.0))


def finalize_sampling(
    effective_token_ids, token_logprobs, last_valid_offset,
    sum_smaller_probs, top_logprobs, top_token_ids,
    effective_accept, is_final, ftp, seqlens_q, row_to_req, is_verify,
    draft_token_logprobs, stop_token_ids,
    sampled_token_ids_gpu, emitted_stop_token,
    # GPU staging outputs (bridge copies to MappedHostMemoryTensor non-blocking)
    sampled_token_ids_out, sampled_token_logprobs_out, sampled_sum_smaller_probs_out,
    sampled_top_logprobs_out, sampled_top_token_ids_out,
    verified_token_ids_out, verified_token_logprobs_out, verified_sum_smaller_probs_out,
    verified_top_logprobs_out, verified_top_token_ids_out,
    first_token_positions_out, accepted_token_last_logprobs_out,
    num_generated_tokens_out, num_verified_tokens_out,
    *, has_sum_smaller_probs, has_confidence, num_steps, has_draft_logprobs, topk_n,
):
    del seqlens_q
    if num_steps == 0:
        sampled_token_ids_gpu.copy_(effective_token_ids)
        last_valid_offset.zero_()
        sampled_token_ids_out.copy_(effective_token_ids)
        sampled_token_logprobs_out.copy_(token_logprobs)
        if has_sum_smaller_probs and sum_smaller_probs is not None:
            sampled_sum_smaller_probs_out.copy_(sum_smaller_probs)
        if topk_n > 0 and top_logprobs is not None and top_token_ids is not None:
            sampled_top_logprobs_out.copy_(top_logprobs)
            sampled_top_token_ids_out.copy_(top_token_ids)
        return

    q = effective_accept.shape[0]
    req_cnt = ftp.shape[0]
    device = ftp.device
    rows = torch.arange(q, dtype=torch.int32, device=device)
    active = row_to_req >= 0
    safe_req = row_to_req.clamp(0, max(req_cnt - 1, 0)).long()
    slot = torch.where(is_final & active, safe_req, req_cnt)
    final_row = torch.zeros(req_cnt + 1, dtype=torch.int32, device=device).scatter_(0, slot, rows)[:req_cnt]
    final_index = final_row.long()
    last_valid_offset.copy_(final_row - ftp)

    step_index = torch.where(active, (rows - ftp[safe_req]).clamp(0, num_steps - 1).long(), num_steps)
    gen_buf = torch.zeros(num_steps + 1, dtype=torch.int32, device=device)
    ver_buf = torch.zeros(num_steps + 1, dtype=torch.int32, device=device)
    gen_buf.scatter_add_(0, step_index, (active & effective_accept).to(torch.int32))
    ver_buf.scatter_add_(0, step_index, (active & is_verify).to(torch.int32))
    num_generated_tokens_out.copy_(gen_buf[:num_steps])
    num_verified_tokens_out.copy_(ver_buf[:num_steps])

    if has_confidence and stop_token_ids is not None:
        row_stops = stop_token_ids.index_select(0, safe_req)
        stop_hits = (effective_token_ids[:, None] == row_stops).any(dim=1)
        emitted_rows = active & (effective_accept | is_final) & stop_hits
        hits = torch.zeros(req_cnt + 1, dtype=torch.int32, device=device).scatter_add_(
            0, torch.where(active, safe_req, req_cnt), emitted_rows.to(torch.int32))[:req_cnt]
        emitted_stop_token.copy_(hits > 0)

    sampled_tok = effective_token_ids.index_select(0, final_index)
    sampled_token_ids_gpu.copy_(sampled_tok)
    sampled_token_ids_out.copy_(sampled_tok)
    sampled_token_logprobs_out.copy_(token_logprobs.index_select(0, final_index))
    verified_token_ids_out.copy_(torch.where(effective_accept, effective_token_ids, -1))
    verified_token_logprobs_out.copy_(torch.where(effective_accept, token_logprobs, 0.0))
    first_token_positions_out.copy_(ftp)
    if has_draft_logprobs and draft_token_logprobs is not None:
        accepted_token_last_logprobs_out.copy_(draft_token_logprobs)
    if has_sum_smaller_probs and sum_smaller_probs is not None:
        sampled_sum_smaller_probs_out.copy_(sum_smaller_probs.index_select(0, final_index))
        verified_sum_smaller_probs_out.copy_(torch.where(effective_accept, sum_smaller_probs, 0.0))
    if topk_n > 0 and top_logprobs is not None and top_token_ids is not None:
        sampled_top_logprobs_out.copy_(top_logprobs.index_select(0, final_index))
        sampled_top_token_ids_out.copy_(top_token_ids.index_select(0, final_index))
        verified_top_logprobs_out.copy_(torch.where(effective_accept[:, None], top_logprobs, 0.0))
        verified_top_token_ids_out.copy_(torch.where(effective_accept[:, None], top_token_ids, 0))


_SSP_CHUNK_ELEMENTS = 1 << 26  # bound the [rows, vocab] masks per chunk


def sum_smaller_probs(logprobs, sample_results, output):
    """Inclusive ascending-probability CDF through the sampled token (ties by column); -1 rows -> 0."""
    rows, vocab = logprobs.shape
    if not rows:
        return
    step = max(1, _SSP_CHUNK_ELEMENTS // max(1, vocab))
    col = torch.arange(vocab, device=logprobs.device)[None, :]
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        lp = logprobs[r0:r1]
        sample = sample_results[r0:r1].long()
        invalid = sample < 0
        safe = sample.clamp(min=0)
        pivot = lp.gather(1, safe[:, None])
        keep = (lp < pivot) | ((lp == pivot) & (col <= safe[:, None]))
        out = (lp.exp() * keep).sum(dim=1)
        output[r0:r1] = out.masked_fill(invalid, 0.0)
