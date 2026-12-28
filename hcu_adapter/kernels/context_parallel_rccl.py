# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Mirror-CP, YOCO, and CP prefill/compress metadata, all scans and lookups on device."""

import torch


def _prefix(values):
    return torch.cat((values.new_zeros(1), values.cumsum(0, dtype=torch.int32)))


def _cp_block_bounds(blk, groups, group_offset, pieces, cp2, c):
    if c > 1:
        begin = c * ((blk * groups + cp2 - 1) // cp2) - group_offset
        end = c * (((blk + 1) * groups + cp2 - 1) // cp2) - group_offset
        return begin, end
    return blk * pieces, (blk + 1) * pieces


def prepare_mirror(cu_q, cu_k, prefixes, reverse, index, ks, ke, rank, *, cp_size, ratios,
                   layout_compress_ratio=1):
    sq, sk = cu_q[1:] - cu_q[:-1], cu_k[1:] - cu_k[:-1]
    cp2 = 2 * cp_size
    c = layout_compress_ratio
    if c > 1:
        group_offset = (sk - sq) % c
        groups = torch.where(sq > 0, (sq + group_offset + c - 1) // c, 0)
        pieces = c * ((groups + cp2 - 1) // cp2)
    else:
        group_offset = torch.zeros_like(sq)
        groups = sq
        pieces = (sq + cp2 - 1) // cp2
    rows = [_prefix((sk // ratio).clamp(min=1)) for ratio in ratios]
    rows.append(_prefix(2 * pieces))
    prefixes.copy_(torch.stack(rows))

    if reverse.numel():
        t = torch.arange(reverse.numel(), device=cu_q.device, dtype=torch.int32)
        seg = torch.searchsorted(cu_q[1:], t, right=True).clamp(max=sq.numel() - 1)
        ps = pieces.index_select(0, seg)
        local = t - cu_q.index_select(0, seg)
        if c > 1:
            g_off = group_offset.index_select(0, seg)
            g_cnt = groups.index_select(0, seg)
            block = ((local + g_off) // c) * cp2 // g_cnt.clamp_min(1)
            offset = local + g_off - c * ((block * g_cnt + cp2 - 1) // cp2)
        else:
            block = local // ps.clamp_min(1)
            offset = local - ps * block
        half = block // cp_size
        owner = block + half * (cp2 - 1 - 2 * block)
        reverse.copy_(owner * rows[-1][-1] + rows[-1].index_select(0, seg) + half * ps + offset)

    if index.numel():
        out = torch.arange(index.numel(), device=cu_q.device, dtype=torch.int32)
        seg = torch.searchsorted(rows[-1][1:], out, right=True).clamp(max=sq.numel() - 1)
        ps = pieces.index_select(0, seg)
        off = out - rows[-1].index_select(0, seg)
        half = off // ps.clamp_min(1)
        block = rank + half * (cp2 - 1 - 2 * rank)
        if c > 1:
            g_off = group_offset.index_select(0, seg)
            g_cnt = groups.index_select(0, seg)
            begin = c * ((block * g_cnt + cp2 - 1) // cp2)
            end = c * (((block + 1) * g_cnt + cp2 - 1) // cp2)
            local = begin + off - half * ps - g_off
            valid = (local >= 0) & (local < sq.index_select(0, seg)) & (off - half * ps < end - begin)
        else:
            local = ps * block + off - half * ps
            valid = local < sq.index_select(0, seg)
        index.copy_(torch.where(valid, cu_q.index_select(0, seg) + local, -1))
        delta = torch.where(valid, sk.index_select(0, seg) - sq.index_select(0, seg) + local + 1, 0)
        for i, ratio in enumerate(ratios):
            start = rows[i].index_select(0, seg)
            ks[i].copy_(start)
            ke[i].copy_(start + delta // ratio)


def yoco_boundary(cu_q, cu_k, cu_compact, prefixes, contribution, reverse, rank, *, cp_size,
                  layout_compress_ratio):
    sq = cu_q[1:] - cu_q[:-1]
    keep = cu_compact[1:] - cu_compact[:-1]
    clip = sq - keep
    cp2 = 2 * cp_size
    c = layout_compress_ratio
    group_offset = (cu_k[1:] - cu_k[:-1] - sq) % c if c > 1 else torch.zeros_like(sq)
    groups = torch.where(sq > 0, (sq + group_offset + c - 1) // c, 0) if c > 1 else sq
    pieces = c * ((groups + cp2 - 1) // cp2) if c > 1 else (sq + cp2 - 1) // cp2

    def kept(block):
        begin, end = _cp_block_bounds(block, groups, group_offset, pieces, cp2, c)
        return (torch.minimum(end, sq) - torch.maximum(begin, clip)).clamp(min=0)

    rows = [_prefix(kept(r) + kept(cp2 - 1 - r)) for r in range(cp_size)]
    rows.append(_prefix(2 * pieces))
    prefixes.copy_(torch.stack(rows))

    if reverse.numel():
        g = torch.arange(reverse.numel(), device=cu_q.device, dtype=torch.int32)
        seg = torch.searchsorted(cu_compact[1:], g, right=True).clamp(max=sq.numel() - 1)
        sq_s, clip_s = sq.index_select(0, seg), clip.index_select(0, seg)
        ps = pieces.index_select(0, seg)
        g_cnt = groups.index_select(0, seg)
        g_off = group_offset.index_select(0, seg)
        local = clip_s + g - cu_compact.index_select(0, seg)
        block = ((local + g_off) // c) * cp2 // g_cnt.clamp_min(1) if c > 1 else local // ps.clamp_min(1)
        half = block // cp_size
        owner = block + half * (cp2 - 1 - 2 * block)
        blk_begin, _ = _cp_block_bounds(block, g_cnt, g_off, ps, cp2, c)
        first_begin, first_end = _cp_block_bounds(owner, g_cnt, g_off, ps, cp2, c)
        kept0 = (torch.minimum(first_end, sq_s) - torch.maximum(first_begin, clip_s)).clamp(min=0)
        ordinal = prefixes[owner.long(), seg] + half * kept0 + (local - torch.maximum(blk_begin, clip_s))
        reverse.copy_(owner * contribution.numel() + ordinal)

    if contribution.numel():
        p = torch.arange(contribution.numel(), device=cu_q.device, dtype=torch.int32)
        valid = p < rows[rank][-1]
        # Safe lookup for padded tail positions, including ranks with no contribution.
        seg = torch.searchsorted(rows[rank][1:], p, right=True).clamp(max=sq.numel() - 1)
        sq_s, clip_s = sq.index_select(0, seg), clip.index_select(0, seg)
        ps = pieces.index_select(0, seg)
        g_cnt = groups.index_select(0, seg)
        g_off = group_offset.index_select(0, seg)
        offset = p - rows[rank].index_select(0, seg)
        first_begin, first_end = _cp_block_bounds(rank, g_cnt, g_off, ps, cp2, c)
        kept0 = (torch.minimum(first_end, sq_s) - torch.maximum(first_begin, clip_s)).clamp(min=0)
        half = (offset >= kept0).to(torch.int32)
        block = rank + half * (cp2 - 1 - 2 * rank)
        blk_begin, _ = _cp_block_bounds(block, g_cnt, g_off, ps, cp2, c)
        local = torch.maximum(blk_begin, clip_s) + offset - half * kept0
        value = rows[-1].index_select(0, seg) + half * ps + (local - blk_begin)
        contribution.copy_(torch.where(valid, value, -1))


def cp_compress_plan(cuq, cuk, cuc, mapping, reverse, index, local_index, batch, compressed_reverse,
                     tail_index, tail_gather, cu_tail, rank, *, tail_size, compress_ratio):
    rows = index.numel()
    c = mapping.numel()
    tails = tail_index.numel()
    q = reverse.numel()
    device = cuq.device
    local_index.copy_(index[compress_ratio - 1 :: compress_ratio])
    batch.zero_()
    if c > 0:
        b = mapping.long()
        cached = cuk[1:] - cuk[:-1] - (cuq[1:] - cuq[:-1])
        ordinal = torch.arange(c, dtype=torch.int32, device=device) - cuc[b]
        last = (cached[b] // compress_ratio + ordinal + 1) * compress_ratio - 1 - cached[b] + cuq[b]
        valid = (last >= cuq[b]) & (last < cuq[b + 1])
        if q > 0:
            rev_val = reverse[last.clamp(0, q - 1).long()] // compress_ratio
            compressed_reverse.copy_(torch.where(valid, rev_val, -1))
        else:
            compressed_reverse.fill_(-1)
    lengths = (cuq[1:] - cuq[:-1]).clamp(max=tail_size)
    cu_tail[:1].zero_()
    torch.cumsum(lengths, 0, dtype=torch.int32, out=cu_tail[1:])
    if tails > 0 and q > 0:
        ord_idx = torch.arange(tails, dtype=torch.int32, device=device)
        tail_batch = torch.searchsorted(cu_tail[1:], ord_idx, right=True).clamp(max=lengths.numel() - 1)
        original = cuq[tail_batch + 1] - lengths[tail_batch] + ord_idx - cu_tail[tail_batch]
        source = reverse[original.clamp(0, q - 1).long()]
        owners = source // rows
        tail_index.copy_(torch.where(owners == rank, source % rows, -1))
        tail_gather.copy_(owners * tails + ord_idx)


def prepare_cp_prefill_metadata(cu_q, cu_k, state_ids, seq_info, positions, swa_slots, pivots,
                                *, window_size, swa_block_size):
    total_q = positions.numel()
    nseq = state_ids.numel()
    if total_q == 0:
        return
    device = cu_q.device
    t = torch.arange(total_q, dtype=torch.int32, device=device)
    seq = torch.searchsorted(cu_q[1:], t, right=True).clamp(max=nseq - 1).long()
    q_len = cu_q[seq + 1] - cu_q[seq]
    q_start = cu_k[seq + 1] - cu_k[seq] - q_len
    j = t - cu_q[seq]
    pos = q_start + j
    positions.copy_(pos)
    swa_slots.copy_(torch.where(q_len - j <= swa_block_size, state_ids[seq] * swa_block_size + pos % swa_block_size, -1))
    abs_lo = torch.maximum(pos - window_size + 1, seq_info[seq, 0]).clamp(min=0)
    start_slot = torch.minimum(abs_lo, q_start) - (q_start - window_size)
    k_lo = (abs_lo - q_start).clamp(min=0)
    pivots[:, 0] = seq.to(torch.int32) * window_size + start_slot
    pivots[:, 1] = window_size - start_slot
    pivots[:, 2] = nseq * window_size + cu_q[seq] + k_lo
    pivots[:, 3] = j - k_lo + 1


def prepare_cp_compressed_metadata(cu_q, cu_k, cu_cq, seq_info, blocks, positions, slots,
                                   *, block_size, ratio):
    total_cq = positions.numel()
    nseq = seq_info.shape[0]
    if total_cq == 0:
        return
    compressed_block_size = block_size // ratio
    device = cu_q.device
    t = torch.arange(total_cq, dtype=torch.int32, device=device)
    seq = torch.searchsorted(cu_cq[1:], t, right=True).clamp(max=nseq - 1).long()
    q_len = cu_q[seq + 1] - cu_q[seq]
    k_len = cu_k[seq + 1] - cu_k[seq]
    c_start = (k_len - q_len) // ratio
    c_end = k_len // ratio
    has_key = c_start != c_end
    j = c_start + t - cu_cq[seq]
    positions.copy_(torch.where(has_key, j * ratio, 0))
    block = j // compressed_block_size
    is_new = has_key & (block >= seq_info[seq, 1])
    if blocks.numel() > 0:
        first_block = (k_len - q_len) // block_size
        blk_idx = torch.where(is_new, seq_info[seq, 2] + block - first_block, 0).clamp(0, blocks.numel() - 1).long()
        physical = blocks[blk_idx]
        slots.copy_(torch.where(is_new, physical * compressed_block_size + j % compressed_block_size, -1))
    else:
        slots.fill_(-1)
