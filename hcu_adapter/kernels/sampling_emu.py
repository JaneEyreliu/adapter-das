# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sampling kernels for the pinned tilelang_ops fused_sample / random_sampling contracts.

Matches the fixed-point grouping and Philox streams of tilelang_ops/cuda/
random_sampling.py @53934847. Accelerator draws stay on device.
"""

from dataclasses import dataclass
import torch

DRAFT_PROB_PENALTY = 5e-5
DRAFT_POS_HASH_MUL = 10000019


@dataclass(frozen=True)
class SamplingDebugConfig:
    """Test configuration matching tilelang_ops/cuda/random_sampling.py."""

    vocab_size: int = 512
    threads: int = 64
    bd: int = 128
    scale_bits: int = 14

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or not (32 <= self.threads <= 1024) or (self.threads & (self.threads - 1)):
            raise ValueError("Invalid SamplingDebugConfig threads or vocab_size")
        if self.bd <= 0 or (self.bd & (self.bd - 1)) or not (1 <= self.scale_bits <= 31):
            raise ValueError("Invalid SamplingDebugConfig bd or scale_bits")

    @property
    def scale(self) -> int:
        return 1 << self.scale_bits


@dataclass(frozen=True)
class SamplingConfig:
    """Layout configuration matching tilelang_ops/cuda/random_sampling.py::Config."""

    vocab_size: int
    threads: int
    bd: int
    scale_bits: int = 31

    @property
    def acc_slots(self) -> int:
        return self.bd

    @property
    def n_chunks(self) -> int:
        return (self.vocab_size + self.bd - 1) // self.bd

    @property
    def n_slots(self) -> int:
        return self.n_chunks

    @property
    def scale(self) -> float:
        return float(1 << self.scale_bits)


def sampling_debug_config() -> SamplingDebugConfig:
    return SamplingDebugConfig()


def sampling_config(vocab_size: int, debug_config: SamplingDebugConfig | None = None) -> SamplingConfig:
    if debug_config is not None:
        if vocab_size != debug_config.vocab_size:
            raise ValueError("SamplingDebugConfig vocab_size mismatch")
        return SamplingConfig(vocab_size, debug_config.threads, debug_config.bd, scale_bits=debug_config.scale_bits)
    if vocab_size >= 8192:
        return SamplingConfig(vocab_size, 256, 2048)
    bd = 1 << (vocab_size - 1).bit_length()
    return SamplingConfig(vocab_size, max(32, min(128, bd)), bd)


def _cpu_draw(seed, seq, mass, wide):
    """Scalar Philox4x32-10 for CPU emulation, using unsigned Python arithmetic."""
    mask = (1 << 32) - 1
    maximum = (1 << (64 if wide else 32)) - 1
    cutoff = maximum - maximum % mass
    counter = 0
    while True:
        a, b, c, d = counter & mask, counter >> 32, seq & mask, (seq >> 32) & mask
        k0, k1 = seed & mask, (seed >> 32) & mask
        for _ in range(10):
            x, y = a * 0xD2511F53, c * 0xCD9E8D57
            a, b, c, d = (y >> 32) ^ b ^ k0, y & mask, (x >> 32) ^ d ^ k1, x & mask
            k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
        draws = ((a << 32) | b, (c << 32) | d) if wide else (a, b, c, d)
        for draw in draws:
            if draw < cutoff:
                return draw % mass
        counter += 1


def _sample_target(seeds, positions, mass, stream, mode):
    if mode == "rng":
        return seeds.to(torch.int64)
    if mode != "seed" or positions is None:
        raise ValueError("Sampling requires seed mode with positions or rng mode with bounded draws")
    seq = positions.to(torch.int64) * 3 + stream
    wide = stream == 2
    # Keep masked rows in range: a zero divisor or cutoff would stall the draw loop.
    mass = mass.clamp_min(1) if wide else mass.clamp(1, (1 << 32) - 1)
    if mass.is_cpu:
        rows = zip(seeds.tolist(), seq.tolist(), mass.tolist(), strict=True)
        return mass.new_tensor([_cpu_draw(seed, pos, total, wide) for seed, pos, total in rows])
    from .sampling_triton import bounded_draw

    return bounded_draw(seeds, seq, mass, wide)


def float_to_fixed(probs, scale_bits=31):
    return torch.floor(probs * (1 << scale_bits)).to(torch.int64).clamp_max((1 << 31) - 1)


_SAMPLE_CHUNK_ELEMENTS = 1 << 26  # bound the per-chunk fixed-point workspace


def random_sampling(probs, seq_seeds, sample_positions=None, is_nextn_predict=False, *, mode="seed", debug_config=None):
    rows, vocab = probs.shape
    out = torch.empty(rows, dtype=torch.int32, device=probs.device)
    if not rows:
        return out
    cfg = sampling_config(vocab, debug_config)
    step = max(1, _SAMPLE_CHUNK_ELEMENTS // vocab)
    for start in range(0, rows, step):
        chunk = slice(start, start + step)
        weights = float_to_fixed(probs[chunk], cfg.scale_bits)
        # Select a residue class first, then the column within that class.
        if cfg.n_chunks > 1:
            padding = cfg.n_chunks * cfg.acc_slots - vocab
            if padding:
                weights = torch.nn.functional.pad(weights, (0, padding))
            weights = weights.view(-1, cfg.n_chunks, cfg.acc_slots)
            group_mass = weights.sum(dim=1)
        else:
            group_mass = weights
        cdf = group_mass.cumsum(dim=1)
        positions = None if sample_positions is None else sample_positions[chunk]
        target = _sample_target(seq_seeds[chunk], positions, cdf[:, -1], 1 if is_nextn_predict else 0, mode)
        group = (cdf > target[:, None]).to(torch.uint8).argmax(dim=1, keepdim=True)
        if cfg.n_chunks == 1:
            out[chunk] = group.squeeze(1)
            continue
        before = cdf.gather(1, group) - group_mass.gather(1, group)
        selected = weights.gather(2, group[:, None, :].expand(-1, cfg.n_chunks, 1)).squeeze(2)
        slot = (selected.cumsum(dim=1) > target[:, None] - before).to(torch.uint8).argmax(dim=1)
        out[chunk] = group.squeeze(1) + slot * cfg.acc_slots
    return out


def rejection_sampling(probs, draft_probs, draft_token_ids, seq_seeds, sample_positions=None,
                       draft_outside_mass=None, *, mode="seed", debug_config=None):
    n, vocab_size = probs.shape
    if not n:
        return torch.empty(0, dtype=torch.int32, device=probs.device)
    cfg = sampling_config(vocab_size, debug_config)
    groups = cfg.acc_slots
    p = float_to_fixed(probs, cfg.scale_bits)
    q = float_to_fixed(draft_probs, cfg.scale_bits)
    slots = 1 << (((vocab_size + groups - 1) // groups) - 1).bit_length()
    size = groups * slots
    outside = (torch.zeros(n, dtype=torch.int64, device=p.device)
               if draft_outside_mass is None else draft_outside_mass.to(torch.int64))
    zp, zq = p.sum(dim=-1), q.sum(dim=-1) + outside
    x = draft_token_ids.long()
    safe_x = x.clamp_min(0)
    p_star = zq * torch.where(x < 0, 0, p.gather(1, safe_x[:, None]).squeeze(1))
    q_star = zp * torch.where(x < 0, outside, q.gather(1, safe_x[:, None]).squeeze(1))
    s = _sample_target(seq_seeds, sample_positions, q_star, 2, mode)
    accepted = (x >= 0) & (s < p_star)

    p_ordered = torch.nn.functional.pad(p, (0, size - vocab_size)).reshape(n, slots, groups).transpose(1, 2).reshape(n, size)
    q_ordered = torch.nn.functional.pad(q, (0, size - vocab_size)).reshape(n, slots, groups).transpose(1, 2).reshape(n, size)
    heights = zq[:, None] * p_ordered.cumsum(dim=-1) - zp[:, None] * q_ordered.cumsum(dim=-1)
    has_outside = draft_outside_mass is not None
    heights = torch.nn.functional.pad(heights, (1, int(has_outside)))
    tree_size = size * (2 if has_outside else 1)
    leaf = torch.where(x < 0, size, (x % groups) * slots + x // groups)
    h = heights.gather(1, (leaf + 1).clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1) + (s - p_star)
    lo, hi = leaf.clone(), leaf + 1
    found = accepted.clone()
    levels = tree_size.bit_length() - 1
    for level in range(levels):
        width = 1 << level
        left = leaf // (2 * width) * (2 * width)
        is_left = (leaf & width) == 0
        outer = torch.where(is_left, left + 2 * width, left)
        endpoint = heights.gather(1, outer.clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1)
        match = ~found & torch.where(is_left, endpoint > h, endpoint <= h)
        lo = torch.where(match, torch.where(is_left, left + width, left), lo)
        hi = torch.where(match, torch.where(is_left, left + 2 * width, left + width), hi)
        found = found | match
    for _ in range(levels):
        active = ~accepted & (hi - lo > 1)
        mid = (lo + hi) // 2
        above = heights.gather(1, mid.clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1) > h
        hi = torch.where(active & above, mid, hi)
        lo = torch.where(active & ~above, mid, lo)
    selected = (lo // slots) + (lo % slots) * groups
    return torch.where(accepted, x, selected).clamp(0, vocab_size - 1).int()


def _apply_top_p_top_k(logits, top_p, top_k):
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True, stable=True)
    sorted_remove = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p.unsqueeze(1)
    remove = torch.zeros_like(sorted_remove).scatter_(1, sorted_idx, sorted_remove)
    logits = logits.masked_fill(remove, float("-inf"))
    vocab = logits.shape[1]
    order = torch.argsort(logits, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(vocab, device=logits.device).expand_as(order))
    remove = (top_k >= 0).unsqueeze(1) & (ranks >= top_k.clamp(max=vocab).unsqueeze(1))
    return logits.masked_fill(remove, float("-inf"))


def fused_sample(logits, temperatures, top_ps, top_ks, sample_positions, sample_position_offsets,
                 sample_position_delta, seq_seeds, is_verify, logprobs, candidate_token_ids, token_index,
                 last_nextn_token_logprobs, mtp_info_read_rows, last_next_n_token_ids,
                 accept_result_verify, draft_selected_logprobs, seed_offset, lse_workspace,
                 draft_outside_mass, *, do_sample, do_reject_sampling):
    del lse_workspace
    work = logits.float() * (1.0 / temperatures).unsqueeze(1)  # logits are read-only
    work = _apply_top_p_top_k(work, top_ps, top_ks)
    lp = torch.log_softmax(work, dim=-1)
    logprobs.copy_(lp)
    if not do_sample:
        return
    probs = lp.exp()
    eff_positions = sample_positions.to(torch.int64) + int(sample_position_delta) * DRAFT_POS_HASH_MUL
    if sample_position_offsets is not None:
        eff_positions = eff_positions + sample_position_offsets.to(torch.int64)
    seed_block = seq_seeds.to(torch.int64) + seed_offset
    sample = random_sampling(probs, seed_block, eff_positions)
    if do_reject_sampling:
        rows = mtp_info_read_rows.long()
        draft_lp = last_nextn_token_logprobs.index_select(0, rows)
        draft_ids = last_next_n_token_ids.index_select(0, rows)
        sentinel = draft_ids < 0
        safe_ids = draft_ids.clamp(min=0).long()
        draft_token_lp = draft_lp.gather(1, safe_ids[:, None]).squeeze(1)
        draft_selected_logprobs.copy_(draft_token_lp.masked_fill(sentinel, float("-inf")))
        # Guard ~is_verify rows with valid placeholders so device-only rejection stays in bounds without host sync.
        fallback_tid = probs.argmax(dim=-1).to(torch.int32)
        safe_tid = torch.where(is_verify, draft_ids, fallback_tid)
        safe_q = torch.where(is_verify.unsqueeze(-1), draft_lp.exp(), probs)
        safe_outside = None if draft_outside_mass is None else torch.where(
            is_verify, draft_outside_mass.to(torch.int64), 0)
        verified = rejection_sampling(
            probs, safe_q, safe_tid, seed_block, eff_positions, safe_outside, mode="seed")
        verdict = torch.where(is_verify, ~sentinel & (verified == draft_ids), True)
        sample = torch.where(is_verify, verified, sample)
        accept_result_verify.copy_(verdict)
    if token_index is not None:
        sample = token_index.gather(1, sample.clamp(0, token_index.shape[1] - 1).long()[:, None]).squeeze(1).to(torch.int32)
    candidate_token_ids.copy_(sample)
