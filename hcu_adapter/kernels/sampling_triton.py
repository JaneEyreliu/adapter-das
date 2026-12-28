# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Device-side Philox draws for DeepInfer's fixed-point sampler."""

import torch
import triton
import triton.language as tl
from triton.language.random import philox


@triton.jit
def _bounded_draw(seeds, sequences, masses, output, WIDE: tl.constexpr):
    row = tl.program_id(0)
    seed = tl.load(seeds + row).to(tl.uint64)
    seq = tl.load(sequences + row).to(tl.uint64)
    mass = tl.load(masses + row).to(tl.uint64)
    counter = tl.full((), 0, tl.uint64)
    if WIDE:
        maximum = ~tl.full((), 0, tl.uint64)
    else:
        maximum = tl.full((), 0xffffffff, tl.uint64)
    cutoff = maximum - maximum % mass
    draw = cutoff
    while draw >= cutoff:
        a, b, c, d = philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32),
                            seq.to(tl.uint32), (seq >> 32).to(tl.uint32))
        # Consume consecutive words in cuRAND order, high word first for verification.
        if WIDE:
            first = (a.to(tl.uint64) << 32) | b.to(tl.uint64)
            second = (c.to(tl.uint64) << 32) | d.to(tl.uint64)
            draw = tl.where(first < cutoff, first, second)
        else:
            draw = tl.where(a < cutoff, a, tl.where(b < cutoff, b, tl.where(c < cutoff, c, d))).to(tl.uint64)
        counter += 1
    tl.store(output + row, draw % mass)


def bounded_draw(seeds, sequences, masses, wide):
    output = torch.empty_like(masses)
    _bounded_draw[(masses.numel(),)](seeds.contiguous(), sequences.contiguous(), masses.contiguous(),
                                     output, wide, num_warps=1)
    return output
