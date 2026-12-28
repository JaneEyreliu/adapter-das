# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep SGLang fused-MoE Triton tiles within the 64 KiB LDS budget."""

import logging
import math
import sys
from functools import wraps

LOG = logging.getLogger("hcu.adapter")

_SMEM_BUDGET = 64 * 1024

_SAFE = {
    "BLOCK_SIZE_M": 32,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
    "num_warps": 4,
    "num_stages": 2,
}


def _implied_smem(cfg, element_bytes):
    # Budget both operands for every stage, even if Triton pipelines fewer.
    bm = cfg.get("BLOCK_SIZE_M", 16)
    bn = cfg.get("BLOCK_SIZE_N", 32)
    bk = cfg.get("BLOCK_SIZE_K", 64)
    stages = cfg.get("num_stages", 2)
    return stages * (bm + bn) * bk * element_bytes


def _clamp(cfg, element_bytes, block_shape):
    if _implied_smem(cfg, element_bytes) <= _SMEM_BUDGET:
        return cfg

    tile = dict(_SAFE, BLOCK_SIZE_M=min(cfg["BLOCK_SIZE_M"], _SAFE["BLOCK_SIZE_M"]))
    # A zero block_n denotes weight-only quantization, not a 2D scale block.
    if block_shape and block_shape[0] > 0:
        # Each tile shares one scale. gcd with 64 gives the largest power
        # of two up to 64 that divides the corresponding scale block.
        block_n, block_k = block_shape
        bn, bk = math.gcd(block_n, 64), math.gcd(block_k, 64)
        if block_k <= 0 or min(bn, bk) < 16:
            raise ValueError(
                "MoE scale block dimensions must be positive and divisible by 16"
            )
        tile.update(BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk)
    return tile


def install():
    from sglang.srt.layers.moe.moe_runner.triton_utils import (
        fused_moe_triton_config as fmc,
    )

    original = fmc.try_get_optimal_moe_config
    if getattr(original, "_hcu_smem_guard", False):
        return

    @wraps(original)
    def _guarded(*args, **kwargs):
        out = original(*args, **kwargs)
        dtype = args[3] if len(args) > 3 else kwargs.get("dtype")
        block_shape = args[6] if len(args) > 6 else kwargs.get("block_shape")
        element_bytes = 1 if dtype in ("fp8_w8a8", "int8_w8a8") else 2
        if not isinstance(out, tuple):
            return _clamp(out, element_bytes, block_shape)

        up, (original_down, max_block_m) = out
        config = _clamp(up, element_bytes, block_shape)
        down = original_down
        if down is not None:
            down = _clamp(down, element_bytes, block_shape)
            if config is up and down is original_down:
                return out
            # Both GEMMs share one expert sort. Only shrink M so both still
            # fit, and never mutate the upstream cache or override dictionary.
            if config["BLOCK_SIZE_M"] != down["BLOCK_SIZE_M"]:
                bm = min(config["BLOCK_SIZE_M"], down["BLOCK_SIZE_M"])
                config = dict(config, BLOCK_SIZE_M=bm)
                down = dict(down, BLOCK_SIZE_M=bm)
        return config, (down, max_block_m)

    _guarded._hcu_smem_guard = True
    # Importing triton_utils above already bound the original by value in
    # fused_moe and the package itself. Include earlier re-exports as well.
    for name, module in tuple(sys.modules.items()):
        if not name.startswith("sglang.") or module is None:
            continue
        if vars(module).get("try_get_optimal_moe_config") is original:
            module.try_get_optimal_moe_config = _guarded
    LOG.info("HCU adapter: fused-MoE Triton config guard installed (64 KiB LDS)")
