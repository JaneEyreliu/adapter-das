# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""DSV4 quant/rope family bridges (silu-fused-quant, MHC stats, sparse rope/norm, q/k norm+rope)

Extracted verbatim from bridges/sglang.py install() under layout
governance 2026-11-18; zero logic change. Section notes below as #
comments (glue-numerics strips comments only).
"""
from __future__ import annotations

import logging
from importlib import import_module


def install(_he=None) -> None:
    # DSV4 MoE silu-clamp x per-token-group-128 fp8 quant in ONE triton kernel
    # (replaces the swiglu-clamp bf16 write + invoke-internal re-quant pair;
    # upstream's fused JIT cuh family is numerically broken on gfx938 --
    # deterministic ~3.5% wrong elements, probes 2026-10-23). Must run AFTER
    # the swiglu-clamp rebind above (the fallback branch depends on it).
    # HCU_SILU_FUSED_QUANT=0 restores the pair.
    try:
        from hcu_adapter.features.dsv4 import dsv4_silu_fused_quant

        dsv4_silu_fused_quant.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: silu fused-quant needle not installed", exc_info=True
        )

    # MHC pre-boundary fused stats on HIP (needle-ized from the 2026-10-22
    # manual tree patches): use_fused_stats flip + mhc_boundary_hip import
    # backfill under the cuda-semantics seam. HCU_MHC_STATS=0 disables.
    try:
        from hcu_adapter.features.dsv4 import dsv4_mhc_stats

        dsv4_mhc_stats.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: MHC fused-stats needle not installed", exc_info=True
        )

    # DSV4.1 sparse indexer rope/norm triton gates: dsv41_sparse gates its
    # two pure-triton kernels (rope_tail_fake_quant_fp4, rmsnorm_fp32) on
    # `torch.version.cuda is not None or is_gfx95_supported()` — both False
    # on DTK (cuda=None, gfx938), forcing the torch complex-rope chain and
    # torch rsqrt norm every step. Bitwise-verified on gfx938
    # (tmp_fetch/parity_sparse_triton.py). HCU_DSV41_SPARSE_TRITON=0
    # restores the torch fallbacks.
    try:
        from hcu_adapter.features.dsv4 import dsv4_sparse_triton_gates

        dsv4_sparse_triton_gates.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: sparse triton-gate needle not installed",
            exc_info=True,
        )

    # DSV4/GLM-5.2-DSA RoPE dispatch uses module-level platform flags.
    # The current norm_rope module owns those flags after the split from
    # elementwise. Its HIP-specific branches are selected under the CUDA seam,
    # while Q/K JIT and AOT selection remains defined by each host version.
    try:
        # 替代档: sgl_kernel dsv4_*（DTK AOT；本处仅 rebind 模块常量）
        norm_rope_path = "sglang.kernels.ops.attention.dsv4.norm_rope"
        try:
            norm_rope = import_module(norm_rope_path)
        except ModuleNotFoundError as exc:
            if exc.name != norm_rope_path:
                raise
            norm_rope = import_module("sglang.kernels.ops.attention.dsv4.elementwise")
        from sglang.srt.utils import common as _seam_common  # noqa: F401

        norm_rope._is_hip = True
        norm_rope._is_xpu = False
        logging.getLogger("hcu.adapter").info(
            "HCU adapter: DSV4 norm_rope HIP routing enabled in %s",
            norm_rope.__name__,
        )
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: dsv4 elementwise bridge not installed",
            exc_info=True,
        )

    # DSV4 Q-RoPE: the fused store is pinned to the rounded-products order (the
    # jit_dpskmeta kBatchedRopeOrder needle); hold the Triton side of that
    # bitwise contract to the same order by launching the module's RoPE kernels
    # with fp fusion off -- contraction there is codegen, and the 12-03 DTK
    # Triton build started emitting v_pk_fma_f32. HCU_DSV4_ROPE_NO_FUSION=0
    # restores the stock launches.
    try:
        from hcu_adapter.features.dsv4 import dsv4_rope_fp_fusion

        dsv4_rope_fp_fusion.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: DSV4 rope fp-fusion pin not installed", exc_info=True
        )
