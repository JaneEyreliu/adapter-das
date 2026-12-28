# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind Wave64 kernels to SGLang 1.0's existing TileLang mHC paths."""

import logging
import math
import os
from contextlib import nullcontext
from importlib import import_module

from hcu_adapter.infra import hcu_env, registry
from hcu_adapter.infra.glm53_launch import hcu_plugin_active


def install() -> None:
    mode, source = hcu_env.resolve("HCU_TILELANG_MHC")
    if mode == "0":
        return

    import torch

    if torch.version.hip is None or (mode != "force" and hcu_plugin_active()):
        return

    # SGLang dispatches pre and post independently. Do not opt in unrelated
    # models through the upstream EnvBool defaults (both default to True).
    fixed = mode == "force" or (mode == "1" and source != "default")
    enabled = ("true", "1", "yes", "y", "on")
    use_pre = fixed or os.getenv("SGLANG_OPT_USE_TILELANG_MHC_PRE", "").lower() in enabled
    use_post = fixed or os.getenv("SGLANG_OPT_USE_TILELANG_MHC_POST", "").lower() in enabled
    if not (use_pre or use_post):
        return

    mhc = import_module("sglang.kernels.ops.layernorm.mhc")
    if getattr(mhc, "_hcu_wave64_installed", False):
        return

    if use_pre:
        original_pre = mhc.mhc_pre

    def mhc_pre(
        residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult_value, sinkhorn_repeat, n_splits=1, n_splits_pre=32, *,
        norm_weight=None, norm_eps=None, eps_outside_sqrt=False,
    ):
        outer_shape = residual.shape[:-2]
        hc_mult, hidden_size = residual.shape[-2:]
        hc_mult3 = hc_mult * (hc_mult + 2)
        hc_hidden_size = hc_mult * hidden_size
        hidden_block = 256 if hc_hidden_size == 16384 else 128
        if (
            eps_outside_sqrt or hc_hidden_size not in (16384, 28672) or hc_mult3 > 32
            or n_splits != 1 or not isinstance(n_splits_pre, int) or n_splits_pre <= 0
            or hc_hidden_size % (n_splits_pre * hidden_block)
        ):
            return original_pre(
                residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                hc_post_mult_value, sinkhorn_repeat, n_splits, n_splits_pre,
                norm_weight=norm_weight, norm_eps=norm_eps, eps_outside_sqrt=eps_outside_sqrt,
            )

        assert residual.dtype == torch.bfloat16
        assert fn.dtype == torch.float32
        assert hc_scale.dtype == torch.float32
        assert hc_base.dtype == torch.float32

        assert fn.shape[0] == hc_mult3
        assert fn.shape[1] == hc_hidden_size
        assert hc_scale.shape == (3,)
        assert hc_base.shape == (hc_mult3,)

        residual_flat = residual.view(-1, hc_mult, hidden_size)
        num_tokens = residual_flat.shape[0]
        if norm_weight is not None:
            assert norm_eps is not None, "norm_eps required when norm_weight is provided"
            assert norm_weight.shape == (hidden_size,), (
                f"norm_weight shape {tuple(norm_weight.shape)} != (hidden_size={hidden_size},)"
            )

        device = residual.device
        post_mix = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=device)
        comb_mix = torch.empty(num_tokens, hc_mult * hc_mult, dtype=torch.float32, device=device)
        # The downstream MoE can reuse layer_input for a symmetric all-reduce.
        pool = nullcontext()
        if (
            hasattr(mhc, "use_symmetric_memory")
            and hasattr(mhc, "get_parallel")
            and hasattr(mhc, "is_allocation_symmetric")
        ):
            pool = mhc.use_symmetric_memory(
                mhc.get_parallel().tp_group, disabled=not mhc.is_allocation_symmetric()
            )
        with pool:
            layer_input = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)

        if num_tokens:
            from sgl_kernel import mhc_tilelang

            # Keep the same FP32 reduction tree on both sides of SGLang's 2048-row
            # cutoff. The big fuse reduces the padded stage-0 partials directly.
            stage0, _ = mhc_tilelang.mhc_pre_gemm_sqrsum_splitk_kernel(
                hc_mult3, hc_hidden_size, split_k=n_splits_pre, token_block=32,
                hidden_block=hidden_block,
            )
            partial = torch.empty(n_splits_pre, num_tokens, 32, dtype=torch.float32, device=device)
            sqrsum = torch.empty(n_splits_pre, num_tokens, dtype=torch.float32, device=device)
            stage0(residual_flat.view(num_tokens, hc_hidden_size), fn, partial, sqrsum)
            tensors = (
                partial, sqrsum, hc_scale, hc_base, residual_flat, post_mix, comb_mix, layer_input,
            )
            params = (
                hidden_size, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            )
            layout = (n_splits_pre, hc_mult, 32)
            if norm_weight is None:
                mhc_tilelang.mhc_pre_big_fuse_tilelang(*tensors, *params, *layout)
            else:
                if norm_weight.dtype != torch.bfloat16:
                    norm_weight = norm_weight.bfloat16()
                if not norm_weight.is_contiguous():
                    norm_weight = norm_weight.contiguous()
                mhc_tilelang.mhc_pre_big_fuse_with_norm_tilelang(
                    *tensors, norm_weight, *params, norm_eps, *layout
                )

        return (
            post_mix.view(*outer_shape, hc_mult, 1),
            comb_mix.view(*outer_shape, hc_mult, hc_mult),
            layer_input.view(*outer_shape, hidden_size),
        )

    def mhc_post(x, residual, post_layer_mix, comb_res_mix):
        if mhc.is_dsa_prefill_cp_interleave():
            x = mhc.strict_contiguous(x)
            residual = mhc.strict_contiguous(residual)
            post_layer_mix = mhc.strict_contiguous(post_layer_mix)
            comb_res_mix = mhc.strict_contiguous(comb_res_mix)
        out = torch.empty_like(residual)
        if x.shape[0] == 0:
            return out
        from sgl_kernel import mhc_tilelang

        hidden = residual.shape[-1]
        num_h_blocks = hidden // math.gcd(hidden, 1024) if x.shape[0] <= 256 else 1
        mhc_tilelang.mhc_post_tilelang(
            comb_res_mix,
            residual,
            post_layer_mix.squeeze(-1),
            x,
            out,
            residual.shape[-2],
            hidden,
            num_h_blocks=num_h_blocks,
        )
        return out

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.size()
        if b * s and mhc.is_gfx1250_supported():
            return mhc._hc_split_sinkhorn_triton(
                mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps
            )
        pre = mixes.new_empty(b, s, hc_mult)
        post = mixes.new_empty(b, s, hc_mult)
        comb = mixes.new_empty(b, s, hc_mult, hc_mult)
        if b * s:
            from sgl_kernel import mhc_tilelang

            kernel = mhc_tilelang.hc_split_sinkhorn_kernel(hc_mult, sinkhorn_iters, eps)
            kernel(
                mixes.view(-1, (2 + hc_mult) * hc_mult),
                hc_scale,
                hc_base,
                pre.view(-1, hc_mult),
                post.view(-1, hc_mult),
                comb.view(-1, hc_mult, hc_mult),
            )
        return pre, post, comb

    # Leave all module globals used by original_pre (including the cached
    # GEMM dispatch and DeepGEMM selector) intact for unsupported inputs.
    bindings = {}
    if use_pre:
        bindings.update(mhc_pre=mhc_pre, hc_split_sinkhorn=hc_split_sinkhorn)
    if use_post:
        bindings["mhc_post"] = mhc_post
    with registry.registration_transaction():
        for name, impl in bindings.items():
            registry.register(
                name, impl, target=f"{mhc.__name__}:{name}", mechanism=registry.MECH_REBIND,
            )
    for name, impl in bindings.items():
        setattr(mhc, name, impl)
    # 1.0's hc_pre/hc_post consult these predicates before calling the
    # TileLang functions. Both upstream predicates unconditionally reject HIP.
    # Keep the host dispatch (including its norm_fused return) intact.
    if use_pre:
        mhc._use_tilelang_mhc_pre = lambda: True
    if use_post:
        mhc._use_tilelang_mhc_post = lambda: True
    mhc._hcu_wave64_installed = True
    logging.getLogger("hcu.adapter").info("Installed Wave64 TileLang mHC for SGLang")
