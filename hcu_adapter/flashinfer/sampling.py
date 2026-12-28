# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Lazy bridges to SGLang's HIP probability-renormalization kernels."""


def _check_probs(probs, check_nan):
    if check_nan and probs.isnan().any().item():
        raise ValueError("Input probabilities contain NaN.")


def top_p_renorm_probs(probs, top_p, check_nan=False):
    _check_probs(probs, check_nan)
    # 替代档: 上游 sglang.kernels.ops.sampling.renorm_triton 作为 flashinfer.sampling 兼容桥
    from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

    return top_p_renorm_probs_triton(probs, top_p)


def top_k_renorm_probs(probs, top_k, check_nan=False):
    _check_probs(probs, check_nan)
    # 替代档: 上游 sglang.kernels.ops.sampling.renorm_triton 作为 flashinfer.sampling 兼容桥
    from sglang.kernels.ops.sampling.renorm_triton import top_k_renorm_probs_triton

    return top_k_renorm_probs_triton(probs, top_k)
