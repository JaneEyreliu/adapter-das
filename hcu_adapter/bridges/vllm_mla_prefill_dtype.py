# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep Core MLA prefix activations floating until the W8A8 projection."""

from functools import wraps


def install_w8a8_prefill_proj_dtype():
    from vllm.model_executor.layers.attention import mla_attention

    current = mla_attention._get_kv_b_proj_input_dtype
    if not getattr(current, '_hcu_w8a8_prefill', False):
        mla_attention._get_kv_b_proj_input_dtype = wrap_w8a8_prefill_proj_dtype(current)


def wrap_w8a8_prefill_proj_dtype(stock_input_dtype):
    import torch

    @wraps(stock_input_dtype)
    def input_dtype(kv_b_proj, use_fp8_prefill):
        dtype = stock_input_dtype(kv_b_proj, use_fp8_prefill)
        if dtype != torch.int8:
            return dtype
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
            CompressedTensorsW8A8Int8,
        )

        if isinstance(getattr(kv_b_proj, 'scheme', None), CompressedTensorsW8A8Int8):
            # The projection quantizes the activation using its own input scale.
            return kv_b_proj.params_dtype
        return dtype

    input_dtype._hcu_w8a8_prefill = True
    return input_dtype
