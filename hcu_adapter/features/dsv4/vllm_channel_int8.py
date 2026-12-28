# SPDX-License-Identifier: Apache-2.0
"""Identify V4 compressed-tensors channel INT8 scales for vLLM loaders."""


def uses_channel_int8_scales(quant_config):
    if getattr(quant_config, "get_name", lambda: None)() != "compressed-tensors":
        return False

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(quant_config, CompressedTensorsConfig):
        return False
    scheme = quant_config.target_scheme_map.get("Linear") or {}
    weights = scheme.get("weights")
    return (
        getattr(weights, "type", None) == "int"
        and weights.num_bits == 8
        and weights.strategy == "channel"
    )
