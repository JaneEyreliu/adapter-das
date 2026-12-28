# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the eager PCP/EP prefill deployments with native defaults."""


def supports_native_pcp_defaults(config):
    model = getattr(config, "model_config", None)
    parallel = getattr(config, "parallel_config", None)
    text = getattr(model, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) in ("deepseek_v41", "deepseek_v41_text")
        and getattr(text, "num_hidden_layers", None) == 40
        and getattr(text, "hidden_size", None) == 5120
        and getattr(model, "enforce_eager", False)
        and getattr(config, "use_v2_model_runner", False)
        and getattr(parallel, "prefill_context_parallel_size", 1) in (4, 8)
        and getattr(parallel, "enable_expert_parallel", False)
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 1
        and getattr(parallel, "decode_context_parallel_size", None) == 1
    )
