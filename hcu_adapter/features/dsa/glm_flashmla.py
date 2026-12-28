# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Route GLM DSA deployments through Core's CLI-aware model."""

from copy import copy
import os

SUPPORTED_ARCHES = frozenset({"gfx936", "gfx938"})
ARCH = "HcuGlmMoeDsaFlashMLAForCausalLM"
OP_NAME = "hcu_glm52_gfx936_dsa_indexer"
_MODEL = "vllm.model_executor.models.deepseek_v2:GlmMoeDsaForCausalLM"
_registered = False


def register_model():
    from vllm import ModelRegistry

    global _registered
    if _registered:
        return
    if ARCH in ModelRegistry.get_supported_archs():
        raise RuntimeError("GLM FlashMLA model registration has another owner")
    ModelRegistry.register_model(ARCH, _MODEL)
    _registered = True


def _require_provider():
    from hcu_adapter.bridges.vllm_sparse_flashmla import require_available

    require_available()


def _channel_int4(config, architecture, hf):
    # The explicit Plugin provider owns the CT schema and expert math. Both
    # W4A8 and W4A16 require the same CLI-aware packed MLA writer and reader.
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    parallel = config.parallel_config
    return (
        architecture == "gfx936"
        and vllm_custom_ops_allowed()
        and config.speculative_config is None
        and parallel.tensor_parallel_size == 8
        and parallel.pipeline_parallel_size == 1
        and not parallel.enable_expert_parallel
        and getattr(hf, "num_hidden_layers", None) == 78
        and getattr(hf, "hidden_size", None) == 6144
        and getattr(hf, "n_routed_experts", None) == 256
        and getattr(hf, "moe_intermediate_size", None) == 2048
    )


def configure(config, architecture):
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None)
    backend = getattr(getattr(config, "attention_config", None), "backend", None)
    if (
        architecture not in SUPPORTED_ARCHES
        or getattr(hf, "model_type", None) != "glm_moe_dsa"
        or getattr(backend, "name", backend) != "FLASHMLA_SPARSE"
    ):
        return
    quant = getattr(model, "quantization", None)
    if quant != "slimquant_w4a8" and not (
        quant == "glm53-channel-int4" and _channel_int4(config, architecture, hf)
    ):
        return
    if (
        config.cache_config.cache_dtype != "fp8_ds_mla"
        or (hf.index_n_heads, hf.index_topk, hf.index_head_dim) != (32, 2048, 128)
    ):
        raise ValueError("GLM FLASHMLA_SPARSE requires fp8_ds_mla and FP8 DSA with 32x128 queries and top-k 2048")
    parallel = config.parallel_config
    if (
        config.attention_config.hisparse_config is not None
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.data_parallel_size != 1
    ):
        raise ValueError("GLM FLASHMLA_SPARSE requires PCP=1, DCP=1, DP=1 and no HiSparse")

    speculative = config.speculative_config
    if speculative is not None and (
        getattr(speculative, "method", None) != "mtp"
        or getattr(speculative, "num_speculative_tokens", None) != 3
    ):
        raise ValueError("GLM speculative candidate supports only mtp with 3 tokens")

    if speculative is not None:
        draft = speculative.draft_model_config
        if getattr(draft.hf_config, "architectures", None) not in (
            ["DeepseekV32MTPModel"], ["DeepSeekMTPModel"],
        ):
            raise ValueError("GLM packed FP8 MTP requires a supported Core DeepSeek draft")

    if speculative is not None:
        draft_backend = getattr(speculative, "attention_backend", None)
        if draft_backend is not None and getattr(draft_backend, "name", draft_backend) != "FLASHMLA_SPARSE":
            raise ValueError("GLM packed FP8 MTP requires draft FLASHMLA_SPARSE")
        if draft_backend is None:
            # MRV1 intentionally drops the target backend; use its public override.
            speculative.attention_backend = config.attention_config.backend

    _require_provider()
    original = model.hf_config
    selected = copy(original)
    selected.architectures = [ARCH]
    model.hf_config = selected
    if model.hf_text_config is original:
        model.hf_text_config = selected

    if speculative is not None:
        # The platform V32 draft hardcodes AMD sparse MLA, whose ordinary FP8
        # reader cannot consume the packed fp8_ds_mla writer. The generic Core
        # MTP owner retains the tuple protocol and CLI-aware attention route.
        draft = speculative.draft_model_config
        original_draft = draft.hf_config
        selected_draft = copy(original_draft)
        selected_draft.architectures = ["DeepSeekMTPModel"]
        draft.hf_config = selected_draft
        if draft.hf_text_config is original_draft:
            draft.hf_text_config = selected_draft

    load = config.load_config
    if load.load_format in ("auto", "safetensors") and load.safetensors_load_strategy is None:
        # Read each shard sequentially instead of faulting pages separately
        # from every TP worker on storage with expensive random reads.
        load.safetensors_load_strategy = "eager"

    compiler = config.compilation_config.inductor_compile_config
    compiler["combo_kernels"] = False
    compiler["benchmark_combo_kernel"] = False
    # Torch 2.13's serialized artifacts can reuse a rank-local BMM buffer
    # on a different GPU or fail serialization. This also defaults AOT off.
    os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")


def add_indexer_split(compilation):
    splitting_ops = compilation.splitting_ops
    op = "vllm::" + OP_NAME
    if (
        splitting_ops is not None
        and not compilation.use_inductor_graph_partition
        and op not in splitting_ops
    ):
        compilation.splitting_ops = [*splitting_ops, op]
