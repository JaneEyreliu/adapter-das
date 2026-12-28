# SPDX-License-Identifier: Apache-2.0
"""FP8 DSA indexer for the GLM FlashMLA deployment."""
import inspect
import logging

from hcu_adapter.infra.native_namespace import bind_native

from .glm_flashmla import ARCH, OP_NAME, add_indexer_split

logger = logging.getLogger("hcu.adapter")
_registered = None


def _register(dispatch_key):
    global _registered
    if _registered is not None:
        return _registered

    import torch
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import (
        LayerNameType, _encode_layer_name, _resolve_layer_name, direct_register_custom_op,
    )
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core
    from .glm_shuffle_mqa_logits import paged_logits

    if hasattr(torch.ops.vllm, OP_NAME):
        raise RuntimeError("GLM-5.2 DSA Torch operator already has an owner")
    for name in ("top_k_per_row_prefill", "top_k_per_row_decode"):
        if not hasattr(torch.ops._C, name):
            raise RuntimeError(f"GLM-5.2 DSA requires vLLM native {name}")

    def prefill_logits(q, kv, weights, starts, ends, *, provider_path=''):
        if provider_path:
            raise RuntimeError('GLM DSA cannot use a C4 prefill provider')
        keys, scales = kv
        # Keep Core's FP8 score math while bounding the per-head [H, Q, K]
        # intermediates independently of Core's reduced [Q, K] logits budget.
        per_row_bytes = max(1, q.shape[1] * keys.shape[0] * 4)
        rows_per_chunk = max(1, (16 * 1024 * 1024) // per_row_bytes)
        if q.shape[0] <= rows_per_chunk:
            return core.fp8_mqa_logits_torch(q, kv, weights, starts, ends)
        scores = torch.empty((q.shape[0], keys.shape[0]), dtype=torch.float32, device=q.device)
        for first in range(0, q.shape[0], rows_per_chunk):
            rows = slice(first, first + rows_per_chunk)
            scores[rows].copy_(core.fp8_mqa_logits_torch(
                q[rows], kv, weights[rows], starts[rows], ends[rows],
            ))
        return scores

    def decode_logits(q, cache, weights, lengths, tables, schedule, max_model_len, *, compress_ratio=1):
        if compress_ratio != 1:
            raise RuntimeError("GLM DSA requires compress_ratio=1")
        if q.shape[1] != 1:
            return core.rocm_fp8_paged_mqa_logits_triton(
                q, cache, weights, lengths, tables, max_model_len,
                cache_layout="SHUFFLE",
            )
        return paged_logits(q[:, 0], cache, weights, lengths.reshape(-1), tables, max_model_len)

    source = inspect.unwrap(core.rocm_aiter_sparse_attn_indexer)
    from hcu_adapter.features.dsa.sparse_indexer_abi import require_indexer_abi, require_prefill_abi

    require_indexer_abi(source)
    require_prefill_abi(core.rocm_fp8_mqa_logits)
    scorer_names = {"rocm_fp8_mqa_logits", "rocm_fp8_paged_mqa_logits"}
    if not scorer_names.issubset(source.__code__.co_names):
        raise RuntimeError("GLM-5.2 DSA ROCm indexer scoring calls changed")
    # The private callable keeps official K insertion, gather, profiling and
    # top-k. Its scorer substitutions belong only to this Adapter op.
    native = bind_native(source, {
        "rocm_fp8_mqa_logits": prefill_logits,
        "rocm_fp8_paged_mqa_logits": decode_logits,
    })

    @eager_break_during_capture
    def indexer(
        hidden: torch.Tensor, prefix: LayerNameType, cache: torch.Tensor,
        q: torch.Tensor, k: torch.Tensor | None, weights: torch.Tensor,
        output: torch.Tensor, max_len: int, max_total: int, skip_insert: bool,
    ) -> None:
        metadata_map = get_forward_context().attn_metadata
        if isinstance(metadata_map, dict):
            index_metadata = metadata_map[_resolve_layer_name(prefix)]
            decode = index_metadata.decode
            if (
                cache.dtype != torch.uint8 or cache.ndim != 3 or cache.shape[-1] != 132
                or (cache.shape[1] != 1 and cache.shape[1] % 16 != 0)
                or cache.stride(1) != 132 or cache.stride(2) != 1
                or cache.stride(0) < cache.shape[1] * 132 or cache.stride(0) % 4
                or cache.storage_offset() % 4
            ):
                raise RuntimeError("GLM-5.2 DSA indexer cache has incompatible packed strides")
        native(
            hidden, prefix, cache, q, None if k is None else k.contiguous(), weights,
            128, "ue8m0", 2048, 128, max_len, max_total, output,
            skip_k_cache_insert=skip_insert,
        )

    def fake(hidden, prefix, cache, q, k, weights, output, max_len, max_total, skip_insert):
        core.rocm_aiter_sparse_attn_indexer_fake(
            hidden, prefix, cache, q, k, weights, 128, "ue8m0", 2048, 128,
            max_len, max_total, output, skip_k_cache_insert=skip_insert,
        )

    def forward(layer, hidden_states, q_quant, k, weights):
        if (
            not isinstance(q_quant, torch.Tensor)
            or q_quant.shape != (hidden_states.shape[0], 32, 128)
            or q_quant.dtype != core.FP8_DTYPE or q_quant.stride(-1) != 1
            or layer.skip_k_cache_insert != (k is None)
            or (k is not None and k.shape != (hidden_states.shape[0], 128))
            or weights.shape != q_quant.shape[:2] or weights.dtype != torch.float32
        ):
            raise RuntimeError("GLM-5.2 DSA indexer received incompatible Q, K or weights")
        torch.ops.vllm.hcu_glm52_gfx936_dsa_indexer(
            hidden_states, _encode_layer_name(layer.k_cache.prefix),
            layer.k_cache.kv_cache, q_quant, k, weights, layer.topk_indices_buffer,
            layer.max_model_len, layer.max_total_seq_len, layer.skip_k_cache_insert,
        )
        return layer.topk_indices_buffer

    direct_register_custom_op(
        OP_NAME, indexer, mutates_args=["cache", "output"],
        fake_impl=fake, dispatch_key=dispatch_key,
    )
    _registered = forward
    logger.info("GLM-5.2 DSA uses Core FP8 prefill and Adapter SHUFFLE Triton decode")
    return _registered


def matches(config):
    return ARCH in (getattr(config.model_config.hf_config, "architectures", None) or ())


def prepare(layer, config):
    from vllm.platforms import current_platform

    if (
        layer.compress_ratio != 1 or layer.topk_tokens != 2048 or layer.head_dim != 128
        or layer.use_fp4_cache or layer.quant_block_size != 128 or layer.scale_fmt != "ue8m0"
        or layer.candidate_blocks is not None or layer.candidate_block_size
        or layer.candidate_write or layer.dcp_world_size != 1 or layer.use_pcp
    ):
        raise ValueError("GLM DSA requires FP8 cache, ratio=1, top-k=2048, head_dim=128, quant_block_size=128, scale_fmt=ue8m0, DCP=1, no PCP and no candidate blocks or writes")
    add_indexer_split(config.compilation_config)
    _register(current_platform.dispatch_key)


def forward(layer, hidden_states, q_quant, k, weights):
    return _registered(layer, hidden_states, q_quant, k, weights)
