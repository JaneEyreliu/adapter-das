# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Restore Core's sparse FlashMLA calls using the DTK vendor ABI.

The native metadata builder, cache reader/writer, PCP path, query padding and
sink handling remain Core-owned. Private function namespaces bind the vendor
callables and Core's existing decode-row capacity helper; no Core module global
or source is rewritten.
Remove these bindings when Core exposes an operator-provider seam.
"""
from __future__ import annotations

from copy import copy

from hcu_adapter.infra.native_namespace import bind_native


def _glm5next_packed_nope(cfg, architecture):
    """Core pads the absent RoPE slot for packed KV and the DTK D576 reader."""
    import torch

    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    model = getattr(cfg, 'model_config', None)
    text = getattr(model, 'hf_text_config', None)
    if architecture != 'gfx936' or getattr(text, 'model_type', None) != 'glm5_next_text':
        return False
    parallel = cfg.parallel_config
    attention = cfg.attention_config
    return (
        vllm_custom_ops_allowed()
        and getattr(attention.backend, 'name', attention.backend) == 'FLASHMLA_SPARSE'
        and cfg.cache_config.cache_dtype == 'fp8_ds_mla'
        and model.dtype == torch.bfloat16 and cfg.speculative_config is None
        and attention.hisparse_config is None
        and parallel.tensor_parallel_size == 8
        and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and (text.kv_lora_rank, text.qk_rope_head_dim, text.num_attention_heads) == (512, 0, 64)
        # Only qualify the compressed index layout exercised with the HCU
        # Kpool indexer. Core's HIP fallback can require global AITER.
        and getattr(text, 'index_n_heads', None) == 32
        and getattr(text, 'index_kpool_compress', False)
        and (text.index_kpool, text.index_head_dim, text.index_topk) == (4, 128, 2048)
    )


def sparse_entry(provider):
    """Older DTK providers lack Core's optional destination-buffer argument."""
    def sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
               topk_length=None, out=None):
        result = provider(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
        if out is None:
            return result
        output, maximum, lse = result
        out.copy_(output)
        return out, maximum, lse
    return sparse


def make_index_group_builder(logical_topk_indices):
    """Use Core's decode-row bound for its persistent conversion tables."""
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows,
    )
    rows = get_sparse_mla_index_group_max_rows(get_current_vllm_config())
    return SparseMLAIndexGroupBuilder(logical_topk_indices, max_decode_rows=rows)


class _QueryWorkspaceConfig:
    """Constructor-local query capacity; all other config reads stay native."""

    def __init__(self, original, rows):
        self.original = original
        self.scheduler_config = copy(original.scheduler_config)
        self.scheduler_config.max_num_batched_tokens = rows

    def __getattr__(self, name):
        return getattr(self.original, name)


def bind_query_workspace_constructor(constructor, query_rows):
    """Bound native Q/output reservations without shrinking global KV gathers."""
    anchors = ('get_current_vllm_config', 'get_prefill_workspace_size')
    if any(name not in constructor.__code__.co_names for name in anchors):
        raise RuntimeError('HY4 query workspace constructor anchor changed')
    get_config = constructor.__globals__[anchors[0]]
    get_kv_rows = constructor.__globals__[anchors[1]]

    def query_config():
        cfg = get_config()
        rows = query_rows(cfg)
        if rows is None:
            return cfg
        if type(rows) is not int or not 0 < rows <= cfg.scheduler_config.max_num_batched_tokens:
            raise ValueError('Invalid HY4 query workspace row capacity')
        return _QueryWorkspaceConfig(cfg, rows)

    def kv_workspace_size(cfg):
        original = cfg.original if isinstance(cfg, _QueryWorkspaceConfig) else cfg
        return get_kv_rows(original)

    return bind_native(constructor, {
        anchors[0]: query_config, anchors[1]: kv_workspace_size})


def _pcp_query_rows(cfg):
    from hcu_adapter.features.hy4.pcp_profile import matches, local_profile_tokens
    return local_profile_tokens(cfg) if matches(cfg) else None


def _glm_current_stream_topk(logical_topk, metadata, *, block_stride_rows, return_valid_counts):
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )
    return triton_convert_req_index_to_global_index(
        metadata.req_id_per_token[:logical_topk.shape[0]],
        metadata.block_table,
        logical_topk,
        BLOCK_SIZE=metadata.block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=logical_topk.shape[1],
        return_valid_counts=return_valid_counts,
    )


def build_backend(vendor):
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
    from vllm.models.hy_v4.nvidia.flashmla_sparse import (
        HYV4FlashMLASparseBackend as NativeBackend,
        HYV4FlashMLASparseImpl as NativeImpl,
    )
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseImpl, FlashMLASparseMetadataBuilder as NativeBuilder,
    )
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    class HcuIndexCapacityImpl(SparseMLACommonImpl):
        __init__ = bind_native(SparseMLACommonImpl.__init__,
            {'SparseMLAIndexGroupBuilder': make_index_group_builder})

    class HcuQueryCapacityImpl(FlashMLASparseImpl):
        __init__ = bind_query_workspace_constructor(
            FlashMLASparseImpl.__init__, _pcp_query_rows)

    class HcuSparseFlashMLAImpl(NativeImpl, HcuQueryCapacityImpl, HcuIndexCapacityImpl):
        def __init__(self, *args, **kwargs):
            from vllm.config import get_current_vllm_config
            cfg = get_current_vllm_config()
            # Core's selector cache does not distinguish ordinary MTP from
            # no speculation. Recheck before allocating any native workspace.
            head_size = args[1] if len(args) > 1 else kwargs.get('head_size')
            if head_size == 512:
                from hcu_adapter.bridges.vllm import detect_hcu

                dtype = args[6] if len(args) > 6 else kwargs.get('kv_cache_dtype')
                if dtype != 'fp8_ds_mla' or not _glm5next_packed_nope(cfg, detect_hcu().architecture):
                    raise ValueError('HCU GLM5Next NoPE D512 requires qualified packed KV without MTP')
            super().__init__(*args, **kwargs)
            parallel = cfg.parallel_config
            self._glm_current_stream = (
                cfg.model_config is not None
                and cfg.model_config.hf_text_config.model_type == "glm_moe_dsa"
                and cfg.cache_config.cache_dtype == "fp8_ds_mla"
                and cfg.attention_config.hisparse_config is None
                and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            )
            if self._glm_current_stream:
                # Use Core's per-layer synchronous conversion for the same
                # logical top-k. No cross-stream Event enters Dynamo's graph.
                self.group_conversion_decode_only = True
                self.index_group = None

        def _convert_logical_to_physical_topk(
            self, logical_topk_indices, attn_metadata, *, block_stride_rows, return_valid_counts
        ):
            if not self._glm_current_stream:
                return super()._convert_logical_to_physical_topk(
                    logical_topk_indices, attn_metadata,
                    block_stride_rows=block_stride_rows, return_valid_counts=return_valid_counts,
                )
            return _glm_current_stream_topk(
                logical_topk_indices, attn_metadata,
                block_stride_rows=block_stride_rows, return_valid_counts=return_valid_counts,
            )

        # DTK reports the key-only LSE with sinks. Do not advertise the native
        # CUDA DCP merge until its single-sink normalization is restored.
        supports_dcp = False
        _bf16_flash_mla_kernel = bind_native(NativeImpl._bf16_flash_mla_kernel,
            {'flash_mla_sparse_fwd': sparse_entry(vendor.flash_mla_sparse_fwd)})
        _fp8_flash_mla_kernel = bind_native(NativeImpl._fp8_flash_mla_kernel,
            {'flash_mla_with_kvcache': vendor.flash_mla_with_kvcache})

    class HcuSparseFlashMLAMetadataBuilder(NativeBuilder):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self.supports_draft_decode_metadata_update = (
                self.pcp_world_size == self.dcp_world_size == 1
                and not self.use_hisparse
                and vllm_config.cache_config.cache_dtype == 'fp8_ds_mla')

        def update_draft_decode_metadata(self, metadata):
            if not self.supports_draft_decode_metadata_update:
                return super().update_draft_decode_metadata(metadata)
            rows = metadata.num_decode_tokens
            if (rows == metadata.num_actual_tokens == metadata.num_prefills == 0):
                return
            if (metadata.num_prefills != 0
                    or rows != metadata.num_actual_tokens
                    or rows != metadata.num_decodes
                    or metadata.max_query_len != 1
                    or metadata.decode_max_query_len != 1):
                raise ValueError('DTK draft update requires uniform one-token decode metadata')
            # Seq lengths, slots and block tables already view runner buffers.
            # FP8 sparse scheduling uses fixed max-model cache lengths and no
            # topk_length; causal validity comes from the changing indices.
            # Only the builder-owned token/request map needs regeneration.
            compute_token_to_req_indices(metadata.query_start_loc,
                metadata.req_id_per_token, rows, rows)

        _build_fp8_mixed_decode_prefill = bind_native(
            NativeBuilder._build_fp8_mixed_decode_prefill,
            {'get_mla_metadata': vendor.get_mla_metadata})
        _build_fp8_separate_prefill_decode = bind_native(
            NativeBuilder._build_fp8_separate_prefill_decode,
            {'get_mla_metadata': vendor.get_mla_metadata})

    class HcuSparseFlashMLABackend(NativeBackend):
        @classmethod
        def get_supported_head_sizes(cls):
            from vllm.config import get_current_vllm_config_or_none

            from hcu_adapter.bridges.vllm import detect_hcu

            cfg = get_current_vllm_config_or_none()
            if (getattr(getattr(cfg, 'cache_config', None), 'cache_dtype', None) == 'fp8_ds_mla'
                    and 512 in super().get_supported_head_sizes()
                    and _glm5next_packed_nope(cfg, detect_hcu().architecture)):
                return [576, 512]
            return [576]

        @classmethod
        def supports_combination(cls, head_size, dtype, kv_cache_dtype, *args, **kwargs):
            # Core resolves skipped layers to 'auto' even if the global cache
            # uses the packed D576 layout. Only that layout pads NoPE queries.
            if head_size == 512 and kv_cache_dtype != 'fp8_ds_mla':
                return 'HCU GLM5Next NoPE D512 requires fp8_ds_mla for this layer'
            return super().supports_combination(head_size, dtype, kv_cache_dtype, *args, **kwargs)

        @staticmethod
        def get_impl_cls():
            return HcuSparseFlashMLAImpl

        @staticmethod
        def get_builder_cls():
            return HcuSparseFlashMLAMetadataBuilder

    # The public backend registry resolves this stable import path. No other
    # Core model/implementation class is rebound or replaced.
    for cls in (HcuSparseFlashMLAImpl, HcuSparseFlashMLAMetadataBuilder,
                HcuSparseFlashMLABackend):
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls
    return HcuSparseFlashMLABackend
