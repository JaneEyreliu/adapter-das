# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""DTK dense FlashMLA for the vLLM ROCm backend registry."""

from dataclasses import dataclass
from functools import wraps

import torch

from flash_mla.flash_mla_interface import (
    FlashMLASchedMeta,
    flash_mla_with_kvcache,
    flash_mla_with_kvcache_fp8,
    flash_mla_with_kvcache_quantization,
    get_mla_decoding_metadata_dense_fp8,
    get_mla_metadata,
)
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonDecodeMetadata,
    MLACommonImpl,
    MLACommonMetadata,
    MLACommonMetadataBuilder,
    QueryLenSupport,
)
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.flashmla import FlashMLABackend
from vllm.v1.attention.backends.utils import (
    reshape_attn_output_for_spec_decode,
    reshape_query_for_spec_decode,
)

from hcu_adapter.bridges.vllm_mla_prefill_dtype import (
    install_w8a8_prefill_proj_dtype,
    wrap_w8a8_prefill_proj_dtype as wrap_w8a8_prefill_proj_dtype,
)
from hcu_adapter.kernels.vllm_dense_e5m2_cache_triton import (
    gather_dense_e5m2,
    store_dense_e5m2,
)

BACKENDS = {
    'auto': f'{__name__}.HcuDenseBF16FlashMLABackend',
    'bfloat16': f'{__name__}.HcuDenseBF16FlashMLABackend',
    'fp8_e5m2': f'{__name__}.HcuDenseFlashMLABackend',
    'fp8_e4m3': f'{__name__}.HcuDenseE4M3FlashMLABackend',
}


def register_backend(kv_cache_dtype='fp8_e5m2'):
    from vllm import _custom_ops
    from vllm.v1.attention.backends import registry

    backend = registry.AttentionBackendEnum.FLASHMLA
    path = BACKENDS[kv_cache_dtype]
    if backend.is_overridden():
        if backend.get_path() != path:
            raise RuntimeError('FLASHMLA already has a different backend owner')
        return
    registry.register_backend(backend, path)
    if kv_cache_dtype == 'fp8_e5m2':
        _custom_ops.gather_and_maybe_dequant_cache = wrap_dense_prefix_gather(
            _custom_ops.gather_and_maybe_dequant_cache
        )
    install_w8a8_prefill_proj_dtype()


def wrap_dense_prefix_gather(stock_gather):
    # MLACommonImpl calls this shared op for hydrated prefix chunks.
    @wraps(stock_gather)
    def gather(src_cache, dst, block_table, cu_seq_lens, token_to_seq,
               num_tokens, kv_cache_dtype, scale, seq_starts=None):
        if (kv_cache_dtype == 'fp8_e5m2' and src_cache.ndim == 3
                and src_cache.size(-1) == 576 and dst.dtype == torch.bfloat16):
            return gather_dense_e5m2(
                src_cache, dst, block_table, cu_seq_lens, token_to_seq,
                num_tokens, scale, seq_starts,
            )
        return stock_gather(
            src_cache, dst, block_table, cu_seq_lens, token_to_seq,
            num_tokens, kv_cache_dtype, scale, seq_starts,
        )

    return gather


def expand_decode_rows(block_table, seq_lens, query_len):
    if query_len == 1:
        return block_table, seq_lens
    offsets = torch.arange(
        query_len - 1, -1, -1, dtype=seq_lens.dtype, device=seq_lens.device
    )
    lengths = (seq_lens[:, None] - offsets).clamp_min_(0).reshape(-1)
    return block_table.repeat_interleave(query_len, dim=0), lengths


@dataclass
class DenseDecodeMetadata(MLACommonDecodeMetadata):
    tile_scheduler_metadata: torch.Tensor
    num_splits: torch.Tensor


@dataclass
class DenseBF16DecodeMetadata(MLACommonDecodeMetadata):
    scheduler_metadata: FlashMLASchedMeta


class DenseBF16MetadataBuilder(
    MLACommonMetadataBuilder[MLACommonMetadata[DenseBF16DecodeMetadata]]
):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    query_len_support = QueryLenSupport.UNIFORM

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(
            kv_cache_spec, layer_names, vllm_config, device, MLACommonMetadata
        )

    def _build_decode(
        self, block_table_tensor, seq_lens_device, max_seq_len,
        query_start_loc_cpu, query_start_loc_device, num_decode_tokens,
        max_query_len, dcp_tot_seq_lens_device,
    ):
        # DTK schedules BF16 from the live lengths on the first layer.
        scheduler_metadata, _ = get_mla_metadata()
        return DenseBF16DecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            dcp_tot_seq_lens=None,
            scheduler_metadata=scheduler_metadata,
        )


class DenseMetadataBuilder(
    MLACommonMetadataBuilder[MLACommonMetadata[DenseDecodeMetadata]]
):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    query_len_support = QueryLenSupport.UNIFORM
    requires_block_table_width = True

    @staticmethod
    def determine_prefill_query_data_type(vllm_config, model_dtype):
        # Use the model dtype for the shared prefill implementation.
        return model_dtype

    def __init__(
        self, kv_cache_spec, layer_names, vllm_config, device, *, block_table_width: int,
    ):
        super().__init__(
            kv_cache_spec, layer_names, vllm_config, device, MLACommonMetadata
        )
        self.num_q_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        self.graph_buffers = None
        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            scheduler = vllm_config.scheduler_config
            max_rows = min(
                scheduler.max_num_batched_tokens,
                scheduler.max_num_seqs * self.reorder_batch_threshold,
            )
            max_len = vllm_config.model_config.max_model_len
            lengths = torch.full((max_rows,), max_len, dtype=torch.int32, device=device)
            tile, splits = get_mla_decoding_metadata_dense_fp8(
                lengths, self.num_q_heads, 1
            )
            self.graph_buffers = (
                torch.empty(max_rows * block_table_width, dtype=torch.int32, device=device),
                lengths,
                tile,
                splits,
            )

    def _build_decode(
        self, block_table_tensor, seq_lens_device, max_seq_len,
        query_start_loc_cpu, query_start_loc_device, num_decode_tokens,
        max_query_len, dcp_tot_seq_lens_device,
    ):
        query_len = int(query_start_loc_cpu.diff().max().item())
        blocks, lengths = expand_decode_rows(
            block_table_tensor, seq_lens_device, query_len
        )
        tile, splits = get_mla_decoding_metadata_dense_fp8(
            lengths, self.num_q_heads, 1
        )
        if self.graph_buffers is not None:
            copies = []
            for buffer, value in zip(
                self.graph_buffers, (blocks, lengths, tile, splits), strict=True
            ):
                if value.numel() > buffer.numel():
                    raise RuntimeError('Dense FlashMLA Graph metadata capacity exceeded')
                stable = buffer.view(-1)[: value.numel()].view(value.shape)
                stable.copy_(value)
                copies.append(stable)
            blocks, lengths, tile, splits = copies
        return DenseDecodeMetadata(
            block_table=blocks,
            seq_lens=lengths,
            dcp_tot_seq_lens=None,
            tile_scheduler_metadata=tile,
            num_splits=splits,
        )


class DenseE5M2Impl(MLACommonImpl[MLACommonMetadata[DenseDecodeMetadata]]):
    supports_dcp = False
    supports_pcp = False
    can_return_lse_for_decode = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The DTK dense E5M2 kernel quantizes the cache and takes BF16 queries.
        self.supports_quant_query_input = False

    def do_kv_cache_update(
        self, kv_c_normed, k_pe, kv_cache, slot_mapping,
        kv_cache_dtype, k_scale, skip_scale=False,
    ):
        store_dense_e5m2(
            kv_c_normed, k_pe, kv_cache, slot_mapping, k_scale, skip_scale,
        )

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        decode = attn_metadata.decode
        assert decode is not None
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        query = q.unsqueeze(1).contiguous()
        cache = kv_c_and_k_pe_cache.view(torch.float8_e5m2).unsqueeze(-2)
        output, lse = flash_mla_with_kvcache_quantization(
            q=query,
            k_cache=cache,
            block_table=decode.block_table,
            cache_seqlens=decode.seq_lens,
            head_dim_v=self.kv_lora_rank,
            tile_scheduler_metadata=decode.tile_scheduler_metadata,
            num_splits=decode.num_splits,
            softmax_scale=self.scale,
            causal=True,
            k_scale=layer._k_scale.reshape(1),
            kv_cache_dtype=self.kv_cache_dtype,
        )
        return output.squeeze(1), lse.squeeze(-1)


class DenseE4M3Impl(MLACommonImpl[MLACommonMetadata[DenseDecodeMetadata]]):
    supports_dcp = False
    supports_pcp = False
    can_return_lse_for_decode = True

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        decode = attn_metadata.decode
        assert decode is not None
        assert isinstance(q, torch.Tensor) and q.dtype == torch.float8_e4m3fn
        cache = kv_c_and_k_pe_cache.view(torch.float8_e4m3fn).unsqueeze(-2)
        output, lse = flash_mla_with_kvcache_fp8(
            q=q.unsqueeze(1).contiguous(),
            k_cache=cache,
            block_table=decode.block_table,
            cache_seqlens=decode.seq_lens,
            head_dim_v=self.kv_lora_rank,
            tile_scheduler_metadata=decode.tile_scheduler_metadata,
            num_splits=decode.num_splits,
            softmax_scale=self.scale,
            causal=True,
            descale_q=layer._q_scale.reshape(1),
            descale_k=layer._k_scale.reshape(1),
        )
        return output.squeeze(1), lse.squeeze(-1)


class DenseBF16Impl(MLACommonImpl[MLACommonMetadata[DenseBF16DecodeMetadata]]):
    supports_dcp = False
    supports_pcp = False
    can_return_lse_for_decode = True

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        decode = attn_metadata.decode
        assert decode is not None
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        query = reshape_query_for_spec_decode(q, attn_metadata.num_decodes)
        output, lse = flash_mla_with_kvcache(
            q=query,
            k_cache=kv_c_and_k_pe_cache.unsqueeze(-2),
            block_table=decode.block_table,
            cache_seqlens=decode.seq_lens,
            head_dim_v=self.kv_lora_rank,
            tile_scheduler_metadata=decode.scheduler_metadata,
            softmax_scale=self.scale,
            causal=True,
            is_fp8_kvcache=False,
        )
        return reshape_attn_output_for_spec_decode(output), lse.transpose(1, 2).reshape(
            -1, query.size(2)
        )


class HcuDenseFlashMLABackend(FlashMLABackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ['fp8_e5m2']

    @staticmethod
    def get_supported_head_sizes():
        return [576]

    @staticmethod
    def get_builder_cls():
        return DenseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return DenseE5M2Impl

    @classmethod
    def supports_combination(
        cls, head_size, dtype, kv_cache_dtype, block_size, use_mla, has_sink,
        use_sparse, use_mm_prefix, device_capability,
    ):
        return None


class HcuDenseE4M3FlashMLABackend(HcuDenseFlashMLABackend):
    supported_kv_cache_dtypes = ['fp8_e4m3']

    @staticmethod
    def get_impl_cls():
        return DenseE4M3Impl


class HcuDenseBF16FlashMLABackend(HcuDenseFlashMLABackend):
    supported_kv_cache_dtypes = ['auto', 'bfloat16']

    @staticmethod
    def get_builder_cls():
        return DenseBF16MetadataBuilder

    @staticmethod
    def get_impl_cls():
        return DenseBF16Impl
