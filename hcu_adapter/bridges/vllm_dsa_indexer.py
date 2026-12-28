# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bind a DSA attention consumer to the existing non-MX HCU indexer body."""
import inspect
from types import MethodType


def bind_attention_indexer(layer, config):
    # Shared-indexer layers keep Core's existing skip/reuse path.
    indexer = getattr(layer, 'indexer', None)
    if indexer is None or getattr(layer, 'skip_topk', False):
        return False
    from hcu_adapter.bridges.vllm import detect_hcu
    detected = detect_hcu()
    if not detected.detected or detected.architecture != 'gfx938':
        raise ValueError('DSA HCU indexer consumer requires genuine gfx938')
    parallel = config.parallel_config
    if (parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or getattr(layer, 'use_pcp', False)
            or indexer.head_dim != 128 or indexer.n_head not in (32, 64)
            or indexer.k_cache.uses_shuffled_layout):
        raise ValueError('DSA consumer requires D128, H32/H64, NORMAL cache and PCP/DCP1')
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.model_executor.layers import sparse_attn_indexer as native
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from hcu_adapter.infra.native_namespace import bind_native
    from hcu_adapter.features.dsa import hy4_sparse_indexer as provider

    original = DeepseekV32Attention._sparse_indexer_and_attn
    active = layer._sparse_indexer_and_attn
    if getattr(active, '_hcu_dsa_indexer_bound', False):
        return False
    if getattr(active, '__func__', active) is not original:
        raise RuntimeError('DSA attention indexer consumer has a foreign owner')
    body = inspect.unwrap(original)
    if body.__globals__.get('sparse_attn_indexer') is not native.sparse_attn_indexer:
        raise RuntimeError('DSA sparse indexer alias changed owner')
    operator = provider.get_operator(config)
    private_body = bind_native(body, {'sparse_attn_indexer': operator})
    wrapped = eager_break_during_capture(private_body)
    wrapped._hcu_dsa_indexer_bound = True
    layer._sparse_indexer_and_attn = MethodType(wrapped, layer)
    from vllm.logger import init_logger
    init_logger('vllm.hcu.dsa').info_once(
        'HCU DSA indexer: Core body/top-k + bounded native prefill + '
        'official Triton paged decode/MTP; no DeepGEMM alias replacement')
    return True
