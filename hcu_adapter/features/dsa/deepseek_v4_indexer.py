"""Admit the target HCU C4 indexer to Core's existing native FP8 operator."""

from threading import Lock

from hcu_adapter.infra.kill_switch import op_disabled

_registration_lock = Lock()


def ensure_native_operator():
    import torch

    with _registration_lock:
        if hasattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer'):
            return
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import direct_register_custom_op
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_aiter_sparse_attn_indexer,
            rocm_aiter_sparse_attn_indexer_fake,
        )

        direct_register_custom_op(
            op_name='rocm_aiter_sparse_attn_indexer',
            op_func=rocm_aiter_sparse_attn_indexer,
            mutates_args=['topk_indices_buffer', 'candidate_blocks'],
            fake_impl=rocm_aiter_sparse_attn_indexer_fake,
            dispatch_key=current_platform.dispatch_key,
        )


def _matches_tp(config):
    model = config.model_config.hf_config
    if not (
        not op_disabled('vllm_sparse_indexer')
        and getattr(model, 'model_type', None) == 'deepseek_v4'
        and getattr(model, 'index_n_heads', None) == 64
        and getattr(model, 'index_head_dim', None) == 128
    ):
        return False
    parallel = getattr(config, 'parallel_config', None)
    cache = getattr(config, 'cache_config', None)
    tp = getattr(parallel, 'tensor_parallel_size', None)
    dp = getattr(parallel, 'data_parallel_size', 1)
    ep = getattr(parallel, 'enable_expert_parallel', False)
    dtype = getattr(cache, 'cache_dtype', None)
    shape = (getattr(model, 'hidden_size', None), getattr(model, 'index_topk', None))
    # The C4 indexer operates on the local batch, independent of EP routing.
    flash = shape == (4096, 512) and ep and (
        (tp == 8 and dp == 1 and dtype == 'fp8_ds_mla')
        or (tp == 4 and dp == 4 and dtype in ('fp8_e4m3', 'fp8_ds_mla'))
    )
    pro = (shape == (7168, 1024) and tp == 16 and dp == 1 and not ep
           and dtype == 'fp8_ds_mla')
    if not (
        (flash or pro)
        and getattr(parallel, 'prefill_context_parallel_size', None) == 1
        and getattr(parallel, 'decode_context_parallel_size', None) == 1
    ):
        return False
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    return detected.detected and detected.architecture in ('gfx936', 'gfx938')


def matches(config):
    from hcu_adapter.features.dsa import deepseek_v4_dp_indexer

    return _matches_tp(config) or deepseek_v4_dp_indexer.matches(config)


def publish_compile_factor():
    from hcu_adapter.features.dsa.deepseek_v4_dp_indexer import publish_compile_factor as publish

    publish()


def prefill_provider_path(config):
    if config is None or not _matches_tp(config):
        return None
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    parallel = config.parallel_config
    if (
        not matches(config) or not detected.detected or detected.architecture != 'gfx938'
        or parallel.tensor_parallel_size != 8 or not parallel.enable_expert_parallel
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.cache_config.cache_dtype != 'fp8_ds_mla'
    ):
        return None
    return 'hcu_adapter.kernels.vllm_prefill_mqa_lightop.fp8_mqa_logits'


def prepare(layer, config):
    from hcu_adapter.features.dsa import deepseek_v4_dp_indexer
    from hcu_adapter.bridges.vllm import detect_hcu

    if deepseek_v4_dp_indexer.matches(config):
        deepseek_v4_dp_indexer.prepare(layer, config)
        layer._hcu_c4_dp = True
        return
    detected = detect_hcu()
    parallel = config.parallel_config
    if not detected.detected or detected.architecture not in ('gfx936', 'gfx938'):
        raise ValueError('DeepSeek-V4 C4 indexer requires genuine gfx936 or gfx938')
    if (
        layer.compress_ratio != 4 or layer.use_fp4_cache
        or not layer.skip_k_cache_insert or layer.head_dim != 128
        or layer.topk_tokens != config.model_config.hf_config.index_topk or layer.quant_block_size != 128
        or layer.scale_fmt != 'ue8m0' or layer.candidate_blocks is not None
        or layer.candidate_block_size or layer.candidate_write
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not _matches_tp(config)
    ):
        raise ValueError('DeepSeek-V4 C4 indexer requires FP8 source-owned K, TP8/EP, TP4/DP4/EP or TP16, PCP1/DCP1 and no candidates')
    import inspect
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_aiter_sparse_attn_indexer
    from hcu_adapter.features.dsa.sparse_indexer_abi import require_indexer_abi

    require_indexer_abi(rocm_aiter_sparse_attn_indexer)
    parameters = inspect.signature(rocm_aiter_sparse_attn_indexer).parameters
    provider = prefill_provider_path(config) if 'prefill_logits_provider' in parameters else None
    if provider:
        ensure_native_operator()
    else:
        deepseek_v4_dp_indexer.ensure_native_operator(tp=True)
    layer._hcu_c4_dp = False
    layer._hcu_prefill_logits_provider = provider or ''
    publish_compile_factor()
    from vllm.logger import init_logger

    init_logger('vllm.hcu.deepseek_v4_indexer').info_once(
        'HCU DeepSeek-V4 C4 indexer: Core FP8 on %s, prefill=%s, '
        'original cache/gather/top-k/Graph ownership; no AITER architecture spoofing',
        detected.architecture, provider or 'Core with bounded Torch fallback',
    )


def forward(layer, hidden_states, q_quant, k, weights):
    if getattr(layer, '_hcu_c4_dp', False):
        from hcu_adapter.features.dsa import deepseek_v4_dp_indexer

        return deepseek_v4_dp_indexer.forward(layer, hidden_states, q_quant, k, weights)
    import torch
    from vllm.utils.torch_utils import _encode_layer_name

    if op_disabled('vllm_sparse_indexer'):
        raise RuntimeError('DeepSeek-V4 C4 indexer was disabled; restart the process')
    if (
        k is not None or not isinstance(q_quant, torch.Tensor)
        or q_quant.ndim != 3 or q_quant.shape[1:] != (64, 128)
        or q_quant.dtype != torch.float8_e4m3fn
        or weights.shape != q_quant.shape[:2] or weights.dtype != torch.float32
        or hidden_states.shape[0] != q_quant.shape[0]
    ):
        raise ValueError('DeepSeek-V4 C4 indexer requires source-owned K, FP8 Q and FP32 per-head weights')
    options = dict(skip_k_cache_insert=True, compress_ratio=4)
    provider = getattr(layer, '_hcu_prefill_logits_provider', '')
    if provider:
        options['prefill_logits_provider'] = provider
        operator = torch.ops.vllm.rocm_aiter_sparse_attn_indexer
    else:
        operator = torch.ops.vllm.hcu_dsv4_c4_tp_sparse_indexer
    return operator(
        hidden_states, _encode_layer_name(layer.k_cache.prefix),
        layer.k_cache.kv_cache, q_quant, None, weights,
        layer.quant_block_size, layer.scale_fmt, layer.topk_tokens, layer.head_dim,
        layer.max_model_len, layer.max_total_seq_len, layer.topk_indices_buffer,
        **options,
    )
