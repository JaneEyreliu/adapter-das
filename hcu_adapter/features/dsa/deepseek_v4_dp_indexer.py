"""Private C4 scoring bindings and DP8-only workspace reduction."""

from threading import Lock
from types import FunctionType

from hcu_adapter.infra.kill_switch import op_disabled
from hcu_adapter.infra.native_namespace import bind_native

_registration_lock = Lock()
_FACTOR = 'VLLM_HCU_DSV4_C4_IMPLEMENTATION'
_OPERATOR = 'hcu_dsv4_c4_sparse_indexer'
_TP_OPERATOR = 'hcu_dsv4_c4_tp_sparse_indexer'
_registered_impl = {}
_HEAD_SCORES_BYTES = 32 * 1024 * 1024


class _C4Workspace:
    def __init__(self, manager):
        self.manager = manager

    def get_simultaneous(self, *requests):
        import torch

        reduced = []
        for shape, dtype in requests:
            if len(shape) == 3 and shape[0] == 64 and dtype == torch.float32:
                shape = shape[1:]
            reduced.append((shape, dtype))
        return self.manager.get_simultaneous(*reduced)

    def __getattr__(self, name):
        return getattr(self.manager, name)


def _c4_paged_logits(q_fp8, cache, weights, lengths, tables, metadata,
                     max_model_len, *, compress_ratio=1):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    if compress_ratio != 4 or cache.shape[1] <= 1:
        raise ValueError('The HCU C4 operator cannot execute a different cache layout')
    kernel = (core.rocm_fp8_paged_mqa_logits_triton if cache.shape[1] % 64 == 0
              else core.fp8_paged_mqa_logits_torch)
    return kernel(q_fp8, cache, weights, lengths, tables, max_model_len)


def _has_aiter_paged_mqa(core):
    from vllm._aiter_ops import rocm_aiter_ops

    if not (rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled()):
        return False
    try:
        return core.paged_mqa_logits_module() is not None
    except ModuleNotFoundError as error:
        # find_spec can raise if an optional AITER parent package is absent.
        if error.name in ('aiter', 'aiter.ops', 'aiter.ops.triton', 'aiter.ops.triton.attention'):
            return False
        raise


def _tp_paged_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                     schedule_metadata, max_model_len, *, compress_ratio=1):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    # Core's Torch fallback reads lengths on the host for single rows (including
    # flattened speculative batches), and assumes interleaved scales for pairs.
    if compress_ratio == 4 and (
        q_fp8.shape[1] == 2 or (q_fp8.shape[1] == 1 and not _has_aiter_paged_mqa(core))
    ):
        if kv_cache_fp8.shape[1] % 64:
            raise ValueError('C4 Triton decode requires 64-aligned pages')
        return core.rocm_fp8_paged_mqa_logits_triton(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len)
    return core.rocm_fp8_paged_mqa_logits(
        q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
        schedule_metadata, max_model_len, compress_ratio=compress_ratio)


def _bounded_prefill(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
    """Bound each FP32 [heads, rows, keys] temporary, not just reduced logits."""
    import torch
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_mqa_logits_torch

    key_count = kv[0].shape[0]
    row_bytes = max(1, q.shape[1] * key_count * 4)
    chunk = max(1, _HEAD_SCORES_BYTES // row_bytes)
    if q.shape[0] <= chunk:
        return fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)
    logits = torch.empty((q.shape[0], key_count), device=q.device, dtype=torch.float32)
    for start in range(0, q.shape[0], chunk):
        rows = slice(start, start + chunk)
        logits[rows].copy_(fp8_mqa_logits_torch(
            q[rows], kv, weights[rows], cu_seqlen_ks[rows], cu_seqlen_ke[rows],
        ))
    return logits


def _native_operator(*, tp=False):
    import inspect
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    original = inspect.unwrap(core.rocm_aiter_sparse_attn_indexer)
    from hcu_adapter.features.dsa.sparse_indexer_abi import require_indexer_abi, require_prefill_abi

    require_indexer_abi(original)
    require_prefill_abi(core.rocm_fp8_mqa_logits)
    required = {'rocm_fp8_mqa_logits', 'rocm_fp8_paged_mqa_logits'}
    if not tp:
        required.add('current_workspace_manager')
    if not isinstance(original, FunctionType) or not required <= set(original.__code__.co_names):
        raise RuntimeError('Core sparse indexer no longer exposes the inspected C4 call sites')
    bindings = {
        'rocm_fp8_paged_mqa_logits': _tp_paged_logits if tp else _c4_paged_logits,
        'rocm_fp8_mqa_logits': bind_native(core.rocm_fp8_mqa_logits, {
            'fp8_mqa_logits_torch': _bounded_prefill,
        }),
    }
    if not tp:
        bindings['current_workspace_manager'] = lambda: _C4Workspace(core.current_workspace_manager())
    implementation = bind_native(original, bindings)
    return eager_break_during_capture(implementation)


def implementation_identity():
    import hashlib
    import inspect
    from pathlib import Path
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name('deepseek_v4_indexer.py').read_bytes())
    digest.update(Path(__file__).with_name('sparse_indexer_abi.py').read_bytes())
    digest.update((Path(__file__).parents[2] / 'kernels' / 'vllm_prefill_mqa_lightop.py').read_bytes())
    digest.update(Path(inspect.getfile(rocm_aiter_mla_sparse)).read_bytes())
    return digest.hexdigest()


def publish_compile_factor():
    from vllm import envs

    with _registration_lock:
        if envs.environment_variables.get(_FACTOR) not in (None, implementation_identity):
            raise RuntimeError('DeepSeek-V4 C4 compile factor has a foreign owner')
        envs.environment_variables[_FACTOR] = implementation_identity


def ensure_native_operator(*, tp=False):
    import torch

    operator = _TP_OPERATOR if tp else _OPERATOR
    with _registration_lock:
        if hasattr(torch.ops.vllm, operator):
            if operator not in _registered_impl:
                raise RuntimeError('The HCU C4 operator has a foreign owner')
            return
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import direct_register_custom_op
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_aiter_sparse_attn_indexer_fake,
        )

        implementation = _native_operator(tp=tp)
        direct_register_custom_op(
            op_name=operator,
            op_func=implementation,
            mutates_args=['topk_indices_buffer', 'candidate_blocks'],
            fake_impl=rocm_aiter_sparse_attn_indexer_fake,
            dispatch_key=current_platform.dispatch_key,
        )
        _registered_impl[operator] = implementation


def matches(config):
    model = config.model_config.hf_config
    if not (
        not op_disabled('vllm_sparse_indexer')
        and getattr(model, 'model_type', None) == 'deepseek_v4'
        and getattr(model, 'hidden_size', None) == 4096
        and getattr(model, 'index_n_heads', None) == 64
        and getattr(model, 'index_head_dim', None) == 128
        and getattr(model, 'index_topk', None) == 512
    ):
        return False
    parallel = getattr(config, 'parallel_config', None)
    cache = getattr(config, 'cache_config', None)
    if not (
        getattr(parallel, 'tensor_parallel_size', None) == 1
        and getattr(parallel, 'data_parallel_size', None) == 8
        and getattr(parallel, 'enable_expert_parallel', False)
        and getattr(parallel, 'prefill_context_parallel_size', None) == 1
        and getattr(parallel, 'decode_context_parallel_size', None) == 1
        and getattr(cache, 'cache_dtype', None) == 'fp8_ds_mla'
    ):
        return False
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    if not detected.detected:
        return False
    if detected.architecture == 'gfx938':
        return True

    # BW1000 uses the same Core FP8 C4 layout for the Flash SlimQuant
    # checkpoint. Keep this admission independent of the TP8 provider.
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    return (
        detected.architecture == 'gfx936'
        and getattr(config.model_config, 'quantization', None) == 'hcu_dsv4_slimquant_w4a8'
        and getattr(parallel, 'pipeline_parallel_size', None) == 1
        and getattr(model, 'n_routed_experts', None) == 256
        and getattr(model, 'num_experts_per_tok', None) == 6
        and getattr(model, 'moe_intermediate_size', None) == 2048
        and vllm_custom_ops_allowed()
    )


def prepare(layer, config):
    if (
        not matches(config)
        or layer.compress_ratio != 4 or layer.use_fp4_cache
        or not layer.skip_k_cache_insert or layer.head_dim != 128
        or layer.topk_tokens != 512 or layer.quant_block_size != 128
        or layer.scale_fmt != 'ue8m0' or layer.candidate_blocks is not None
        or layer.candidate_block_size or layer.candidate_write
    ):
        raise ValueError('DeepSeek-V4 C4 requires source-owned FP8 K, TP1/DP8/EP, PCP1/DCP1 and no candidates')
    ensure_native_operator()
    publish_compile_factor()


def forward(layer, hidden_states, q_quant, k, weights):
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
        raise ValueError('DeepSeek-V4 C4 requires source-owned K, FP8 Q and FP32 per-head weights')
    return torch.ops.vllm.hcu_dsv4_c4_sparse_indexer(
        hidden_states, _encode_layer_name(layer.k_cache.prefix),
        layer.k_cache.kv_cache, q_quant, None, weights,
        layer.quant_block_size, layer.scale_fmt, layer.topk_tokens, layer.head_dim,
        layer.max_model_len, layer.max_total_seq_len, layer.topk_indices_buffer,
        skip_k_cache_insert=True, compress_ratio=4,
    )
