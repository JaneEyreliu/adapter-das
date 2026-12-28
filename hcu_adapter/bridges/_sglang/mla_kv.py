from functools import wraps
from types import FunctionType

from hcu_adapter.infra.glm53_launch import hcu_plugin_active

_INTERFACE = "sglang.kernels.ops.attention.flash_mla_interface"


def _bind_sparse(interface):
    from hcu_adapter.infra import registry
    from sgl_kernel.dsa_sparse_mla_triton import try_sparse

    original = interface.flash_mla_sparse_fwd
    if getattr(original, "_hcu_fixed_splits", False):
        return

    @wraps(original)
    def sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, *,
               use_legacy=True):
        result = try_sparse(q, kv, indices, sm_scale, d_v, attn_sink, topk_length,
                            use_legacy=use_legacy)
        if result is not None:
            return result
        return original(q, kv, indices, sm_scale, d_v, attn_sink, topk_length,
                        use_legacy=use_legacy)

    sparse._hcu_fixed_splits = True
    interface.flash_mla_sparse_fwd = sparse
    registry.register(
        "sglang_mla_sparse", sparse, target=f"{_INTERFACE}:flash_mla_sparse_fwd",
        mechanism=registry.MECH_REBIND,
        detail="SGLang sparse MLA with fixed Triton splits and native statistics",
    )


def install():
    import torch

    from hcu_adapter.infra import hcu_config, hcu_env, post_import, registry

    if torch.version.hip is None:
        return
    if hcu_env.resolve("HCU_PLATFORM_SEMANTICS")[0] != "cuda":
        return

    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    from sgl_kernel.flash_mla_fp8_emu import sparse_decode
    from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd

    registry.register(
        "sglang_mla_sparse", flash_mla_sparse_fwd,
        target="sgl_kernel.flash_mla_sparse:flash_mla_sparse_fwd",
        mechanism=registry.MECH_SEAM,
        detail="SGLang-only configured BF16 native sparse MLA with compatibility fallback",
    )

    registry.register(
        "sglang_mla_fp8", sparse_decode,
        target="sgl_kernel.flash_mla:flash_mla_with_kvcache[V32_NO_ROPE]",
        mechanism=registry.MECH_SEAM,
        detail="SGLang-only packed E4M3 sparse attention compatibility",
    )

    from sgl_kernel import dsa_sparse_mla_triton

    if (not hcu_plugin_active() and dsa_sparse_mla_triton._enabled()
            and hcu_config.load()["ops"].get("sglang_mla_sparse") is None):
        # The wheel compatibility bridge runs later during startup.
        post_import.on_module_loaded(_INTERFACE, _bind_sparse)

    original = MLATokenToKVPool._write_mla_kv_buffer
    if getattr(original, "_hcu_packed_mla", False):
        return

    adapted = FunctionType(
        original.__code__, dict(original.__globals__, _is_hip=False),
        original.__name__, original.__defaults__, original.__closure__,
    )
    adapted.__kwdefaults__ = original.__kwdefaults__

    @wraps(original)
    def write(pool, *args, **kwargs):
        if not pool.dsa_kv_cache_store_fp8:
            return original(pool, *args, **kwargs)
        return adapted(pool, *args, **kwargs)

    write._hcu_packed_mla = True
    MLATokenToKVPool._write_mla_kv_buffer = write
    registry.register(
        "platform_detect", write,
        target="sglang.srt.mem_cache.memory_pool:MLATokenToKVPool._write_mla_kv_buffer",
        mechanism=registry.MECH_REBIND,
        detail="packed DSA FP8 KV uses the upstream scaled-row writer",
    )
