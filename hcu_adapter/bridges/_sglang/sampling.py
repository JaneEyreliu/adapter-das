def top_k_renorm_probs(probs, top_k):
    # 替代档: sgl_kernel.sampling.top_k_renorm_prob；此桥复用上游 Triton。
    from sglang.kernels.ops.sampling.renorm_triton import top_k_renorm_probs_triton

    return top_k_renorm_probs_triton(probs, top_k)


def top_p_renorm_probs(probs, top_p):
    # 替代档: sgl_kernel.sampling.top_p_renorm_prob；此桥复用上游 Triton。
    from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

    return top_p_renorm_probs_triton(probs, top_p)


def install():
    import importlib
    import sys

    import flashinfer.sampling as sampling

    from hcu_adapter._base import Missing
    from hcu_adapter.infra import registry
    from ._publication import Binding, publish

    # Prepare every provider/consumer before touching host symbols or records.
    from hcu_adapter.kernels.sglang_tree_sampling_triton import (
        tree_speculative_sampling_target_only,
    )

    module = importlib.import_module("sglang.kernels.ops.speculative.sampling")
    original = module.tree_speculative_sampling_target_only
    dflash = importlib.import_module("sglang.srt.speculative.dflash_utils")
    grammar = _prepare_grammar_bitmask()
    bindings = [] if grammar is None else [grammar]

    renormalizers = (
        ("top_k_renorm_probs", top_k_renorm_probs),
        ("top_p_renorm_probs", top_p_renorm_probs),
    )
    originals = {name: getattr(sampling, name) for name, _ in renormalizers}
    for name, implementation in renormalizers:
        bindings.append(Binding.prepare(sampling, name, implementation))
    for name, loaded in list(sys.modules.items()):
        if name.startswith("sglang.") and loaded is not None:
            if vars(loaded).get("tree_speculative_sampling_target_only") is original:
                bindings.append(Binding.prepare(
                    loaded, "tree_speculative_sampling_target_only",
                    tree_speculative_sampling_target_only,
                ))
            for plural, implementation in renormalizers:
                for alias in (plural, plural[:-1]):
                    value = vars(loaded).get(alias)
                    if value is originals[plural] or (
                        type(value) is Missing
                        and value._lib == "flashinfer"
                        and value._name == f"flashinfer.sampling.{plural}"
                    ):
                        bindings.append(Binding.prepare(loaded, alias, implementation))
    dflash_sampler = getattr(dflash, "tree_speculative_sampling_target_only", None)
    if dflash_sampler is None and dflash.is_hip():
        bindings.append(Binding.prepare(
            dflash, "tree_speculative_sampling_target_only",
            tree_speculative_sampling_target_only,
        ))
    if (
        dflash_sampler is original
        or dflash_sampler is tree_speculative_sampling_target_only
        or (dflash_sampler is None and dflash.is_hip())
    ) and all(callable(getattr(dflash, name, None)) for name in (
        "top_k_renorm_prob", "top_p_renorm_prob",
    )):
        bindings.append(Binding.prepare(dflash, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True))

    def register():
        if grammar is not None:
            _register_grammar_bitmask(grammar.implementation)
        for name, implementation in renormalizers:
            registry.register(
                "sampling", implementation, f"flashinfer.sampling.{name}",
                registry.MECH_REBIND,
                detail="SGLang native HIP Triton renormalization through CUDA import face",
            )
        registry.register(
            "sglang_tree_sampling", tree_speculative_sampling_target_only,
            "sglang.kernels.ops.speculative.sampling.tree_speculative_sampling_target_only",
            registry.MECH_REBIND,
            detail="Target-only tree traversal and residual sampling without FlashInfer headers",
        )

    publish(bindings, register)


def install_grammar_bitmask():
    from ._publication import publish

    binding = _prepare_grammar_bitmask()
    if binding is not None:
        publish([binding], lambda: _register_grammar_bitmask(binding.implementation))


def _prepare_grammar_bitmask():
    import functools

    import torch

    if not getattr(torch.version, "hip", None):
        return

    # JIT 唯一实现：只约束原 kernel 的 launch 参数，保留计算体与别名。
    from sglang.kernels.ops.grammar.bitmask_ops import apply_token_bitmask_inplace_kernel

    from ._publication import Binding

    kernel = apply_token_bitmask_inplace_kernel
    original = kernel.run
    if getattr(original, "_hcu_grammar_launch", False):
        return

    @functools.wraps(original)
    def run(*args, **kwargs):
        if args and args[0].device.type == "cuda":
            properties = torch.cuda.get_device_properties(args[0].device)
            warp_size = getattr(properties, "warp_size", 64)
            kwargs["num_warps"] = min(kwargs.get("num_warps", 4), 1024 // warp_size)
        return original(*args, **kwargs)

    run._hcu_grammar_launch = True
    return Binding.prepare(kernel, "run", run)


def _register_grammar_bitmask(run):
    from hcu_adapter.infra import registry

    registry.register(
        "sampling", run,
        "sglang.kernels.ops.grammar.bitmask_ops.apply_token_bitmask_inplace_kernel.run",
        registry.MECH_REBIND,
        detail="Bound grammar Triton launch to 1024 threads using the hardware warp size",
    )
