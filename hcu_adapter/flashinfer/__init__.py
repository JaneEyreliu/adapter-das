# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""`flashinfer` (NVIDIA attention/decoding library) adapter for HCU.

sglang imports flashinfer eagerly behind `is_flashinfer_available()` checks in
several attention backends and norm/sampling ops, and the unified fused-op
layer references `sgl_kernel.flash_infer`-style helpers. On HCU flashinfer
cannot be installed (CUDA arch neurons), so this adapter satisfies imports
with loud lazy stubs. Attention on HCU runs the in-tree attention backends
(fa3/triton); flashinfer-backed attention paths fail with a clear message
naming the missing kernel entry.

Per-subtask #229/#234 findings, the main import surfaces covered:
    flashinfer.norm (rmsnorm), flashinfer.cascade.merge_state,
    flashinfer (top_k_top_p_sampling_from_probs, decode/prefill wrappers)

§0.5 is_cuda 路线追加（2026-10-12, bw7）：is_cuda 语义让上游走进 CUDA 分支
的 flashinfer 特性探测，探测必须回答"没有"而不是"有但坏"：
    - flashinfer.comm.mnnvl          -> deny（上游两处 except ImportError
                                        兜底，回默认 process group）
    - comm.allreduce_fusion 族       -> ABSENT（上游 hasattr 探测失败走
                                        standard-allreduce 回退 + unavailable
                                        旗标，与 HCU 自家 AR 路线一致）
    - flashinfer.gdn_prefill/gdn_decode/gdn_kernels
                                     -> deny（上游 _get_flashinfer_gdn_kernels
                                        except ImportError 兜底答 available=
                                        False → flashinfer_gdn_prefill_default
                                        回 None → GDN prefill 回 triton；
                                        2026-10-13：Qwen3.5-27B e2e 首验暴露，
                                        此前响亮 stub 让 loader 内 except 只接
                                        ImportError 不接 NotImplementedError，
                                        未皂数）
"""

import sys

from hcu_adapter._base import ABSENT, LibStubFinder, is_registered
from hcu_adapter.flashinfer.sampling import (
    top_k_renorm_probs,
    top_p_renorm_probs,
)


def rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
    # Importing sgl_kernel registers this shadow package. Resolve its kernel
    # at call time so importing the shadow first does not recurse into a
    # partially initialized module. Registration itself stays at startup.
    from sgl_kernel.layernorm import rmsnorm as _sgl_rmsnorm

    return _sgl_rmsnorm(input, weight, eps=eps, out=out, enable_pdl=enable_pdl)


def fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
    from sgl_kernel.layernorm import fused_add_rmsnorm as _sgl_fused_add_rmsnorm

    return _sgl_fused_add_rmsnorm(
        input, residual, weight, eps=eps, enable_pdl=enable_pdl
    )


class _FlashInferFinder(LibStubFinder):
    def __init__(self):
        super().__init__(
            "flashinfer",
            allowlist={
                # raise AttributeError so `from flashinfer import sampling`
                # falls through to importing submodule `flashinfer.sampling`
                # instead of binding a Missing handle.
                "flashinfer": {
                    "sampling": ABSENT,
                },
                "flashinfer.sampling": {
                    "top_p_renorm_probs": top_p_renorm_probs,
                    "top_k_renorm_probs": top_k_renorm_probs,
                },
                "flashinfer.norm": {
                    "rmsnorm": rmsnorm,
                    "fused_add_rmsnorm": fused_add_rmsnorm,
                },
                "flashinfer.rope": {
                    "apply_rope_with_cos_sin_cache_inplace": ABSENT,
                },
                "flashinfer.comm": {
                    "allreduce_fusion": ABSENT,
                    "create_allreduce_fusion_workspace": ABSENT,
                },
                # raise AttributeError on getattr so `from flashinfer.decode
                # import X` falls back to a submodule import, which the deny
                # entry below then refuses -> from-import raises ImportError
                # (caught by flashinfer_backend.py:2516 -> GQA heuristic).
                # Either half alone fails: plain-missing binds a Missing
                # handle (loud NotImplementedError leaks through the
                # caller's except), ABSENT-without-deny stubs X as a
                # submodule ("module object is not callable").
                "flashinfer.decode": {
                    "_grouped_size_compiled_for_decode_kernels": ABSENT,
                },
            },
            deny=(
                "flashinfer.comm.mnnvl",
                "flashinfer.gdn_prefill",
                "flashinfer.gdn_decode",
                "flashinfer.gdn_kernels",
                "flashinfer.decode._grouped_size_compiled_for_decode_kernels",
                "flashinfer.rope.apply_rope_with_cos_sin_cache_inplace",
            ),
        )


def register() -> None:
    if not is_registered(_FlashInferFinder, "flashinfer"):
        sys.meta_path.insert(0, _FlashInferFinder())

    try:
        from hcu_adapter.infra import registry as _reg

        _reg.register(
            "rms_norm",
            rmsnorm,
            target="flashinfer.norm:rmsnorm",
            mechanism=_reg.MECH_SEAM,
            detail="sgl_kernel.layernorm rmsnorm compatibility",
        )
        _reg.register(
            "rms_norm",
            fused_add_rmsnorm,
            target="flashinfer.norm:fused_add_rmsnorm",
            mechanism=_reg.MECH_SEAM,
            detail="sgl_kernel.layernorm fused add+rmsnorm compatibility",
        )
    except Exception:
        pass

    # sampler face: sglang's is_cuda branch imports from flashinfer.sampling;
    # bind to the same torch-reference kernels sgl_kernel exports (§0.5).
    try:
        from sgl_kernel.sampling import (
            min_p_sampling_from_probs,
            softmax,
            top_k_top_p_sampling_from_probs,
        )

        _f = next(
            f
            for f in sys.meta_path
            if isinstance(f, _FlashInferFinder)
        )
        _f.allowlist.setdefault("flashinfer.sampling", {}).update(
            {
                "min_p_sampling_from_probs": min_p_sampling_from_probs,
                "softmax": softmax,
                "top_p_renorm_probs": top_p_renorm_probs,
                "top_k_renorm_probs": top_k_renorm_probs,
                "top_k_top_p_sampling_from_probs": top_k_top_p_sampling_from_probs,
            }
        )
        try:
            from hcu_adapter.infra import registry as _reg

            _reg.register(
                "sampling",
                min_p_sampling_from_probs,
                target="flashinfer.sampling:min_p/topk_topp",
                mechanism=_reg.MECH_SEAM,
                detail="torch reference tier; sglang sampler face",
            )
            _reg.register(
                "sampling",
                softmax,
                target="flashinfer.sampling:softmax",
                mechanism=_reg.MECH_SEAM,
                detail="triton port (online 2-pass row softmax with per-row"
                " temperature); dspark verify SoftmaxTemp hot path",
            )
        except Exception:
            pass
    except Exception:
        pass
