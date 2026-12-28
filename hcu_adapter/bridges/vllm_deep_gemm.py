# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in DTK bridge for vLLM grouped FP8 MoE with logical FP32 scales."""

import importlib.machinery
import importlib.util
import logging
import sys

from hcu_adapter.infra import hcu_env as _env

log = logging.getLogger("hcu.adapter")

_CONTIG = "m_grouped_fp8_gemm_nt_contiguous"
_MASKED = "m_grouped_fp8_gemm_nt_masked"
_REQUIRED = (
    _CONTIG, _MASKED, "transform_sf_into_required_layout",
    "get_mk_alignment_for_contiguous_layout",
    "set_mk_alignment_for_contiguous_layout",
)


def _enabled() -> bool:
    return (
        _env.vllm_custom_ops_allowed()
        and _env.enabled("HCU_DEEPGEMM_BRIDGE")
        and _env.enabled("HCU_TRITON_MASKED_FP8")
        and _env.enabled("HCU_TRITON_CONTIG")
    )


def support_deep_gemm() -> bool:
    """Only a successfully installed, still active DTK alias can opt Core in."""
    shim = sys.modules.get("deep_gemm")
    return (
        _enabled()
        and getattr(shim, "_hcu_vllm_grouped", False)
        and shim.dtk_deepgemm is sys.modules.get("deepgemm")
        and all(callable(getattr(shim, name, None)) for name in _REQUIRED)
    )


def _logical_weight_scales(
    sf, mn, k, recipe, num_groups, is_sfa=False, disable_ue8m0_cast=True,
):
    """Core passes [experts, N/128, K/128]; Triton reads that layout as-is."""
    import torch

    if is_sfa or not disable_ue8m0_cast or tuple(recipe) != (1, 128, 128):
        raise NotImplementedError("Expected logical FP32 128x128 weight scales")
    if (
        mn % 128 or k % 128 or sf.dtype != torch.float32
        or sf.shape != (num_groups, mn // 128, k // 128)
    ):
        raise ValueError("Invalid grouped FP8 weight scale shape or dtype")
    return sf


def _grouped(block_gemm, native, pack_weight):
    def dispatch(a, b, d, *args, disable_ue8m0_cast=True, **kwargs):
        if not disable_ue8m0_cast:
            raise NotImplementedError("DTK DeepGEMM does not support UE8M0 casts")
        weight, scale = b
        if weight.dim() == 3:
            # Block quantization never needs DTK packing, even on gfx938.
            e, n, k = weight.shape
            if scale.shape == (e, n // 128, k // 128):
                return block_gemm(a, b, d, *args, **kwargs)
            x, x_scale = a
            if (
                not k or not n or x.shape[-1] != k or scale.numel() != e * n
                or x_scale.numel() != x.numel() // k
                or not callable(pack_weight) or not callable(native)
            ):
                raise NotImplementedError("Unsupported DTK channel recipe or packer")
            # .data writes bypass _version, and inference tensors have no
            # version counter. Only the owner can safely reuse packed weights.
            b = (pack_weight(weight.contiguous()), scale)
        elif weight.dim() != 7 or not callable(native):
            raise NotImplementedError("Expected native or packed DTK FP8 weights")
        return native(a, b, d, *args, **kwargs)

    return dispatch


def install() -> bool:
    """Register vLLM's grouped ABI without changing Core or a third-party wheel."""
    if not _enabled():
        return False
    if "deep_gemm" in sys.modules:
        return support_deep_gemm()
    try:
        if importlib.util.find_spec("deep_gemm") is not None:
            return False
        if "deepgemm" not in sys.modules and importlib.util.find_spec("deepgemm") is None:
            return False
        import deepgemm as dtk

        from ..features.deep_gemm import deep_gemm_contig_triton as alignment
        from ..features.deep_gemm import deep_gemm_dtk, deep_gemm_fp8_triton

        # Resolve all required entries before publishing the alias. The shared
        # installer otherwise treats Triton import failures as best-effort.
        contiguous = deep_gemm_fp8_triton.m_grouped_fp8_gemm_nt_contiguous
        masked = deep_gemm_fp8_triton.fp8_m_grouped_gemm_nt_masked
        if not all(map(callable, (
            contiguous, masked, alignment.get_mk_alignment_for_contiguous_layout,
            alignment.set_mk_alignment_for_contiguous_layout,
        ))):
            return False
        shim = deep_gemm_dtk.install()
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
        log.warning("Skipping optional DeepGEMM bridge: %s", exc)
        return False
    if shim is None or getattr(shim, "dtk_deepgemm", None) is not dtk:
        return False

    # Core's E8M0 oracle checks the dense fp8_gemm_nt symbol. The shared
    # SGLang dense fallback is not that ABI; never advertise it to vLLM.
    vars(shim).pop("fp8_gemm_nt", None)
    shim.transform_sf_into_required_layout = _logical_weight_scales
    shim.get_mn_major_tma_aligned_tensor = (
        shim.utils.layout.get_mn_major_tma_aligned_tensor
    )
    shim.m_grouped_fp8_gemm_nt_contiguous = _grouped(
        contiguous, getattr(dtk, _CONTIG, None),
        getattr(dtk, "pack_fp8_contiguous_weight", None),
    )
    # Core prefers the modern name, while the shared Triton shim exports the old one.
    shim.m_grouped_fp8_gemm_nt_masked = _grouped(
        masked, getattr(dtk, _MASKED, None),
        getattr(dtk, "pack_fp8_masked_weight", None),
    )
    shim.fp8_m_grouped_gemm_nt_masked = shim.m_grouped_fp8_gemm_nt_masked
    for module in (shim, shim.utils, shim.utils.layout):
        if module.__spec__ is None:
            module.__spec__ = importlib.machinery.ModuleSpec(
                module.__name__, loader=None, origin=shim.__file__,
            )
    shim._hcu_vllm_grouped = True
    return support_deep_gemm()
