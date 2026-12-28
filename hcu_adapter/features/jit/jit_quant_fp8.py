# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""JIT per_token_group_quant.{cuh} HIP fp8 portability patch.

Compiler-input transformation: _apply operates only on private adapter staging
assets via jit_sources. install() delegates to that complete bundle pipeline;
no community source or module origin is rewritten.


The quant kernel's fp8 `WeightTrait` references CUDA-only traits
(`DTypeTrait<fp8_e4m3_t>::kFloatMax` — that specialization is compiled
out under USE_ROCM in type.cuh, where HIP aliases fp8 to raw uint8
storage). The DTK HIP runtime *does* carry the full conversion family
(`__hip_cvt_float2_to_fp8x2` with `__HIP_E4M3` OCP interpretation), so
the patch re-points the fp8 clamp constant at the literal 448.0f and the
packed convert at the DTK API. Bit-parity note: SATFINITE + pre-clamp
matches the CUDA trait comment in-place (non-finite -> 448/-448 codes).
"""

import logging
import pathlib

LOG = logging.getLogger("hcu.adapter")

# E4M3 max as a literal (the trait member does not exist under USE_ROCM)
_NEEDLE_MAX = "static constexpr float kMaxValue = DTypeTrait<fp8_e4m3_t>::kFloatMax;"
_REPL_MAX = "static constexpr float kMaxValue = 448.0f;  // HCU: literal (HIP trait is compiled out); OCP e4m3 fn semantics"

_NEEDLE_QUANT = (
    "  SGL_DEVICE static packed2_t quant(const float2 v) {\n"
    "    return packed2_t{float2{fminf(v.x, kMaxValue), fminf(v.y, kMaxValue)}};\n"
    "  }"
)
_REPL_QUANT = (
    "  SGL_DEVICE static packed2_t quant(const float2 v) {\n"
    "    // HCU: HIP fp8 is storage-typed (uint16 packed codes); use the\n"
    "    // DTK conversion family with OCP e4m3 interpretation (== CUDA\n"
    "    // e4m3_fn). Pre-clamp keeps the SATFINITE comment above true.\n"
    "    float2 c = float2{fminf(v.x, kMaxValue), fminf(v.y, kMaxValue)};\n"
    "    return (packed2_t)__hip_cvt_float2_to_fp8x2(c, __HIP_SATFINITE, __HIP_E4M3);\n"
    "  }"
)

_PATCHES = (
    ("gemm/per_token_group_quant.cuh", _NEEDLE_MAX, _REPL_MAX),
    ("gemm/per_token_group_quant.cuh", _NEEDLE_QUANT, _REPL_QUANT),
)

# Under HIP fp8_e4m3_t is uint8 storage, so the community static_cast would
# truncate a numeric value into a byte instead of encoding an OCP FP8 value.
# Apply to both the CTA and warp kernels in the private compiler-input bundle.
_NEEDLE_TOKEN_CVT = (
    "output_vec[j] = static_cast<fp8_e4m3_t>("
    "math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));"
)
_REPL_TOKEN_CVT = (
    "output_vec[j] = __hip_cvt_float_to_fp8("
    "math::max(math::min(value, 448.0f), -448.0f), "
    "__HIP_SATFINITE, __HIP_E4M3);"
)
_PATCHES += (("gemm/per_token_quant_fp8.cuh", _NEEDLE_TOKEN_CVT, _REPL_TOKEN_CVT),)
# This export writes OCP e4m3fn, not the architecture-default FNUZ format.
# Match its scale divisor to the explicit OCP conversion without changing the
# shared math constant used by other, independently validated kernel families.
_NEEDLE_TOKEN_SCALE = " / math::FP8_E4M3_MAX"
_REPL_TOKEN_SCALE = " / 448.0f"
_PATCHES += (("gemm/per_token_quant_fp8.cuh", _NEEDLE_TOKEN_SCALE, _REPL_TOKEN_SCALE),)
_NEEDLE_TOKEN_INCLUDE = "#include <sgl_kernel/tensor.h>"
_REPL_TOKEN_INCLUDE = "#include <hip/hip_runtime.h>\n#include <hip/hip_fp8.h>\n" + _NEEDLE_TOKEN_INCLUDE
_PATCHES += (("gemm/per_token_quant_fp8.cuh", _NEEDLE_TOKEN_INCLUDE, _REPL_TOKEN_INCLUDE),)

# The per-tensor kernel only needs atomic::max. Its shared atomic header also
# declares unused CUDA PTX event helpers, which HIP rejects even without calls.
# Keep the existing HIP CAS maximum, local to this compiler input only.
_TENSOR_ATOMIC = """#include <sgl_kernel/utils.cuh>
namespace sglang::device::atomic {
SGL_DEVICE float max(float* addr, float value) {
  int* bits = reinterpret_cast<int*>(addr);
  int old = *bits, assumed;
  do {
    assumed = old;
    old = atomicCAS(bits, assumed, __float_as_int(fmaxf(value, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}
}
"""
_PATCHES += (
    ("gemm/per_tensor_quant_fp8.cuh", _NEEDLE_TOKEN_INCLUDE, _REPL_TOKEN_INCLUDE),
    ("gemm/per_tensor_quant_fp8.cuh", "#include <sgl_kernel/atomic.cuh>", _TENSOR_ATOMIC),
)

# anchor-baseline(③): per-tensor fp8 cast — v0.5.22..v1.0.0: fp8_e4m3_clip()
# clamps first and the cast sees `value`; v1.0.1: the helper is gone and the cast
# argument is fminf(value, math::FP8_E4M3_MAX) ("the fp8 cast saturates; the min
# only maps NaN to +448"). Each arm hands the DTK conversion the argument its
# tree hands the CUDA cast, so the NaN mapping stays upstream's; the needle the
# file carries is the discriminator. One arm must apply. The cast arm's constant
# is already the literal; every other community FP8_E4M3_MAX in this input is
# rewritten as before.
_TENSOR_FILE = "gemm/per_tensor_quant_fp8.cuh"
_TENSOR_CASTS = (
    ("static_cast<DST_DTYPE>(value)",
     "__hip_cvt_float_to_fp8(value, __HIP_SATFINITE, __HIP_E4M3)"),
    ("static_cast<DST_DTYPE>(fminf(value, math::FP8_E4M3_MAX))",
     "__hip_cvt_float_to_fp8(fminf(value, 448.0f), __HIP_SATFINITE, __HIP_E4M3)"),
)
_TENSOR_CONSTANT = ("math::FP8_E4M3_MAX", "448.0f")

# v0.5.22 added a second-generation kernel file whose fp8 store path calls
# the CUDA conversion family by its __nv spelling (per_token_group_quant_
# 8bit_v2.cuh:325/332 — gfx938 hipcc: unknown type name
# '__nv_fp8x2_storage_t'; undeclared __NV_SATFINITE/__NV_E4M3). DTK's
# amd_hip_fp8.h carries the identical-shape __hip family; the mapping is
# purely nominal (both SATFINITE + OCP e4m3).
_NEEDLE_V2_PACKED = "reinterpret_cast<__nv_fp8x2_storage_t*>(&output_buf)"
_REPL_V2_PACKED = "reinterpret_cast<__hip_fp8x2_storage_t*>(&output_buf)"
_NEEDLE_V2_CVT = "__nv_cvt_float2_to_fp8x2(outputx2, __NV_SATFINITE, __NV_E4M3)"
_REPL_V2_CVT = "__hip_cvt_float2_to_fp8x2(outputx2, __HIP_SATFINITE, __HIP_E4M3)"

# anchor-baseline(①): the v2 kernel's fp8 store — v0.5.22..v1.0.0: two __nv-spelled
# sites (the patches below); v1.0.1: upstream has its own USE_ROCM branch
# (fp8x2_storage_t = __hip_fp8x2_storage_t, cvt_f32x2_to_fp8x2_e4m3 with
# SATFINITE and E4M3 off the FNUZ arches) = upstream self-heal, both patches are
# skipped loudly.
_V2_SELF_HEAL = "cvt_f32x2_to_fp8x2_e4m3(outputx2)"

_PATCHES_V2 = (
    ("gemm/per_token_group_quant_8bit_v2.cuh", _NEEDLE_V2_PACKED, _REPL_V2_PACKED),
    ("gemm/per_token_group_quant_8bit_v2.cuh", _NEEDLE_V2_CVT, _REPL_V2_CVT),
)

# v0.5.23's quant rework added a bf16+fp8 fast path in run_packed16 that
# brace-constructs the packed fp8 pair straight from float2:
#   out[i] = Q2{scaled};
# Under USE_ROCM fp8x2_e4m3_t is raw uint16_t storage (utils.cuh) with no
# float2 constructor — gfx936 hipcc dies with "no viable conversion from
# 'const float2' to 'Q2'" the first time the v0.5.23 call sites instantiate
# the bf16/u8 family (group-quant bridge + fp8 quantized-linear chains,
# 2026-11-15 bw47 forensics). Route it through the same DTK SATFINITE
# conversion the generic branch already uses, but WITHOUT WeightTrait's
# +-448 pre-clamp: v0.5.23's bf16 semantics deliberately keep NaN observable
# (see the trait comment in-place); __HIP_SATFINITE saturates infinities and
# out-of-range finites on both stacks, so unclamped conversion is the
# bit-faithful equivalent of CUDA's Q2{scaled}.
_NEEDLE_BF16_FAST = "out[i] = Q2{scaled};"
_REPL_BF16_FAST = (
    "out[i] = (Q2)__hip_cvt_float2_to_fp8x2(scaled, __HIP_SATFINITE, __HIP_E4M3);"
    "  // HCU: raw-uint16 fp8x2 has no float2 ctor; unclamped SATFINITE == CUDA brace-init"
)

# The community DSV4 software converter saturates exp8 >= 15, collapsing
# the valid OCP top segment [256, 448] to 448. On verified gfx938, use
# DTK's OCP conversion branch, as already used by generic/v2 quantization.
# Keep other architectures (especially gfx942/FNUZ) on their original path.
# anchor-baseline(①): where the helpers' arch conditional lives — v0.5.22..v1.0.0:
# sgl_kernel/deepseek_v4/fp8_utils.cuh; v1.0.1: sgl_kernel/quantization/fp8.cuh
# (fp8_utils.cuh only forwards to it). Exactly one header carries the needle;
# none does = raise.
_NEEDLE_DSV4_CVT = "#elif defined(__gfx950__) || defined(__gfx1200__) || defined(__gfx1201__)"
_REPL_DSV4_CVT = _NEEDLE_DSV4_CVT + " || defined(__gfx938__)"
_DSV4_CVT_HEADERS = ("deepseek_v4/fp8_utils.cuh", "quantization/fp8.cuh")
_PATCHES_INCLUDE = tuple(
    (name, _NEEDLE_DSV4_CVT, _REPL_DSV4_CVT) for name in _DSV4_CVT_HEADERS
)

# HIP: __hip_bfloat162 has no __shfl_xor overload (reduce<double/bf162> in
# the quant kernel goes through warp.cuh) — route it through the uint16
# bit pattern and shuffle that.
_NEEDLE_SHFL = (
    "#else\n"
    "      value = Trait::reduce(value, __shfl_xor(value, mask, kStart));\n"
    "#endif"
)
_REPL_SHFL = (
    "#else\n"
    "      __hip_bfloat162 _v;\n"
    "      if constexpr (std::is_same_v<T, __hip_bfloat162>) {\n"
    "        unsigned int _b = *reinterpret_cast<unsigned int*>(&value);\n"
    "        _b = __shfl_xor(_b, mask, kStart);\n"
    "        _v = *reinterpret_cast<__hip_bfloat162*>(&_b);\n"
    "      } else {\n"
    "        _v = __shfl_xor(value, mask, kStart);\n"
    "      }\n"
    "      value = Trait::reduce(value, _v);\n"
    "#endif"
)

# same for the kFinish branch
_NEEDLE_SHFL2 = (
    "#else\n"
    "      value = Trait::reduce(value, __shfl_xor(value, mask, kFinish));\n"
    "#endif"
)
_REPL_SHFL2 = _REPL_SHFL.replace("mask, kStart", "mask, kFinish")

_PATCHES_WARP = (
    ("warp.cuh", _NEEDLE_SHFL, _REPL_SHFL),
    ("warp.cuh", _NEEDLE_SHFL2, _REPL_SHFL2),
)


def _apply(root, register):
    """Transform adapter-owned staging files; never pass a community root."""

    import hcu_adapter.infra.registry as _reg
    from hcu_adapter.infra.atomic_io import atomic_write

    csrc = root / "csrc"
    inc = root / "include" / "sgl_kernel"
    applied = 0
    registered = []  # needles applied now, keyed by the file they patch
    missing = []

    def read(path):
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def patch(base, rel, needle, repl, optional=False):
        """Apply one needle; False when this tree does not carry it."""
        nonlocal applied
        path = base / rel
        text = read(path)
        if repl in text:
            applied += 1  # already patched (spawn'd child / second install)
            return True
        if needle not in text:
            if not optional:
                missing.append(rel)
            return False
        atomic_write(path, text.replace(needle, repl))
        applied += 1
        registered.append((rel, needle))
        return True

    # _PATCHES_WARP and _PATCHES_INCLUDE rel paths are already relative to inc
    for rel, needle, repl in _PATCHES:
        patch(csrc, rel, needle, repl)

    v2 = read(csrc / _PATCHES_V2[0][0])
    if _V2_SELF_HEAL in v2:
        LOG.info(
            "jit_quant_fp8: v2 kernel fp8 store carries its own HIP branch "
            "upstream (self-healed); __nv -> __hip patch skipped"
        )
        for rel, needle, repl in _PATCHES_V2:
            if needle in read(csrc / rel):
                raise RuntimeError(
                    "jit_quant_fp8: upstream needles changed: " + rel
                )
    else:
        for rel, needle, repl in _PATCHES_V2:
            patch(csrc, rel, needle, repl)

    for rel, needle, repl in _PATCHES_WARP:
        patch(inc, rel, needle, repl)
    if not [True for rel, needle, repl in _PATCHES_INCLUDE
            if patch(inc, rel, needle, repl, optional=True)]:
        missing.append(_DSV4_CVT_HEADERS[0])
    # Cast arm first: the v1.0.1 arm's needle contains the constant.
    if not [True for needle, repl in _TENSOR_CASTS
            if patch(csrc, _TENSOR_FILE, needle, repl, optional=True)]:
        missing.append(_TENSOR_FILE)
    patch(csrc, _TENSOR_FILE, *_TENSOR_CONSTANT, optional=True)

    if missing:
        raise RuntimeError("jit_quant_fp8: upstream needles changed: " + ",".join(missing))

    # v0.5.23+ only: the bf16 packed fast-path store (see _NEEDLE_BF16_FAST).
    # Pre-v0.5.23 trees legitimately lack the path, so tolerate absence (one
    # transform bundle serves both lines) and register only when the patch is
    # actually live on this tree.
    _p_fast = csrc / "gemm/per_token_group_quant.cuh"
    _text_fast = _p_fast.read_text(encoding="utf-8")
    if _REPL_BF16_FAST in _text_fast:
        pass  # already applied (re-run over a patched staging copy)
    elif _NEEDLE_BF16_FAST in _text_fast:
        atomic_write(_p_fast, _text_fast.replace(_NEEDLE_BF16_FAST, _REPL_BF16_FAST))
        register(
            "per_token_quant",
            "gfx936-hipcc-fp8-cvt",
            target="text:sglang/kernels/jit/csrc/gemm/per_token_group_quant.cuh",
            mechanism=_reg.MECH_TEXT,
            detail=_NEEDLE_BF16_FAST,
        )
    else:
        LOG.info("jit_quant_fp8: bf16 packed fast path absent (pre-v0.5.23 cuh)")

    # TEXT_PATCH_ALLOWLIST keys are (op, exact needle); the registry gate
    # fingerprints a text patch by its detail, so each needle registers as its
    # own record (same op on the same file target is not a conflict). Only the
    # needles live on this tree are registered.
    for r, n in registered:
        register(
            "per_token_quant",
            "gfx936-hipcc-fp8-cvt",
            target=f"text:sglang/kernels/jit/{'csrc/' + r if r.startswith('gemm/') else 'include/sgl_kernel/' + r}",
            mechanism=_reg.MECH_TEXT,
            detail=n,
        )
    LOG.info(
        "HCU adapter: JIT per-token-group-quant fp8 patch installed "
        "(%d edits)", applied,
    )


def install():
    """Compatibility entry: prepare the complete immutable JIT input bundle."""
    from .jit_sources import install as install_inputs

    return install_inputs()
