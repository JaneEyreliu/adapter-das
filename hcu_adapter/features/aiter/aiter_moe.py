# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DTK aiter fused-MoE bridge (recipe ported from the das fork's
``fused_experts_impl_aiter`` hook in moe_runner/triton_utils/fused_moe.py).

What it does
------------
When the stock triton MoE runner would call ``fused_experts`` for a
w8a8 (fp8 or int8) bf16-activation MoE layer, this bridge first tries the
DTK aiter ``aiter_moe`` kernel:

  * blockwise quant (``block_shape=[128,128]``) -> ASM solution, keyed by
    the tuned_fmoe_asm_w8a8_group.csv rows;
  * channelwise quant (``block_shape=None``) -> moe_c solution, keyed by
    the moe_c_configs JSONs.

Only the ASM and moe_c solutions are admitted by this bridge. Newer DTK
wheels can return success with an untuned Triton default, so the status
alone does not establish a supported solution. Missing or other solutions
fall back to the stock triton kernel and log the miss once per shape.
Once a weight is shuffled in place, a later request for its original
layout is an error, even if the token count changes.

Validation (validation-host-18, BW200/gfx938, dtk26041 image 20261010):
  E=256 / inter=512 / K=4096 / topk=8, fp8_w8a8 blockwise, solution=asm
  need_shuffle=False -> rel 0.043 (bf16 in, dynamic act quant inside
  kernel) and rel 0.024 (pre-quantized fp8 + per-token-group a1_scale)
  against a dequantized bf16 reference.
GLM-5.3-Flash MoE shapes (E=288 inter-per-rank 256; E=36 inter 2048 for
EP8) are absent from both tuned tables -> they ride the triton fallback
until Hygon ships csv rows (or a local tuning pass fills them).

Knob: HCU_FUSED_MOE_IMPL = auto | aiter | triton (auto default).
"""

from __future__ import annotations

import logging
import os

import torch

LOG = logging.getLogger("hcu.adapter")

_MODE_TRITON = ("triton", "torch", "off", "0")
_MODE_AITER_ONLY = ("aiter",)

# (E, N1, N2, K, top_k, block_size) keys already logged as "no aiter
# config" -- keep the serve log at one line per shape.
_miss_log_once: set = set()
_hit_log: set = set()

# True means converted in place. False pins raw storage read by a graph.
_SHUF_FLAG = "_hcu_aiter_moe_c_shuffled"


def _mode() -> str:
    from hcu_adapter.infra import hcu_env

    v, _src = hcu_env.resolve("HCU_FUSED_MOE_IMPL")
    return (v or "auto").strip().lower()


def _dbg(reason: str):
    if os.environ.get("HCU_AITER_MOE_DEBUG", ""):
        LOG.warning("HCU aiter moe debug: %s", reason)


def _activation_str(activation) -> str:
    """stock MoeRunnerConfig.activation may be int / str / enum."""
    if isinstance(activation, bool):
        return "silu"
    if isinstance(activation, int):
        return {0: "silu", 1: "gelu", 2: "situ"}.get(activation, "silu")
    s = str(activation).split(".")[-1].lower()
    if "gelu" in s:
        return "gelu"
    if "situ" in s:
        return "situ"
    return "silu"


def _is_shuffled(w: torch.Tensor) -> bool:
    return (
        getattr(w, _SHUF_FLAG, None) is True
        or getattr(w, "is_shuffled", False) is True
    )


def _pin_raw_for_capture(w: torch.Tensor) -> bool:
    # A graph recorded against raw storage must keep seeing raw bytes on
    # replay, even if a later eager call selects another solution.
    if getattr(w, _SHUF_FLAG, None) is False:
        return True
    if w.is_cuda and torch.cuda.is_current_stream_capturing():
        try:
            setattr(w, _SHUF_FLAG, False)
        except (AttributeError, TypeError, RuntimeError):
            pass  # Unmarkable weights always use a temporary.
        return True
    return False


@torch.no_grad()
def _shuffled(w: torch.Tensor) -> torch.Tensor:
    if _is_shuffled(w):
        return w
    from aiter.ops.shuffle import moe_layout_shuffle_gemm2

    out = moe_layout_shuffle_gemm2(w.contiguous()).view(w.shape)
    if not w.is_contiguous() or _pin_raw_for_capture(w):
        return out
    # Establish that the marker sticks before changing any weight bytes.
    try:
        setattr(w, _SHUF_FLAG, True)
    except (AttributeError, TypeError, RuntimeError):
        return out
    if getattr(w, _SHUF_FLAG, None) is not True:
        return out
    try:
        # Also permit inference weights passed outside their creation context.
        with torch.inference_mode():
            w.copy_(out)
    except Exception:
        delattr(w, _SHUF_FLAG)
        raise
    del out
    return w


def try_aiter_fused_moe(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_output,
    moe_runner_config,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    w1_scale,
    w2_scale,
    a1_scale,
    block_shape,
    b1=None,
    b2=None,
):
    """Run the DTK aiter fused-MoE for this call, or return None to fall
    back to the stock triton kernel."""

    def _require_raw():
        # Selection varies with M. Never pass converted weights to Triton
        # or to an AITER solution that expects the checkpoint layout.
        for weight in (w1, w2):
            if not (use_fp8_w8a8 or use_int8_w8a8) and getattr(
                weight, _SHUF_FLAG, None
            ) is not True:
                continue  # Other quantization schemes own their layout flags.
            if _is_shuffled(weight):
                raise RuntimeError(
                    "fused_moe: cannot use raw layout with shuffled weights"
                )
            _pin_raw_for_capture(weight)

    mode = _mode()
    explicit_aiter = mode in _MODE_AITER_ONLY
    if mode in _MODE_TRITON:
        _require_raw()
        _dbg(f"mode={mode}")
        return None

    def _refuse(reason):
        # governance 3b-8 (2026-11-19): in AUTO, shape/coverage guards are
        # deterministic selection (config-table facts) and may pass through
        # to the stock path; an EXPLICIT aiter request that cannot be
        # honored for this call is a hard error -- no descent.
        if explicit_aiter:
            raise RuntimeError(
                f"fused_moe: explicit tier 'aiter' refused this call ({reason}); "
                "runtime fallback is forbidden (governance 3b-8) -- fix "
                "the config/wheel or select another tier")
        _require_raw()
        _dbg(reason)

    if (
        hidden_states.dtype != torch.bfloat16
        or not (use_fp8_w8a8 or use_int8_w8a8)
        or b1 is not None
        or b2 is not None
        or w1.dim() != 3
        or getattr(moe_runner_config, "no_combine", False)
    ):
        return _refuse(
            f"guard dtype={hidden_states.dtype} fp8={use_fp8_w8a8} "
            f"i8={use_int8_w8a8} b1={b1 is not None} b2={b2 is not None} "
            f"dim={w1.dim()} no_combine="
            f"{getattr(moe_runner_config, 'no_combine', False)}")
    # v1 contract (validated): kernel quantizes activations itself
    if a1_scale is not None:
        return _refuse("a1_scale set (pre-quant path unsupported)")

    try:
        from aiter.moe import MoeQuantType, aiter_moe, get_aiter_moe_config
    except ImportError:
        return _refuse("aiter not importable")

    if use_fp8_w8a8:
        quant_type = getattr(MoeQuantType, "FP8_W8A8", None)
    else:
        quant_type = getattr(MoeQuantType, "W8A8", None)
    if quant_type is None:
        _require_raw()
        _dbg("quant enum missing")
        return None

    M, K = hidden_states.shape
    E, N1, _ = w1.shape
    N2 = w2.shape[1]
    topk_weights, topk_ids, _ = topk_output
    top_k = topk_ids.shape[-1]
    block_size = 0 if not block_shape else int(block_shape[1])
    activation = _activation_str(getattr(moe_runner_config, "activation", "silu"))

    # governance 3b-8: a config-lookup exception is a bug, not a
    # selection outcome -- it propagates in every mode.
    status, cfg = get_aiter_moe_config(
        M=M, E=E, N1=N1, N2=N2, K=K, top_k=top_k,
        block_size=block_size, dtype=hidden_states.dtype,
        quant_type=quant_type, activation=activation,
    )
    # DTK can report success for its untuned Triton fallback. Keep the
    # bridge's validated ASM/moe_c contract; all other solutions stay on
    # the original SGLang path, including in explicit aiter mode.
    solution = getattr(cfg, "solution_type", None)
    if not status or solution not in ("asm", "moe_c"):
        _require_raw()
        key = (E, N1, N2, K, top_k, block_size)
        if key not in _miss_log_once:
            _miss_log_once.add(key)
            LOG.warning(
                "HCU aiter moe: no validated ASM/moe_c config for "
                "E=%d N1=%d N2=%d K=%d topk=%d block=%d sol=%s "
                "-> stock triton kernel (log-once)", *key, solution
            )
        if explicit_aiter:
            raise RuntimeError(
                "fused_moe: explicit tier 'aiter' has no validated config "
                f"for E={E} N1={N1} N2={N2} K={K} topk={top_k} "
                f"block={block_size} (solution={solution}); "
                "runtime fallback is forbidden (governance 3b-8) -- tune "
                "the config or select another tier"
            )
        return None

    if getattr(cfg, "need_shuffle", False):
        aw1 = _shuffled(w1)
        aw2 = _shuffled(w2)
    else:
        _require_raw()
        aw1, aw2 = w1, w2

    routed = getattr(moe_runner_config, "routed_scaling_factor", None)
    gemm1_limit = getattr(moe_runner_config, "swiglu_limit", None)
    if gemm1_limit is None:
        gemm1_limit = getattr(moe_runner_config, "gemm1_clamp_limit", None)
    if len(_hit_log) < 3:
        _hit_log.add((E, N1, N2, K, top_k, block_size))
        LOG.info(
            "HCU aiter moe: kernel ENGAGED E=%d N1=%d N2=%d K=%d topk=%d "
            "block=%d sol=%s limit=%s", E, N1, N2, K, top_k, block_size,
            getattr(cfg, "solution_type", "?"), gemm1_limit)
    output = aiter_moe(
        hidden_states,
        aw1,
        aw2,
        topk_weights.to(torch.float32),
        topk_ids.to(torch.int32),
        cfg,
        bool(getattr(moe_runner_config, "inplace", False)),
        activation,
        w1_scale,
        w2_scale,
        None,
        None,
        None,  # a1_scale: dynamic act quant inside the kernel
        None,
        block_shape,
        E,
        None,
        float(routed) if routed is not None else 1.0,
        output_dtype=hidden_states.dtype,
        gemm1_alpha=getattr(moe_runner_config, "gemm1_alpha", None),
        gemm1_limit=gemm1_limit,
    )
    if bool(getattr(moe_runner_config, "inplace", False)):
        return hidden_states
    if output is None:
        raise RuntimeError("fused_moe: aiter_moe returned no output")
    return output


def install():
    """Wrap stock ``fused_experts`` (triton MoE runner core entry)."""
    if _mode() in _MODE_TRITON:
        LOG.info("HCU aiter moe bridge: off (HCU_FUSED_MOE_IMPL=%s)", _mode())
        return

    mod_name = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
    pkg_name = "sglang.srt.layers.moe.moe_runner.triton_utils"
    try:
        import importlib

        fm = importlib.import_module(mod_name)
    except ImportError:
        LOG.info("HCU aiter moe bridge: %s not importable -> skip", mod_name)
        return

    orig = getattr(fm, "fused_experts", None)
    if orig is None or getattr(orig, "_hcu_aiter_moe", False):
        return

    def fused_experts_hcu(
        hidden_states, w1, w2, topk_output, moe_runner_config, **kwargs
    ):
        # governance 3b-8 (2026-11-19): NO blanket exception descent. A
        # None return is the auto mode's deterministic per-shape selection
        # (config-table facts) and passes to the stock path; an exception
        # from a tier that was selected for this call propagates as-is --
        # "never take the server down for a vendor-kernel experiment" was
        # exactly how perf regressions became untraceable.
        out = try_aiter_fused_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_output=topk_output,
            moe_runner_config=moe_runner_config,
            use_fp8_w8a8=kwargs.get("use_fp8_w8a8", False),
            use_int8_w8a8=kwargs.get("use_int8_w8a8", False),
            w1_scale=kwargs.get("w1_scale"),
            w2_scale=kwargs.get("w2_scale"),
            a1_scale=kwargs.get("a1_scale"),
            block_shape=kwargs.get("block_shape"),
            b1=kwargs.get("b1"),
            b2=kwargs.get("b2"),
        )
        if out is not None:
            return out
        return orig(hidden_states, w1, w2, topk_output, moe_runner_config, **kwargs)

    fused_experts_hcu._hcu_aiter_moe = True
    fm.fused_experts = fused_experts_hcu
    # the triton_utils package re-exports fused_experts at import time --
    # rebind that copy too so from-imports pick the wrapper up.
    try:
        import importlib

        pkg = importlib.import_module(pkg_name)
        if getattr(pkg, "fused_experts", None) is orig:
            pkg.fused_experts = fused_experts_hcu
    except Exception:
        LOG.debug("Could not rebind the fused_experts package export", exc_info=True)
    LOG.info("HCU aiter moe bridge: fused_experts wrapped (mode=%s)", _mode())
