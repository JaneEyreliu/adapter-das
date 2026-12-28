# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""The single-CTA moe_align is selected only where its kernel is compiled.

sglang v1.0.1 gave ``moe_align_block_size``
(srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py) a fast path:
when the routing tensor fits one thread block, ``moe_align_single_cta`` builds
``MoeAlignBlockSizeKernel<...>::run_single_cta``. The runner keys the choice on
``is_cuda()``, which the adapter's platform seam answers True on HCU (the
model layer runs CUDA semantics, governance §0.5), while the JIT compiles the
kernel with ``-DUSE_ROCM`` and the source keeps ``run_single_cta`` under
``#ifndef USE_ROCM``. The first MoE model of the L2 suite on v1.0.1
(Qwen3-30B-A3B, nightly 2026-12-20 run 50575608734) died at graph capture on
``no member named 'run_single_cta' in 'sglang::MoeAlignBlockSizeKernel<int>'``.
Upstream's own entry in kernels/ops/moe/moe_align.py guards the same choice
with ``torch.version.hip is None`` -- a truth the seam leaves alone -- and
takes the general kernel on ROCm; the runner imports the two functions by
value and bypasses that guard.

anchor-baseline(③): ``select_single_cta_threads`` in
``sglang.kernels.ops.moe.moe_align`` -- rebound right after the module loads,
before the runner imports the name, to answer None on a HIP build: what the
function already means by None, there is no single-CTA kernel for this
workload. v0.5.22..v1.0.0 have no such function and are left alone.
Discriminator = the selection and the entry are plain functions and the
kernel source compiles ``run_single_cta`` only without ``USE_ROCM``. A tree
that compiles it for ROCm as well is recognised and left alone (logged); one
whose functions are no longer plain raises. The runner module is watched too,
so a copy imported by value before the source was bound is replaced by the
bound selection.
"""
import logging
import sys
import types
from pathlib import Path

LOG = logging.getLogger("hcu.adapter")

_SOURCE = "sglang.kernels.ops.moe.moe_align"
_RUNNER = "sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size"
_NAME = "select_single_cta_threads"
_ENTRY = "moe_align_single_cta"
_TARGET = _SOURCE + ":" + _NAME
_MARKER = "_hcu_moe_align_single_cta"
_KERNEL = Path("jit") / "csrc" / "moe" / "moe_align_kernel.cu"


def _compiled_without_rocm(path):
    """Whether every ``run_single_cta`` of the kernel source sits under
    ``#ifndef USE_ROCM``; None when the source has no such entry."""
    stack = []
    seen = False
    excluded = True
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        directive, _, rest = line.lstrip().partition(" ")
        if directive == "#ifndef" and rest.split()[:1] == ["USE_ROCM"]:
            stack.append(True)
        elif directive in ("#if", "#ifdef", "#ifndef"):
            stack.append(None)
        elif directive == "#else" and stack and stack[-1] is not None:
            stack[-1] = not stack[-1]  # the ROCm branch of #ifndef USE_ROCM
        elif directive == "#elif" and stack:
            stack[-1] = None
        elif directive == "#endif" and stack:
            stack.pop()
        elif "run_single_cta" in line and not directive.startswith("//"):
            seen = True
            excluded = excluded and any(frame is True for frame in stack)
    return excluded if seen else None


def _kernel_source(module):
    """``jit/csrc/moe/moe_align_kernel.cu`` of the package ``module`` is in."""
    source = getattr(module, "__file__", None)
    if not source:
        raise RuntimeError(
            "moe_align_single_cta: the entry module has no file -- upstream "
            "changed; re-derive (governance §5.3)"
        )
    path = Path(source).resolve().parents[2] / _KERNEL
    if not path.is_file():
        raise RuntimeError(
            "moe_align_single_cta: %s is not under the entry module's package "
            "-- upstream changed; re-derive (governance §5.3)" % _KERNEL.as_posix()
        )
    return path


def _make_select(original, host):
    """The selection over ``host`` (the module's globals): the platform truth
    is read off torch at call time, as the module's own entry reads it."""

    def select(*args, **kwargs):
        if host["torch"].version.hip is not None:
            return None
        return original(*args, **kwargs)

    select.__name__ = original.__name__
    select.__qualname__ = original.__qualname__
    setattr(select, _MARKER, True)
    return select


def _bind(module):
    """The entry module, right after it loads (or at once when it is loaded)."""
    from hcu_adapter.infra import registry

    select = getattr(module, _NAME, None)
    if select is None:
        return  # this tree has no single-CTA alignment (v0.5.22..v1.0.0)
    if getattr(select, _MARKER, False):
        return  # already bound (a second install over a loaded module)
    torch = module.__dict__.get("torch")
    if not (isinstance(select, types.FunctionType)
            and isinstance(getattr(module, _ENTRY, None), types.FunctionType)
            and isinstance(torch, types.ModuleType)):
        raise RuntimeError(
            "moe_align_single_cta: the selection and the entry are no longer "
            "plain functions over the module's torch -- upstream changed; "
            "re-derive (governance §5.3)"
        )
    excluded = _compiled_without_rocm(_kernel_source(module))
    if excluded is None:
        raise RuntimeError(
            "moe_align_single_cta: run_single_cta is not in the kernel source "
            "-- upstream changed; re-derive (governance §5.3)"
        )
    if not excluded:
        LOG.info(
            "HCU adapter: moe_align single-CTA entry is no longer kept from "
            "ROCm upstream (self-healed); rebind skipped"
        )
        return
    bound = _make_select(select, module.__dict__)
    setattr(module, _NAME, bound)
    registry.register(
        "platform_detect",
        bound,
        target=_TARGET,
        mechanism=registry.MECH_REBIND,
        detail="sglang v1.0.1 moe_align single-CTA selection: the kernel is "
               "not compiled for ROCm, so a HIP build takes the general kernel",
    )
    LOG.info(
        "HCU adapter: moe_align single-CTA selection answers None on a HIP "
        "build (rebound)"
    )


def _bind_runner(module):
    """The runner copies the selection by value: a copy taken before the entry
    module was bound is replaced with the bound selection, so both names stay
    the same function, as upstream has them."""
    select = getattr(module, _NAME, None)
    if select is None or getattr(select, _MARKER, False):
        return  # no fast path here, or already the bound selection
    if select.__module__ != _SOURCE or _SOURCE not in sys.modules:
        raise RuntimeError(
            "moe_align_single_cta: the runner's selection no longer comes "
            "from %s -- upstream changed; re-derive (governance §5.3)" % _SOURCE
        )
    _bind(sys.modules[_SOURCE])
    setattr(module, _NAME, getattr(sys.modules[_SOURCE], _NAME))


def install():
    from hcu_adapter.infra import post_import

    # No import from here: both modules keep their places in the load order.
    # The entry module is rebound the moment its body has run, before the
    # runner imports the selection by value; the runner is watched for a copy
    # taken before that.
    post_import.on_module_loaded(_SOURCE, _bind)
    post_import.on_module_loaded(_RUNNER, _bind_runner)
