# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""JIT act-and-mul vector-width gate reads the arch that compiles the kernel.

sglang v1.0.1 moved ``_jit_act_supported`` (srt/layers/activation.py) to module
level and reads the width off ``current_arch().cuda``. The adapter's platform
seam keeps the kernel layer's HIP truth (governance §0.5), so on HCU
``current_arch()`` is a ``HipArch`` and ``.cuda`` is None: every
``silu_and_mul`` / ``gelu_and_mul`` raised ``AttributeError: 'NoneType' object
has no attribute 'max_vec_bytes'`` (nightly 2026-12-19, L1.5 kernels segment,
test_original_dense_mlp). The width only decides whether a shape may go to the
JIT act kernel (hidden size a multiple of kMaxVecBytes/dtype), a constant of
the device that compiles it -- the base ``DeviceArch.max_vec_bytes`` upstream
itself reads in softmax_jit; the CUDA subclass adds only the Blackwell 32B.

anchor-baseline(③): ``_jit_act_supported`` -- v0.5.22..v1.0.0: the width came
from ``torch.cuda.get_device_capability()`` (32 if major >= 10 else 16), no
arch object; v1.0.1: ``current_arch().cuda.max_vec_bytes``, rebound here to
``(cuda or arch).max_vec_bytes``. Discriminator = the set of names the
function's code references (co_names): the capability form and a form that
reads the arch-neutral ``max_vec_bytes`` are left alone; the exact v1.0.1 set
is rebound; anything else raises.
"""
import logging
import types

LOG = logging.getLogger("hcu.adapter")

_MODULE = "sglang.srt.layers.activation"
_NAME = "_jit_act_supported"
_TARGET = _MODULE + ":" + _NAME
_MARKER = "_hcu_jit_act_vec_width"
_V101_NAMES = frozenset((
    "_jit_act_max_vec_bytes", "current_arch", "cuda", "max_vec_bytes",
    "shape", "dtype", "itemsize",
))


def _make_supported(host):
    """The gate over ``host`` (the activation module's globals): the width
    cache stays the module global and ``current_arch`` is read at call time,
    as upstream's own function does."""

    def supported(out):
        width = host.get("_jit_act_max_vec_bytes")
        if width is None:
            arch = host["current_arch"]()
            cuda = arch.cuda
            width = (cuda if cuda is not None else arch).max_vec_bytes
            host["_jit_act_max_vec_bytes"] = width
        return out.shape[-1] % (width // out.dtype.itemsize) == 0

    return supported


def _bind(module):
    from hcu_adapter.infra import registry

    function = getattr(module, _NAME, None)
    if function is None:
        return  # this tree has no vector-width gate
    if getattr(function, _MARKER, False):
        return  # already bound (a second install over a loaded module)
    if not isinstance(function, types.FunctionType):
        raise RuntimeError(
            "jit_act_vec_width: _jit_act_supported is no longer a plain "
            "function -- upstream changed; re-derive (governance §5.3)"
        )
    names = frozenset(function.__code__.co_names)
    if "get_device_capability" in names:
        return  # v0.5.22..v1.0.0: torch.cuda.get_device_capability() answers on HIP
    if "current_arch" in names and "cuda" not in names:
        LOG.info(
            "HCU adapter: JIT act vector-width gate reads the arch-neutral "
            "width upstream (self-healed); rebind skipped"
        )
        return
    if names != _V101_NAMES or function.__code__.co_varnames != ("out",):
        raise RuntimeError(
            "jit_act_vec_width: _jit_act_supported contract changed -- "
            "upstream changed; re-derive (governance §5.3)"
        )
    bound = _make_supported(function.__globals__)
    bound.__name__ = function.__name__
    bound.__qualname__ = function.__qualname__
    setattr(bound, _MARKER, True)
    setattr(module, _NAME, bound)
    registry.register(
        "platform_detect",
        bound,
        target=_TARGET,
        mechanism=registry.MECH_REBIND,
        detail="sglang v1.0.1 JIT act vector width: read the arch that "
               "compiles the kernel (the CUDA narrow is None on HCU)",
    )
    LOG.info(
        "HCU adapter: JIT act vector-width gate reads the running arch "
        "(rebound)"
    )


def install():
    from hcu_adapter.infra import post_import

    # No import from here: the module keeps its place in the boot order and
    # the gate is rebound right after its body runs, before any caller gets it.
    post_import.on_module_loaded(_MODULE, _bind)
