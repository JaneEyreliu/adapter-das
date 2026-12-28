# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""JIT mamba causal-conv1d device patch -- the host matcher rejects HCU tensors.

Compiler-input transformation: _apply operates only on private adapter staging
assets via jit_sources. install() delegates to that complete bundle pipeline;
no community source or module origin is rewritten.


``sglang/kernels/jit/csrc/mamba/causal_conv1d.cuh`` verifies every tensor of
both entry points (``causal_conv1d_fwd``, ``causal_conv1d_update``) against a
device constrained with ``set_options<kDLCUDA>()``. The DLPack bridge hands an
HCU tensor as kDLROCM, so the match fails before any kernel launches:

    Tensor match failed ... at .../csrc/mamba/causal_conv1d.cuh:691
    Root cause: Device value [rocm:0] not in the allowed options: [cuda]

sglang v1.0.0 reaches this matcher from the Mamba2 paths: both L1.5 failures
on gfx938 (``mamba-fresh-input-graph`` and ``mamba-prefill-decode``) stop at
the ``causal_conv1d_update`` entry. Upstream's own indirection ``kDLGPU =
kDLROCM`` (include/sgl_kernel/utils.cuh, under HIP) is the spelling every
other kernel already uses; the two sites are rewritten to it. The file carries
the same two sites in sglang v0.5.22 and v0.5.23, so the rewrite applies there
as well.
"""

import logging

LOG = logging.getLogger("hcu.adapter")

_RELPATH = "mamba/causal_conv1d.cuh"
_NEEDLE = "  device_sym.set_options<kDLCUDA>();"
_REPLACEMENT = "  device_sym.set_options<kDLGPU>();"


def _apply(root, register):
    """Transform adapter-owned staging files; never pass a community root."""

    path = root / "csrc" / _RELPATH
    if not path.is_file():
        return 0
    text = path.read_text(encoding="utf-8")
    # Counting occurrences, not first-match-only, so every entry point of the
    # release converges; zero means already patched or spelled differently.
    count = text.count(_NEEDLE)
    if not count:
        return 0
    from hcu_adapter.infra.atomic_io import atomic_write

    atomic_write(path, text.replace(_NEEDLE, _REPLACEMENT))

    import hcu_adapter.infra.registry as _reg

    # TEXT_PATCH_ALLOWLIST keys are (op, exact needle) -- one record per
    # site, jit_concat_mla pattern.
    for _ in range(count):
        register(
            "platform_detect",  # device-type portability patch; nearest catalog op
            "gfx93x-hipcc-portability",
            target=f"text:sglang/kernels/jit/csrc/{_RELPATH}",
            mechanism=_reg.MECH_TEXT,
            detail=_NEEDLE,
        )
    LOG.info(
        "HCU adapter: JIT causal_conv1d device patch installed (%d edits)",
        count,
    )
    return count


def install():
    """Compatibility entry: prepare the complete immutable JIT input bundle."""
    from .jit_sources import install as install_inputs

    return install_inputs()
