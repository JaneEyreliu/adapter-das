# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSV4 Q-RoPE: launch the Triton RoPE kernels with fp fusion off (gfx938, 2026-12-04).

``fused_q_norm_rope`` (JIT ``deepseek_v4/main_norm_rope.cuh``) must be bitwise
the Triton RoPE it replaces; upstream pins that contract with rtol = atol = 0
(``test/registered/kernels/ops/attention/test_dsv4_q_rope_store.py``) and
jit_dpskmeta stages the rounded-products order for HCU (``HCU: Triton here
rounds both products``). That order only holds while Triton itself rounds both
products.

Upstream launches its RoPE kernels with Triton's default
``enable_fp_fusion=True``. Whether the backend then contracts
``x * cos -/+ x * sin`` into one FMA is a codegen decision, not a contract: the
LLIR carries no ``contract`` flags, yet the 12-03 DTK Triton build emits
``v_pk_fma_f32`` for the flat kernel where the 11-25 build kept
``v_pk_mul_f32`` + ``v_pk_add_f32``. Either HIP order is then bitwise-equal on
one build and about 2 in 100000 of the rope elements (one bf16 ULP) off on the
other. Pin the launches: with fusion off the backend cannot contract, so both
sides of the contract are deterministic on every build. All three kernels of
the module are held -- which one is the reference depends on the caller: the
batched flag is off whenever ``is_hip()`` reads False under the CUDA seam (the
upstream test, and any model that skips ``set_batched_rope``), on it is the
flat kernel. Rebind the module-global kernel objects -- call sites resolve
them at runtime -- and leave every other launch option untouched. v0.5.23 /
v1.0.0 keep the module at ``dsv4.rope``, v0.5.22 flat at
``attention.deepseek_v4_rope``.

Gate: ``HCU_DSV4_ROPE_NO_FUSION`` (default on; ``=0`` restores the stock
launches).
"""

from __future__ import annotations

import logging
import os
from importlib import import_module

LOG = logging.getLogger("hcu.adapter")

# v0.5.23 / v1.0.0 keep the module under dsv4/; v0.5.22 has it flat
ROPE_MODULES = (
    "sglang.kernels.ops.attention.dsv4.rope",
    "sglang.kernels.ops.attention.deepseek_v4_rope",
)
# per-(token, head) rows (batched flag on, 3D), 2D batched, per-token contig (flag off)
ROPE_KERNELS = (
    "apply_rotary_emb_flat_kernel",
    "apply_rotary_emb_triton_kernel_batched",
    "apply_rotary_emb_triton_kernel",
)
FLAG = "_hcu_rope_no_fusion"


class NoFusionLaunch:
    """``kernel[grid](...)`` with ``enable_fp_fusion=False``; the stock launch otherwise."""

    def __init__(self, kernel):
        self._kernel = kernel

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            kwargs["enable_fp_fusion"] = False
            return launch(*args, **kwargs)

        return call


def pin(module):
    """Hold every RoPE kernel the module has at fp fusion off (idempotent)."""
    if getattr(module, FLAG, False):
        return ()
    pinned = tuple(name for name in ROPE_KERNELS if hasattr(module, name))
    for name in pinned:
        setattr(module, name, NoFusionLaunch(getattr(module, name)))
    setattr(module, FLAG, True)
    return pinned


def install() -> None:
    if os.environ.get("HCU_DSV4_ROPE_NO_FUSION") == "0":
        return
    for name in ROPE_MODULES:
        try:
            module = import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            continue  # this host version keeps the RoPE kernels in the other module
        pinned = pin(module)
        if pinned:
            LOG.info(
                "HCU DSV4 rope: %s launched with fp fusion off in %s "
                "(HCU_DSV4_ROPE_NO_FUSION=0 restores the stock launches)",
                ", ".join(pinned),
                module.__name__,
            )
