# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The QSA pool keeps the sparse-attention Triton launches inside the 64 KiB LDS of gfx936/gfx938."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_adapter import qsa_pool
from hcu_adapter.infra import registry

QSA = "sglang.srt.layers.attention.qsa"
# upstream _L20_CONFIGS: (limit, (BLOCK_N, num_warps, num_stages))
L20_CONFIGS = (
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
)


@pytest.fixture
def fake_module(monkeypatch):
    modules = {}

    def create(name):
        if name not in modules:
            module = ModuleType(name)
            module.__path__ = []
            modules[name] = module
            monkeypatch.setitem(sys.modules, name, module)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(create(parent), child, module)
        return modules[name]

    return create


def host(fake_module, monkeypatch, arch, configs=L20_CONFIGS):
    """The sglang QSA modules the pool installs into; returns the sparse_attn stand-in."""
    fake_module("hcu_adapter.kernels.qsa_scatter_triton").scatter_rows = Mock()
    boltops = fake_module("hcu_adapter.kernels.qsa_mqa_boltops")
    boltops.prefill, boltops.decode = Mock(), Mock()
    monkeypatch.setattr(registry, "register", Mock())
    fake_module("sglang.srt.mem_cache.qsa_kv_pool").QSATokenToKVPool = type(
        "QSATokenToKVPool", (), {}
    )
    mqa = fake_module(f"{QSA}.mqa")
    mqa.HAS_TILELANG = True
    mqa.qsa_mqa_prefill, mqa.qsa_mqa_decode = Mock(), Mock()
    fake_module(f"{QSA}.qsa_indexer").QSAIndexer = type("QSAIndexer", (), {})
    sparse_attn = fake_module(f"{QSA}.sparse_attn")
    sparse_attn._get_best_config = lambda total_q: next(
        cfg for limit, cfg in configs if total_q <= limit
    )
    sparse_attn.torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda index: SimpleNamespace(gcnArchName=arch))
    )
    return sparse_attn


@pytest.mark.parametrize("arch", ("gfx936", "gfx938:sramecc+:xnack-"))
def test_lds_guard_trims_the_64_wide_two_stage_tiles(fake_module, monkeypatch, arch):
    sparse_attn = host(fake_module, monkeypatch, arch)

    qsa_pool.install()

    # a small batch keeps the tile width and loses a stage; a wider one keeps the stages
    assert sparse_attn._get_best_config(33) == (64, 8, 1)
    assert sparse_attn._get_best_config(64) == (64, 8, 1)
    assert sparse_attn._get_best_config(65) == (32, 4, 2)
    assert sparse_attn._get_best_config(128) == (32, 4, 2)


def test_lds_guard_leaves_the_configs_that_never_reached_64_kib_alone(fake_module, monkeypatch):
    sparse_attn = host(fake_module, monkeypatch, "gfx938")

    qsa_pool.install()

    assert sparse_attn._get_best_config(16) == (32, 8, 2)
    assert sparse_attn._get_best_config(129) == (32, 4, 2)
    assert sparse_attn._get_best_config(513) == (16, 1, 2)


def test_lds_guard_leaves_another_arch_as_the_host_configured_it(fake_module, monkeypatch):
    sparse_attn = host(fake_module, monkeypatch, "gfx950")

    qsa_pool.install()

    assert sparse_attn._get_best_config(64) == (64, 8, 2)
    assert sparse_attn._get_best_config(96) == (64, 4, 2)


def test_lds_guard_installs_once(fake_module, monkeypatch):
    sparse_attn = host(fake_module, monkeypatch, "gfx938")

    qsa_pool.install()
    guard = sparse_attn._get_best_config
    qsa_pool.install()

    assert sparse_attn._get_best_config is guard
    assert sparse_attn._get_best_config(96) == (32, 4, 2)
