# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Serve-time native-ops hard gate (bridges/sglang_native_ops_gate.py).

A server launch without native sgl_kernel ops must abort loudly instead of
silently serving on runtime ninja JIT (2026-11-19 directive). The gate is
armed through ``infra.post_import`` and checks
``sgl_kernel._native.native_available`` in ``ModelRunner.__init__``.

These tests cover the armed gate's verdicts on a module that is already in
``sys.modules`` (the callback then runs inside ``install()`` itself). The
arming on a plain ``import`` statement -- the path launch_server takes --
is pinned in test_post_import_sites.py.
"""

import sys
import types

import pytest

import hcu_adapter.bridges.sglang_native_ops_gate as gate

TARGET = "sglang.srt.model_executor.model_runner"


def _fresh_runner():
    """A NEW class per use: the gate mutates cls.__init__ in place, so a
    shared module-level class would carry the closure across tests."""
    class _ModelRunner:
        def __init__(self, *args, **kwargs):
            self.started = True

    return _ModelRunner


@pytest.fixture()
def runner_module(monkeypatch):
    mod = types.ModuleType(TARGET)
    mod.ModelRunner = _fresh_runner()
    monkeypatch.setitem(sys.modules, TARGET, mod)
    return mod


def _arm(runner_module):
    """Fresh class -> install. The module is already loaded, so the watch
    dispatches inside install(): nothing else has to import it."""
    runner_module.ModelRunner = _fresh_runner()
    gate.install()


def _set_native(monkeypatch, available: bool):
    import sgl_kernel._native as nat

    monkeypatch.setattr(nat, "native_available", lambda: available)


@pytest.fixture()
def armed(runner_module):
    _arm(runner_module)
    return runner_module


def test_install_arms_a_loaded_module_without_any_import_call(armed):
    # The defect class this gate belonged to: a hook that waits for its
    # module to come through importlib.import_module never sees a plain
    # `import`. Loaded first or imported later, the class must be wrapped.
    assert armed.ModelRunner._hcu_native_ops_gated is True
    assert armed.ModelRunner.__init__.__name__ == "_init"


def test_launch_aborts_without_native(armed, monkeypatch):
    _set_native(monkeypatch, False)
    with pytest.raises(RuntimeError, match="native sgl_kernel ops"):
        armed.ModelRunner()


def test_launch_passes_with_native(armed, monkeypatch):
    _set_native(monkeypatch, True)
    runner = armed.ModelRunner()
    assert runner.started


def test_env0_downgrades_to_warning(runner_module, monkeypatch, caplog):
    monkeypatch.setenv("HCU_REQUIRE_NATIVE", "0")
    _arm(runner_module)  # reads the env: required=False
    _set_native(monkeypatch, False)
    with caplog.at_level("WARNING", logger="hcu.adapter"):
        runner = runner_module.ModelRunner()  # must NOT raise
    assert runner.started
    assert any("native sgl_kernel ops" in r.message for r in caplog.records)


def test_double_install_keeps_a_single_wrapper(runner_module, monkeypatch):
    # The scheduler process installs once, a re-run of the install chain must
    # not stack a second check on the same class.
    _arm(runner_module)
    wrapped = runner_module.ModelRunner.__init__
    gate.install()
    assert runner_module.ModelRunner.__init__ is wrapped
