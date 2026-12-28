# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run a callback the moment a module is loaded, however it is imported.

Three adapter sites used to arm themselves by replacing
``importlib.import_module`` and waiting for the watched module to come
through it. That only works for callers that go through the function:
Python's ``import`` statement resolves through ``__import__`` and never
calls it, so a module loaded the ordinary way -- which is how upstream
loads ``sglang.srt.model_executor.model_runner`` -- never reached the
hook and the site stayed unarmed (2026-12-03; the serve-time native-ops
gate was silent on every ``launch_server`` start).

This module watches the import system itself: a ``sys.meta_path`` finder
that yields the real spec and wraps its ``exec_module`` so the callback
runs right after the module body has executed, before the importer gets
the module back. A module that is already in ``sys.modules`` when the
watch is registered is dispatched immediately, so the order of "install
the adapter" versus "import sglang" no longer matters.
"""
from __future__ import annotations

import logging
import sys
from typing import Callable

import importlib.abc
import importlib.machinery

LOG = logging.getLogger("hcu.adapter")

# name -> callbacks still waiting for the module (and not yet run)
_PENDING: dict[str, list[Callable[[object], None]]] = {}
_FINDER = None


def _dispatch(name: str, module: object) -> None:
    callbacks = _PENDING.pop(name, None)
    if not callbacks:
        return
    for callback in callbacks:
        try:
            callback(module)
        except Exception:
            LOG.warning(
                "HCU adapter: post-import callback for %s failed", name,
                exc_info=True,
            )


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Yield the real spec for a watched module with ``exec_module`` wrapped."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _PENDING:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None:
            # namespace package: nothing to wrap, the module cannot carry
            # the attributes being watched.
            return spec
        if not hasattr(spec.loader, "exec_module"):
            # a load_module-only loader cannot be wrapped; say so rather
            # than leave the watch silently unarmed (the defect this
            # module exists to remove).
            LOG.warning(
                "HCU adapter: post-import watch for %s cannot wrap loader "
                "%r (no exec_module); hook left unarmed",
                fullname, type(spec.loader),
            )
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module, _orig=orig_exec, _name=fullname):
            _orig(module)
            _dispatch(_name, module)

        # A per-spec loader view so a cached loader is never mutated.
        class _Loader:
            def __getattr__(self, item):
                return getattr(loader, item)

            def exec_module(self, module):
                exec_module(module)

        spec.loader = _Loader()
        return spec


def on_module_loaded(name: str, callback: Callable[[object], None]) -> None:
    """Call ``callback(module)`` once ``name`` is importable.

    If the module is already loaded the callback runs before this returns;
    otherwise it runs right after the module body executes, whichever import
    statement or API brought it in. Safe to call several times per name.
    """
    loaded = sys.modules.get(name)
    if loaded is not None:
        # A module still initialising (circular import) is not "loaded":
        # leave it to the finder so the callback sees the finished module.
        if getattr(loaded, "__spec__", None) is None or not getattr(
                loaded.__spec__, "_initializing", False):
            _dispatch_now(name, loaded, callback)
            return
    _PENDING.setdefault(name, []).append(callback)
    global _FINDER
    if _FINDER is None:
        _FINDER = _PostImportFinder()
        sys.meta_path.insert(0, _FINDER)


def _dispatch_now(name: str, module: object, callback) -> None:
    try:
        callback(module)
    except Exception:
        LOG.warning(
            "HCU adapter: post-import callback for %s failed", name,
            exc_info=True,
        )


def reset() -> None:
    """Drop every pending watch and the finder (tests; not for serving)."""
    global _FINDER
    _PENDING.clear()
    if _FINDER is not None:
        try:
            sys.meta_path.remove(_FINDER)
        except ValueError:
            pass
        _FINDER = None
