# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Framework-free process-local model lifecycle declarations and dispatch.

Hosts provide their own admission at invocation; this module does not inspect
worker/configuration types, executors or framework environment caches. Owners
register during activation (spawn) or inherit declarations (fork). Callback
failures abort dispatch. No optimization is selected here.
"""

from __future__ import annotations

import os
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock


class PostModelLoadError(RuntimeError):
    """A callback conflicts, fails, or lacks a supported load boundary."""


class ModelMutationError(RuntimeError):
    """A mutation guard conflicts, fails, or lacks a supported worker boundary."""


@dataclass(frozen=True)
class ModelMutationContext:
    worker: object
    operation: str
    role: str

    @property
    def vllm_config(self):
        """Legacy opaque worker accessor; shared dispatch never reads it."""
        return self.worker.vllm_config


@dataclass(frozen=True)
class PostModelLoadContext:
    worker: object
    load_dummy_weights: bool

    @property
    def vllm_config(self):
        """Legacy opaque worker accessor; shared dispatch never reads it."""
        return self.worker.vllm_config


@dataclass(frozen=True)
class _ScopedPostModelLoad:
    callback: Callable[[PostModelLoadContext], None]
    applies_to: Callable[[PostModelLoadContext], bool]

    def __call__(self, context):
        return self.callback(context)


class _Callbacks:
    def __init__(self):
        self.callbacks: dict[str, Callable] = {}
        self.reset()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self.reset)

    def reset(self):
        # Keep declarations: host plugin-loader once flags can survive fork, so
        # a worker may not reactivate extensions. Only our synchronization
        # and invocation state reset. Owners manage their own captured state.
        self.pid = os.getpid()
        self.lock = RLock()
        self.dispatching = False

    def ensure_process(self):
        if self.pid != os.getpid():
            self.reset()


_lifecycle_pid = os.getpid()
_lifecycle_lock = RLock()


def _reset_lifecycle_lock() -> None:
    global _lifecycle_pid, _lifecycle_lock
    _lifecycle_pid = os.getpid()
    _lifecycle_lock = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lifecycle_lock)


_callbacks = _Callbacks()
_mutation_guards = _Callbacks()


def _ensure_lifecycle_process() -> None:
    if _lifecycle_pid != os.getpid():
        _reset_lifecycle_lock()
    _callbacks.ensure_process()
    _mutation_guards.ensure_process()


def _require_synchronous(callback, label: str) -> None:
    implementations = (callback,) if inspect.isroutine(callback) else (callback, callback.__call__)
    if any(check(implementation) for implementation in implementations for check in (
        inspect.iscoroutinefunction, inspect.isasyncgenfunction,
        inspect.isgeneratorfunction,
    )):
        raise TypeError(f"{label} must be synchronous")


def _preflight_lifecycle_hooks(
    post_model_load_owner, post_model_load_callback,
    model_mutation_owner, model_mutation_guard,
) -> bool:
    """Caller holds the lifecycle gate and both registries; no state is written."""
    unchanged = True
    for registry, owner, callback, label, error in (
        (_callbacks, post_model_load_owner, post_model_load_callback,
         "post-model-load", PostModelLoadError),
        (_mutation_guards, model_mutation_owner, model_mutation_guard,
         "model-mutation", ModelMutationError),
    ):
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError(f"{label} owner must be a non-empty string")
        if not callable(callback):
            raise TypeError(f"{label} callback must be callable")
        _require_synchronous(callback, f"{label} callback")
        previous = registry.callbacks.get(owner)
        if previous is not None and previous is not callback:
            raise error(f"{label} owner {owner!r} already registered")
        unchanged = unchanged and previous is callback
    if unchanged:
        return False
    if _callbacks.dispatching:
        raise PostModelLoadError("cannot register lifecycle hooks during post-model-load dispatch")
    if _mutation_guards.dispatching:
        raise ModelMutationError("cannot register lifecycle hooks during model-mutation dispatch")
    return True


def preflight_model_lifecycle_hooks(
    *, post_model_load_owner: str,
    post_model_load_callback: Callable[[PostModelLoadContext], None],
    model_mutation_owner: str,
    model_mutation_guard: Callable[[ModelMutationContext], None],
) -> None:
    """Check the two named hooks without registering or invoking either one.

    This is a current-state query, not a reservation. Atomic registration repeats
    these checks. Both callbacks must be synchronous; identical declarations are
    idempotent, including an entirely unchanged pair during dispatch.
    """
    _ensure_lifecycle_process()
    with _lifecycle_lock, _callbacks.lock, _mutation_guards.lock:
        _preflight_lifecycle_hooks(
            post_model_load_owner, post_model_load_callback,
            model_mutation_owner, model_mutation_guard,
        )


def register_model_lifecycle_hooks(
    *, post_model_load_owner: str,
    post_model_load_callback: Callable[[PostModelLoadContext], None],
    model_mutation_owner: str,
    model_mutation_guard: Callable[[ModelMutationContext], None],
) -> None:
    """Register this post-load/guard pair atomically, restoring both on failure.

    Legacy registration and dispatch share the gate, so other threads cannot
    dispatch a partially registered pair. This only transacts the two Adapter
    registries, not any extension-owned activation or model state.
    """
    _ensure_lifecycle_process()
    with _lifecycle_lock, _callbacks.lock, _mutation_guards.lock:
        if not _preflight_lifecycle_hooks(
            post_model_load_owner, post_model_load_callback,
            model_mutation_owner, model_mutation_guard,
        ):
            return
        before_load = dict(_callbacks.callbacks)
        before_mutation = dict(_mutation_guards.callbacks)
        try:
            register_post_model_load(post_model_load_owner, post_model_load_callback)
            register_model_mutation_guard(model_mutation_owner, model_mutation_guard)
        except BaseException:
            _callbacks.callbacks.clear()
            _callbacks.callbacks.update(before_load)
            _mutation_guards.callbacks.clear()
            _mutation_guards.callbacks.update(before_mutation)
            raise


def register_post_model_load(
    owner: str, callback: Callable[[PostModelLoadContext], None],
    *, applies_to: Callable[[PostModelLoadContext], bool] | None = None,
) -> None:
    """Register a callback, optionally scoped before host admission.

    Exact callback/scope identities are idempotent; neither can replace an owner.
    A scope must synchronously return bool using configuration only, without
    loading or mutating a model. Unselected owners do not require host admission.
    Register during activation, not dispatch. Fork preserves declarations but
    resets synchronization; callbacks keep mutable model state process-local.
    """
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("post-model-load owner must be a non-empty string")
    if not callable(callback):
        raise TypeError("post-model-load callback must be callable")
    if applies_to is not None:
        if not callable(applies_to):
            raise TypeError("post-model-load scope must be callable")
        _require_synchronous(applies_to, "post-model-load scope")
    _ensure_lifecycle_process()
    with _lifecycle_lock, _callbacks.lock:
        previous = _callbacks.callbacks.get(owner)
        if (previous is callback and applies_to is None) or (
            isinstance(previous, _ScopedPostModelLoad)
            and previous.callback is callback and previous.applies_to is applies_to
        ):
            return
        if previous is not None:
            raise PostModelLoadError(f"post-model-load owner {owner!r} already registered")
        if _callbacks.dispatching:
            raise PostModelLoadError("cannot register during post-model-load dispatch")
        _callbacks.callbacks[owner] = (
            callback if applies_to is None else _ScopedPostModelLoad(callback, applies_to)
        )


def dispatch_post_model_load(
    worker, *, load_dummy_weights: bool,
    before_dispatch: Callable[[], None] | None = None,
) -> None:
    """Worker-only dispatch after super.load_model; once per successful call.

    Scopes run in owner order under the lifecycle gate before host admission.
    If any owners apply, optional host admission runs before their callbacks.
    Exceptions abort loading; there is no implicit retry or load latch.
    """
    _ensure_lifecycle_process()
    with _lifecycle_lock, _callbacks.lock:
        if not _callbacks.callbacks:
            return
        if _callbacks.dispatching:
            raise PostModelLoadError("recursive post-model-load dispatch")
        _callbacks.dispatching = True
        try:
            context = PostModelLoadContext(worker, load_dummy_weights)
            selected = []
            for owner, callback in sorted(_callbacks.callbacks.items()):
                if isinstance(callback, _ScopedPostModelLoad):
                    try:
                        applies = callback.applies_to(context)
                        if type(applies) is not bool:
                            if inspect.iscoroutine(applies):
                                applies.close()
                            raise TypeError("post-model-load scope must return bool")
                    except Exception as exc:
                        raise PostModelLoadError(
                            f"post-model-load scope {owner!r} failed: {exc}"
                        ) from exc
                    if not applies:
                        continue
                selected.append((owner, callback))
            if not selected:
                return
            if before_dispatch is not None:
                _require_synchronous(before_dispatch, "post-model-load admission")
                before_dispatch()
            for owner, callback in selected:
                try:
                    callback(context)
                except Exception as exc:
                    raise PostModelLoadError(
                        f"post-model-load owner {owner!r} failed: {exc}"
                    ) from exc
        finally:
            _callbacks.dispatching = False


def register_model_mutation_guard(
    owner: str, callback: Callable[[ModelMutationContext], None],
) -> None:
    """Register a named pre-mutation guard; owners decide which models to protect.

    Same-callable registration is idempotent. Fork retains declarations and
    resets synchronization only; owners must preserve or reject inherited state.
    """
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("model-mutation owner must be a non-empty string")
    if not callable(callback):
        raise TypeError("model-mutation guard must be callable")
    _require_synchronous(callback, "model-mutation guard")
    _ensure_lifecycle_process()
    with _lifecycle_lock, _mutation_guards.lock:
        previous = _mutation_guards.callbacks.get(owner)
        if previous is callback:
            return
        if previous is not None:
            raise ModelMutationError(f"model-mutation owner {owner!r} already registered")
        if _mutation_guards.dispatching:
            raise ModelMutationError("cannot register during model-mutation dispatch")
        _mutation_guards.callbacks[owner] = callback


def dispatch_model_mutation(worker, *, operation: str, role: str) -> None:
    """Dispatch before a host mutation; an exception prevents the mutation.

    No runtime config/cache availability gate is imposed here. Guards must use
    their loaded-model ownership, even after config overrides, and pass through
    workers they do not own. Registration/recursive dispatch during a guard is
    rejected. No guard can authorize or execute an update on its own.
    """
    if (
        not isinstance(operation, str) or not operation.strip()
        or not isinstance(role, str) or not role.strip()
    ):
        raise ValueError("model-mutation operation/role must be non-empty strings")
    _ensure_lifecycle_process()
    with _lifecycle_lock, _mutation_guards.lock:
        if _mutation_guards.dispatching:
            raise ModelMutationError("recursive model-mutation dispatch")
        _mutation_guards.dispatching = True
        try:
            context = ModelMutationContext(worker, operation, role)
            for owner, callback in sorted(_mutation_guards.callbacks.items()):
                try:
                    result = callback(context)
                except Exception as exc:
                    raise ModelMutationError(
                        f"model-mutation owner {owner!r} refused {operation}/{role}: {exc}"
                    ) from exc
                if result is not None:
                    if inspect.iscoroutine(result):
                        result.close()
                    raise ModelMutationError(
                        f"model-mutation owner {owner!r} violated {operation}/{role}: "
                        "model-mutation guards must return None or raise"
                    )
        finally:
            _mutation_guards.dispatching = False
