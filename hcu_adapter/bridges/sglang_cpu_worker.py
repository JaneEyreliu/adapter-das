# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep SGLang's CPU-only service workers off the cards (opt-in).

The detokenizer workers, the detokenizer router, a data-parallel controller
whose schedulers the engine already launched, and the HTTP tokenizer workers
of a text model run no kernel. On the CUDA reference platform the runtime is
loaded in them and no context is kept: no VRAM, no compute queue. The HIP
runtime of a DTK may instead retain a context as soon as the import chain
touches it, and with many tokenizer workers the queues of the first card are
oversubscribed (reported from another DTK site with eight tokenizer workers
and more). On the DTK of the release 1.0.0 image no CPU-only worker keeps a
context (measured 2026-12-18: a KFD process without a card), so this is off
by default: ``HCU_SGLANG_CPU_WORKER_ISOLATION=1`` turns it on.

Enabled, the parent names a CPU-only spawn with a one-use hint in the
environment of the child it starts (multiprocessing hands a spawned child the
parent's environment at exec). The child's sitecustomize consumes the hint
before anything imports torch, hides the cards from the HIP runtime and leaves
the adapter's bridges out: the worker then runs SGLang's stock CPU-side code,
as it does on a machine without cards. SGLang's files are not modified.
"""

from contextlib import contextmanager
from functools import wraps
import json
import logging
import multiprocessing
import os
import sys
import threading

LOG = logging.getLogger("hcu.adapter")
OPT_IN_ENV = "HCU_SGLANG_CPU_WORKER_ISOLATION"
HINT_ENV = "_HCU_ADAPTER_SGLANG_CPU_WORKER"
_MARKER = "_hcu_sglang_cpu_worker"
# No other start overlaps a hinted one: the hint lives in the parent's
# environment for the length of that start.
_LOCK = threading.RLock()

# What the environment of an isolated worker says. Both visibility variables
# hide every card from the HIP runtime, and they agree: vLLM's ROCm platform
# refuses to import when the two differ.
HIDDEN_ENV = {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}

ROLES = ("detokenizer", "detokenizer_router", "dp_controller", "http_worker")

# The entry points SGLang starts without a card in mind, by module and name.
_DETOKENIZER = ("sglang.srt.managers.detokenizer_manager", "run_detokenizer_process")
_ROUTER = ("sglang.srt.managers.multi_tokenizer_mixin", "run_multi_detokenizer_router_process")
_DP_CONTROLLER = ("sglang.srt.managers.data_parallel_controller", "run_data_parallel_controller_process")
# uvicorn's spawned worker; SGLang's own HTTP application is the one that is CPU-only.
_HTTP_WORKER = ("uvicorn._subprocess", "subprocess_started")
_SGLANG_HTTP_APP = "sglang.srt.entrypoints.http_server:app"
_ENTRY_ROLES = {_DETOKENIZER: "detokenizer", _ROUTER: "detokenizer_router", _HTTP_WORKER: "http_worker"}


def enabled():
    """``HCU_SGLANG_CPU_WORKER_ISOLATION=1``: off unless the operator asks for it."""
    from hcu_adapter.infra import hcu_env

    value, source = hcu_env.resolve(OPT_IN_ENV)
    return source == "explicit" and value == "1"


def _model_takes_images():
    """Whether the model may run an image processor in its HTTP workers.

    Read from what the parent process holds. What cannot be read counts as
    yes: the cards stay, which is SGLang's stock behavior.
    """
    try:
        # SGLang 1.0: the ModelConfig of this process, built once from the published config
        from sglang.srt.runtime_context import process_model_config

        answer = getattr(process_model_config(), "is_multimodal", None)
    except Exception:
        answer = None
    if answer is None:
        # SGLang 0.5 and the server with a single tokenizer: the model config of its tokenizer manager
        http_server = sys.modules.get("sglang.srt.entrypoints.http_server")
        state = vars(http_server).get("_global_state") if http_server is not None else None
        model_config = getattr(getattr(state, "tokenizer_manager", None), "model_config", None)
        answer = getattr(model_config, "is_multimodal", None)
    return answer is not False


def cpu_worker_role(process):
    """The CPU-only role of the process about to start, or None when it may need a card.

    A scheduler, a custom entry point, a controller that launches its own
    schedulers, and a worker of an application other than SGLang's own keep the
    cards.
    """
    target = getattr(process, "_target", None)
    kwargs = getattr(process, "_kwargs", None) or {}
    entry = (getattr(target, "__module__", None), getattr(target, "__qualname__", None))
    if entry == _DP_CONTROLLER:
        return "dp_controller" if kwargs.get("prelaunched_schedulers") else None
    if entry == _HTTP_WORKER:
        if getattr(kwargs.get("config"), "app", None) == _SGLANG_HTTP_APP and not _model_takes_images():
            return "http_worker"
        return None
    return _ENTRY_ROLES.get(entry)


@contextmanager
def _cpu_worker_hint(role):
    """Publish the hint for the child started inside; restore the environment on every exit."""
    previous = os.environ.get(HINT_ENV)
    os.environ[HINT_ENV] = json.dumps({"parent_pid": os.getpid(), "role": role})
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(HINT_ENV, None)
        else:
            os.environ[HINT_ENV] = previous


def isolate_inherited_cpu_worker():
    """Hide the cards in a spawned CPU-only worker before anything imports torch.

    True when this process is one. The hint is consumed whenever it is present
    and names a spawn child: one that reached another process (a grandchild,
    a child of another start) is dropped and that process keeps the cards.
    """
    hint = os.environ.pop(HINT_ENV, None)
    if hint is None or "--multiprocessing-fork" not in sys.argv:
        return False
    try:
        hint = json.loads(hint)
        parent, role = hint["parent_pid"], hint["role"]
        well_formed = type(parent) is int and parent >= 0 and role in ROLES
    except (ValueError, TypeError, KeyError):
        well_formed = False
    if not well_formed:
        LOG.warning("HCU adapter: dropping a malformed CPU-only worker hint")
        return False
    if parent != os.getppid():
        return False
    os.environ.update(HIDDEN_ENV)
    LOG.info("HCU adapter: CPU-only SGLang worker (%s): cards hidden, bridges not installed", role)
    return True


def _start_method_of(process):
    """How ``start`` launches this process object: the way of its class, else of the default context.

    A ``Process`` of the default context carries no ``_start_method``: SGLang's
    ``mp.Process`` after ``set_start_method("spawn", force=True)``. ``start`` then
    asks the default context, as this does.
    """
    method = getattr(process, "_start_method", None)
    if method is None:
        method = multiprocessing.get_context().get_start_method()
    return method


def _wrap_start(original):
    """``BaseProcess.start`` that starts a CPU-only worker with the hint and everything else as before."""

    @wraps(original)
    def start(self, *args, **kwargs):
        # Only a spawned child runs sitecustomize, where the hint is consumed.
        if not enabled() or _start_method_of(self) != "spawn":
            return original(self, *args, **kwargs)
        with _LOCK:
            role = cpu_worker_role(self)
            if role is None:
                return original(self, *args, **kwargs)
            with _cpu_worker_hint(role):
                return original(self, *args, **kwargs)

    setattr(start, _MARKER, True)
    return start


def install():
    """Name SGLang's CPU-only workers at their spawn; nothing changes while the opt-in is off."""
    if not enabled():
        return
    from hcu_adapter.infra import registry
    from multiprocessing.process import BaseProcess

    original = BaseProcess.start
    if getattr(original, _MARKER, False):
        return
    BaseProcess.start = _wrap_start(original)
    registry.register(
        "sglang_cpu_worker",
        _cpu_worker_hint,
        target="multiprocessing.process:BaseProcess.start",
        mechanism=registry.MECH_REBIND,
        detail="one-use parent-scoped hint around the spawn of SGLang's CPU-only service workers",
    )
    LOG.info("HCU adapter: SGLang CPU-only service worker isolation installed")
