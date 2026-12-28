# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.33 preload integration for explicit HCU providers only."""
from __future__ import annotations

import inspect
from typing import Callable

from hcu_adapter.infra import registry

_FACTORY: Callable | None = None


def run_daemon(global_rank, local_rank, vllm_config, distributed_init_method,
               socket_dir, ready_queue, is_draft=False, dp_rank=0, pp_rank=0,
               seed_config=None):
    """Importable spawn target. A fresh interpreter must activate its own owner."""
    from vllm.logger import configure_logging
    from vllm.plugins import load_general_plugins

    if logging_config := getattr(vllm_config, "logging_config", None):
        configure_logging(logging_config)
    load_general_plugins()
    if _FACTORY is None:
        raise RuntimeError("HCU preload provider missing in spawned daemon")
    check_provider(_FACTORY)
    daemon = _FACTORY(
        vllm_config, global_rank, local_rank, distributed_init_method, socket_dir,
        is_draft, dp_rank, pp_rank, seed_config=seed_config,
    )
    daemon.load_model()
    daemon.warmup()
    daemon.release_distributed()
    daemon.serve_forever(
        ready_callback=lambda: ready_queue.put((daemon.role, daemon.global_rank))
    )


def check_provider(factory):
    from vllm.model_executor.model_loader.weight_cache import daemon

    if _FACTORY is not factory or daemon._run_daemon is not run_daemon:
        raise RuntimeError("HCU preload spawn target changed owner")


def register_provider(factory):
    """The CLI imports the target inside cmd(), after general-plugin discovery."""
    global _FACTORY
    from vllm.model_executor.model_loader.weight_cache import daemon

    if _FACTORY is not None:
        check_provider(factory)
        return
    original = daemon._run_daemon
    if not issubclass(factory, daemon.WeightCacheDaemon):
        raise TypeError("Expected a native WeightCacheDaemon subclass")
    if (not inspect.isfunction(original)
            or original.__module__ != daemon.__name__
            or original.__name__ != "_run_daemon"
            or original.__globals__ is not vars(daemon)
            or hasattr(original, "__wrapped__")):
        raise RuntimeError("Foreign vLLM preload owner")

    def parameters(fn):
        return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

    if parameters(original) != parameters(run_daemon):
        raise RuntimeError("Unsupported vLLM daemon spawn ABI")
    registry.replace(daemon, "_run_daemon", run_daemon,
                     namespace="hcu_preload", expected=original)
    _FACTORY = factory
    check_provider(factory)
