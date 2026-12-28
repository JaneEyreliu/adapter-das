# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host selection for the automatic HCU adapter bootstrap."""

from __future__ import annotations

import importlib
import logging
import os
import re
import sys
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import PurePath

HOST_ENV = "HCU_ADAPTER_HOST"
ACTIVE_HOST_ENV = "_HCU_ADAPTER_ACTIVE_HOST"

_HOSTS = frozenset({"sglang", "vllm", "deepinfer"})
_PUBLIC_CHOICES = _HOSTS | {"auto", "none"}
_PROPAGATED_CHOICES = _HOSTS | {"none"}
# Launchers that start a host without naming it: the sglang plugin's module
# (``python -m hcu_sglang``) and its console script run sglang's server, and
# the router (``sglang_router``, ``sglang-router``) starts sglang servers
# from a process that imports sglang itself.
_LAUNCHER_HOSTS = {
    "hcu_sglang": "sglang",
    "hcu-sglang-serve": "sglang",
    "sglang_router": "sglang",
    "sglang-router": "sglang",
}
# Interpreter options whose value is a separate token: that value is not the
# script path that ends the interpreter's own options.
_INTERPRETER_OPTS_WITH_VALUE = frozenset({"-W", "-Q", "-X", "--check-hash-based-pycs"})
_installed_pid: int | None = None
_spawned_child = False

LOG = logging.getLogger("hcu.adapter")

# Mark routine service state separately from warnings about failures and refusals.
SERVICE_STATE = {"once_per_service": True}


class _ServiceStateFilter(logging.Filter):
    """Hide routine service-state warnings at log level 0."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING or not getattr(record, "once_per_service", False):
            return True
        from hcu_adapter.infra import hcu_env

        return hcu_env.summary_due()


class _UntilHostLogging(logging.Filter):
    """Pass while the host has not configured logging and there is a stderr to write to."""

    def filter(self, record: logging.LogRecord) -> bool:
        return sys.stderr is not None and not logging.getLogger().handlers


def _boot_handler() -> logging.StreamHandler:
    """stderr handler in the host's ``[time] message`` shape, active until the host logs."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    handler.addFilter(_UntilHostLogging())
    return handler


def _apply_adapter_log_level() -> None:
    """Default-quiet adapter chatter, and a timestamp on what remains.

    INFO describes startup and DEBUG describes runtime diagnostics. Until
    the host configures logging, visible records go straight to stderr in
    the host's ``[time] message`` shape.
    """
    from . import hcu_env

    LOG.setLevel((logging.WARNING, logging.INFO, logging.DEBUG)[hcu_env.adapter_log_mode()])
    if not LOG.handlers:
        LOG.addHandler(_boot_handler())
    if not any(isinstance(item, _ServiceStateFilter) for item in LOG.filters):
        LOG.addFilter(_ServiceStateFilter())


_apply_adapter_log_level()


def is_spawned_child() -> bool:
    """True when a parent process already selected the host for this process.

    The selection travels to spawn children through the adapter's private key;
    it is recorded before this process writes its own copy.
    """
    return _spawned_child


def _choice(raw: object, *, variable: str, allowed: frozenset[str]) -> str:
    value = str(raw or "").strip().lower()
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{variable} must be one of: {choices}; got {raw!r}")
    return value


def _host_from_module(module_name: object) -> str | None:
    module_root = str(module_name).strip().lower().split(".", 1)[0]
    if module_root in _HOSTS:
        return module_root
    return _LAUNCHER_HOSTS.get(module_root)


def _host_from_module_launch(command: Sequence[str]) -> str | None:
    """Host started as ``python <options> -m <module>``, else None.

    ``command`` is the interpreter's own command line (``sys.orig_argv``).
    With ``-m`` the module name never reaches ``sys.argv``: at startup its
    first element is the bare flag ``-m``, and only ``sys.orig_argv`` names
    the module. Everything after the script path, ``-c`` or ``-`` belongs to
    the program, so a later ``-m`` is no launch.
    """
    tokens = [str(raw).strip() for raw in command]
    skip_value = False
    for index in range(1, len(tokens)):
        token = tokens[index]
        if skip_value:
            skip_value = False
        elif token == "-m":
            if index + 1 < len(tokens):
                return _host_from_module(tokens[index + 1])
            return None
        elif token in _INTERPRETER_OPTS_WITH_VALUE:
            skip_value = True
        elif token in {"-c", "-"}:
            return None
        elif token.startswith("-") and len(token) > 1:
            continue
        else:
            return None
    return None


def _host_from_argv(argv: Sequence[str], orig_argv: Sequence[str] = ()) -> str | None:
    """Host named by the launch command: ``-m <module>``, a console script
    or a bare module path. None when the command names no host.

    ``argv`` is ``sys.argv`` at startup: under ``-m`` its first element is
    the bare flag (runpy replaces it with the module file only afterwards),
    so the module comes from ``orig_argv``."""
    intended = _host_from_module_launch(orig_argv)
    if intended is not None or not argv:
        return intended

    launcher = str(argv[0]).strip().lower().replace("\\", "/")
    basename = PurePath(launcher).name
    if basename.endswith(".exe"):
        basename = basename[: -len(".exe")]
    if basename in _HOSTS:
        return basename
    if basename in _LAUNCHER_HOSTS:
        return _LAUNCHER_HOSTS[basename]
    if "/" not in launcher:
        return _host_from_module(launcher)
    return None


def _host_from_loaded(loaded_modules: Iterable[str]) -> str | None:
    roots = {str(name).split(".", 1)[0] for name in loaded_modules}
    present = roots & _HOSTS
    if len(present) == 1:
        return next(iter(present))
    if {"sglang", "vllm"}.issubset(present):
        return "sglang"
    return None


def _detect_host(
    argv: Sequence[str],
    loaded_modules: Iterable[str],
    environment: Mapping[str, str],
    orig_argv: Sequence[str] = (),
) -> tuple[str | None, str]:
    public = _choice(
        environment.get(HOST_ENV, "auto"),
        variable=HOST_ENV,
        allowed=_PUBLIC_CHOICES,
    )
    if public != "auto":
        return (None if public == "none" else public), "explicit"

    inherited_raw = environment.get(ACTIVE_HOST_ENV)
    if inherited_raw:
        inherited = _choice(
            inherited_raw,
            variable=ACTIVE_HOST_ENV,
            allowed=_PROPAGATED_CHOICES,
        )
        return (None if inherited == "none" else inherited), "inherited"

    intended = _host_from_argv(argv, orig_argv)
    if intended is not None:
        return intended, "argv"

    loaded = _host_from_loaded(loaded_modules)
    if loaded is not None:
        return loaded, "loaded-module"

    # What is installed says nothing about what this process was started for:
    # a bare ``python``, ``pip`` or ``pytest`` sees the same packages as a
    # server. Only a launch (or the operator, or the parent) names the host.
    return None, "no-launch-clue"


def detect_host(
    argv: Sequence[str],
    loaded_modules: Iterable[str],
    environment: Mapping[str, str],
    *,
    orig_argv: Sequence[str] = (),
) -> str | None:
    """Select at most one framework without importing any framework."""
    host, _ = _detect_host(argv, loaded_modules, environment, orig_argv)
    return host


def propagate_host(host: str, environment: MutableMapping[str, str]) -> None:
    """Persist an automatic selection for spawn children without changing config."""
    selected = _choice(
        host,
        variable=ACTIVE_HOST_ENV,
        allowed=_PROPAGATED_CHOICES,
    )
    environment[ACTIVE_HOST_ENV] = selected


def _is_hip() -> bool:
    try:
        import torch

        return getattr(torch.version, "hip", None) is not None
    except Exception:
        return False


def _loaded_module_names() -> tuple[str, ...]:
    return tuple(sys.modules)


# vllm's env_override.py writes these unconditionally at `import vllm`
# ("for all processes created by vllm ... that interact with vllm workers"),
# so they leak from OUR import chain into every child this process later
# spawns. On HCU the leak is fatal: PYTORCH_NVML_BASED_CUDA_CHECK=1 makes
# c10 answer device queries through NVML, which does not exist here — a
# child born with it aborts at the first extension dlopen whose static
# init queries device properties (flash_attn_2_cuda: c10::AcceleratorError
# "no ROCm-capable device is detected" -> terminate, SIGABRT), e.g. the
# tools/gen_tier_matrix.py subprocess of ci/l0_gate.py's impl-naming check
# (2026-11-16, image 0.5.22-20261116-1356). Snapshot the user's pre-import
# state and restore it after the bridge installs; values the user set
# explicitly are kept.
_IMPORT_LEAKED_ENV = ("PYTORCH_NVML_BASED_CUDA_CHECK",)


def _restore_import_env(snapshot: dict) -> None:
    for key, was in snapshot.items():
        if was is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = was


def install() -> None:
    """Install common guards and one host bridge at most once per process.

    Only a process that was launched as a host gets a bridge (or one told so
    by ``HCU_ADAPTER_HOST`` or by its parent). Any other process -- a bare
    interpreter, ``pip``, ``pytest``, an unrelated script -- is left exactly
    as it would be without the adapter: no bridge, no log line, no torch.
    """
    global _installed_pid, _spawned_child

    pid = os.getpid()
    if _installed_pid == pid:
        return
    if sys.argv and PurePath(sys.argv[0]).name in {"ninja", "ninja.exe"}:
        _installed_pid = pid
        return
    original_argv = getattr(sys, "orig_argv", ())
    if sys.argv == ["-c"] and "-c" in original_argv:
        index = original_argv.index("-c") + 1
        if index < len(original_argv) and re.fullmatch(
            r"from multiprocessing\.resource_tracker import main;main\([0-9]+\)",
            original_argv[index],
        ):
            _installed_pid = pid
            return

    try:
        host, source = _detect_host(
            argv=sys.argv,
            loaded_modules=_loaded_module_names(),
            environment=os.environ,
            orig_argv=original_argv,
        )
    except ValueError as exc:
        _installed_pid = pid
        if _is_hip():
            LOG.warning("HCU adapter bootstrap disabled: %s", exc)
        return

    if host is None:
        _installed_pid = pid
        return

    # A CPU-only SGLang service worker hides the cards before the HIP probe
    # imports torch; it runs SGLang's stock CPU-side code and gets no bridge.
    if host == "sglang":
        from hcu_adapter.bridges.sglang_cpu_worker import isolate_inherited_cpu_worker

        if isolate_inherited_cpu_worker():
            _installed_pid = pid
            return

    if host == "sglang" and ACTIVE_HOST_ENV not in os.environ:
        from .glm53_launch import apply_launch_defaults

        apply_launch_defaults(sys.argv, original_argv)

    # The HIP probe imports torch: it comes after the selection so that a
    # process with no host never pays for it.
    if not _is_hip():
        _installed_pid = pid
        return

    if host == "sglang":
        from hcu_adapter.bridges.sglang_spawn_device import select_inherited_device

        select_inherited_device()

    _installed_pid = pid
    _spawned_child = ACTIVE_HOST_ENV in os.environ
    propagate_host(host, os.environ)
    from . import hcu_env

    if hcu_env.summary_due():
        LOG.info("HCU adapter bootstrap: host=%s source=%s", host, source)
    elif not _spawned_child:
        LOG.warning("HCU adapter active")

    env_snapshot = {k: os.environ.get(k) for k in _IMPORT_LEAKED_ENV}
    try:
        try:
            if host != "deepinfer":
                importlib.import_module("hcu_adapter.bridges.common").install()
        except Exception:
            LOG.warning("HCU adapter: common bridge not installed", exc_info=True)

        try:
            importlib.import_module(f"hcu_adapter.bridges.{host}").install()
        except Exception:
            LOG.warning("HCU adapter: %s bridge not installed", host, exc_info=True)
    finally:
        _restore_import_env(env_snapshot)
