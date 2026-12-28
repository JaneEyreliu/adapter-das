# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU sleep transfers over the official vLLM singleton and VMM extension."""

from __future__ import annotations

import ctypes
import gc
import inspect
import logging
import mmap
from functools import wraps
from importlib.metadata import version

import torch
from packaging.version import Version
from vllm.device_allocator import cumem as core

from hcu_adapter.bridges.vllm import VllmCompatibilityError, detect_hcu

LOG = logging.getLogger("hcu.adapter")


class _Transfer:
    def __init__(self):
        self.staging = None
        self.to_host = core.libcudart.lib.hipMemcpyDtoHAsync
        self.to_device = core.libcudart.lib.hipMemcpyHtoDAsync
        for function in (self.to_host, self.to_device):
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            function.restype = ctypes.c_int

    def run(self, device, ptr, size, backup, *, to_host=False):
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            if self.staging is None:
                self.staging = torch.empty(
                    64 << 20,
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
            staging = self.staging
            if backup is None:
                staging.zero_()
            for offset in range(0, size, staging.numel()):
                count = min(staging.numel(), size - offset)
                if to_host:
                    core.libcudart.CUDART_CHECK(
                        self.to_host(
                            staging.data_ptr(),
                            ptr + offset,
                            count,
                            stream.cuda_stream,
                        )
                    )
                    stream.synchronize()
                    backup[offset : offset + count].copy_(staging[:count])
                else:
                    if backup is not None:
                        staging[:count].copy_(backup[offset : offset + count])
                    core.libcudart.CUDART_CHECK(
                        self.to_device(
                            ptr + offset,
                            staging.data_ptr(),
                            count,
                            stream.cuda_stream,
                        )
                    )
                    stream.synchronize()


def _require_restored(allocator):
    if allocator._hcu_pending_restore:
        raise RuntimeError(
            "Complete HCU memory restoration before sleeping or discarding."
        )


def _sleep(self, offload_tags=None):
    _require_restored(self)
    if offload_tags is None:
        offload_tags = (self.default_tag,)
    elif isinstance(offload_tags, str):
        offload_tags = (offload_tags,)
    if not isinstance(offload_tags, tuple):
        raise TypeError("offload_tags must be a tuple, string, or None")
    transfer = _Transfer()
    backups = {}
    total_bytes = 0
    backup_bytes = 0
    for ptr, data in self.pointer_to_data.items():
        if data.is_asleep:
            if (data.tag in offload_tags) != (data.cpu_backup_tensor is not None):
                LOG.warning(
                    "HCU sleep retains the policy of already sleeping allocations"
                )
            continue
        size = data.handle[1]
        total_bytes += size
        if data.tag in offload_tags:
            region = mmap.mmap(-1, size)
            backup = torch.frombuffer(region, dtype=torch.uint8)
            transfer.run(data.handle[0], ptr, size, backup, to_host=True)
            backups[ptr] = backup
            backup_bytes += size
    # Allocate every CPU backup while every device address is still mapped.
    # Otherwise DTK can reuse a released device range for a later host backup.
    for ptr, data in self.pointer_to_data.items():
        if not data.is_asleep:
            core.unmap_and_release(data.handle)
            data.is_asleep = True
            data.cpu_backup_tensor = backups.get(ptr)
    LOG.info(
        "HCU sleep freed %.2f GiB, backed up %.2f GiB in CPU memory",
        total_bytes / 1024**3,
        backup_bytes / 1024**3,
    )
    gc.collect()
    torch.accelerator.empty_cache()


def _wake_up(self, tags=None):
    gc.collect()
    torch.accelerator.empty_cache()
    pending = self._hcu_pending_restore
    selected = {
        ptr: data
        for ptr, data in self.pointer_to_data.items()
        if (data.is_asleep or ptr in pending)
        and (tags is None or data.tag in tags or data.tag not in core.DEFERRABLE_TAGS)
    }
    if not pending.issubset(selected):
        raise RuntimeError("Retry HCU wake-up with the unfinished tags.")
    for ptr, data in selected.items():
        if data.is_asleep:
            core.create_and_map(data.handle)
            data.is_asleep = False
            pending.add(ptr)
    transfer = _Transfer()
    for ptr, data in selected.items():
        transfer.run(data.handle[0], ptr, data.handle[1], data.cpu_backup_tensor)
        data.cpu_backup_tensor = None
        pending.remove(ptr)


def install(vllm_config):
    """Install once before the official worker creates its allocator instance."""
    if (
        not vllm_config.model_config.enable_sleep_mode
        or Version(version("vllm")).release[:2] != (0, 33)
        or not detect_hcu().detected
        or not core.PIN_MEMORY
    ):
        return False
    cls = core.CuMemAllocator
    if vars(cls).get("_hcu_sleep_installed", False):
        return False
    # A Core carrying the upstreamed fix already owns this behavior.
    if hasattr(cls, "_wake_up_rocm"):
        return False
    signatures = {
        "__init__": ("self",),
        "sleep": ("self", "offload_tags"),
        "wake_up": ("self", "tags"),
        "discard": ("self", "tags"),
        "_python_free_callback": ("self", "ptr"),
    }
    for name, parameters in signatures.items():
        if tuple(inspect.signature(getattr(cls, name)).parameters) != parameters:
            raise VllmCompatibilityError(f"HCU sleep allocator ABI changed at {name}")
    if cls.instance is not None:
        raise VllmCompatibilityError("Install HCU sleep before allocator construction")
    # Resolve all runtime symbols before publishing any method.
    _Transfer()
    initialize = cls.__init__
    discard = cls.discard
    free = cls._python_free_callback

    @wraps(initialize)
    def initialize_hcu(self):
        self._hcu_pending_restore = set()
        initialize(self)

    @wraps(discard)
    def discard_hcu(self, tags):
        _require_restored(self)
        return discard(self, tags)

    @wraps(free)
    def free_hcu(self, ptr):
        self._hcu_pending_restore.discard(ptr)
        return free(self, ptr)

    cls.__init__ = initialize_hcu
    cls._python_free_callback = free_hcu
    cls.discard = discard_hcu
    cls.sleep = _sleep
    cls.wake_up = _wake_up
    cls._hcu_sleep_installed = True
    LOG.info("HCU sleep transfers installed on the official vLLM allocator")
    return True
