# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Optional, prebuilt unpacked INT8 projection for DSV4.1.

Inputs are token-major [M,G,K], checkpoint-order INT8 weights [G*N,K]
and one FP32 weight scale per channel. The result is [M,G,N]. Quantization
retains the SGLang-DAS absmax floor (1e-10) and roundf (ties away from zero).
"""

from functools import lru_cache
from importlib import metadata
from importlib.machinery import PathFinder
import logging
from pathlib import Path
import sys
from threading import Lock, local

import torch

_LOG = logging.getLogger('hcu.adapter')
_NAMESPACE = 'hcu_dsv41_int8'
_SCHEMAS = (
    'dsv41_int8_quantize_out(Tensor x, Tensor(a!) q, Tensor(b!) scales) -> ()',
    'dsv41_int8_gemm_out(Tensor q, Tensor w, Tensor(a!) out, int groups, int tile_n, '
    'bool group_major, int algo_rank=0) -> ()',
    'dsv41_int8_scale_out(Tensor acc, Tensor xs, Tensor ws, Tensor(a!) out, '
    'int groups, bool group_major) -> ()',
)
_NAMES = tuple(schema.split('(', 1)[0] for schema in _SCHEMAS)
_LOAD_LOCK = Lock()
_WARMED = local()  # hipBLASLt's handle and plan caches are thread-local too.


def _packaged_library():
    # Resolve the normal sgl-kernel distribution without running its bootstrap.
    package = PathFinder.find_spec('sgl_kernel', sys.path)
    locations = package.submodule_search_locations if package is not None else None
    if locations:
        extension = PathFinder.find_spec('sgl_kernel.dsv41_int8_ops', locations)
        if extension is not None and extension.origin:
            return str(Path(extension.origin).resolve())
    # A source checkout on PYTHONPATH can shadow the paired installed wheel.
    for distribution in metadata.distributions(name='sgl-kernel'):
        for entry in distribution.files or ():
            if (entry.parent.as_posix() == 'sgl_kernel'
                    and entry.name.startswith('dsv41_int8_ops.') and entry.suffix == '.so'):
                path = Path(distribution.locate_file(entry))
                if path.is_file():
                    return str(path.resolve())
    return None


@lru_cache(maxsize=1)
def _native_ops():
    """Resolve the three CUDA dispatch kernels from the paired HIP package."""
    if not torch.version.hip:
        return None
    try:
        path = _packaged_library()
        if path is None:
            raise RuntimeError('dsv41_int8_ops is absent from the sgl-kernel HIP package')
        with _LOAD_LOCK:
            if path not in torch.ops.loaded_libraries:
                # Dispatcher duplicate registrations may abort in C++. Refuse an
                # already occupied namespace before loading this optional library.
                for name in _NAMES:
                    try:
                        torch._C._dispatch_find_schema_or_throw(f'{_NAMESPACE}::{name}', '')
                    except RuntimeError:
                        continue
                    raise RuntimeError(f'foreign registration for {_NAMESPACE}::{name}')
                torch.ops.load_library(path)
        namespace = getattr(torch.ops, _NAMESPACE)
        for name, definition in zip(_NAMES, _SCHEMAS):
            qualified = f'{_NAMESPACE}::{name}'
            schema = torch._C._dispatch_find_schema_or_throw(qualified, '').schema()
            if (str(schema) != str(torch._C.parse_schema(f'{_NAMESPACE}::{definition}'))
                    or not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, 'CUDA')):
                raise RuntimeError(f'incompatible HIP registration for {qualified}')
        return tuple(getattr(namespace, name).default for name in _NAMES)
    except (AttributeError, ImportError, OSError, RuntimeError) as error:
        _LOG.warning('DSV4.1 INT8 HIP projection unavailable: %s', error)
        return None


@lru_cache(maxsize=16)
def _supported_device(device):
    try:
        name = torch.cuda.get_device_properties(device).gcnArchName
    except (AttributeError, RuntimeError):
        return False
    return name.split(':', 1)[0] == 'gfx938'


def try_projection(x, weight, weight_scale):
    """Return the HIP projection or None before any operator launch.

    Compilation and a graph capture without a matching eager call use the
    caller's original provider. Launch failures propagate without retry.
    """
    if torch.compiler.is_compiling() or not torch.version.hip:
        return None
    if (not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 3
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or weight.ndim != 2 or weight.dtype != torch.int8 or not weight.is_contiguous()
            or weight_scale.dtype != torch.float32 or not weight_scale.is_contiguous()
            or x.device != weight.device or x.device != weight_scale.device
            or any(t.is_neg() for t in (x, weight, weight_scale))):
        return None
    rows, groups, width = x.shape
    channels, weight_width = weight.shape
    if (not groups or not width or width % 4 or width != weight_width
            or not channels or channels % groups or channels >= 2**31
            or rows * groups >= 2**31 or width >= 2**17
            or weight_scale.shape not in ((channels,), (channels, 1))):
        return None
    rank = channels // groups
    key = (x.device, rows, groups, rank, width)
    warmed = getattr(_WARMED, 'keys', None)
    with torch.cuda.device(x.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing and (warmed is None or key not in warmed):
        return None
    if not _supported_device(x.device):
        return None
    native = _native_ops()
    if native is None:
        return None

    if not rows:
        return x.new_empty((0, groups, rank))
    quantize_out, gemm_out, scale_out = native
    x = x.contiguous()
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, groups, 1), dtype=torch.float32, device=x.device)
    acc = torch.empty((rows, groups, rank), dtype=torch.int32, device=x.device)
    out = x.new_empty((rows, groups, rank))
    quantize_out(x, codes, scales)
    gemm_out(codes, weight, acc, groups, 0, False, 0)
    scale_out(acc, scales, weight_scale, out, groups, False)
    if not capturing:
        if warmed is None:
            _WARMED.keys = warmed = set()
        warmed.add(key)
    return out
