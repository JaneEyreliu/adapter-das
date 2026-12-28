# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import logging
from functools import lru_cache
from threading import Lock

import torch

from hcu_adapter.infra import hcu_env, kill_switch, registry

_log = logging.getLogger(__name__)
_lock = Lock()
_handles = {}
_max_streams = 4
_workspace_bytes = 8 * 1024 * 1024

_c_int = ctypes.c_int
_pointer = ctypes.c_void_p
_op_none, _op_transpose = 111, 112
_f32, _bf16 = 151, 168
_solution_index = 1
_tested_version = b'5.2.0.cbf066ce4-dirty'
_alpha, _beta = ctypes.c_float(1.0), ctypes.c_float(0.0)


@lru_cache(maxsize=1)
def _library():
    try:
        lib = ctypes.CDLL('librocblas.so.5')
        lib.rocblas_get_version_string.argtypes = [_pointer, ctypes.c_size_t]
        version = ctypes.create_string_buffer(128)
        if (
            lib.rocblas_get_version_string(version, len(version))
            or version.value != _tested_version
        ):
            return None
        lib.rocblas_create_handle.argtypes = [ctypes.POINTER(_pointer)]
        lib.rocblas_destroy_handle.argtypes = [_pointer]
        lib.rocblas_set_stream.argtypes = [_pointer, _pointer]
        lib.rocblas_set_device_memory_size.argtypes = [_pointer, ctypes.c_size_t]
        lib.rocblas_gemm_ex.argtypes = [
            _pointer, _c_int, _c_int, _c_int, _c_int, _c_int,
            _pointer, _pointer, _c_int, _c_int, _pointer, _c_int, _c_int,
            _pointer, _pointer, _c_int, _c_int, _pointer, _c_int, _c_int,
            _c_int, _c_int, ctypes.c_int32, ctypes.c_uint32,
        ]
    except (OSError, AttributeError) as exc:
        _log.debug('DTK rocBLAS BF16 GEMM unavailable: %s', exc)
        return None
    return lib


def _create_handle(lib, stream):
    handle = _pointer()
    if lib.rocblas_create_handle(ctypes.byref(handle)):
        return None
    if (
        lib.rocblas_set_stream(handle, stream.cuda_stream)
        or lib.rocblas_set_device_memory_size(handle, _workspace_bytes)
    ):
        lib.rocblas_destroy_handle(handle)
        return None
    return handle


@lru_cache(maxsize=1)
def _register_provider():
    registry.register(
        'diffusion_bf16_gemm', 'dtk',
        target='hcu_adapter.kernels.diffusion_bf16_gemm_dtk.try_linear',
        mechanism=registry.MECH_SEAM,
        detail='Explicit BF16 rocBLAS GEMM with FP32 accumulation',
    )


def try_linear(x, weight, *, solution):
    if not (
        torch.version.hip is not None
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and torch.cuda.device_count() == 1
        and hcu_env.arch_name() == 'gfx936'
        and not torch.is_grad_enabled()
        and not kill_switch.op_disabled('diffusion_bf16_gemm')
        and isinstance(solution, int)
        and 0 < solution <= 2147483647
    ):
        return None
    lib = _library()
    if lib is None:
        return None
    rows, inner = x.shape
    cols = weight.shape[0]
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(x.device)
        with _lock:
            handle = _handles.get(stream)
            if handle is None:
                if len(_handles) >= _max_streams:
                    return None
                handle = _create_handle(lib, stream)
                if handle is None:
                    return None
                _handles[stream] = handle
            output = x.new_empty((rows, cols))
            status = lib.rocblas_gemm_ex(
                handle, _op_transpose, _op_none, cols, rows, inner,
                ctypes.byref(_alpha), weight.data_ptr(), _bf16, inner,
                x.data_ptr(), _bf16, inner, ctypes.byref(_beta),
                output.data_ptr(), _bf16, cols, output.data_ptr(), _bf16, cols,
                _f32, _solution_index, solution, 0,
            )
        if status:
            _log.debug('DTK rocBLAS BF16 GEMM rejected solution %d: %d', solution, status)
            return None
        x.record_stream(stream)
        weight.record_stream(stream)
    _register_provider()
    return output
