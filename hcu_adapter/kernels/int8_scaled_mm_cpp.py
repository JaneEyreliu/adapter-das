# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Zero-workspace, runtime-qualified vendor INT8 GEMM; unsupported stays native."""
from __future__ import annotations
import ctypes
from functools import lru_cache
import hashlib
import logging
from pathlib import Path
import subprocess
import tempfile
import torch


def _library_signature(source, header, library):
    """Pin source/header/vendor bytes without timestamps or stat formatting."""
    digest = hashlib.sha256()
    for path in (source, header, library):
        # Hash files independently to keep their boundaries unambiguous. Stream
        # the vendor library so cache lookup does not allocate a full copy.
        content = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest()[:24]


@lru_cache(maxsize=1)
def _library():
    # The optional provider must not make a worker depend on a writable cache
    # or a loadable cached binary. Cache failure for this process as well.
    # Execution errors remain outside this boundary and still propagate.
    try:
        return _load_library()
    except (OSError, subprocess.SubprocessError, RuntimeError, AttributeError) as error:
        logging.getLogger('hcu.adapter').info('INT8 vendor heuristic unavailable: %s', error)
        return None


def _load_library():
    # The installed headers compile the ABI; never deserialize an opaque algo
    # from a different vendor library. Compilation happens only outside capture.
    import fcntl
    source=Path(__file__).with_suffix('.cpp')
    root=Path('/opt/dtk')
    header=root/'include/hipblaslt/hipblaslt.h'
    library=root/'lib/libhipblaslt.so'
    if not source.is_file() or not header.is_file() or not library.is_file():return None
    signature=_library_signature(source, header, library)
    directory=Path.home()/'.cache/hcu_adapter/int8_lt'/signature
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=directory/'kernel.so'
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                built=Path(temporary)/'kernel.so'
                command=['g++','-std=c++17','-D__HIP_PLATFORM_AMD__','-fmax-errors=3',
                    '-O2','-shared','-fPIC','-I'+str(root/'include'),'-L'+str(root/'lib'),
                    '-Wl,-rpath,'+str(root/'lib'),str(source),'-lhipblaslt','-o',str(built)]
                result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
                (directory/'build.log').write_bytes(result.stdout)
                if result.returncode:raise RuntimeError('vendor extension compile failed')
                built.replace(target)
    lib=ctypes.CDLL(str(target));fn=lib.hcu_int8_lt_run
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6+[ctypes.c_char_p,ctypes.c_int]
    fn.restype=ctypes.c_int
    fn_grouped=lib.hcu_int8_lt_run_grouped
    fn_grouped.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6+[ctypes.c_char_p,ctypes.c_int,ctypes.c_ulonglong]
    fn_grouped.restype=ctypes.c_int
    lib.hcu_int8_lt_route.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p,ctypes.c_ulonglong]
    lib.hcu_int8_lt_route.restype=ctypes.c_int
    lib.plan_root=directory/'plans'
    return lib


@lru_cache(maxsize=16)
def _plan_directory(root, device):
    properties=torch.cuda.get_device_properties(device)
    architecture=str(getattr(properties,'gcnArchName','')).split(':')[0]
    directory=root/(architecture+'_'+str(properties.multi_processor_count))
    try:
        directory.mkdir(parents=True,exist_ok=True)
    except OSError:
        return b''
    return str(directory).encode()

@lru_cache(maxsize=16)
def _device_supported(device):
    properties=torch.cuda.get_device_properties(device)
    return str(getattr(properties,'gcnArchName','')).split(':')[0]=='gfx938'


def current_lt_route(m, n, k, device, *, capture_group=0):
    """Return True for a ready LT plan, False for Triton, None on a cold eager call."""
    with torch.cuda.device(device):
        if not _device_supported(device):
            return False
        if not _library.cache_info().currsize:
            return False if torch.cuda.is_current_stream_capturing() else None
        lib = _library()
        if lib is None:
            return False
        route = lib.hcu_int8_lt_route(
            m, n, k, torch.cuda.current_stream(device).cuda_stream, capture_group)
        return None if route < 0 else bool(route)


def try_scaled_mm(a,w,sa,sw,*,tune=False,capture_group=0):
    """a[M,K], w[N,K], FP32 token/channel scales; output BF16 or None.

    Shape families are bounded by the vendor tile domain, never by one batch
    size or request length. Capture uses device-warmed plans and separate
    graph/stream handles, including auxiliary streams absent during warmup.
    Pass a nonzero ``capture_group`` only for strictly serial piecewise graph
    segments on the same stream so they share one handle instead of exhausting
    the capture-handle reserve before FULL graphs are captured.
    Cold shapes and exhausted handle reserves or budgets use the fallback.
    Pass tune=True only during independent offline tuning; serving reads its
    cached solution or uses the current vendor default without benchmarking.
    """
    if (not a.is_cuda or a.dtype!=torch.int8 or w.dtype!=a.dtype
        or a.ndim!=2 or w.ndim!=2 or not a.is_contiguous() or not w.is_contiguous()
        or w.device!=a.device or not _device_supported(a.device)):return None
    m,k=a.shape;n=w.shape[0]
    if not (0 < m <= 2147483647 and 0 < n <= 2147483647
            and 0 < k <= 2147483647 and w.shape[1] == k):return None
    if (sa.dtype!=torch.float32 or sw.dtype!=torch.float32 or sa.device!=a.device
        or sw.device!=a.device or not sa.is_contiguous() or not sw.is_contiguous()
        or sa.numel()!=m or sw.numel()!=n):return None
    # The C ABI creates handles and keys its cache with hipGetDevice. Capture
    # state also belongs to the current device's stream, not the caller's GPU.
    # Restore the caller even when the provider falls back or raises.
    with torch.cuda.device(a.device):
        capturing=torch.cuda.is_current_stream_capturing()
        if tune and (capturing or torch.distributed.is_initialized()):
            raise RuntimeError('INT8 tuning requires independent execution outside graph capture')
        # Capture must never compile a library or create a plan directory.
        if capturing and not _library.cache_info().currsize:return None
        lib=_library()
        if lib is None:return None
        directory=b'' if capturing else _plan_directory(lib.plan_root,a.device)
        allow_tune=0 if capturing else (2 if tune else 1)
        # The vendor ABI consumes raw pointers. Ordinary tensors reuse storage.
        a,w,sa,sw=a.resolve_neg(),w.resolve_neg(),sa.resolve_neg(),sw.resolve_neg()
        out=torch.empty((m,n),device=a.device,dtype=torch.bfloat16)
        if capture_group:
            result=lib.hcu_int8_lt_run_grouped(m,n,k,a.data_ptr(),w.data_ptr(),sa.data_ptr(),sw.data_ptr(),
                out.data_ptr(),torch.cuda.current_stream(a.device).cuda_stream,directory,allow_tune,
                int(capture_group))
        else:
            result=lib.hcu_int8_lt_run(m,n,k,a.data_ptr(),w.data_ptr(),sa.data_ptr(),sw.data_ptr(),
                out.data_ptr(),torch.cuda.current_stream(a.device).cuda_stream,directory,allow_tune)
        if result<0:raise RuntimeError('INT8 vendor heuristic execution failed')
        return out if result else None
