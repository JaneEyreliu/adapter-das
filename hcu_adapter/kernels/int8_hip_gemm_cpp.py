"""Native gfx938 HIP INT8 MFMA W8A8 GEMM provider (TRA-109-v4)."""

from __future__ import annotations

from contextlib import suppress
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import torch

_LIB_CACHE: Optional[ctypes.CDLL] = None
_BUILD_FAILED: bool = False
_HIP_SOURCE_PATH = Path(__file__).with_name("int8_hip_gemm.hip")
_INT32_MAX = (1 << 31) - 1


def _hip_gemm_enabled() -> bool:
    val = os.environ.get("HCU_INT8_HIP_GEMM", "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


@lru_cache(maxsize=16)
def _device_supported(device: torch.device) -> bool:
    props = torch.cuda.get_device_properties(device)
    return str(getattr(props, "gcnArchName", "")).split(":", 1)[0] == "gfx938"


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        # Allow compiler-only warmup on a host without a GPU. A device error
        # must not be interpreted as permission to build during capture.
        if torch.cuda.is_available():
            raise
        return False


def _find_hipcc() -> Optional[str]:
    dtk_hipcc = "/opt/dtk/bin/hipcc"
    if os.path.isfile(dtk_hipcc) and os.access(dtk_hipcc, os.X_OK):
        return dtk_hipcc
    return shutil.which("hipcc")


def _cache_dir() -> Path:
    custom = os.environ.get("HCU_INT8_HIP_CACHE_DIR", "").strip()
    if custom:
        return Path(custom)
    return Path.home() / ".cache" / "hcu_adapter" / "int8_hip"


def _bind_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    fn = lib.hcu_int8_hip_run
    fn.argtypes = [
        ctypes.c_void_p,  # hipStream_t stream
        ctypes.c_int,     # kernel_id
        ctypes.c_void_p,  # a
        ctypes.c_void_p,  # w_nk
        ctypes.c_void_p,  # sa
        ctypes.c_void_p,  # sw
        ctypes.c_void_p,  # bias
        ctypes.c_int,     # bias_kind
        ctypes.c_void_p,  # out
        ctypes.c_int,     # m
        ctypes.c_int,     # n
        ctypes.c_int,     # k
    ]
    fn.restype = ctypes.c_int
    return lib


def _compile_or_load_library() -> Optional[ctypes.CDLL]:
    global _LIB_CACHE, _BUILD_FAILED
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if _BUILD_FAILED or _is_capturing():
        return None

    try:
        cache_dir = _cache_dir()
    except (OSError, RuntimeError):
        # Path.home() can fail for a container UID with no passwd entry.
        _BUILD_FAILED = True
        return None

    try:
        src_bytes = _HIP_SOURCE_PATH.read_bytes()
        src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"int8_hip_gemm_{src_hash}.so"
        cached = so_path.is_file()
    except OSError:
        _BUILD_FAILED = True
        return None

    if not cached:
        lock_path = cache_dir / f"int8_hip_gemm_{src_hash}.lock"
        tmp_path = cache_dir / f".int8_hip_gemm_{src_hash}.{os.getpid()}.so.tmp"
        try:
            with lock_path.open("a") as lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                if not so_path.is_file():
                    hipcc = _find_hipcc()
                    if not hipcc:
                        _BUILD_FAILED = True
                        return None
                    cmd = [
                        hipcc,
                        "-std=c++17",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "--offload-arch=gfx938",
                        "-mcode-object-version=6",
                        "-D_GLIBCXX_USE_CXX11_ABI=1",
                        "-Wno-return-type-void-func",
                        str(_HIP_SOURCE_PATH),
                        "-o",
                        str(tmp_path),
                    ]
                    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                    if proc.returncode != 0 or not tmp_path.is_file():
                        tmp_path.unlink(missing_ok=True)
                        _BUILD_FAILED = True
                        return None
                    os.replace(tmp_path, so_path)
        except OSError:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            _BUILD_FAILED = True
            return None

    try:
        _LIB_CACHE = _bind_library(ctypes.CDLL(str(so_path)))
        return _LIB_CACHE
    except (OSError, AttributeError):  # Unloadable library or missing entry point.
        _BUILD_FAILED = True
        return None


def warmup() -> bool:
    """Pre-compile/load the HIP shared library outside graph capture."""
    if not _hip_gemm_enabled():
        return False
    return _compile_or_load_library() is not None


def _within_offset_bounds(m: int, n: int, k: int, *, max_m: int) -> bool:
    if m <= 0 or n <= 0 or k <= 0:
        return False
    if m > _INT32_MAX or n > _INT32_MAX or k > _INT32_MAX:
        return False
    return 64 * k < _INT32_MAX and max_m * k < _INT32_MAX


def select_kernel_id(m: int, n: int, k: int) -> Optional[int]:
    """Select the gfx938 kernel_id (0..13) for (M, N, K), or None to fall back."""
    if m <= 0 or n < 512 or k < 512 or (k & 255) != 0:
        return None
    max_m = min(m, 16 if m <= 16 else (32 if m <= 32 else (48 if m <= 48 else 32)))
    if not _within_offset_bounds(m, n, k, max_m=max_m):
        return None

    if m <= 16:
        # BM=16 kernels:
        # 0: ck2b_16, 1: ck2b_32, 2: ck2b_48, 3: h4_64_s1, 4: h4_64_s0
        if n >= 65536:
            return 4
        if n >= 10240:
            return 3
        if n >= 4608 and k >= 2048:
            return 2
        if n >= 2560 and k >= 2048:
            return 1
        return 0

    if m <= 32:
        # BM=32 kernels:
        # 5: ck2b_16, 6: ck2b_32, 7: ck2b_48, 8: h4_64_s1, 9: h4_64_s0
        if n >= 65536 or (n >= 24576 and k >= 4096):
            return 9
        if n >= 10240:
            return 8
        if n >= 4608 and k >= 2048:
            return 7
        if n > 2048:
            return 6
        return 5

    if m <= 48:
        # At 33..48, hipBLASLt excels on N<=8192; native HIP wins on wide N>=10240 (K>=1536)
        # and N in (1920, 2560]. Other shapes fall back cleanly via None.
        if n >= 24576 and k >= 2048:
            return 12
        if n >= 10240 and k >= 1536:
            return 13
        if 1920 < n <= 2560 and k >= 2048:
            return 7
        return None

    # M > 48: valid fallback when try_hip_scaled_mm is invoked directly;
    # vllm_scaled_mm.py dispatch() gates HIP GEMM to 1 <= M <= 48.
    if n >= 65536 or (n >= 24576 and k >= 4096):
        return 9
    if n >= 10240:
        return 8
    return 6


def try_hip_scaled_mm(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    kernel_id: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Execute native gfx938 HIP INT8 W8A8 GEMM: out[M, N] = bf16((A @ W^T) * sa[:,None] * sw[None,:] + bias)."""
    if not _hip_gemm_enabled():
        return None
    if not (
        isinstance(a, torch.Tensor)
        and isinstance(w_nk, torch.Tensor)
        and isinstance(sa, torch.Tensor)
        and isinstance(sw, torch.Tensor)
    ):
        return None
    if bias is not None and not isinstance(bias, torch.Tensor):
        return None
    if a.ndim != 2 or w_nk.ndim != 2:
        return None
    if not (a.is_cuda and w_nk.is_cuda and sa.is_cuda and sw.is_cuda):
        return None
    if w_nk.device != a.device or sa.device != a.device or sw.device != a.device:
        return None
    if not _device_supported(a.device):
        return None
    if a.dtype != torch.int8 or w_nk.dtype != torch.int8:
        return None
    if sa.dtype != torch.float32 or sw.dtype != torch.float32:
        return None
    if not (a.is_contiguous() and w_nk.is_contiguous() and sa.is_contiguous() and sw.is_contiguous()):
        return None

    m, k = a.shape
    n, wk = w_nk.shape
    if k != wk or m <= 0 or n <= 0 or k < 256 or (k & 255) != 0:
        return None
    if not _within_offset_bounds(m, n, k, max_m=min(m, 48)):
        return None
    if sa.numel() != m or sw.numel() != n:
        return None

    bias_kind = 0
    if bias is not None:
        if not (bias.is_cuda and bias.device == a.device and bias.ndim == 1 and bias.shape[0] == n and bias.is_contiguous()):
            return None
        if bias.dtype == torch.bfloat16:
            bias_kind = 1
        elif bias.dtype == torch.float32:
            bias_kind = 2
        else:
            return None

    kid = select_kernel_id(m, n, k) if kernel_id is None else int(kernel_id)
    if kid is None or kid < 0 or kid > 13:
        return None

    # Capture is a property of the current device's stream. Direct callers
    # need the same guard as the vLLM bridge, including during a cold load.
    with torch.cuda.device(a.device):
        lib = _compile_or_load_library()
        if lib is None:
            return None

        # HIP reads physical storage, including for contiguous negative views.
        a, w_nk = a.resolve_neg(), w_nk.resolve_neg()
        sa, sw = sa.resolve_neg(), sw.resolve_neg()
        if bias is not None:
            bias = bias.resolve_neg()
        bias_ptr = 0 if bias is None else int(bias.data_ptr())
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        stream_ptr = int(torch.cuda.current_stream(a.device).cuda_stream)
        rc = lib.hcu_int8_hip_run(
            ctypes.c_void_p(stream_ptr),
            ctypes.c_int(kid),
            ctypes.c_void_p(int(a.data_ptr())),
            ctypes.c_void_p(int(w_nk.data_ptr())),
            ctypes.c_void_p(int(sa.data_ptr())),
            ctypes.c_void_p(int(sw.data_ptr())),
            ctypes.c_void_p(bias_ptr),
            ctypes.c_int(bias_kind),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_int(m),
            ctypes.c_int(n),
            ctypes.c_int(k),
        )
    if rc < 0:
        return None
    if rc > 0:
        raise RuntimeError(
            f"hcu_int8_hip_run launch failed: kernel_id={kid} shape=({m}, {n}, {k}) hipError={rc}"
        )
    return out
