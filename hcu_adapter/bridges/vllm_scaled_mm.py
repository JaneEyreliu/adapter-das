# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Install a narrow execution bridge for the official FP8/INT8 Triton providers.

Public linear registration appends providers and cannot replace the existing
INT8 fallback's execution backend. Bind its shared module global instead of
copying native apply/load/quantization or changing selector priority. All math
and metadata admission remain in the framework-free kernel module.
"""
from __future__ import annotations

from importlib import import_module
import inspect
import logging
import sys

_LOG = logging.getLogger('hcu.adapter')
_MARKER = '_hcu_lightop_scaled_mm'


def _piecewise_capture_group() -> int:
    """Share one hipBLASLt capture handle per stream across serial PIECEWISE segments.

    Under FULL_AND_PIECEWISE, vLLM captures ~20 PIECEWISE sizes (~41 graph
    segments each) before FULL graphs. Grouping those strictly serial segments
    prevents PIECEWISE capture from exhausting the capture-handle budget before
    Target FULL and Draft FULL graphs are recorded.
    """
    bcg = sys.modules.get('vllm.compilation.breakable_cudagraph')
    if bcg is not None:
        cls = getattr(bcg, 'BreakableCUDAGraphCapture', None)
        if cls is not None and cls.is_active():
            return 1
    fc_mod = sys.modules.get('vllm.forward_context')
    if fc_mod is not None:
        is_avail = getattr(fc_mod, 'is_forward_context_available', None)
        if callable(is_avail) and is_avail():
            mode = getattr(fc_mod.get_forward_context(), 'cudagraph_runtime_mode', None)
            if getattr(mode, 'name', None) == 'PIECEWISE':
                return 1
    return 0


def _markov_uses_lt(rows, device):
    # W2 has K=256, below the native HIP GEMM minimum. A warmed LT plan
    # and official Triton use different FP32 scaling orders.
    import torch
    from hcu_adapter.kernels.int8_scaled_mm_cpp import current_lt_route

    with torch.cuda.device(device):
        group = _piecewise_capture_group() if torch.cuda.is_current_stream_capturing() else 0
        return current_lt_route(rows, 129280, 256, device, capture_group=group)


def install() -> bool:
    from hcu_adapter.infra import registry
    from hcu_adapter.infra import hcu_config, hcu_env
    from hcu_adapter.bridges.vllm import detect_hcu, VllmCompatibilityError
    from hcu_adapter.infra.kill_switch import op_disabled

    detection = detect_hcu()
    if not detection.detected or detection.architecture not in ('gfx936', 'gfx938'):
        return False
    choice = hcu_config.load()['ops'].get('vllm_scaled_mm', 'auto')
    disabled = not hcu_env.vllm_custom_ops_allowed() or op_disabled('vllm_scaled_mm')
    module = import_module('vllm.model_executor.kernels.linear.scaled_mm.triton')
    installed = getattr(module, _MARKER, None)
    if installed is not None:
        binding, policy = installed
        if module.triton_scaled_mm is not binding or policy != (choice, disabled):
            raise VllmCompatibilityError('HCU scaled-MM binding/policy changed; start a fresh process')
        return False
    if disabled or choice == 'triton':
        return False
    if choice not in ('auto', 'lightop'):
        raise VllmCompatibilityError('Unsupported vllm_scaled_mm backend: ' + choice)
    try:
        vendor = import_module('lightop.gemm_ops').hipblaslt_w8a8_channelwise_gemm
    except (ImportError, AttributeError) as exc:
        if choice == 'auto':
            _LOG.info('HCU scaled-MM: LightOp unavailable; retain official Triton')
            return False
        raise VllmCompatibilityError('LightOp scaled-MM explicitly requested but unavailable') from exc
    expected = ('a','b','scale_a','scale_b','m','n','k','transpose_flag','out_dtype','bias')
    if tuple(inspect.signature(vendor).parameters) != expected:
        raise VllmCompatibilityError('LightOp channelwise GEMM ABI changed')
    original = module.triton_scaled_mm
    parameters = tuple(inspect.signature(original).parameters.values())
    if (tuple(p.name for p in parameters[:6]) != ('input','weight','scale_a','scale_b','out_dtype','bias')
            or any(p.default is inspect.Parameter.empty for p in parameters[6:])):
        raise VllmCompatibilityError('Official Triton scaled-MM ABI changed')
    fp8 = getattr(getattr(module, 'TritonFP8ScaledMMLinearKernel', None),
                  'apply_scaled_mm', None)
    # v0.32 calls the shared global directly; v0.33 delegates via a custom-op
    # implementation. Preserve each host's methods and reject unknown ownership.
    int8 = getattr(module, '_int8_scaled_mm_func', None)
    if int8 is None:
        int8 = getattr(getattr(module, 'TritonInt8ScaledMMLinearKernel', None),
                       'apply_weights', None)
    if any(getattr(fn, '__globals__', None) is not vars(module)
           or 'triton_scaled_mm' not in getattr(getattr(fn, '__code__', None), 'co_names', ())
           for fn in (fp8, int8)):
        if choice == 'auto':
            _LOG.info('HCU scaled-MM: unsupported host call site; retain official Triton')
            return False
        raise VllmCompatibilityError('Official FP8/INT8 shared GEMM call site changed')

    import torch
    from hcu_adapter.kernels.scaled_mm_lightop import scaled_mm, supported
    from hcu_adapter.kernels.int8_hip_gemm_cpp import try_hip_scaled_mm
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import try_scaled_mm
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as try_int8_lt

    architecture = detection.architecture
    native_warmed_devices = set()

    def try_int8_scaled_mm(a, weight, sa, sb):
        # Capture groups belong to hipBLASLt. Resolve the group only when
        # this provider is actually called, on the input device's stream.
        if torch.cuda.is_current_stream_capturing():
            group = _piecewise_capture_group()
            if group:
                return try_int8_lt(a, weight, sa, sb, capture_group=group)
        return try_int8_lt(a, weight, sa, sb)

    # Opaque to Dynamo; actual dispatch uses concrete runtime dimensions. The
    # original Triton INT8 custom op remains intact and delegates here as well.
    def dispatch(A: torch.Tensor, B: torch.Tensor, As: torch.Tensor,
                 Bs: torch.Tensor, out_dtype: torch.dtype,
                 bias: torch.Tensor | None = None) -> torch.Tensor:
        if supported(A, B, As, Bs, out_dtype, bias, architecture):
            # The vendor handle and capture predicate both follow the tensor device.
            with torch.cuda.device(A.device):
                if A.dtype == torch.int8 and architecture == 'gfx938':
                    # Official Triton indexes scales at unit stride. Keep the
                    # original shapes and the same values on cold and hot paths.
                    As = As.resolve_neg().contiguous()
                    Bs = Bs.resolve_neg().contiguous()
                    try_hip = 1 <= A.shape[0] <= 48
                    if out_dtype == torch.bfloat16 and (try_hip or bias is None):
                        # The HIP provider selects a kernel before loading its
                        # library. Share the expanded scales with hipBLASLt on a miss.
                        sa = As.reshape(-1, 1).expand(A.shape[0], 1).contiguous()
                        sb = Bs.reshape(-1, 1).expand(B.shape[1], 1).contiguous()
                        weight = B.t()
                        if try_hip:
                            optimized = try_hip_scaled_mm(A, weight, sa, sb, bias=bias)
                            if optimized is not None:
                                return optimized
                        if bias is None:
                            optimized = try_int8_scaled_mm(A, weight, sa, sb)
                            if optimized is not None:
                                return optimized
                    # PyTorch ignores singleton strides but Triton checks both
                    # matrices. Admission guarantees dense A and B.t(), so the
                    # canonical views preserve each address and storage offset.
                    if 1 in A.shape:
                        A = A.as_strided(A.shape, (A.shape[1], 1))
                    if 1 in B.shape:
                        B = B.as_strided(B.shape, (1, B.shape[0]))
                    # Never enter the installed legacy INT8 dispatch on a miss:
                    # it can report success with unwritten output. Qualification
                    # and official fallback cover all shapes without a blacklist.
                    return original(A, B, As, Bs, out_dtype, bias)
                capturing = torch.cuda.is_current_stream_capturing()
                if A.dtype == torch.float8_e4m3fn:
                    if not capturing and out_dtype == torch.bfloat16 and bias is None:
                        sa = As.reshape(-1, 1).expand(A.shape[0], 1).contiguous()
                        sb = Bs.reshape(-1, 1).expand(B.shape[1], 1).contiguous()
                        optimized = try_scaled_mm(A, B.t(), sa, sb)
                        if optimized is not None:
                            return optimized
                    # LightOp owns a single handle per device. Only the default
                    # eager stream may use it, including its first (warmup) call.
                    if capturing or torch.cuda.current_stream(A.device) != torch.cuda.default_stream(A.device):
                        # A contiguous singleton row can have stride (0, 1).
                        # Triton also validates the leading stride. Rebuild the
                        # view from the dense row without copying its storage.
                        if A.shape[0] == 1:
                            A = A[0].unsqueeze(0)
                        # Triton addresses scales by element offset, without strides.
                        return original(A, B, As.contiguous(), Bs.contiguous(), out_dtype, bias)
                elif A.device not in native_warmed_devices and not capturing:
                    scaled_mm(A, B, As, Bs, out_dtype, bias, gemm=vendor)
                    native_warmed_devices.add(A.device)
                return scaled_mm(A, B, As, Bs, out_dtype, bias, gemm=vendor)
        return original(A, B, As, Bs, out_dtype, bias)

    def fake(A, B, As, Bs, out_dtype, bias=None):
        return torch.empty((A.shape[0], B.shape[1]), dtype=out_dtype, device=A.device)

    op = torch.library.custom_op(
        'hcu_adapter::vllm_lightop_scaled_mm', dispatch, mutates_args=(),
        schema='(Tensor A, Tensor B, Tensor As, Tensor Bs, ScalarType out_dtype, Tensor? bias=None) -> Tensor',
    )
    op.register_fake(fake)

    def routed(input, weight, scale_a, scale_b, out_dtype, bias=None, *args, **kwargs):
        if args or kwargs:
            return original(input, weight, scale_a, scale_b, out_dtype, bias, *args, **kwargs)
        return op(input, weight, scale_a, scale_b, out_dtype, bias)

    registry.register(
        op='vllm_scaled_mm', impl='lightop',
        target=module.__name__ + '.triton_scaled_mm',
        mechanism=registry.MECH_REBIND, source=__name__,
        detail=f'{architecture}; native FP8/INT8 providers and loading preserved; '
               'token/channel LightOp with metadata fallback to official Triton',
    )
    if architecture == 'gfx938':
        routed._hcu_markov_uses_lt = _markov_uses_lt
    module.triton_scaled_mm = routed
    setattr(module, _MARKER, (routed, (choice, disabled)))
    _LOG.info('HCU scaled-MM: LightOp enabled on %s; unsupported contracts use official Triton', architecture)
    return True
