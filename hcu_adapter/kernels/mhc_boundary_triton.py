# SPDX-License-Identifier: Apache-2.0
"""Two-stage gfx938 mHC boundary with the serving BF16 storage boundary.

Adapted from SGLang mhc_boundary_hip.py (Apache-2.0), source SHA256
58ef20e278484a8d8b47f522aa742b8b1757c0fe5bf3e574e100f1bdd2b6f602. Preserve this serving implementation's distinct Post FMA
and BF16 storage boundaries; no Core or provider symbols are changed.
"""
import logging
import math
import os
import sys
import time
import weakref
from importlib import import_module

import torch
import triton
import triton.language as tl

from hcu_adapter.infra.kill_switch import op_disabled

_LOG = logging.getLogger('hcu.adapter')
_PACKED_FN_CACHE = {}
_LIGHTOP_STAGE2_MODULES = ('lightop', 'lightop.attention', 'lightop.attention.mhc')
_LIGHTOP_STAGE2_STATE = None


def _pack_dense_fn(fn, block_k=32):
    slices = 5120 // block_k
    padded = torch.zeros((32, 4, slices, block_k), dtype=torch.float32, device=fn.device)
    padded[:24] = fn.view(24, 4, slices, block_k)
    return padded.permute(2, 1, 3, 0).contiguous()


def _alloc_packed_fn(fn, block_k=32):
    slices = 5120 // block_k
    with torch.inference_mode(False):
        with torch.no_grad():
            return torch.empty((slices, 4, block_k, 32), dtype=torch.float32, device=fn.device)


def _fn_matches_cache(fn, block_k, packed):
    if not isinstance(fn, torch.Tensor):
        return False
    slices = 5120 // block_k
    return (tuple(fn.shape) == (24, 20480)
            and fn.dtype == torch.float32
            and fn.is_cuda
            and tuple(packed.shape) == (slices, 4, block_k, 32)
            and packed.dtype == torch.float32
            and packed.device == fn.device)


def _refresh_cached_weights(*, mark_dirty):
    for key, entry in list(_PACKED_FN_CACHE.items()):
        ref, _version, _dirty, (packed, event, stream_id) = entry
        fn = ref()
        block_k = key[1]
        if fn is None or not _fn_matches_cache(fn, block_k, packed):
            _PACKED_FN_CACHE.pop(key, None)
            continue
        try:
            version = fn._version
        except RuntimeError:
            _PACKED_FN_CACHE.pop(key, None)
            continue
        if torch.cuda.is_current_stream_capturing():
            entry[2] = True
            continue
        stream = torch.cuda.current_stream(fn.device)
        if stream.cuda_stream != stream_id:
            stream.wait_event(event)
            packed.record_stream(stream)
        with torch.inference_mode():
            packed.copy_(_pack_dense_fn(fn, block_k))
        event = torch.cuda.Event()
        event.record(stream)
        entry[1] = version
        entry[2] = mark_dirty
        entry[3] = (packed, event, stream.cuda_stream)


def invalidate_packed_weights():
    """Refresh live cached packed fn tensors in-place before an in-place mutation."""
    _refresh_cached_weights(mark_dirty=True)


def refresh_packed_weights():
    """Refresh live cached packed fn tensors in-place after weight mutation completes."""
    _refresh_cached_weights(mark_dirty=False)


def _pack_fn(fn, block_k=32):
    """Pack dense fn [24, 20480] FP32 -> [5120 // block_k, 4, block_k, 32] FP32.

    Keyed by (id(fn), block_k) with version-counter + dirty-flag verification
    and weakref cleanup. When fn._version advances or weights are invalidated,
    refresh the existing cached buffer in-place via .copy_() so already-captured
    HIP graphs continue reading updated weights at the same device address.
    If a tensor has no version counter, shape/device changes, or stream capture
    is active without a clean cached entry, pack into a private buffer.
    """
    if torch.is_inference(fn):
        return _pack_dense_fn(fn, block_k)
    key = (id(fn), block_k)
    stream = torch.cuda.current_stream(fn.device)
    try:
        version = fn._version
    except RuntimeError:
        _PACKED_FN_CACHE.pop(key, None)
        return _pack_dense_fn(fn, block_k)

    entry = _PACKED_FN_CACHE.get(key)
    if entry is not None:
        ref, cached_version, dirty, (packed, event, stream_id) = entry
        if ref() is fn and _fn_matches_cache(fn, block_k, packed):
            refresh = cached_version != version or dirty
            if torch.cuda.is_current_stream_capturing():
                # Capture records writes for later replay. It cannot publish a
                # refreshed shared buffer to eager callers or an older graph.
                return _pack_dense_fn(fn, block_k) if refresh else packed
            if stream.cuda_stream != stream_id:
                stream.wait_event(event)
                packed.record_stream(stream)
            if refresh:
                with torch.inference_mode():
                    packed.copy_(_pack_dense_fn(fn, block_k))
                event = torch.cuda.Event()
                event.record(stream)
                entry[1] = version
                entry[2] = False
                entry[3] = (packed, event, stream.cuda_stream)
            return packed
        _PACKED_FN_CACHE.pop(key, None)

    if torch.cuda.is_current_stream_capturing():
        return _pack_dense_fn(fn, block_k)
    packed = _alloc_packed_fn(fn, block_k)
    with torch.inference_mode():
        packed.copy_(_pack_dense_fn(fn, block_k))
    event = torch.cuda.Event()
    event.record(stream)
    ref = weakref.ref(
        fn,
        lambda r, k=key: _PACKED_FN_CACHE.pop(k, None)
        if (_PACKED_FN_CACHE.get(k) or (None,))[0] is r else None,
    )
    _PACKED_FN_CACHE[key] = [ref, version, False, (packed, event, stream.cuda_stream)]
    return packed


def _lightop_stage2_state():
    global _LIGHTOP_STAGE2_STATE
    modules = tuple(sys.modules.get(name) for name in _LIGHTOP_STAGE2_MODULES)
    exports = vars(modules[-1]) if modules[-1] is not None else {}
    owners = modules + (exports.get('mhc_stage2_dual'), exports.get('supports_mhc_stage2_dual'))
    state = _LIGHTOP_STAGE2_STATE
    if (state is None or state['pid'] != os.getpid()
            or any(old is not new for old, new in zip(state['owners'], owners))):
        # Keep owners alive so replacement cannot recycle an object's identity.
        state = {'pid': os.getpid(), 'owners': owners, 'unavailable': False, 'warnings': {}}
        _LIGHTOP_STAGE2_STATE = state
    return state


def _warn_lightop_stage2(message, error):
    warnings = _lightop_stage2_state()['warnings']
    now = time.monotonic()
    previous = warnings.get(message)
    if previous is None or now - previous >= 60:
        warnings[message] = now
        _LOG.warning(message, error)


def stage2_lightop_available(device=None):
    """Probe capability per call; cache only missing modules/exports per process owner."""
    if op_disabled('vllm_mhc_stage2'):
        return None
    if _lightop_stage2_state()['unavailable']:
        return None
    message = 'LightOp mhc_stage2_dual capability probe failed, falling back: %s'
    try:
        module = import_module('lightop.attention.mhc')
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        if isinstance(error, ModuleNotFoundError) and error.name in _LIGHTOP_STAGE2_MODULES:
            _lightop_stage2_state()['unavailable'] = True
        _warn_lightop_stage2(message, error)
        return None
    try:
        mhc_stage2_dual = getattr(module, 'mhc_stage2_dual', None)
        supports_mhc_stage2_dual = getattr(module, 'supports_mhc_stage2_dual', None)
        if not callable(mhc_stage2_dual) or not callable(supports_mhc_stage2_dual):
            _lightop_stage2_state()['unavailable'] = True
            _warn_lightop_stage2(message, ImportError('LightOp Stage-2 callable exports unavailable'))
            return None
        if not supports_mhc_stage2_dual(device):
            return None
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        _warn_lightop_stage2(message, error)
        return None
    return mhc_stage2_dual


def _norm_supported(residual, norm_weight, norm_eps):
    if norm_weight is None:
        return True
    return (isinstance(norm_weight, torch.Tensor)
            and norm_weight.is_cuda and norm_weight.device == residual.device
            and norm_weight.dtype == torch.bfloat16
            and tuple(norm_weight.shape) == (5120,) and norm_weight.is_contiguous()
            and norm_weight.data_ptr() % 16 == 0
            and not norm_weight.is_neg() and not norm_weight.is_conj()
            and isinstance(norm_eps, (int, float))
            and math.isfinite(norm_eps) and norm_eps >= 0)


def supported(residual, fn, scale, base, previous, x, post_in, comb_in,
              rms_eps, pre_eps, sinkhorn_eps, post_mult, repeat,
              norm_weight=None, norm_eps=1e-6):
    """Bound the serving seam; unsupported callers keep their existing path."""
    core = (residual, fn, scale, base)
    if (not all(isinstance(value, torch.Tensor) for value in core)
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')
            or torch.get_float32_matmul_precision() != 'highest'
            # This kernel shares EPS between pre and Sinkhorn; their equality
            # is an arithmetic constraint, independent of model defaults.
            or pre_eps != sinkhorn_eps
            or not all(isinstance(v, (int, float)) and math.isfinite(v)
                       for v in (rms_eps, pre_eps, sinkhorn_eps, post_mult))
            or rms_eps < 0 or pre_eps <= 0
            or type(repeat) is not int or repeat < 1
            or residual.ndim != 3 or residual.shape[1:] != (4, 5120)
            or residual.shape[0] <= 0 or residual.dtype != torch.bfloat16
            or fn.shape != (24, 20480) or fn.dtype != torch.float32
            or scale.shape != (3,) or base.shape != (24,)
            or scale.dtype != torch.float32 or base.dtype != torch.float32):
        return False
    if not _norm_supported(residual, norm_weight, norm_eps):
        return False
    m = residual.shape[0]
    tensors = list(core)
    if x is not None:
        post_tensors = (x, post_in, comb_in)
        if (not all(isinstance(value, torch.Tensor) for value in post_tensors)
                or x.dtype != torch.bfloat16 or x.shape != (m, 5120)
                or post_in.shape not in ((m, 4), (m, 4, 1))
                or comb_in.shape != (m, 4, 4)
                or post_in.dtype != torch.float32 or comb_in.dtype != torch.float32):
            return False
        tensors.extend(post_tensors)
    elif norm_weight is None:
        return False
    if previous is not None:
        if (not isinstance(previous, torch.Tensor) or previous.shape != (m, 4)
                or previous.dtype != torch.float32):
            return False
        tensors.append(previous)
    if not all(value.is_cuda and value.device == residual.device and value.is_contiguous()
               and not value.is_neg() and not value.is_conj() for value in tensors):
        return False
    props = torch.cuda.get_device_properties(residual.device)
    return props.gcnArchName.split(':')[0] == 'gfx938'


@triton.jit
def _mix_row(
    row,
    part_mix_ptr,
    part_sq_ptr,
    scratch_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SLICES_PAD: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    """_hc_mix_reduce_sinkhorn_kernel for one row with a tree fixed by NUM_SLICES; scratch_ptr
    ([m, 32] fp32) round-trips the reduced mixes so the sinkhorn starts from a plain layout."""
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]

    s_idx = tl.arange(0, SLICES_PAD)
    s_ok = s_idx < NUM_SLICES
    off = (s_idx * m + row) * MIX
    a_pre = tl.sum(
        tl.load(
            part_mix_ptr + off[:, None] + j[None, :],
            mask=s_ok[:, None],
            other=0.0,
        ),
        axis=0,
    )
    a_post = tl.sum(
        tl.load(
            part_mix_ptr + off[:, None] + HC + j[None, :],
            mask=s_ok[:, None],
            other=0.0,
        ),
        axis=0,
    )
    a_comb = tl.sum(
        tl.load(
            part_mix_ptr
            + off[:, None, None]
            + 2 * HC
            + jj[None, :, :] * HC
            + kk[None, :, :],
            mask=s_ok[:, None, None],
            other=0.0,
        ),
        axis=0,
    )
    sq = tl.sum(tl.load(part_sq_ptr + s_idx * m + row, mask=s_ok, other=0.0), axis=0)
    sp = scratch_ptr + row * 32
    tl.store(sp + j, a_pre)
    tl.store(sp + HC + j, a_post)
    tl.store(sp + 2 * HC + jj * HC + kk, a_comb)
    tl.debug_barrier()
    a_pre = tl.load(sp + j)
    a_post = tl.load(sp + HC + j)
    a_comb = tl.load(sp + 2 * HC + jj * HC + kk)
    rsqrt = tl.rsqrt(sq * inv_k + rms_eps)

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    pre = tl.sigmoid(a_pre * rsqrt * s0 + tl.load(base_ptr + j)) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = POST_MULT * tl.sigmoid(a_post * rsqrt * s1 + tl.load(base_ptr + HC + j))
    tl.store(post_ptr + row * HC + j, post)

    comb = a_comb * rsqrt * s2 + tl.load(base_ptr + 2 * HC + jj * HC + kk)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


@triton.jit
def _mix_reduce(
    part_mix_ptr,
    part_sq_ptr,
    scratch_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SLICES_PAD: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    """One program per row of _mix_row (fallback Stage 2 when LightOp is off/unavailable)."""
    _mix_row(
        tl.program_id(0),
        part_mix_ptr,
        part_sq_ptr,
        scratch_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        m,
        inv_k,
        rms_eps,
        MIX=MIX,
        HC=HC,
        NUM_SLICES=NUM_SLICES,
        SLICES_PAD=SLICES_PAD,
        ITERS=ITERS,
        EPS=EPS,
        POST_MULT=POST_MULT,
    )


@triton.jit
def _boundary_partials_packed(
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_packed_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    M,
    H: tl.constexpr,
    x_stride_m,
    res_stride_m,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_POST: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
):
    """Fused Stage 1 over packed fn [SLICES, 4, BLOCK_K, 32] FP32."""
    tl.static_assert(HC == 4, "HC must be 4")
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_h = pid_t * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, MIX_PAD)
    mask_n = offs_n < MIX
    m2 = mask_m[:, None]

    if HAS_POST:
        xa = tl.load(x_ptr + offs_m[:, None] * x_stride_m + offs_h[None, :], mask=m2, other=0.0).to(tl.float32)
        r_off = offs_m[:, None] * res_stride_m + offs_h[None, :]
        r0 = tl.load(res_ptr + r_off + 0 * H, mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(res_ptr + r_off + 1 * H, mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(res_ptr + r_off + 2 * H, mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(res_ptr + r_off + 3 * H, mask=m2, other=0.0).to(tl.float32)
        cj = tl.arange(0, HC)
        post_tile = tl.load(post_in_ptr + offs_m[:, None] * HC + cj[None, :], mask=m2, other=0.0).to(tl.float32)
        cc = tl.arange(0, HC * HC)
        comb_tile = tl.load(comb_in_ptr + offs_m[:, None] * (HC * HC) + cc[None, :], mask=m2, other=0.0).to(tl.float32)
    if HAS_COMBINE:
        pj = tl.arange(0, HC)
        pre_tile = tl.load(pre_prev_ptr + offs_m[:, None] * HC + pj[None, :], mask=m2, other=0.0).to(tl.float32)
        y = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    w_base = (w_packed_ptr + pid_t * (HC * BLOCK_K * MIX_PAD)
              + tl.arange(0, BLOCK_K)[:, None] * MIX_PAD + offs_n[None, :])
    for k in tl.static_range(HC):
        if HAS_POST:
            pk = tl.sum(tl.where((cj == k)[None, :], post_tile, 0.0), axis=1)
            c0 = tl.sum(tl.where((cc == 0 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c1 = tl.sum(tl.where((cc == 1 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c2 = tl.sum(tl.where((cc == 2 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c3 = tl.sum(tl.where((cc == 3 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            mixed = tl.fma(r0, c0[:, None], 0.0)
            mixed = tl.fma(r1, c1[:, None], mixed)
            mixed = tl.fma(r2, c2[:, None], mixed)
            mixed = tl.fma(r3, c3[:, None], mixed)
            v = mixed + xa * pk[:, None]
            vb = v.to(res_out_ptr.dtype.element_ty)
            tl.store(
                res_out_ptr + offs_m[:, None] * (HC * H) + k * H + offs_h[None, :],
                vb,
                mask=m2,
            )
            xt = vb.to(tl.float32)
        else:
            xt = tl.load(
                res_ptr + offs_m[:, None] * res_stride_m + k * H + offs_h[None, :],
                mask=m2,
                other=0.0,
            ).to(tl.float32)
        if HAS_COMBINE:
            pp = tl.sum(tl.where((pj == k)[None, :], pre_tile, 0.0), axis=1)
            y += pp[:, None] * xt
        w_tile = tl.load(w_base + k * (BLOCK_K * MIX_PAD))
        acc += tl.dot(xt, w_tile, input_precision='ieee')
        sq += tl.sum(xt * xt, axis=1)
    tl.store(
        part_mix_ptr + (pid_t * M + offs_m[:, None]) * MIX + offs_n[None, :],
        acc,
        mask=m2 & mask_n[None, :],
    )
    tl.store(part_sq_ptr + pid_t * M + offs_m, sq, mask=mask_m)
    if HAS_COMBINE:
        tl.store(
            y_ptr + offs_m[:, None] * H + offs_h[None, :],
            y.to(y_ptr.dtype.element_ty),
            mask=m2,
        )


@torch.inference_mode()
def boundary_with_norm(residual, fn, scale, base, previous, x=None, post_in=None, comb_in=None,
                       rms_eps=1.e-20, *, block_k=32, warps=None,
                       norm_weight=None, norm_eps=1e-6,
                       emit_int8=False, post_mult=2.0, eps=1e-6, repeat=20):
    """Fused 2-launch mHC boundary + exact RMSNorm + dynamic INT8.

    Returns (updated, post, comb, layer_or_normed, pre, q_out, q_scales).
    When has_post is False (x is None), updated is None so callers can keep
    custom ops non-aliasing without returning input residual directly.
    When norm_weight is None, q_out and q_scales are None and layer_or_normed is
    the unnormalized BF16 collapse. When norm_weight is provided, Stage 2 runs
    LightOp mhc_stage2_dual (concurrent exact hipcub::BlockReduce RMSNorm/INT8
    and DPP4 Sinkhorn), or cleanly falls back to Triton _mix_reduce + rms_int8_cpp /
    rms_norm when Stage-2 is disabled, slices are outside (80, 160), or LightOp
    is unavailable/unsupported.
    """
    m, hc, h = residual.shape
    has_post = x is not None
    has_combine = previous is not None

    slices = h // block_k
    if m <= 48:
        block_m, default_warps = 16, 2
    elif m <= 64:
        block_m, default_warps = 32, 4
    else:
        block_m, default_warps = 64, 4
    if warps is None:
        warps = default_warps

    fn_packed = _pack_fn(fn, block_k)
    mix = torch.empty((slices, m, 24), device=residual.device, dtype=torch.float32)
    square = torch.empty((slices, m), device=residual.device, dtype=torch.float32)
    updated = torch.empty_like(residual) if has_post else None
    res_out_arg = updated if has_post else residual
    layer_buf = (torch.empty((m, h), device=residual.device, dtype=torch.bfloat16)
                 if has_combine else res_out_arg)

    _boundary_partials_packed[(triton.cdiv(m, block_m), slices)](
        x if has_post else residual,
        residual,
        post_in if has_post else square,
        comb_in if has_post else square,
        previous if has_combine else square,
        fn_packed,
        res_out_arg,
        layer_buf,
        mix,
        square,
        m,
        h,
        x.stride(0) if has_post else residual.stride(0),
        residual.stride(0),
        HC=4,
        MIX=24,
        MIX_PAD=32,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        HAS_POST=has_post,
        HAS_COMBINE=has_combine,
        num_warps=warps,
        num_stages=1,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    # A singleton-row slice is already contiguous and would alias updated.
    # Custom-op outputs require independent storage even when M == 1.
    layer = (layer_buf if has_combine else
             res_out_arg[:, 0].clone(memory_format=torch.contiguous_format))

    stage2_fn = (
        stage2_lightop_available(residual.device)
        if slices in (80, 160)
        else None
    )
    if stage2_fn is not None and (
            norm_weight is None
            or (layer.data_ptr() % 16 == 0
                and norm_weight.is_contiguous()
                and norm_weight.data_ptr() % 16 == 0)):
        try:
            pre, post, comb, y_out, q_out, q_scales = stage2_fn(
                mix, square, scale, base,
                layer if norm_weight is not None else None,
                norm_weight,
                float(rms_eps), float(eps), float(post_mult), float(norm_eps),
                int(repeat), bool(emit_int8 and norm_weight is not None),
            )
            out_layer = y_out if norm_weight is not None else layer
            return updated, post, comb, out_layer, pre, q_out, q_scales
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError) as error:
            _warn_lightop_stage2(
                'LightOp mhc_stage2_dual rejected call, falling back to Triton Stage-2: %s',
                error,
            )

    # Fallback Stage 2 (Triton _mix_reduce + rms_int8_cpp / rms_norm).
    scratch = torch.empty((m, 32), device=residual.device, dtype=torch.float32)
    pre = torch.empty((m, 4), device=residual.device, dtype=torch.float32)
    post = torch.empty((m, 4, 1), device=residual.device, dtype=torch.float32)
    comb = torch.empty((m, 4, 4), device=residual.device, dtype=torch.float32)
    _mix_reduce[(m,)](
        mix, square, scratch, scale, base, pre, post, comb, m, 1. / 20480, rms_eps,
        MIX=24, HC=4, NUM_SLICES=slices, SLICES_PAD=triton.next_power_of_2(slices),
        ITERS=repeat, EPS=eps, POST_MULT=post_mult, num_warps=4, enable_fp_fusion=False,
    )
    if norm_weight is not None:
        if emit_int8:
            from .rms_int8_cpp import module as rms_int8_mod
            y_out, q_out, q_scales = rms_int8_mod().apply(layer, norm_weight, float(norm_eps))
            return updated, post, comb, y_out, pre, q_out, q_scales
        from vllm.ir.ops.layernorm import rms_norm
        y_out = rms_norm(layer, norm_weight, float(norm_eps))
        return updated, post, comb, y_out, pre, None, None
    return updated, post, comb, layer, pre, None, None


@torch.inference_mode()
def boundary(residual, fn, scale, base, previous, x=None, post_in=None, comb_in=None,
             rms_eps=1.e-20,
             *, block_k=64, warps=4, post_mult=2.0, eps=1e-6, repeat=20):
    """Return updated residual,post,comb,collapsed BF16 input,and next pre."""
    m, hc, h = residual.shape
    assert residual.is_cuda and residual.is_contiguous() and residual.dtype == torch.bfloat16
    assert hc == 4 and h == 5120 and m > 0
    assert tuple(fn.shape) == (24, 20480) and fn.dtype == torch.float32 and fn.is_contiguous()
    assert scale.shape == (3,) and base.shape == (24,) and scale.dtype == base.dtype == torch.float32
    assert block_k in (32, 64, 128, 256) and warps in (2, 4)
    assert torch.get_float32_matmul_precision() == 'highest' and not torch.is_autocast_enabled('cuda')
    props = torch.cuda.get_device_properties(residual.device)
    assert props.gcnArchName.split(':')[0] == 'gfx938'
    has_post = x is not None
    if has_post:
        assert x.shape == (m, h) and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert post_in.shape in ((m, 4), (m, 4, 1)) and comb_in.shape == (m, 4, 4)
        assert post_in.dtype == comb_in.dtype == torch.float32
    if previous is not None:
        assert previous.shape == (m, 4) and previous.dtype == torch.float32 and previous.is_contiguous()
    tensors = [residual, fn, scale, base] + ([previous] if previous is not None else [])
    tensors += [x, post_in, comb_in] if has_post else []
    assert all(value.device == residual.device and value.is_contiguous() for value in tensors)
    updated, post, comb, layer, pre, _, _ = boundary_with_norm(
        residual, fn, scale, base, previous, x, post_in, comb_in, rms_eps,
        block_k=block_k, warps=warps,
        post_mult=post_mult, eps=eps, repeat=repeat,
    )
    return (residual if updated is None else updated), post, comb, layer, pre
