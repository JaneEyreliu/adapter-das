# SPDX-License-Identifier: Apache-2.0
"""Native BF16 inverse RoPE together with empty-row writeback."""
from __future__ import annotations

import logging
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_LOG = logging.getLogger('vllm.hcu_adapter')
_qualified_inverse_rope = {}
_preflight = {'refusal': None}


def inverse_rope_refusal():
    """Why the last preflight in this process refused the fused writeback; None if it did not."""
    return _preflight['refusal']


def _refuse(inputs, output, expected, rows, heads, with_extra):
    differing = int((output.view(torch.uint8) != expected.view(torch.uint8)).sum().item())
    _preflight['refusal'] = '%s: %d of %d output bytes differ from vLLM Core (rows=%d heads=%d extra=%s)' % (
        inputs, differing, output.numel() * 2, rows, heads, with_extra)
    _LOG.warning('HCU inverse RoPE preflight output differs from vLLM Core -- %s; fused writeback refused',
                 _preflight['refusal'])


def _native_entries(native):
    return (getattr(native, '_inverse_rope_gptj_kernel', None),
            getattr(native, 'rocm_inverse_rope_rows_', None))


def _native_matches(device):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    entries = _native_entries(native)
    if not all(callable(entry) for entry in entries):
        return False
    key = (os.getpid(), device, *entries)
    return key in _qualified_inverse_rope


def _selected_fma_mode(device):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    key = (os.getpid(), device, *_native_entries(native))
    return _qualified_inverse_rope.get(key, 1)


if triton is not None:
    from .mla_decode_rope_tiles_triton import _mask_copy_inverse_rope_heads

    @triton.jit
    def _mask_copy_inverse_rope(Result, Output, Main, Extra, Positions, CS,
                                HEADS: tl.constexpr, HAS_EXTRA: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        base = (row * HEADS + head) * 512
        count = tl.load(Main + row)
        if HAS_EXTRA:
            count += tl.load(Extra + row)
        n = tl.arange(0, 512)
        value = tl.load(Result + base + n, (n < 448) & (count > 0), other=0.)
        tl.store(Output + base + n, value, n < 448)
        pos = tl.load(Positions + row).to(tl.int64)
        k = tl.arange(0, 32)
        a = tl.load(Result + base + 448 + 2 * k, count > 0, other=0.).to(tl.float32)
        b = tl.load(Result + base + 448 + 2 * k + 1, count > 0, other=0.).to(tl.float32)
        cos = tl.load(CS + pos * 64 + k)
        sin = tl.load(CS + pos * 64 + 32 + k)
        # Keep the native expression and default fused arithmetic.
        # Empty rows rotate positive BF16 zeros too, preserving signed zeros.
        even = a * cos + b * sin
        odd = b * cos - a * sin
        tl.store(Output + base + 448 + 2 * k, even.to(tl.bfloat16))
        tl.store(Output + base + 448 + 2 * k + 1, odd.to(tl.bfloat16))


def _inverse_rope_cases(device, native_inverse_rope):
    """Yield one native-reference case at a time, releasing it before the next."""
    det_angle = torch.arange(256 * 32, device=device, dtype=torch.float32).reshape(256, 32) / 61
    det_cos_sin = torch.cat((det_angle.cos(), det_angle.sin()), dim=1)
    del det_angle
    for rows, heads in ((1, 64), (8, 128), (48, 64), (64, 128), (256, 64), (256, 128)):
        bits = torch.arange(rows * heads * 512, device=device, dtype=torch.int32)
        result = bits.to(torch.int16).view(torch.bfloat16).reshape(rows, heads, 512)
        del bits
        row = torch.arange(rows, device=device, dtype=torch.int32)
        for with_extra in (False, True):
            main = row % 3 - 1
            extra = row % 2 if with_extra else None
            live = main > 0 if extra is None else main + extra > 0
            positions = (255 - row).to(torch.int64) if with_extra else 255 - row
            expected = torch.where(live[:, None, None], result, 0.)
            native_inverse_rope(expected, positions, det_cos_sin, 64)
            yield ('deterministic angles', rows, heads, with_extra,
                   result, main, extra, positions, det_cos_sin, expected)
            del expected, main, extra, positions, live
        del result, row
    del det_cos_sin

    generator = torch.Generator(device=device).manual_seed(231211)
    for rows, heads in ((17, 64), (42, 128), (129, 64), (256, 128)):
        angle = torch.randn(512, 32, device=device, generator=generator)
        cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
        del angle
        for with_extra in (False, True):
            result = (torch.randn(rows, heads, 512, device=device, dtype=torch.float32,
                                  generator=generator) * .25).to(torch.bfloat16)
            main = torch.randint(-1, 3, (rows,), device=device, dtype=torch.int32,
                                 generator=generator)
            extra = (torch.randint(0, 3, (rows,), device=device, dtype=torch.int32,
                                   generator=generator) if with_extra else None)
            positions = torch.randint(0, 512, (rows,), device=device, dtype=torch.int64,
                                      generator=generator)
            live = main > 0 if extra is None else main + extra > 0
            expected = torch.where(live[:, None, None], result, 0.)
            native_inverse_rope(expected, positions, cos_sin, 64)
            yield ('random angles', rows, heads, with_extra,
                   result, main, extra, positions, cos_sin, expected)
            del result, expected, main, extra, positions, live
        del cos_sin


@torch.inference_mode()
def qualify_inverse_rope(device):
    """Check the installed inverse RoPE against fused BF16 writeback before capture."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    device = torch.device(device)
    if triton is None or device.type != 'cuda':
        return False
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if getattr(torch.cuda.get_device_properties(device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return False
    entries = _native_entries(native)
    if not all(callable(entry) for entry in entries):
        return False
    if _native_matches(device):
        return True
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            # Eliminate failing modes as each sample arrives. A surviving mode
            # must still pass all twenty cases byte-for-byte, in the same
            # preference order, without retaining all inputs/reference outputs.
            modes = [1, 3, 2, 4, 5, 0]
            for case in _inverse_rope_cases(device, entries[1]):
                label, rows, heads, with_extra, result, main, extra, positions, cos_sin, expected = case
                surviving = []
                for fma_mode in modes:
                    output = torch.empty_like(result)
                    _mask_copy_inverse_rope_heads[(rows, triton.cdiv(heads, 16))](
                        result, output, main, extra, positions, cos_sin,
                        heads, with_extra, 16, fma_mode, num_warps=4,
                        enable_fp_fusion=(fma_mode == 0))
                    if torch.equal(output.view(torch.uint8), expected.view(torch.uint8)):
                        surviving.append(fma_mode)
                    elif not surviving and fma_mode == modes[-1]:
                        _refuse(label, output, expected, rows, heads, with_extra)
                    del output
                if not surviving:
                    return False
                modes = surviving
                # Release caller references before the generator allocates the
                # next case; the generator also drops its previous references.
                del case, result, main, extra, positions, cos_sin, expected
            matched_mode = modes[0]
        except torch.cuda.OutOfMemoryError:
            raise
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as error:
            _preflight['refusal'] = 'preflight unavailable: %s' % error
            _LOG.warning('HCU inverse RoPE preflight unavailable: %s', error)
            return False
    _preflight['refusal'] = None
    _qualified_inverse_rope[(os.getpid(), device, *entries)] = matched_mode
    _LOG.info('HCU fused MLA inverse RoPE writeback admitted after native preflight (fma_mode=%d)',
              matched_mode)
    return True


def try_mask_copy_rope(result, output, main_lens, extra_lens, positions, cos_sin):
    if triton is None or positions is None or cos_sin is None:
        return False
    tensors = (result, output, main_lens, positions, cos_sin) + (() if extra_lens is None else (extra_lens,))
    if (result.ndim != 3 or not 0 < result.shape[0] <= 256
            or result.shape[1:] not in ((64, 512), (128, 512))
            or output is None or output.shape != result.shape
            or result.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
            or not all(t.is_cuda and t.device == result.device and t.is_contiguous()
                       and not t.is_neg() for t in tensors)
            or main_lens.shape != (result.shape[0],) or main_lens.dtype != torch.int32
            or (extra_lens is not None and (extra_lens.shape != main_lens.shape or extra_lens.dtype != torch.int32))
            or positions.shape != main_lens.shape or positions.dtype not in (torch.int32, torch.int64)
            or cos_sin.ndim != 2 or cos_sin.shape[0] == 0
            or cos_sin.shape[1] != 64 or cos_sin.dtype != torch.float32):
        return False
    if getattr(torch.cuda.get_device_properties(result.device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return False
    if not _native_matches(result.device):
        return False
    fma_mode = _selected_fma_mode(result.device)
    _mask_copy_inverse_rope_heads[(result.shape[0], triton.cdiv(result.shape[1], 16))](
        result, output, main_lens, extra_lens, positions, cos_sin,
        result.shape[1], extra_lens is not None, 16, fma_mode, num_warps=4,
        enable_fp_fusion=(fma_mode == 0))
    return True
