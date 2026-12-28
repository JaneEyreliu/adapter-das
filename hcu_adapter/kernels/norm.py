# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Backend facade（门面）: Validation and backend selection for norm; no numerical implementation."""

from .norm_emu import norm as _torch_norm


def norm(x, out, weight, residual, residual_out, sf, extra_sf, origin, *,
         backend, has_residual, eps, out_scale, do_fp8_cast,
         num_per_channels, col_packed, round_sf, use_packed_ue8m0,
         return_origin_out, shared_sf_block_m):
    import torch

    tensors = [x, out, weight]
    if has_residual:
        tensors.extend((residual, residual_out))
    if do_fp8_cast:
        tensors.append(sf)
    if return_origin_out:
        tensors.append(origin)
    if shared_sf_block_m:
        tensors.append(extra_sf)
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        raise ValueError("norm tensors must share one HCU device")
    if x.ndim != 3 or out.shape != x.shape or weight.shape != (x.shape[-1],):
        raise ValueError("Expected x/out[B,M,D] and weight[D]")
    if x.dtype not in (torch.bfloat16, torch.float32) or weight.dtype != x.dtype:
        raise TypeError("norm requires matching BF16/FP32 input and weight")
    if out.dtype != (torch.float8_e4m3fn if do_fp8_cast else x.dtype):
        raise TypeError("norm output dtype does not match the requested format")
    if any(t.stride(-1) != 1 for t in tensors[:3]) or not weight.is_contiguous():
        raise ValueError("norm input/output rows and weight must be dense")
    if has_residual and any(t.shape != x.shape or t.dtype != x.dtype or
                            t.stride(-1) != 1 for t in (residual, residual_out)):
        raise ValueError("Residual tensors must match input shape/dtype with dense rows")
    if return_origin_out and (origin.shape != x.shape or origin.dtype != x.dtype or
                              origin.stride(-1) != 1):
        raise ValueError("Origin output must match input shape/dtype with dense rows")
    if do_fp8_cast:
        groups = x.shape[-1] // num_per_channels
        if col_packed:
            expected = (*x.shape[:-1], (groups + 3) // 4, 4)
        else:
            expected = (*x.shape[:-1], groups)
        if sf.shape != expected or sf.dtype != (torch.uint8 if use_packed_ue8m0 else torch.float32):
            raise ValueError("Scale tensor does not match the requested byte/float layout")
        if sf.stride(-1) != 1 and use_packed_ue8m0:
            raise ValueError("Packed scale bytes must be adjacent inside each pack")
    if shared_sf_block_m:
        m = x.shape[1]
        needed = ((m + shared_sf_block_m - 1) // shared_sf_block_m *
                  ((shared_sf_block_m + 127) // 128 * 128))
        if (x.shape[0] != 1 or x.shape[-1] % 128 or extra_sf.ndim != 3 or
                extra_sf.shape[0] < needed or extra_sf.shape[1:] != (x.shape[-1] // 128, 4) or
                extra_sf.dtype != torch.uint8):
            raise ValueError("Invalid mega-MoE shared scale buffer")
    if not x.numel():
        return
    options = dict(has_residual=has_residual, eps=eps, out_scale=out_scale,
                   do_fp8_cast=do_fp8_cast, num_per_channels=num_per_channels,
                   col_packed=col_packed, round_sf=round_sf,
                   use_packed_ue8m0=use_packed_ue8m0,
                   return_origin_out=return_origin_out, shared_sf_block_m=shared_sf_block_m)
    if backend == "triton":
        from . import norm_triton as triton_elementwise

        triton_elementwise.norm(x, out, weight, residual, residual_out, sf, extra_sf, origin, **options)
    elif backend == "torch":
        _torch_norm(x, out, weight, residual, residual_out, sf, extra_sf, origin, **options)
    elif backend == "lightop":
        from .norm_lightop import norm as lightop_norm

        lightop_norm(x, out, weight, residual, residual_out, sf, extra_sf, origin, **options)
    else:
        raise ValueError("Unknown norm backend: " + backend)


def norm_forward(x, weight, eps, residual=None, out_scale=1.0, with_rstd=False, out=None, out_dtype=None, *, backend="triton"):
    """Facade for tile_kernels.quant.norm_forward: Triton fast-path with pure torch fallback."""
    from . import norm_emu

    if backend == "torch":
        return norm_emu.norm_forward(
            x, weight, eps, residual=residual, out_scale=out_scale,
            with_rstd=with_rstd, out=out, out_dtype=out_dtype,
        )
    if backend != "triton":
        raise ValueError("Unknown norm_forward backend: " + backend)
    target_dtype, result, residual_out, rstd = norm_emu._prepare_norm_forward_outputs(
        x, residual, with_rstd, out, out_dtype,
    )
    if x.numel() == 0:
        return result, rstd, residual_out
    is_2d = x.ndim == 2
    if (x.is_cuda and x.dtype == weight.dtype and target_dtype == x.dtype
            and x.stride(-1) == 1 and result.stride(-1) == 1 and weight.is_contiguous()
            and not with_rstd
            and (residual is None or (residual.shape == x.shape and residual.dtype == x.dtype and residual.stride(-1) == 1))):
        from . import norm_triton

        x3 = x.unsqueeze(0) if is_2d else x
        y3 = result.unsqueeze(0) if is_2d else result
        r3 = (residual.unsqueeze(0) if is_2d else residual) if residual is not None else x3
        ro3 = (residual_out.unsqueeze(0) if is_2d else residual_out) if residual is not None else y3
        norm_triton.norm(
            x3, y3, weight, r3, ro3, x3, x3, y3,
            has_residual=residual is not None, eps=eps, out_scale=out_scale,
            do_fp8_cast=False, num_per_channels=0, col_packed=False,
            round_sf=False, use_packed_ue8m0=False,
            return_origin_out=False, shared_sf_block_m=0,
        )
        return result, None, residual_out
    return norm_emu.norm_forward(
        x, weight, eps, residual=residual, out_scale=out_scale,
        with_rstd=with_rstd, out=result, out_dtype=target_dtype,
    )


def norm_forward_and_per_token_cast(
    x,
    weight,
    eps,
    residual=None,
    out_scale=1.0,
    with_out_bf16=False,
    with_rstd=False,
    out=None,
    mega_moe_sf=None,
    mega_moe_block_m=0,
    fmt="e4m3",
    num_per_channels=32,
    round_sf=True,
    use_packed_ue8m0=True,
    use_tma_aligned_col_major_sf=True,
    *,
    backend="triton",
    **kwargs,
):
    """Facade for tile_kernels.quant.norm_forward_and_per_token_cast: Triton fast-path with torch fallback."""
    import torch
    from . import norm_emu

    if backend == "torch":
        return norm_emu.norm_forward_and_per_token_cast(
            x, weight, eps, residual=residual, out_scale=out_scale,
            with_out_bf16=with_out_bf16, with_rstd=with_rstd, out=out,
            mega_moe_sf=mega_moe_sf, mega_moe_block_m=mega_moe_block_m,
            fmt=fmt, num_per_channels=num_per_channels, round_sf=round_sf,
            use_packed_ue8m0=use_packed_ue8m0,
            use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
            **kwargs,
        )
    if backend != "triton":
        raise ValueError("Unknown norm_forward_and_per_token_cast backend: " + backend)

    q, sf, out_bf16, residual_out, rstd, is_2d, hidden, sf_width = norm_emu._prepare_norm_cast_outputs(
        x, residual, with_out_bf16, with_rstd, out,
        mega_moe_block_m, fmt, num_per_channels, round_sf,
        use_packed_ue8m0, use_tma_aligned_col_major_sf, dict(kwargs),
    )
    if x.numel() == 0:
        return (q, sf), out_bf16, rstd, residual_out
    tokens = x.shape[-2]
    sf_u8 = norm_emu._packed_sf_u8_view(sf, tokens, sf_width, is_2d) if use_packed_ue8m0 else (sf.unsqueeze(0) if is_2d else sf)
    extra_sf_u8 = norm_emu._extra_sf_u8_view(mega_moe_sf, hidden) if mega_moe_block_m else None
    can_triton = (
        x.is_cuda and x.dtype == weight.dtype
        and x.stride(-1) == 1 and q.stride(-1) == 1 and weight.is_contiguous()
        and not with_rstd and (not with_out_bf16 or x.dtype == torch.bfloat16)
        and (residual is None or (residual.shape == x.shape and residual.dtype == x.dtype and residual.stride(-1) == 1))
        and sf_u8 is not None
        and (mega_moe_block_m == 0 or extra_sf_u8 is not None)
    )
    if can_triton:
        from . import norm_triton

        x3 = x.unsqueeze(0) if is_2d else x
        q3 = q.unsqueeze(0) if is_2d else q
        r3 = (residual.unsqueeze(0) if is_2d else residual) if residual is not None else x3
        ro3 = (residual_out.unsqueeze(0) if is_2d else residual_out) if residual is not None else q3
        orig3 = (out_bf16.unsqueeze(0) if is_2d else out_bf16) if with_out_bf16 else q3
        ext3 = extra_sf_u8 if mega_moe_block_m else q3
        norm_triton.norm(
            x3, q3, weight, r3, ro3, sf_u8, ext3, orig3,
            has_residual=residual is not None, eps=eps, out_scale=out_scale,
            do_fp8_cast=True, num_per_channels=num_per_channels,
            col_packed=use_packed_ue8m0, round_sf=round_sf,
            use_packed_ue8m0=use_packed_ue8m0,
            return_origin_out=with_out_bf16, shared_sf_block_m=mega_moe_block_m,
        )
        return (q, sf), out_bf16, None, residual_out
    return norm_emu.norm_forward_and_per_token_cast(
        x, weight, eps, residual=residual, out_scale=out_scale,
        with_out_bf16=with_out_bf16, with_rstd=with_rstd, out=(q, sf),
        mega_moe_sf=mega_moe_sf, mega_moe_block_m=mega_moe_block_m,
        fmt=fmt, num_per_channels=num_per_channels, round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        **kwargs,
    )
