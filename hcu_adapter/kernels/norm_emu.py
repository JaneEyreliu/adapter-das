# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Torch implementation of the existing norm contract."""

def norm(x, out, weight, residual, residual_out, sf, extra_sf, origin, *,
                has_residual, eps, out_scale, do_fp8_cast, num_per_channels,
                col_packed, round_sf, use_packed_ue8m0,
                return_origin_out, shared_sf_block_m):
    import torch

    value = x + residual if has_residual else x
    if has_residual:
        residual_out.copy_(value)
    value = value.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    result = normalized * (weight.float() * out_scale)
    if return_origin_out:
        origin.copy_(result)
    if not do_fp8_cast:
        out.copy_(result)
        return
    # Upstream casts the norm result back to input dtype BEFORE measuring amax.
    q = result.to(x.dtype).float().reshape(*x.shape[:-1], -1, num_per_channels)
    amax = q.abs().amax(-1).clamp_min(1e-4)
    if round_sf:
        scale_bits = (amax / 448.0).view(torch.int32)
        exponent_byte = ((scale_bits - 1) >> 23) + 1
        multiplier = ((254 - exponent_byte) << 23).view(torch.float32)
        scale = (exponent_byte << 23).view(torch.float32)
        packed = exponent_byte.to(torch.uint8)
    else:
        multiplier = 448.0 / amax
        scale = amax / 448.0
    out.copy_((q * multiplier[..., None]).reshape(x.shape).to(out.dtype))
    if use_packed_ue8m0:
        if col_packed:
            # The final incomplete int32 pack has unspecified padding bytes.
            for lane in range(4):
                count = packed[..., lane::4].shape[-1]
                sf[..., :count, lane].copy_(packed[..., lane::4])
        else:
            sf.copy_(packed)
    else:
        sf.copy_(scale)
    if shared_sf_block_m:
        row = torch.arange(x.shape[1], device=x.device)
        local = row % shared_sf_block_m
        mapped = (row // shared_sf_block_m * ((shared_sf_block_m + 127) // 128 * 128) +
                  local // 128 * 128 + local % 32 * 4 + local % 128 // 32)
        extra_sf.index_copy_(0, mapped, packed.reshape(x.shape[1], -1, 4))


def _packed_sf_u8_view(sf, tokens, sf_width, is_2d):
    import torch

    if sf.dtype == torch.uint8 and sf.shape[-2:] == (sf_width, 4) and sf.stride(-1) == 1:
        return sf.unsqueeze(0) if is_2d else sf
    if is_2d and sf.dtype == torch.int32 and sf.ndim == 2 and sf.stride(0) == 1:
        return sf.T.view(torch.uint8).unflatten(1, (tokens, 4)).transpose(0, 1).unsqueeze(0)
    if not is_2d and sf.dtype == torch.int32 and sf.ndim == 3 and sf.stride(1) == 1:
        return sf.transpose(1, 2).view(torch.uint8).unflatten(2, (tokens, 4)).transpose(1, 2)
    if sf.dtype in (torch.int16, torch.int32) and sf.stride(-1) == 1 and sf.shape[-1] * sf.element_size() == sf_width * 4:
        view = sf.view(torch.uint8).unflatten(-1, (sf_width, 4))
        return view.unsqueeze(0) if is_2d else view
    return None


def _write_packed_sf(sf, packed_u8, is_2d, use_tma_aligned_col_major_sf):
    import torch

    packed_2d = packed_u8.squeeze(0) if is_2d else packed_u8
    if sf.dtype == torch.uint8:
        sf.copy_(packed_2d)
        return
    if use_tma_aligned_col_major_sf and sf.dtype == torch.int32 and (
            (is_2d and sf.stride(0) == 1) or (not is_2d and sf.stride(1) == 1)):
        raw = sf.T.view(torch.uint8) if is_2d else sf.transpose(-2, -1).view(torch.uint8)
        tokens = packed_2d.shape[-3]
        for lane in range(4):
            rows = packed_2d[..., lane]
            if is_2d:
                raw[:rows.shape[1], lane::4].copy_(rows.T)
            else:
                raw[..., :rows.shape[-1], lane::4].copy_(rows.transpose(-2, -1))
        return
    if sf.stride(-1) == 1 and sf.dtype in (torch.int16, torch.int32):
        bytes_needed = sf.shape[-1] * sf.element_size()
        sf.view(torch.uint8).copy_(packed_2d.reshape(*packed_2d.shape[:-2], -1)[..., :bytes_needed])
        return
    raise ValueError("Unsupported packed scale tensor layout for norm_forward_and_per_token_cast")


def _extra_sf_u8_view(extra_sf, hidden):
    import torch

    if extra_sf is None:
        return None
    packs = hidden // 128
    if extra_sf.dtype == torch.uint8 and extra_sf.ndim == 3 and extra_sf.shape[1:] == (packs, 4) and extra_sf.stride(-1) == 1:
        return extra_sf
    if extra_sf.dtype in (torch.int16, torch.int32) and extra_sf.ndim == 2 and extra_sf.stride(-1) == 1 and extra_sf.shape[1] * extra_sf.element_size() == packs * 4:
        return extra_sf.view(torch.uint8).unflatten(-1, (packs, 4))
    return None


def _prepare_norm_forward_outputs(x, residual, with_rstd, out, out_dtype):
    import torch

    if x.ndim not in (2, 3):
        raise ValueError("norm_forward expects 2D [M, D] or 3D [B, M, D] input")
    target_dtype = out.dtype if out is not None else (x.dtype if out_dtype is None else out_dtype)
    result = torch.empty(x.shape, dtype=target_dtype, device=x.device) if out is None else out
    residual_out = torch.empty_like(x) if residual is not None else None
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) if with_rstd else None
    return target_dtype, result, residual_out, rstd


def norm_forward(x, weight, eps, residual=None, out_scale=1.0, with_rstd=False, out=None, out_dtype=None):
    """Align with tile_kernels.quant.norm_forward for 2D/3D inputs (pure torch)."""
    import torch

    _, result, residual_out, rstd = _prepare_norm_forward_outputs(x, residual, with_rstd, out, out_dtype)
    if x.numel() == 0:
        return result, rstd, residual_out

    value = x + residual if residual is not None else x
    if residual_out is not None:
        residual_out.copy_(value)
    value_fp32 = value.float()
    rstd_val = torch.rsqrt(value_fp32.square().mean(-1, keepdim=True) + eps)
    normed = value_fp32 * rstd_val * (weight.float() * out_scale)
    result.copy_(normed)
    if with_rstd:
        rstd = rstd_val.squeeze(-1)
    return result, rstd, residual_out


def _prepare_norm_cast_outputs(
    x, residual, with_out_bf16, with_rstd, out,
    mega_moe_block_m, fmt, num_per_channels, round_sf,
    use_packed_ue8m0, use_tma_aligned_col_major_sf, kwargs,
):
    import torch

    use_e4m3_sf = kwargs.pop("use_e4m3_sf", False)
    if kwargs or fmt != "e4m3" or use_e4m3_sf:
        raise NotImplementedError("HCU norm_forward_and_per_token_cast supports FP8 E4M3 activations without E4M3 scales only")
    if x.ndim not in (2, 3):
        raise ValueError("norm_forward_and_per_token_cast expects 2D [M, D] or 3D [B, M, D] input")
    hidden = x.shape[-1]
    if hidden <= 0 or hidden % num_per_channels:
        raise ValueError("Hidden size must be divisible by num_per_channels")
    if use_packed_ue8m0 and not round_sf:
        raise ValueError("Packed UE8M0 scales require round_sf=True")

    is_2d = x.ndim == 2
    groups = hidden // num_per_channels
    sf_width = (groups + 3) // 4 if use_packed_ue8m0 else groups
    if out is None:
        q, sf = None, None
    else:
        q, sf = out
    if q is None:
        q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    if sf is None:
        if use_packed_ue8m0 and use_tma_aligned_col_major_sf:
            tokens = x.shape[-2]
            aligned_tokens = (tokens + 3) // 4 * 4
            if is_2d:
                sf = torch.empty_strided((tokens, sf_width), (1, aligned_tokens), dtype=torch.int32, device=x.device)
            else:
                batch = x.shape[0]
                sf = torch.empty_strided((batch, tokens, sf_width), (sf_width * aligned_tokens, 1, aligned_tokens),
                                         dtype=torch.int32, device=x.device)
        else:
            sf_dtype = torch.int32 if use_packed_ue8m0 else torch.float32
            sf = torch.empty((*x.shape[:-1], sf_width), dtype=sf_dtype, device=x.device)

    out_bf16 = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device) if with_out_bf16 else None
    residual_out = torch.empty_like(x) if residual is not None else None
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) if with_rstd else None
    return q, sf, out_bf16, residual_out, rstd, is_2d, hidden, sf_width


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
    **kwargs,
):
    """Align with tile_kernels.quant.norm_forward_and_per_token_cast (pure torch)."""
    import torch

    q, sf, out_bf16, residual_out, rstd, is_2d, hidden, sf_width = _prepare_norm_cast_outputs(
        x, residual, with_out_bf16, with_rstd, out,
        mega_moe_block_m, fmt, num_per_channels, round_sf,
        use_packed_ue8m0, use_tma_aligned_col_major_sf, kwargs,
    )
    if x.numel() == 0:
        return (q, sf), out_bf16, rstd, residual_out

    tokens = x.shape[-2]
    x3 = x.unsqueeze(0) if is_2d else x
    q3 = q.unsqueeze(0) if is_2d else q
    r3 = (residual.unsqueeze(0) if is_2d else residual) if residual is not None else x3
    ro3 = (residual_out.unsqueeze(0) if is_2d else residual_out) if residual is not None else q3
    orig3 = (out_bf16.unsqueeze(0) if is_2d else out_bf16) if with_out_bf16 else q3
    if use_packed_ue8m0:
        sf_tmp = torch.empty((*x3.shape[:-1], sf_width, 4), dtype=torch.uint8, device=x.device)
    else:
        sf_tmp = sf.unsqueeze(0) if is_2d else sf
    ext_tmp = (
        torch.empty(((tokens + mega_moe_block_m - 1) // mega_moe_block_m * ((mega_moe_block_m + 127) // 128 * 128),
                     hidden // 128, 4), dtype=torch.uint8, device=x.device)
        if mega_moe_block_m else q3
    )
    norm(
        x3, q3, weight.to(x.dtype), r3, ro3, sf_tmp, ext_tmp, orig3,
        has_residual=residual is not None, eps=eps, out_scale=out_scale,
        do_fp8_cast=True, num_per_channels=num_per_channels,
        col_packed=use_packed_ue8m0, round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
        return_origin_out=with_out_bf16, shared_sf_block_m=mega_moe_block_m,
    )
    if use_packed_ue8m0:
        _write_packed_sf(sf, sf_tmp, is_2d, use_tma_aligned_col_major_sf)
    if mega_moe_block_m:
        if mega_moe_sf.dtype == torch.uint8:
            mega_moe_sf.copy_(ext_tmp)
        else:
            bytes_needed = mega_moe_sf.shape[-1] * mega_moe_sf.element_size()
            mega_moe_sf.view(torch.uint8).copy_(ext_tmp.reshape(ext_tmp.shape[0], -1)[..., :bytes_needed])
    if with_rstd:
        val = (x + residual) if residual is not None else x
        rstd = torch.rsqrt(val.float().square().mean(-1) + eps)
    return (q, sf), out_bf16, rstd, residual_out
