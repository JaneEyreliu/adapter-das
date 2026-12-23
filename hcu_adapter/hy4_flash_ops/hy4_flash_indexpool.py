"""Triton kernels for the Hunyuan-4-Flash IndexPool indexer and window layers.

Layout contract (shared with ``hunyuan_v4_flash.FlashIndexPool``):

* Each completed group of ``RATIO`` tokens stores one pooled FP8 key (128 bytes)
  plus an fp32 scale in the DSA index-key cache, at the KV slot of the group's
  first token. A cache page holds ``PAGE`` tokens: the keys of the page first
  (``PAGE * 128`` bytes), then their scales (``PAGE * 4`` bytes).
* Logical token ``t`` of a request lives at slot ``pages[b, t // 64] * 64 + t % 64``.
* Rope is GPT-J style on the last 64 dims and emits the rotated half
  de-interleaved ([even pairs, odd pairs]); keys and queries share the layout.
"""

import os
import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.dsa.kpool_fp8_index import _hadamard128

INDEX_DIM = 128
ROPE_DIM = 64
FP8_MAX = 448.0
TOKENS_PER_PAGE = 64


@triton.jit
def _rope_quant_row(x, pos, inv_freq_ptr):
    """x: [128] fp32 (bf16 values). Returns (fp8 values as fp32 in [-448, 448],
    power-of-two scale)."""
    idx = tl.arange(0, 128)
    is_pe = idx >= 64
    j = tl.where(is_pe, idx - 64, 0)
    # De-interleaved output position j < 32 takes the even element of pair j,
    # j >= 32 the odd element of pair j - 32.
    pair = tl.where(j < 32, j, j - 32)
    inv = tl.load(inv_freq_ptr + pair, mask=is_pe, other=0.0)
    freq = pos.to(tl.float32) * inv
    c = tl.cos(freq)
    s = tl.sin(freq)
    even_idx = 64 + 2 * pair
    odd_idx = even_idx + 1
    xe = tl.gather(x, even_idx, 0)
    xo = tl.gather(x, odd_idx, 0)
    rot = tl.where(j < 32, xe * c - xo * s, xo * c + xe * s)
    x = tl.where(is_pe, rot.to(tl.bfloat16).to(tl.float32), x)
    x = _hadamard128(x)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax / 448.0)))
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)
    return q, scale


@triton.jit
def _mrope_positions(p0, p1, p2, S1: tl.constexpr, S2: tl.constexpr):
    idx = tl.arange(0, 128)
    j = tl.where(idx >= 64, idx - 64, 0)
    pair = tl.where(j < 32, j, j - 32)
    use_h = (pair % 3 == 1) & (pair < 3 * S1)
    use_w = (pair % 3 == 2) & (pair < 3 * S2)
    return tl.where(use_h, p1, tl.where(use_w, p2, p0))


@triton.jit
def _query_kernel(
    query_ptr,  # [R, H, 128] bf16
    pos_ptr,  # [R] int64, or [R, 3] with MROPE
    hw_ptr,  # [R, H] fp32 head weights (raw projection)
    inv_freq_ptr,  # [32] fp32
    q_out_ptr,  # [R, H, 128] fp8
    w_out_ptr,  # [R, H] fp32
    q_stride_r,
    q_stride_h,
    hw_stride_r,
    pos_stride_r,
    pos_stride_a,
    weight_scale,
    H: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    x = tl.load(query_ptr + r * q_stride_r + h * q_stride_h + d).to(tl.float32)
    if MROPE:
        row = pos_ptr + r * pos_stride_r
        pos = _mrope_positions(
            tl.load(row),
            tl.load(row + pos_stride_a),
            tl.load(row + 2 * pos_stride_a),
            S1,
            S2,
        )
    else:
        pos = tl.load(pos_ptr + r)
    q, scale = _rope_quant_row(x, pos, inv_freq_ptr)
    tl.store(q_out_ptr + (r * H + h) * 128 + d, q.to(q_out_ptr.dtype.element_ty))
    hw = tl.load(hw_ptr + r * hw_stride_r + h).to(tl.float32)
    tl.store(w_out_ptr + r * H + h, hw * weight_scale * scale)


def _mrope_args(positions, mrope_section):
    if mrope_section is None:
        return positions, 0, 0, dict(MROPE=False, S1=0, S2=0)
    if positions.ndim == 1:
        positions = positions[:, None].expand(-1, 3)
    return (
        positions,
        positions.stride(0),
        positions.stride(1),
        dict(MROPE=True, S1=mrope_section[1], S2=mrope_section[2]),
    )


def indexpool_query(
    query, positions, head_weights, inv_freq, num_heads, mrope_section=None
):
    """Rope + Hadamard + FP8 of the indexer queries; head weights folded with the
    query scales. query: [R, H*128] bf16; head_weights: [R, H] (any float dtype,
    unit stride on the head axis)."""
    rows = query.shape[0]
    query = query.view(rows, num_heads, INDEX_DIM)
    q_out = torch.empty(
        (rows, num_heads, INDEX_DIM), dtype=torch.float8_e4m3fn, device=query.device
    )
    w_out = torch.empty((rows, num_heads), dtype=torch.float32, device=query.device)
    if rows == 0:
        return q_out, w_out
    positions, pos_stride_r, pos_stride_a, mrope = _mrope_args(positions, mrope_section)
    _query_kernel[(rows, num_heads)](
        query,
        positions,
        head_weights,
        inv_freq,
        q_out,
        w_out,
        query.stride(0),
        query.stride(1),
        head_weights.stride(0),
        pos_stride_r,
        pos_stride_a,
        num_heads**-0.5 * INDEX_DIM**-0.5,
        H=num_heads,
        num_warps=1,
        **mrope,
    )
    return q_out, w_out


@triton.jit
def _pool_write_kernel(
    raw_ptr,  # [slots, 128] bf16 raw keys
    member_ptr,  # [G, RATIO] int64 member slots
    first_pos_ptr,  # [G] position of the group's first token, [G, 3] with MROPE
    write_ptr,  # [G] int64 destination slot (< 0: skip)
    wv_ptr,  # [128, 128] fp32, transposed: [in, out]
    wg_ptr,  # [128, 128] fp32, transposed: [in, out]
    ape_ptr,  # [RATIO, 128] fp32
    norm_ptr,  # [128] fp32
    inv_freq_ptr,
    buf_ptr,  # uint8 index cache, [pages, PAGE * 132]
    buf_page_stride,
    pos_stride_g,
    pos_stride_a,
    eps,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    g = tl.program_id(0)
    dst = tl.load(write_ptr + g)
    if dst < 0:
        return
    rows = tl.arange(0, 16)
    live = rows < RATIO
    slots = tl.load(member_ptr + g * RATIO + rows, mask=live, other=0)
    if MROPE:
        row = first_pos_ptr + g * pos_stride_g
        pos = _mrope_positions(
            tl.load(row),
            tl.load(row + pos_stride_a),
            tl.load(row + 2 * pos_stride_a),
            S1,
            S2,
        )
    else:
        pos = tl.load(first_pos_ptr + g)
    _pool_group(
        raw_ptr,
        slots,
        live,
        pos,
        dst,
        wv_ptr,
        wg_ptr,
        ape_ptr,
        norm_ptr,
        inv_freq_ptr,
        buf_ptr,
        buf_page_stride,
        eps,
        PAGE,
    )


@triton.jit
def _pool_group(
    raw_ptr,
    slots,  # [16] int64 member slots (rows >= RATIO masked by `live`)
    live,
    pos,  # position of the group's first token
    dst,  # destination slot
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    eps,
    PAGE: tl.constexpr,
):
    rows = tl.arange(0, 16)
    d = tl.arange(0, 128)
    # y = x @ W^T with W^T pre-transposed ([in, out], row-major); accumulate
    # over 32-wide input chunks to keep the weight tiles out of local memory.
    values = tl.zeros((16, 128), dtype=tl.float32)
    gates = tl.zeros((16, 128), dtype=tl.float32)
    for k0 in tl.static_range(0, 128, 32):
        kk = k0 + tl.arange(0, 32)
        x = tl.load(
            raw_ptr + slots[:, None] * 128 + kk[None, :], mask=live[:, None], other=0.0
        ).to(tl.float32)
        wv = tl.load(wv_ptr + kk[:, None] * 128 + d[None, :])
        wg = tl.load(wg_ptr + kk[:, None] * 128 + d[None, :])
        values += tl.dot(x, wv, input_precision="ieee")
        gates += tl.dot(x, wg, input_precision="ieee")
    ape = tl.load(
        ape_ptr + rows[:, None] * 128 + d[None, :], mask=live[:, None], other=0.0
    )
    logits = tl.where(live[:, None], gates + ape, -float("inf"))
    m = tl.max(logits, axis=0)
    e = tl.exp(logits - m[None, :])
    p = e / tl.sum(e, axis=0)[None, :]
    pooled = tl.sum(tl.where(live[:, None], values * p, 0.0), axis=0)
    w = tl.load(norm_ptr + d)
    pooled = pooled * tl.rsqrt(tl.sum(pooled * pooled, axis=0) / 128 + eps) * w
    pooled = pooled.to(tl.bfloat16).to(tl.float32)
    q, scale = _rope_quant_row(pooled, pos, inv_freq_ptr)
    page = dst // PAGE
    row = dst % PAGE
    base = buf_ptr + page * buf_page_stride
    tl.store(base + row * 128 + d, q.to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    scale_ptr = (base + PAGE * 128 + row * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


@triton.jit(do_not_specialize=("pages_stride", "num_pages", "raw_slots"))
def _decode_update_kernel(
    key_ptr,  # [R, >=128] bf16 raw key projection (before its RMSNorm)
    key_stride,
    key_norm_ptr,  # [128] bf16 RMSNorm weight of the raw key
    key_eps,
    out_loc_ptr,  # [R] this step's KV slot of each row
    seqlen_ptr,  # [R] int32 sequence length including this token
    pages_ptr,  # [R, NP] int32 64-token page table (row r is request r)
    pages_stride,
    num_pages,
    raw_ptr,  # [slots, 128] bf16 raw keys
    raw_slots,
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    xyz_ptr,  # [slots, 3] int32 MRoPE positions per KV slot (MROPE only)
    eps,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """Decode: normalize and store each row's raw key, then pool the row's group
    if this token completes it."""
    r = tl.program_id(0)
    d = tl.arange(0, 128)
    x = tl.load(key_ptr + r * key_stride + d).to(tl.float32)
    w = tl.load(key_norm_ptr + d).to(tl.float32)
    key = x * tl.rsqrt(tl.sum(x * x, axis=0) / 128 + key_eps) * w
    slot = tl.load(out_loc_ptr + r).to(tl.int64)
    slot = tl.minimum(tl.maximum(slot, 0), raw_slots - 1)
    tl.store(raw_ptr + slot * 128 + d, key.to(tl.bfloat16))
    pos = tl.load(seqlen_ptr + r).to(tl.int64) - 1
    if (pos >= 0) & (pos % RATIO == RATIO - 1):
        # The other threads re-read this row's key from global memory.
        tl.debug_barrier()
        rows = tl.arange(0, 16)
        live = rows < RATIO
        first = pos - (RATIO - 1)
        tok = first + tl.where(live, rows, 0)
        page = tl.load(
            pages_ptr + r * pages_stride + tl.minimum(tok // 64, num_pages - 1),
            mask=live,
            other=0,
        ).to(tl.int64)
        slots = tl.minimum(tl.maximum(page * 64 + tok % 64, 0), raw_slots - 1)
        dst = tl.sum(tl.where(rows == 0, slots, 0), axis=0)
        if MROPE:
            rope_pos = _mrope_positions(
                tl.load(xyz_ptr + dst * 3),
                tl.load(xyz_ptr + dst * 3 + 1),
                tl.load(xyz_ptr + dst * 3 + 2),
                S1,
                S2,
            )
        else:
            rope_pos = first
        _pool_group(
            raw_ptr,
            slots,
            live,
            rope_pos,
            dst,
            wv_ptr,
            wg_ptr,
            ape_ptr,
            norm_ptr,
            inv_freq_ptr,
            buf_ptr,
            buf_page_stride,
            eps,
            PAGE,
        )


def indexpool_decode_update(
    raw_key_proj,
    key_norm_weight,
    key_eps,
    out_loc,
    seq_lens,
    pages,
    raw_keys,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    rope_xyz=None,
    mrope_section=None,
):
    """Decode step of the IndexPool cache: RMSNorm + store of each row's raw key,
    and the pooled FP8 key of every group this step completes.

    raw_key_proj: [R, 128] bf16 (row stride free); seq_lens: [R] int32 including
    this token; pages: [R, NP] int32 64-token page table. With MRoPE, rope_xyz
    [slots, 3] int32 holds each KV slot's (t, h, w) position."""
    rows = raw_key_proj.shape[0]
    if rows == 0:
        return
    assert raw_key_proj.stride(1) == 1
    mrope = mrope_section is not None
    _decode_update_kernel[(rows,)](
        raw_key_proj,
        raw_key_proj.stride(0),
        key_norm_weight,
        key_eps,
        out_loc,
        seq_lens,
        pages,
        pages.stride(0),
        pages.shape[1],
        raw_keys,
        raw_keys.shape[0],
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        rope_xyz if mrope else raw_keys,
        eps,
        RATIO=4,
        PAGE=page_size,
        MROPE=mrope,
        S1=mrope_section[1] if mrope else 0,
        S2=mrope_section[2] if mrope else 0,
        num_warps=4,
    )


@triton.jit
def _gather_raw_to_fp32_kernel(
    raw_ptr,       # [slots, 128] bf16
    slots_ptr,     # [N] int64
    out_ptr,       # [N, 128] fp32
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    slots = tl.load(slots_ptr + rows, mask=rmask, other=0)
    slots = tl.maximum(slots, 0)
    d = tl.arange(0, 128)
    x = tl.load(raw_ptr + slots[:, None] * 128 + d[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(out_ptr + rows[:, None] * 128 + d[None, :], x, mask=rmask[:, None])


@triton.jit
def _pool_write_from_vg_kernel(
    vg_ptr,        # [G*RATIO, 256] fp32 ([..., :128]=val, [..., 128:]=gate)
    first_pos_ptr,
    write_ptr,
    ape_ptr,       # [RATIO, 128] fp32
    norm_ptr,      # [128] fp32
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    pos_stride_g,
    pos_stride_a,
    eps,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    g = tl.program_id(0)
    dst = tl.load(write_ptr + g)
    if dst < 0:
        return
    if MROPE:
        row = first_pos_ptr + g * pos_stride_g
        pos = _mrope_positions(
            tl.load(row),
            tl.load(row + pos_stride_a),
            tl.load(row + 2 * pos_stride_a),
            S1,
            S2,
        )
    else:
        pos = tl.load(first_pos_ptr + g)
    r = tl.arange(0, 4)
    d = tl.arange(0, 128)
    row_base = (g * RATIO + r[:, None]) * 256
    values = tl.load(vg_ptr + row_base + d[None, :])
    gates = tl.load(vg_ptr + row_base + 128 + d[None, :])
    ape = tl.load(ape_ptr + r[:, None] * 128 + d[None, :])
    logits = gates + ape
    m = tl.max(logits, axis=0)
    e = tl.exp(logits - m[None, :])
    p = e / tl.sum(e, axis=0)[None, :]
    pooled = tl.sum(values * p, axis=0)
    w = tl.load(norm_ptr + d)
    pooled = pooled * tl.rsqrt(tl.sum(pooled * pooled, axis=0) / 128 + eps) * w
    pooled = pooled.to(tl.bfloat16).to(tl.float32)
    q, scale = _rope_quant_row(pooled, pos, inv_freq_ptr)
    page = dst // PAGE
    row_i = dst % PAGE
    base = buf_ptr + page * buf_page_stride
    tl.store(base + row_i * 128 + d, q.to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    scale_ptr = (base + PAGE * 128 + row_i * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


_WVG_CACHE = {}


def indexpool_pool_write(
    raw_keys,
    member_slots,
    first_positions,
    write_slots,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    mrope_section=None,
):
    """Pool each group of raw keys and store its FP8 key at ``write_slots``.

    ``wv_t``/``wg_t`` are the value/gate projection weights transposed to
    [in, out] and contiguous. ``first_positions`` is [G], or [G, 3] with MRoPE."""
    groups = member_slots.shape[0]
    if groups == 0:
        return
    first_positions, pos_stride_g, pos_stride_a, mrope = _mrope_args(
        first_positions.contiguous(), mrope_section
    )
    # _HCU_HY4_FLASH_FAST_POOL_WRITE: For prefill-sized group counts (G>=64, RATIO=4),
    # replace per-group 4-row Triton dot (reloading 128KB weights G times) with a single
    # fused gather->fp32 + rocBLAS FP32 GEMM + lightweight pool/rope/quant kernel (~6-8x faster).
    if (
        groups >= 64
        and member_slots.shape[1] == 4
        and raw_keys.shape[-1] == 128
        and wv_t.dtype == torch.float32
        and wg_t.dtype == torch.float32
        and os.environ.get("HCU_HY4_FLASH_FAST_POOL_WRITE", "1") != "0"
    ):
        ms_flat = member_slots.contiguous().reshape(-1)
        n_rows = int(ms_flat.shape[0])
        x_f32 = torch.empty((n_rows, 128), dtype=torch.float32, device=raw_keys.device)
        _gather_raw_to_fp32_kernel[(triton.cdiv(n_rows, 16),)](
            raw_keys.contiguous(), ms_flat, x_f32, n_rows, BLOCK_N=16, num_warps=4,
        )
        cache_key = (wv_t.data_ptr(), wg_t.data_ptr(), wv_t.device)
        w_vg = _WVG_CACHE.get(cache_key)
        if w_vg is None:
            w_vg = torch.cat([wv_t, wg_t], dim=1).contiguous()
            if len(_WVG_CACHE) > 64:
                _WVG_CACHE.clear()
            _WVG_CACHE[cache_key] = w_vg
        vg = torch.mm(x_f32, w_vg)
        _pool_write_from_vg_kernel[(groups,)](
            vg,
            first_positions,
            write_slots.contiguous(),
            ape,
            key_norm,
            inv_freq,
            index_buf,
            index_buf.stride(0),
            pos_stride_g,
            pos_stride_a,
            eps,
            RATIO=4,
            PAGE=page_size,
            num_warps=1,
            **mrope,
        )
        return
    _pool_write_kernel[(groups,)](
        raw_keys,
        member_slots.contiguous(),
        first_positions,
        write_slots.contiguous(),
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        pos_stride_g,
        pos_stride_a,
        eps,
        RATIO=member_slots.shape[1],
        PAGE=page_size,
        num_warps=4,
        **mrope,
    )


@triton.jit(do_not_specialize=("pages_stride", "num_pages", "G"))
def _logits_kernel(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64 query positions; groups before the query's are scored
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    G,
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    r = tl.program_id(0)
    gb = tl.program_id(1)
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    pos = tl.load(pos_ptr + r)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    in_range = groups < G
    if gb * BLOCK_G >= upper:
        tl.store(out_ptr + r * G + groups, -float("inf"), mask=in_range)
        return
    live = groups < upper
    b = tl.load(row_batch_ptr + r)
    tok = groups * RATIO
    page_col = tl.minimum(tok // 64, num_pages - 1)
    page = tl.load(pages_ptr + b * pages_stride + page_col, mask=live, other=0).to(
        tl.int64
    )
    slot = page * 64 + tok % 64
    kpage = slot // PAGE
    krow = slot % PAGE
    d = tl.arange(0, 128)
    kbase = buf_ptr + kpage * buf_page_stride
    k = (
        tl.load(
            kbase[:, None] + krow[:, None] * 128 + d[None, :],
            mask=live[:, None],
            other=0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.bfloat16)
    )
    ks = tl.load(
        (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
        mask=live,
        other=0.0,
    )
    hs = tl.arange(0, H)
    q = tl.load(q_ptr + (r * H + hs[:, None]) * 128 + d[None, :]).to(tl.bfloat16)
    w = tl.load(w_ptr + r * H + hs)
    s = tl.dot(q, tl.trans(k))  # [H, BLOCK_G] fp32
    s = tl.maximum(s, 0.0) * w[:, None]
    logits = tl.sum(s, axis=0) * ks
    logits = tl.where(live, logits, -float("inf"))
    tl.store(out_ptr + r * G + groups, logits, mask=in_range)


@triton.jit
def _logits_rows_kernel(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    R,
    G,
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """BLOCK_R query rows share each tile of pooled keys (one MMA with
    M = BLOCK_R * H). A row block that spans two requests scores row by row."""
    rb = tl.program_id(0)
    gb = tl.program_id(1)
    rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < R
    last = tl.minimum(rb * BLOCK_R + BLOCK_R, R) - 1
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    in_range = groups < G
    pos = tl.load(pos_ptr + rows, mask=row_mask, other=-1)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    out_offs = rows[:, None].to(tl.int64) * G + groups[None, :]
    out_mask = row_mask[:, None] & in_range[None, :]
    if gb * BLOCK_G >= tl.max(upper, axis=0):
        tl.store(out_ptr + out_offs, -float("inf"), mask=out_mask)
        return
    b_first = tl.load(row_batch_ptr + rb * BLOCK_R)
    b_last = tl.load(row_batch_ptr + last)
    d = tl.arange(0, 128)
    hs = tl.arange(0, H)
    if b_first == b_last:
        live_g = groups < tl.max(upper, axis=0)
        tok = groups * RATIO
        page_col = tl.minimum(tok // 64, num_pages - 1)
        page = tl.load(
            pages_ptr + b_first * pages_stride + page_col, mask=live_g, other=0
        ).to(tl.int64)
        slot = page * 64 + tok % 64
        kpage = slot // PAGE
        krow = slot % PAGE
        kbase = buf_ptr + kpage * buf_page_stride
        k = (
            tl.load(
                kbase[:, None] + krow[:, None] * 128 + d[None, :],
                mask=live_g[:, None],
                other=0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
        )
        ks = tl.load(
            (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
            mask=live_g,
            other=0.0,
        )
        qr = (rows[:, None] * H + hs[None, :]).reshape(BLOCK_R * H)
        qm = tl.broadcast_to(row_mask[:, None], (BLOCK_R, H)).reshape(BLOCK_R * H)
        q = tl.load(
            q_ptr + qr[:, None] * 128 + d[None, :], mask=qm[:, None], other=0.0
        ).to(tl.bfloat16)
        w = tl.load(w_ptr + qr, mask=qm, other=0.0)
        s = tl.dot(q, tl.trans(k))  # [BLOCK_R * H, BLOCK_G]
        s = tl.maximum(s, 0.0) * w[:, None]
        logits = tl.sum(s.reshape(BLOCK_R, H, BLOCK_G), axis=1) * ks[None, :]
        logits = tl.where(groups[None, :] < upper[:, None], logits, -float("inf"))
        tl.store(out_ptr + out_offs, logits, mask=out_mask)
    else:
        for i in tl.static_range(BLOCK_R):
            r = rb * BLOCK_R + i
            if r < R:
                p = tl.load(pos_ptr + r)
                up = tl.where(p >= 0, p // RATIO, 0)
                live = groups < up
                b = tl.load(row_batch_ptr + r)
                tok = groups * RATIO
                page = tl.load(
                    pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
                    mask=live,
                    other=0,
                ).to(tl.int64)
                slot = page * 64 + tok % 64
                kbase = buf_ptr + (slot // PAGE) * buf_page_stride
                krow = slot % PAGE
                k = (
                    tl.load(
                        kbase[:, None] + krow[:, None] * 128 + d[None, :],
                        mask=live[:, None],
                        other=0,
                    )
                    .to(tl.float8e4nv, bitcast=True)
                    .to(tl.bfloat16)
                )
                ks = tl.load(
                    (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
                    mask=live,
                    other=0.0,
                )
                q = tl.load(q_ptr + (r * H + hs[:, None]) * 128 + d[None, :]).to(
                    tl.bfloat16
                )
                w = tl.load(w_ptr + r * H + hs)
                s = tl.dot(q, tl.trans(k))
                s = tl.maximum(s, 0.0) * w[:, None]
                logits = tl.sum(s, axis=0) * ks
                logits = tl.where(live, logits, -float("inf"))
                tl.store(out_ptr + r.to(tl.int64) * G + groups, logits, mask=in_range)


# Rows from which scoring shares key tiles across query rows.
_LOGITS_ROW_BLOCK_MIN_ROWS = 64
_LOGITS_ROWS_CONFIG = (8, 128, 4)  # (BLOCK_R, BLOCK_G, num_warps)


@triton.jit(do_not_specialize=("pages_stride", "num_pages", "R", "G"))
def _logits_verify_loop_kernel(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [R or B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    R,
    G,
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP_W: tl.constexpr,
    BLOCK_G: tl.constexpr,
    CHUNK_W: tl.constexpr,
    USE_FP8_DOT: tl.constexpr = False,
):
    """Target-verify grouped logits: load pooled K tile ONCE per request and
    reuse it across all GROUP_W draft tokens in CHUNK_W-row tiles (3.7x faster
    than per-row _logits_kernel with zero register spill, HIP Graph safe)."""
    req_idx = tl.program_id(0)
    gb = tl.program_id(1)
    r0 = req_idx * GROUP_W
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    in_range = groups < G

    max_up = tl.zeros((), dtype=tl.int64)
    for j in tl.static_range(GROUP_W):
        r = r0 + j
        if r < R:
            p = tl.load(pos_ptr + r)
            up = tl.where(p >= 0, p // RATIO, 0)
            max_up = tl.maximum(max_up, up)

    if gb * BLOCK_G >= max_up:
        for j in tl.static_range(GROUP_W):
            r = r0 + j
            if r < R:
                tl.store(out_ptr + r.to(tl.int64) * G + groups, -float("inf"), mask=in_range)
        return

    b = tl.load(row_batch_ptr + r0)
    live_g = groups < max_up
    tok = groups * RATIO
    page_col = tl.minimum(tok // 64, num_pages - 1)
    page = tl.load(pages_ptr + b * pages_stride + page_col, mask=live_g, other=0).to(tl.int64)
    slot = page * 64 + tok % 64
    kpage = slot // PAGE
    krow = slot % PAGE
    d = tl.arange(0, 128)
    kbase = buf_ptr + kpage * buf_page_stride
    k_fp8 = tl.load(
        kbase[:, None] + krow[:, None] * 128 + d[None, :],
        mask=live_g[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    k = k_fp8 if USE_FP8_DOT else k_fp8.to(tl.bfloat16)
    k_t = tl.trans(k)
    ks = tl.load(
        (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
        mask=live_g,
        other=0.0,
    )
    hs = tl.arange(0, H)
    cw_offs = tl.arange(0, CHUNK_W)
    for c0 in tl.static_range(0, GROUP_W, CHUNK_W):
        rows = r0 + c0 + cw_offs
        rmask = (c0 + cw_offs < GROUP_W) & (rows < R)
        pos_c = tl.load(pos_ptr + rows, mask=rmask, other=-1)
        up_c = tl.where(pos_c >= 0, pos_c // RATIO, 0)
        qr = (rows[:, None] * H + hs[None, :]).reshape(CHUNK_W * H)
        qm = tl.broadcast_to(rmask[:, None], (CHUNK_W, H)).reshape(CHUNK_W * H)
        q_raw = tl.load(q_ptr + qr[:, None] * 128 + d[None, :], mask=qm[:, None], other=0.0)
        q = q_raw if USE_FP8_DOT else q_raw.to(tl.bfloat16)
        w = tl.load(w_ptr + qr, mask=qm, other=0.0)
        s = tl.dot(q, k_t)
        s = tl.maximum(s, 0.0) * w[:, None]
        logits = tl.sum(s.reshape(CHUNK_W, H, BLOCK_G), axis=1) * ks[None, :]
        logits = tl.where(groups[None, :] < up_c[:, None], logits, -float("inf"))
        tl.store(out_ptr + rows[:, None].to(tl.int64) * G + groups[None, :], logits, mask=rmask[:, None] & in_range[None, :])


def indexpool_logits(
    q_fp8, weights, pages, row_to_batch, positions, index_buf, page_size, num_groups,
    verify_group_width: int = 1,
):
    """Logits of every row against the pooled groups before its own
    (``positions // 4`` of them); -inf past those up to ``num_groups`` columns."""
    rows, heads, _ = q_fp8.shape
    out = torch.empty((rows, num_groups), dtype=torch.float32, device=q_fp8.device)
    if rows == 0 or num_groups == 0:
        return out
    block = 64
    # _HCU_HY4_FLASH_FAST_VERIFY_LOGITS: Share pooled K tile across draft tokens of each verify request.
    if (
        verify_group_width in (2, 4, 6, 8)
        and rows % verify_group_width == 0
        and rows < _LOGITS_ROW_BLOCK_MIN_ROWS
        and os.environ.get("HCU_HY4_FLASH_FAST_VERIFY_LOGITS", "1") != "0"
    ):
        v_block = int(os.environ.get("SGLANG_HCU_INDEXPOOL_LOGITS_BLOCK_G", str(block)))
        v_chunk = int(os.environ.get("SGLANG_HCU_INDEXPOOL_LOGITS_CHUNK_W", "2"))
        if v_chunk > verify_group_width:
            v_chunk = verify_group_width
        v_warps = int(os.environ.get("SGLANG_HCU_INDEXPOOL_LOGITS_WARPS", "2"))
        v_fp8 = os.environ.get("SGLANG_HCU_INDEXPOOL_LOGITS_FP8_DOT", "0") == "1"
        _logits_verify_loop_kernel[
            (rows // verify_group_width, triton.cdiv(num_groups, v_block))
        ](
            q_fp8,
            weights,
            pages,
            row_to_batch,
            positions,
            index_buf,
            index_buf.stride(0),
            out,
            pages.stride(0),
            pages.shape[1],
            rows,
            num_groups,
            H=heads,
            RATIO=4,
            PAGE=page_size,
            GROUP_W=verify_group_width,
            BLOCK_G=v_block,
            CHUNK_W=v_chunk,
            USE_FP8_DOT=v_fp8,
            num_warps=v_warps,
        )
        return out
    if rows >= _LOGITS_ROW_BLOCK_MIN_ROWS:
        block_r, block, warps = _LOGITS_ROWS_CONFIG
        _logits_rows_kernel[
            (triton.cdiv(rows, block_r), triton.cdiv(num_groups, block))
        ](
            q_fp8,
            weights,
            pages,
            row_to_batch,
            positions,
            index_buf,
            index_buf.stride(0),
            out,
            pages.stride(0),
            pages.shape[1],
            rows,
            num_groups,
            H=heads,
            RATIO=4,
            PAGE=page_size,
            BLOCK_R=block_r,
            BLOCK_G=block,
            num_warps=warps,
        )
        return out
    _logits_kernel[(rows, triton.cdiv(num_groups, block))](
        q_fp8,
        weights,
        pages,
        row_to_batch,
        positions,
        index_buf,
        index_buf.stride(0),
        out,
        pages.stride(0),
        pages.shape[1],
        num_groups,
        H=heads,
        RATIO=4,
        PAGE=page_size,
        BLOCK_G=block,
        num_warps=4,
    )
    return out


@triton.jit
def _expand_kernel(
    picked_ptr,  # [R, K] int64/int32 candidate groups (any order)
    value_ptr,  # [R, K] fp32 their logits (-inf: not a candidate)
    pos_ptr,  # [R] int64
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    offset_ptr,  # [R] int64 ragged offsets (RAGGED only)
    out_ptr,  # [R, TOPK] int32
    pages_stride,
    num_pages,
    K,
    RAGGED: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOPK: tl.constexpr,
):
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    b = tl.load(row_batch_ptr + r)
    off = 0
    if RAGGED:
        off = tl.load(offset_ptr + r)
    cols = tl.arange(0, TOPK)
    tl.store(out_ptr + r * TOPK + cols, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    # History: valid picked groups, packed in order of appearance.
    ks = tl.arange(0, BLOCK_K)
    in_k = ks < K
    group = tl.load(picked_ptr + r * K + ks, mask=in_k, other=0).to(tl.int64)
    val = tl.load(value_ptr + r * K + ks, mask=in_k, other=-float("inf"))
    valid = in_k & (val > -float("inf")) & (group >= 0) & (group < upper)
    dst = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    n_hist = tl.sum(valid.to(tl.int32), axis=0)
    for o in tl.static_range(RATIO):
        tok = group * RATIO + o
        if RAGGED:
            v = off + tok
        else:
            page = tl.load(
                pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
                mask=valid,
                other=0,
            ).to(tl.int64)
            v = page * 64 + tok % 64
        tl.store(out_ptr + r * TOPK + dst * RATIO + o, v.to(tl.int32), mask=valid)
    # Tail: the query's own group up to the query.
    t = tl.arange(0, RATIO)
    tok = upper * RATIO + t
    live = (pos >= 0) & (tok <= pos)
    if RAGGED:
        v = off + tok
    else:
        page = tl.load(
            pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
            mask=live,
            other=0,
        ).to(tl.int64)
        v = page * 64 + tok % 64
    tl.store(out_ptr + r * TOPK + n_hist * RATIO + t, v.to(tl.int32), mask=live)


def indexpool_expand(
    picked, values, positions, pages, row_to_batch, ragged_offsets, topk
):
    """Packed sparse indices: the valid picked groups' tokens, then the query's
    own group up to the query, then -1."""
    rows = positions.shape[0]
    out = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    ragged = ragged_offsets is not None
    k = picked.shape[1]
    assert (k + 1) * 4 <= topk, f"{k} picked groups and the tail exceed topk {topk}"
    _expand_kernel[(rows,)](
        picked,
        values,
        positions,
        pages,
        row_to_batch,
        ragged_offsets if ragged else positions,
        out,
        pages.stride(0),
        pages.shape[1],
        k,
        RAGGED=ragged,
        RATIO=4,
        BLOCK_K=triton.next_power_of_2(max(k, 16)),
        TOPK=topk,
        num_warps=4,
    )
    return out


@triton.jit
def _window_kernel(
    pos_ptr,
    pages_ptr,
    row_batch_ptr,
    offset_ptr,
    full_to_swa_ptr,
    out_ptr,
    pages_stride,
    num_pages,
    WINDOW: tl.constexpr,
    RAGGED: tl.constexpr,
    HAS_SWA_MAP: tl.constexpr,
    TOPK: tl.constexpr,
):
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    cols = tl.arange(0, TOPK)
    first = tl.maximum(pos - WINDOW + 1, 0)
    tok = first + cols
    valid = (pos >= 0) & (tok <= pos)
    if RAGGED:
        off = tl.load(offset_ptr + r)
        val = off + tok
    else:
        b = tl.load(row_batch_ptr + r)
        page_col = tl.minimum(tok // 64, num_pages - 1)
        page = tl.load(pages_ptr + b * pages_stride + page_col, mask=valid, other=0).to(
            tl.int64
        )
        val = page * 64 + tok % 64
        if HAS_SWA_MAP:
            val = tl.load(full_to_swa_ptr + val, mask=valid, other=-1).to(tl.int64)
    tl.store(out_ptr + r * TOPK + cols, tl.where(valid, val, -1).to(tl.int32))


def window_indices(
    positions,
    pages,
    row_to_batch,
    ragged_offsets,
    window,
    topk,
    full_to_swa_mapping=None,
):
    assert window <= topk, f"window {window} exceeds topk {topk}"
    rows = positions.shape[0]
    out = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    ragged = ragged_offsets is not None
    has_swa_map = (not ragged) and (full_to_swa_mapping is not None)
    _window_kernel[(rows,)](
        positions,
        pages,
        row_to_batch,
        ragged_offsets if ragged else positions,
        full_to_swa_mapping if has_swa_map else positions,
        out,
        pages.stride(0),
        pages.shape[1],
        WINDOW=window,
        RAGGED=ragged,
        HAS_SWA_MAP=has_swa_map,
        TOPK=topk,
        num_warps=4,
    )
    return out


@triton.jit
def _gather_k_bf16_kernel(
    pages_ptr,  # [NP] int32 for one request
    buf_ptr,  # [num_kpages, buf_page_stride] uint8
    buf_page_stride,
    out_k_ptr,  # [G, 128] bf16
    num_pages,
    G,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Gather one request's pooled FP8 keys and FP32 scales once into
    contiguous scaled BF16 [G, 128] for lightop.mqa_logits."""
    gb = tl.program_id(0)
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    live = groups < G
    tok = groups * RATIO
    page_col = tl.minimum(tok // 64, num_pages - 1)
    page = tl.load(pages_ptr + page_col, mask=live, other=0).to(tl.int64)
    slot = page * 64 + tok % 64
    kpage = slot // PAGE
    krow = slot % PAGE
    kbase = buf_ptr + kpage * buf_page_stride
    d = tl.arange(0, 128)
    k = (
        tl.load(
            kbase[:, None] + krow[:, None] * 128 + d[None, :],
            mask=live[:, None],
            other=0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    ks = tl.load(
        (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
        mask=live,
        other=0.0,
    )
    k_scaled = (k * ks[:, None]).to(tl.bfloat16)
    tl.store(
        out_k_ptr + groups[:, None].to(tl.int64) * 128 + d[None, :],
        k_scaled,
        mask=live[:, None],
    )


def indexpool_gather_k_bf16(req_pages, index_buf, page_size, num_groups):
    """Gather one request's pooled keys [num_groups, 128] as scaled BF16."""
    out = torch.empty((num_groups, 128), dtype=torch.bfloat16, device=index_buf.device)
    if num_groups == 0:
        return out
    _gather_k_bf16_kernel[(triton.cdiv(num_groups, 64),)](
        req_pages.contiguous(),
        index_buf,
        index_buf.stride(0),
        out,
        req_pages.shape[0],
        num_groups,
        RATIO=4,
        PAGE=page_size,
        BLOCK_G=64,
        num_warps=4,
    )
    return out


@triton.jit
def _drop_min_512_to_511_kernel(
    logits_ptr,
    idx512_ptr,
    out_val_ptr,
    out_idx_ptr,
    G,
    logits_stride,
    out_val_stride,
    out_idx_stride,
):
    """Convert exact top-512 ragged indices into exact top-511 (values, indices)
    by dropping the single minimum element (or an invalid -1/-inf slot)."""
    r = tl.program_id(0)
    j = tl.arange(0, 512)
    idx = tl.load(idx512_ptr + r.to(tl.int64) * 512 + j)
    valid = (idx >= 0) & (idx < G)
    safe_idx = tl.where(valid, idx, 0).to(tl.int64)
    val = tl.load(
        logits_ptr + r.to(tl.int64) * logits_stride + safe_idx,
        mask=valid,
        other=-float("inf"),
    )
    val = tl.where(valid, val, -float("inf"))
    min_pos = tl.argmin(val, axis=0)
    last_idx = tl.load(idx512_ptr + r.to(tl.int64) * 512 + 511)
    last_valid = (last_idx >= 0) & (last_idx < G)
    last_safe = tl.where(last_valid, last_idx, 0).to(tl.int64)
    last_val = tl.load(
        logits_ptr + r.to(tl.int64) * logits_stride + last_safe,
        mask=last_valid,
        other=-float("inf"),
    )
    last_val = tl.where(last_valid, last_val, -float("inf"))
    is_min = j == min_pos
    final_idx = tl.where(is_min, last_idx, idx)
    final_val = tl.where(is_min, last_val, val)
    final_ok = (final_idx >= 0) & (final_idx < G) & (final_val > -float("inf"))
    out_idx = tl.where(final_ok, final_idx, 0).to(tl.int64)
    out_val = tl.where(final_ok, final_val, -float("inf"))
    keep = j < 511
    tl.store(out_idx_ptr + r.to(tl.int64) * out_idx_stride + j, out_idx, mask=keep)
    tl.store(out_val_ptr + r.to(tl.int64) * out_val_stride + j, out_val, mask=keep)


def indexpool_topk_511(logits, lengths_i32, zero_offsets_i32, idx512_buf, out_val, out_idx):
    """Exact unordered top-511 via lightop.topk_transform_ragged_v2(512) + drop min."""
    import lightop

    rows, num_groups = logits.shape
    if rows == 0:
        return out_val, out_idx
    lightop.topk_transform_ragged_v2(
        logits,
        lengths_i32,
        out_offsets=zero_offsets_i32,
        out_indices=idx512_buf,
    )
    _drop_min_512_to_511_kernel[(rows,)](
        logits,
        idx512_buf,
        out_val,
        out_idx,
        num_groups,
        logits.stride(0),
        out_val.stride(0),
        out_idx.stride(0),
        num_warps=4,
    )
    return out_val, out_idx


@triton.jit(do_not_specialize=("pages_stride", "num_pages", "raw_slots"))
def _verify_update_kernel(
    key_ptr,  # [B*WIDTH, >=128] bf16 raw key projection (before its RMSNorm)
    key_stride,
    key_norm_ptr,  # [128] bf16 RMSNorm weight of the raw key
    key_eps,
    out_loc_ptr,  # [B*WIDTH] this step's KV slot of each row
    seqlen_ptr,  # [B] int32 sequence length BEFORE this verify block (starts)
    pages_ptr,  # [B*WIDTH, NP] int32 64-token page table
    pages_stride,
    num_pages,
    raw_ptr,  # [slots, 128] bf16 raw keys
    raw_slots,
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    xyz_ptr,  # [slots, 3] int32 MRoPE positions per KV slot (MROPE only)
    eps,
    WIDTH: tl.constexpr,
    NUM_G: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """Target-verify fused cache update: for each request b, RMSNorm + store
    all WIDTH raw keys into raw_ptr, barrier within the workgroup, then pool
    every group completed by this verify block (skipping dead groups)."""
    b = tl.program_id(0)
    d = tl.arange(0, 128)
    w_kn = tl.load(key_norm_ptr + d).to(tl.float32)
    base_r = b * WIDTH
    for t in tl.static_range(WIDTH):
        r = base_r + t
        x = tl.load(key_ptr + r * key_stride + d).to(tl.float32)
        key = x * tl.rsqrt(tl.sum(x * x, axis=0) / 128 + key_eps) * w_kn
        slot = tl.load(out_loc_ptr + r).to(tl.int64)
        slot = tl.minimum(tl.maximum(slot, 0), raw_slots - 1)
        tl.store(raw_ptr + slot * 128 + d, key.to(tl.bfloat16))
    tl.debug_barrier()
    out_loc_0 = tl.load(out_loc_ptr + base_r).to(tl.int64)
    if out_loc_0 == 0:
        return
    start = tl.load(seqlen_ptr + b).to(tl.int64)
    rows = tl.arange(0, 16)
    live = rows < RATIO
    g0 = start // RATIO
    end_pos = start + WIDTH
    for g_idx in tl.static_range(NUM_G):
        group = g0 + g_idx
        if (group + 1) * RATIO <= end_pos:
            first = group * RATIO
            tok = first + tl.where(live, rows, 0)
            safe_tok = tl.maximum(tok, 0)
            page_col = tl.minimum(safe_tok // 64, num_pages - 1)
            page = tl.load(
                pages_ptr + base_r * pages_stride + page_col,
                mask=live,
                other=0,
            ).to(tl.int64)
            slots = tl.minimum(tl.maximum(page * 64 + safe_tok % 64, 0), raw_slots - 1)
            dst = tl.sum(tl.where(rows == 0, slots, 0), axis=0)
            if MROPE:
                rope_pos = _mrope_positions(
                    tl.load(xyz_ptr + dst * 3),
                    tl.load(xyz_ptr + dst * 3 + 1),
                    tl.load(xyz_ptr + dst * 3 + 2),
                    S1,
                    S2,
                )
            else:
                rope_pos = first
            _pool_group(
                raw_ptr,
                slots,
                live,
                rope_pos,
                dst,
                wv_ptr,
                wg_ptr,
                ape_ptr,
                norm_ptr,
                inv_freq_ptr,
                buf_ptr,
                buf_page_stride,
                eps,
                PAGE,
            )


def indexpool_verify_update(
    raw_key_proj,
    key_norm_weight,
    key_eps,
    out_loc,
    seq_lens,
    pages,
    raw_keys,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    batch_size: int,
    rope_xyz=None,
    mrope_section=None,
):
    """Fused target-verify IndexPool update: 1 kernel replaces token_key_norm +
    raw_buf index_put + _verify_pool_groups (~26 micro-kernels) + _pool_write_kernel."""
    rows = raw_key_proj.shape[0]
    if rows == 0 or batch_size <= 0:
        return
    assert raw_key_proj.stride(1) == 1
    assert rows % batch_size == 0
    width = rows // batch_size
    mrope = mrope_section is not None
    _verify_update_kernel[(batch_size,)](
        raw_key_proj,
        raw_key_proj.stride(0),
        key_norm_weight,
        key_eps,
        out_loc,
        seq_lens,
        pages,
        pages.stride(0),
        pages.shape[1],
        raw_keys,
        raw_keys.shape[0],
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        rope_xyz if mrope else raw_keys,
        eps,
        WIDTH=width,
        NUM_G=width // 4 + 1,
        RATIO=4,
        PAGE=page_size,
        MROPE=mrope,
        S1=mrope_section[1] if mrope else 0,
        S2=mrope_section[2] if mrope else 0,
        num_warps=4,
    )


@triton.jit(do_not_specialize=("pages_stride", "num_pages", "G", "logits_stride"))
def _drop_min_512_and_expand_kernel(
    logits_ptr,
    idx512_ptr,
    pos_ptr,
    pages_ptr,
    row_batch_ptr,
    offset_ptr,
    out_ptr,
    G,
    logits_stride,
    pages_stride,
    num_pages,
    RAGGED: tl.constexpr,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Fused drop-min (512 -> 511) + expand (511 groups -> 2044 tokens + own group -> 2048).
    Eliminates intermediate val/idx tensors, 1 kernel launch/layer, and 4x redundant page gathers."""
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    b = tl.load(row_batch_ptr + r)
    off = 0
    if RAGGED:
        off = tl.load(offset_ptr + r)

    cols = tl.arange(0, TOPK)
    tl.store(out_ptr + r.to(tl.int64) * TOPK + cols, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()

    j = tl.arange(0, 512)
    idx = tl.load(idx512_ptr + r.to(tl.int64) * 512 + j)
    v512 = (idx >= 0) & (idx < G)
    safe_idx = tl.where(v512, idx, 0).to(tl.int64)
    val = tl.load(
        logits_ptr + r.to(tl.int64) * logits_stride + safe_idx,
        mask=v512,
        other=-float("inf"),
    )
    val = tl.where(v512, val, -float("inf"))
    min_pos = tl.argmin(val, axis=0)
    last_idx = tl.load(idx512_ptr + r.to(tl.int64) * 512 + 511)
    last_valid = (last_idx >= 0) & (last_idx < G)
    last_safe = tl.where(last_valid, last_idx, 0).to(tl.int64)
    last_val = tl.load(
        logits_ptr + r.to(tl.int64) * logits_stride + last_safe,
        mask=last_valid,
        other=-float("inf"),
    )
    last_val = tl.where(last_valid, last_val, -float("inf"))
    is_min = j == min_pos
    group = tl.where(is_min, last_idx, idx).to(tl.int64)
    fval = tl.where(is_min, last_val, val)
    valid = (j < 511) & (fval > -float("inf")) & (group >= 0) & (group < G) & (group < upper)
    dst = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    n_hist = tl.sum(valid.to(tl.int32), axis=0)

    # All RATIO=4 tokens of a group lie inside the same 64-token page: 1 gather instead of 4.
    tok0 = group * RATIO
    if RAGGED:
        base_slot = off + tok0
    else:
        page = tl.load(
            pages_ptr + b * pages_stride + tl.minimum(tok0 // 64, num_pages - 1),
            mask=valid,
            other=0,
        ).to(tl.int64)
        base_slot = page * 64 + (tok0 % 64)
    for o in tl.static_range(RATIO):
        tl.store(
            out_ptr + r.to(tl.int64) * TOPK + dst * RATIO + o,
            (base_slot + o).to(tl.int32),
            mask=valid,
        )

    # Tail: query's own group up to pos (also all in the same 64-token page).
    t = tl.arange(0, RATIO)
    tok = upper * RATIO + t
    live = (pos >= 0) & (tok <= pos)
    if RAGGED:
        tail_v = off + tok
    else:
        t_tok0 = upper * RATIO
        t_page = tl.load(
            pages_ptr + b * pages_stride + tl.minimum(t_tok0 // 64, num_pages - 1),
            mask=(pos >= 0),
            other=0,
        ).to(tl.int64)
        tail_v = t_page * 64 + (t_tok0 % 64) + t
    tl.store(
        out_ptr + r.to(tl.int64) * TOPK + n_hist * RATIO + t,
        tail_v.to(tl.int32),
        mask=live,
    )


def indexpool_topk_511_expand(
    logits,
    lengths_i32,
    zero_offsets_i32,
    idx512_buf,
    positions,
    pages,
    row_to_batch,
    ragged_offsets,
    topk,
):
    """Exact unordered top-511 + expand in 2 kernels (lightop topk512 + fused drop-min+expand)."""
    import lightop

    rows, num_groups = logits.shape
    out = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    lightop.topk_transform_ragged_v2(
        logits,
        lengths_i32,
        out_offsets=zero_offsets_i32,
        out_indices=idx512_buf,
    )
    ragged = ragged_offsets is not None
    _drop_min_512_and_expand_kernel[(rows,)](
        logits,
        idx512_buf,
        positions,
        pages,
        row_to_batch,
        ragged_offsets if ragged else positions,
        out,
        num_groups,
        logits.stride(0),
        pages.stride(0),
        pages.shape[1],
        RAGGED=ragged,
        RATIO=4,
        TOPK=topk,
        num_warps=4,
    )
    return out
