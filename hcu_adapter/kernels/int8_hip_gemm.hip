// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Native gfx938 (CDNA2) INT8 MFMA W8A8 GEMM kernels for Decode & Draft.
// Accumulates exact INT32 products across K, rescales in FP32 with per-token SA,
// per-channel SW, optional 1D bias (none/bf16/fp32), and converts via RNE to BF16.

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(a, b, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

__device__ __forceinline__ u32x4 make_rsrc_bound(const void* ptr, uint32_t num_bytes) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    r[2] = __builtin_hcu_readfirstlane(num_bytes);
    r[3] = 0x00027000u;
    return r;
}

template <bool SLC>
__device__ __forceinline__ u32x4 bload_x4(u32x4 rsrc, int s_off, int v_off) {
    u32x4 dst;
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
    return dst;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

__device__ __forceinline__ float load_bias_f32(const void* bias, int bias_kind, int col) {
    if (bias_kind == 0 || bias == nullptr) return 0.0f;
    if (bias_kind == 1) {
        uint16_t b = reinterpret_cast<const uint16_t*>(bias)[col];
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        __builtin_memcpy(&f, &u, sizeof(float));
        return f;
    }
    return reinterpret_cast<const float*>(bias)[col];
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    static_assert(REMAIN >= 0 && REMAIN <= 24);
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 7) asm volatile("s_waitcnt vmcnt(7)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

template <int BM, int BN, int BLK_TH, int WARPS_M, int WARPS_K, int M_TILES, int N_TILES, int SLICE_CAP_BYTES>
__device__ __forceinline__ void ck_reduce_store_epilogue(
    int tid, int wm, int wk, int lane_id, int kgrp, int cta_n0,
    int valid_m, int N,
    const float* __restrict__ SA_m, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ Out_m,
    int8_t* s_red_raw,
    const i32x4 (&acc)[M_TILES][N_TILES]
) {
    int32_t* s_red = reinterpret_cast<int32_t*>(s_red_raw);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= SLICE_CAP_BYTES) ? M_TILES : 1;
    constexpr int SLICE_ROWS = (TILE_PER_PASS == M_TILES) ? BM : 16;

    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                int mr = (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN;
            int ln = idx - mr * BN;
            int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            int n_col = cta_n0 + ln;
            if (m_local < valid_m && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) {
                    tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                }
                float b_val = load_bias_f32(Bias, bias_kind, n_col);
                Out_m[static_cast<int64_t>(m_local) * N + n_col] =
                    f32_to_bf16_u16(static_cast<float>(tot) * SA_m[m_local] * SW[n_col] + b_val);
            }
        }
    }
}

// =========================================================================
// Family 1: v30_h4_occ3 (BK=256, 2-ks pair wf[2][NT], 0-bank-conflict LDS,
// coalesced u32x4 epilogue, optional bias, multi-M blockIdx.y).
// Ideal for wide shapes N > 10240 (WQ-B, WQ-B_16k, EngramWKV, LMHead, MarkovHead).
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v30_h4_occ3(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);
    const int warp_m0 = wm * (M_TILES * 16);
    const int total_k256 = K >> 8;

    const int8_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const float* SA_m = SA + cta_m0;
    uint16_t* Out_m = Out + static_cast<int64_t>(cta_m0) * N;

    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                af[mt][ks]     = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
                af[mt][4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096 + 128]);
            }
        }
        __syncthreads();
    };
    auto store_w_barrier = [&]() __attribute__((always_inline)) {
        if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(0)]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(1)]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(2)]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(3)]) = swap64_if(wr[3], wr_lds_flg(3));
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
    };
    auto compute_half_2ks = [&](int h_off, int a_base) __attribute__((always_inline)) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2][N_TILES];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][a_base + g * 2 + k0], acc[mt][nt]);
        }
    };

    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int s_k = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            compute_half_2ks(0, 0);
            compute_half_2ks(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_half_2ks(0, 0);
        compute_half_2ks(128, 4);
    }

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s_buf);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
        int n_col = cta_n0 + ln;
        float sw_val = (n_col < N) ? SW[n_col] : 0.0f;
        float b_val  = (n_col < N) ? load_bias_f32(Bias, bias_kind, n_col) : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = warp_m0 + mt * 16 + kgrp + r * 4;
                if (m_local < valid_m)
                    s_out[m_local * BN + ln] = f32_to_bf16_u16(
                        static_cast<float>(acc[mt][nt][r]) * SA_m[m_local] * sw_val + b_val);
            }
    }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP) {
            uint16_t* dst = Out_m + static_cast<int64_t>(r) * N + cta_n0 + c8;
            if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0 && (cta_n0 + c8 + 7 < N)) {
                *reinterpret_cast<u32x4*>(dst) =
                    *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
            } else {
                for (int e = 0; e < 8 && cta_n0 + c8 + e < N; ++e)
                    dst[e] = s_out[r * BN + c8 + e];
            }
        }
    }
}

// =========================================================================
// Family 2: v30_ck_2buf (Double-buffered s.w[2] + DBL_A s.a, BK=256, In-CTA Split-K)
// Ideal for Q/KV-A, IndexerWQB, SharedGateUp, SharedDown, WO-B, eh_proj at M<=32!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, bool DBL_A>
__global__ __launch_bounds__(WARPS_M * WARPS_K * 64, 1)
void v30_ck_2buf(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    constexpr int BM = WARPS_M * M_TILES * 16, BN = N_TILES * 16, BLK_TH = WARPS_M * WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER, KS_SUB = 8 / WARPS_K;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x, wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_K), wk = (WARPS_M == 1) ? wid : (wid - wm * WARPS_K);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);
    const int warp_m0 = wm * (M_TILES * 16);

    const int8_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const float* SA_m = SA + cta_m0;
    uint16_t* Out_m = Out + static_cast<int64_t>(cta_m0) * N;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 256];
        alignas(16) int8_t a[A_BUFS][BM * 256];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K);

    const int row_k_step = W_ROWS_PER_ITER * K, w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[abuf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1), half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256(a_rd_row0, c_tot & 7, sub8) + half_off;
            int wbase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    const int total_bk = K >> 8;
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_a(0, ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(1, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0); store_w(0, wr0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads(); compute(1, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_a(0, ar0); store_w(0, wr0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(0, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads(); compute(0, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        }
    }

    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= sizeof(s.w)) ? M_TILES : 1;
    constexpr int SLICE_ROWS = (TILE_PER_PASS == M_TILES) ? BM : 16;
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                int mr = (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&s.a[0][0]);
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN;
            int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            int n_col = cta_n0 + ln;
            if (m_local < valid_m && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                float b_val = load_bias_f32(Bias, bias_kind, n_col);
                s_out[mr * BN + ln] = f32_to_bf16_u16(
                    static_cast<float>(tot) * SA_m[m_local] * SW[n_col] + b_val);
            }
        }
        __syncthreads();
        constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
        const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
        if (tid < ROWS_PER_STEP * TH_PER_ROW) {
            for (int mr = rb; mr < SLICE_ROWS; mr += ROWS_PER_STEP) {
                int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
                if (m_local < valid_m) {
                    uint16_t* dst = Out_m + static_cast<int64_t>(m_local) * N + cta_n0 + c8;
                    if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0 && (cta_n0 + c8 + 7 < N)) {
                        *reinterpret_cast<u32x4*>(dst) =
                            *reinterpret_cast<const u32x4*>(&s_out[mr * BN + c8]);
                    } else {
                        for (int e = 0; e < 8 && cta_n0 + c8 + e < N; ++e)
                            dst[e] = s_out[mr * BN + c8 + e];
                    }
                }
            }
        }
    }
}

// =========================================================================
// Family 3: v30_ck_1buf (Single-buf BK=256 In-CTA Split-K, low LDS & low VGPR!)
// Ideal for M in [33..48] (ck_m48_32 on SharedGateUp/SharedDown/WO-B/Indexer,
// ck_m48_64 on EngramWKV/LMHead).
// =========================================================================
template <int M_TILES, int N_TILES, bool W_SLC>
__global__ __launch_bounds__(256, 1)
void v30_ck_1buf(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    constexpr int WARPS_K = 4;
    constexpr int BM = M_TILES * 16, BN = N_TILES * 16;
    constexpr int W_LOAD_ITERS = BN / 16;
    constexpr int A_LOAD_ITERS = BM / 16;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x, wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);

    const int8_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const float* SA_m = SA + cta_m0;
    uint16_t* Out_m = Out + static_cast<int64_t>(cta_m0) * N;

    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K);

    const int row_k_step = 16 * K, w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][2];

    auto store_a = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * 4096]) = swap64_if(ar[i], sub_flg);
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_tot = wk * 4 + (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + (c_tot >> 3) * 128;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
        }
        __syncthreads();
    };
    auto store_w = [&]() __attribute__((always_inline)) {
        wait_vmcnt<0>();
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * 4096]) = swap64_if(wr[i], sub_flg);
        __syncthreads();
    };
    auto compute = [&]() __attribute__((always_inline)) {
        i32x2 wf[2][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_tot = wk * 4 + (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + (c_tot >> 3) * 128;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][ks], acc[mt][nt]);
    };

    const int total_k256 = K >> 8;
    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a();
        store_w();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int sk = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, sk + i * row_k_step, w_voff0);
            compute();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, sk + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a();
            store_w();
        }
        compute();
    }

    ck_reduce_store_epilogue<BM, BN, 256, 1, WARPS_K, M_TILES, N_TILES, SHARED_BYTES>(
        tid, 0, wk, lane_id, kgrp, cta_n0, valid_m, N, SA_m, SW, Bias, bias_kind, Out_m, s_buf, acc
    );
}

}  // namespace

extern "C" {

// Kernel ID enum exposed to int8_hip_gemm_cpp.py:
//   0: m16_ck2b_16     (BM=16, BN=16, WK=4, DBL_A=true,  SLC=true)
//   1: m16_ck2b_32     (BM=16, BN=32, WK=4, DBL_A=true,  SLC=true)
//   2: m16_ck2b_48     (BM=16, BN=48, WK=4, DBL_A=true,  SLC=true)
//   3: m16_h4_64_s1    (BM=16, BN=64, 1x4,  SLC=true)
//   4: m16_h4_64_s0    (BM=16, BN=64, 1x4,  SLC=false)
//   5: m32_ck2b_16     (BM=32, BN=16, WK=4, DBL_A=true,  SLC=true)
//   6: m32_ck2b_32     (BM=32, BN=32, WK=4, DBL_A=true,  SLC=true)
//   7: m32_ck2b_48     (BM=32, BN=48, WK=4, DBL_A=false, SLC=true)
//   8: m32_h4_64_s1    (BM=32, BN=64, 2x2,  SLC=true)
//   9: m32_h4_64_s0    (BM=32, BN=64, 2x2,  SLC=false)
//  10: m48_ck2b_16     (BM=48, BN=16, WK=4, DBL_A=false, SLC=true)
//  11: m48_ck1b_32     (BM=48, BN=32, WK=4, 1-buf,       SLC=true)
//  12: m48_ck1b_64     (BM=48, BN=64, WK=4, 1-buf,       SLC=true)
//  13: m48_h4_64_s1    (BM=48, BN=64, 1x4,  SLC=true)

int hcu_int8_hip_run(
    hipStream_t stream,
    int kernel_id,
    const int8_t* a,
    const int8_t* w_nk,
    const float* sa,
    const float* sw,
    const void* bias,
    int bias_kind,
    uint16_t* out,
    int m,
    int n,
    int k
) {
    constexpr int64_t kInt32Max = 2147483647LL;
    if (m <= 0 || n <= 0 || k <= 0 || (k & 255) != 0) return -1;
    const int64_t k64 = static_cast<int64_t>(k);
    const int64_t max_m = (m < 48) ? static_cast<int64_t>(m) : 48LL;
    if (64LL * k64 >= kInt32Max || max_m * k64 >= kInt32Max) return -1;
    auto make_grid = [&](int bm, int bn) -> dim3 {
        return dim3(
            static_cast<unsigned int>((static_cast<int64_t>(n) + bn - 1) / bn),
            static_cast<unsigned int>((static_cast<int64_t>(m) + bm - 1) / bm),
            1
        );
    };
    switch (kernel_id) {
        case 0: {
            v30_ck_2buf<1, 1, 1, 4, true, true><<<make_grid(16, 16), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 1: {
            v30_ck_2buf<1, 2, 1, 4, true, true><<<make_grid(16, 32), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 2: {
            v30_ck_2buf<1, 3, 1, 4, true, true><<<make_grid(16, 48), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 3: {
            v30_h4_occ3<1, 1, 1, 4, true, 1><<<make_grid(16, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 4: {
            v30_h4_occ3<1, 1, 1, 4, false, 1><<<make_grid(16, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 5: {
            v30_ck_2buf<2, 1, 1, 4, true, true><<<make_grid(32, 16), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 6: {
            v30_ck_2buf<2, 2, 1, 4, true, true><<<make_grid(32, 32), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 7: {
            v30_ck_2buf<2, 3, 1, 4, true, false><<<make_grid(32, 48), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 8: {
            v30_h4_occ3<1, 2, 2, 2, true, 1><<<make_grid(32, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 9: {
            v30_h4_occ3<1, 2, 2, 2, false, 1><<<make_grid(32, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 10: {
            v30_ck_2buf<3, 1, 1, 4, true, false><<<make_grid(48, 16), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 11: {
            v30_ck_1buf<3, 2, true><<<make_grid(48, 32), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 12: {
            v30_ck_1buf<3, 4, true><<<make_grid(48, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        case 13: {
            v30_h4_occ3<3, 1, 1, 4, true, 1><<<make_grid(48, 64), 256, 0, stream>>>(a, w_nk, sa, sw, bias, bias_kind, out, m, n, k);
            break;
        }
        default:
            return -2;
    }
    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
