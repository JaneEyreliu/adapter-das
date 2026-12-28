# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""One Wave64 CTA per row. Select by (score, -local_id), emit by local_id."""

import hashlib
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

SUPPORTED_GROUP_TOPK = (128, 160, 192, 224, 256, 512)

# Keep the HIP source in the Python wheel. Materialize it by digest under
# SGLang's existing JIT cache, without editing its sources or package data.
_SOURCE = r"""
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <climits>
#include <cstdio>

namespace sglang {
namespace ordered_kpool {
constexpr int threads = 512;
constexpr int window = 2 * threads;

__device__ __forceinline__ uint64_t rank_key(float score, int group) {
  const uint32_t bits = __float_as_uint(score);
  const uint32_t ordered = (bits >> 31) ? ~bits : (bits | 0x80000000u);
  return (uint64_t(ordered) << 32) | ~uint32_t(group);
}

// One thread owns both ends of a comparator. Each stage has disjoint
// writers, including when its endpoints belong to different waves.
template <int N, bool Descending, typename T>
__device__ void bitonic(T* data) {
  for (int size = 2; size <= N; size *= 2) {
    for (int step = size / 2; step; step /= 2) {
      for (int t = threadIdx.x; t < N / 2; t += blockDim.x) {
        const int a = 2 * t - (t & (step - 1));
        const int b = a + step;
        const bool down = ((a & size) == 0) == Descending;
        const T x = data[a], y = data[b];
        if (down ? x < y : x > y) {
          data[a] = y;
          data[b] = x;
        }
      }
      __syncthreads();
    }
  }
}

template <int K>
__global__ __launch_bounds__(threads) void select_groups(
    const float* score, int64_t stride, int64_t width, const int32_t* lengths,
    int32_t* out, int pool, int cols, const int32_t* pages, int64_t page_stride,
    int page_rows, int page_cols, const int32_t* page_ids, const int32_t* offsets,
    const int32_t* starts, const int32_t* seq) {
  constexpr int padded = K <= 128 ? 128 : K <= 256 ? 256 : 512;
  __shared__ uint64_t keys[window];
  __shared__ int ids[padded];
  const int64_t row = blockIdx.x;
  const int start = starts ? starts[row] : 0;
  const int n = lengths[row] > 0 ? lengths[row] : 0;
  const int64_t history = int64_t(n < K ? n : K) * pool;
  const int tail = seq ? seq[row] % pool : 0;
  const int64_t page = page_ids ? page_ids[row] : row;
  const int64_t offset = offsets ? offsets[row] : 0;
  // Check the entire logical interval once per row, also on graph replay.
  // The minimum translated token is already bounded by the int32 offset.
  const int64_t last = int64_t(n) * pool + (tail > 0 ? tail : 0) - 1;
  if (last > INT_MAX || last + offset > INT_MAX) {
    if (threadIdx.x == 0) printf("KPool token or offset exceeds int32\n");
    __builtin_trap();
  }
  if (n > K) {
    // After each window the first K keys are the best of the entire prefix.
    // Zero ranks below every real key, including -inf and negative NaNs.
    for (int64_t base = 0; base < n; base += (base == 0 ? window : window - K)) {
      const int keep = base == 0 ? 0 : K;
      for (int i = threadIdx.x + keep; i < window; i += blockDim.x) {
        const int64_t g = base + i - keep;
        const int64_t col = start + g;
        keys[i] = (g < n && col >= 0 && col < width)
                      ? rank_key(score[row * stride + col], int(g)) : 0;
      }
      __syncthreads();
      bitonic<window, true>(keys);
    }
    for (int t = threadIdx.x; t < padded; t += blockDim.x) {
      ids[t] = t < K ? int(~uint32_t(keys[t])) : INT_MAX;
    }
    __syncthreads();
    bitonic<padded, false>(ids);
  }
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const int col = static_cast<int>(i);  // cols was checked before launch
    int64_t token = -1;
    if (col < history) {
      const int group = n > K ? ids[col / pool] : col / pool;
      if (group >= 0 && group < n) token = int64_t(group) * pool + col % pool;
    } else if (col < history + tail) {
      token = int64_t(n) * pool + (col - history);
    }
    if (token >= 0) {
      if (pages) {
        token = page >= 0 && page < page_rows && token < page_cols
                    ? pages[page * page_stride + token] : -1;
      } else {
        token += offset;
      }
    }
    out[row * cols + col] = static_cast<int32_t>(token);
  }
}

using Tensor = tvm::ffi::TensorView;
using Optional = tvm::ffi::Optional<Tensor>;
const int32_t* ptr(const Optional& t) {
  return t.has_value() ? static_cast<const int32_t*>(t.value().data_ptr()) : nullptr;
}
void transform(Tensor score, Tensor lengths, Tensor dst, int64_t pool,
               Optional pages, Optional offsets, Optional starts, Optional seq, Optional page_ids) {
  const auto rows = static_cast<uint32_t>(score.shape()[0]);
  host::LaunchKernel(rows, threads, score.device())(
      select_groups<ADAPTER_GROUP_TOPK>, static_cast<const float*>(score.data_ptr()),
      int64_t(score.strides()[0]), int64_t(score.shape()[1]), static_cast<const int32_t*>(lengths.data_ptr()),
      static_cast<int32_t*>(dst.data_ptr()), int(pool), int(dst.shape()[1]), ptr(pages),
      pages.has_value() ? int64_t(pages.value().strides()[0]) : int64_t(0),
      pages.has_value() ? int(pages.value().shape()[0]) : 0,
      pages.has_value() ? int(pages.value().shape()[1]) : 0,
      ptr(page_ids), ptr(offsets), ptr(starts), ptr(seq));
}
}  // namespace ordered_kpool
}  // namespace sglang
"""


@cache
def _jit(groups):
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.jit.utils.compile.cache import cache_root

    content = _SOURCE.encode()
    digest = hashlib.sha256(content).hexdigest()
    path = cache_root().resolve() / "hcu_adapter" / f"ordered_kpool_{digest}.cuh"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != content:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(path)
    return load_jit(
        f"hcu_ordered_kpool_{groups}_{digest[:12]}",
        cuda_files=[str(path)],
        cuda_wrappers=[("transform", "ordered_kpool::transform")],
        extra_cuda_cflags=[f"-DADAPTER_GROUP_TOPK={groups}"],
    )


def _launch(groups, score, *args):
    if not score.is_cuda:
        raise ValueError("KPool selection requires a GPU tensor")
    with torch.cuda.device(score.device):
        _jit(groups).transform(score, *args)


def fast_kpool_topk_transform_fused(
    score, lengths, kpool, topk, page_table=None, topk_indices_offset=None,
    row_starts=None, seq_lens=None, page_table_row_index=None,
):
    if kpool <= 1 or topk % kpool or topk // kpool not in SUPPORTED_GROUP_TOPK:
        raise ValueError("unsupported pooled top-k budget")
    if score.ndim != 2 or score.dtype != torch.float32 or score.stride(1) != 1:
        raise ValueError("expected FP32 scores with unit column stride")
    rows = score.shape[0]
    if page_table is not None:
        if topk_indices_offset is not None or page_table.ndim != 2 or page_table.stride(1) != 1:
            raise ValueError("expected only a token page table with unit column stride")
        if page_table.device != score.device or page_table.dtype != torch.int32:
            raise ValueError("page table must be int32 on the score device")
        if page_table_row_index is None and page_table.shape[0] != rows:
            raise ValueError("page table row count mismatch")
    elif page_table_row_index is not None:
        raise ValueError("page_table_row_index requires page_table")

    def vector(x):
        if x is None:
            return None
        if x.device != score.device or x.shape != (rows,) or x.dtype != torch.int32:
            raise ValueError("expected one int32 per query on the score device")
        return x.contiguous()

    if lengths is None:
        raise ValueError("missing group lengths")
    cols = topk + (kpool - 1 if seq_lens is not None else 0)
    page_shape = () if page_table is None else page_table.shape
    if max(rows, score.shape[1], kpool, cols, *page_shape) > torch.iinfo(torch.int32).max:
        raise OverflowError("KPool dimensions and group IDs must fit int32")
    result = score.new_empty((rows, cols), dtype=torch.int32)
    if rows:
        args = (
            score, vector(lengths), result, kpool, page_table, vector(topk_indices_offset),
            vector(row_starts), vector(seq_lens), vector(page_table_row_index),
        )
        if page_table is not None and not page_table.numel():
            return result.fill_(-1)
        _launch(topk // kpool, *args)
    return result
