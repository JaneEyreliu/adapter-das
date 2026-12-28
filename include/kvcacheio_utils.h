// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Minimal excerpt of upstream sgl-kernel aot include/utils.h (v0.5.22,
// lines 342-350), carrying ONLY the WARP_SIZE macro needed by the vendored
// csrc/kvcacheio/transfer.cu (the full utils.h FP8 section is gfx942-gated
// and hard-fails gfx936 builds).

#pragma once

#ifndef USE_ROCM
#define WARP_SIZE 32
#else
#if defined(__GFX9__) || !defined(__HIP_DEVICE_COMPILE__)
#define WARP_SIZE 64
#else
#define WARP_SIZE 32
#endif
#endif
