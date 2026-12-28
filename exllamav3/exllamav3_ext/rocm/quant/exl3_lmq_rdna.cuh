#pragma once

#include <ATen/Tensor.h>

#if defined(USE_ROCM)

// Build 1-bit sign or 2-bit Lloyd-Max weights + optimal column scales directly from EXL3 trellis on GPU,
// stored in N-block-major contiguous layout for sequential DRAM streaming during block-max screening.
//   q_bits == 1: w_q is (N/128, K/32, 8, 16) int32  (~160 MiB for 202K x 6656)
//   q_bits == 2: w_q is (N/128, K/16, 8, 16) int32  (~321 MiB for 202K x 6656)
//   col_scale:   (N,) fp32
void exl3_lmq_build(
    const at::Tensor& trellis,
    at::Tensor& w_q,
    at::Tensor& col_scale,
    int bits,
    bool mcg,
    bool mul1,
    int q_bits
);

// Lossless 1-bit/2-bit WMMA block-max screen + top-B block union + exact EXL3 WMMA rescore + exact top-k.
//   x_had:     (M, K) fp16, already input-Hadamard-rotated (1 <= M <= 16)
//   trellis:   (K/16, N/16, 16*bits) int16
//   svh:       (N,) fp16
//   w_q:       N-block-major packed 1-bit or 2-bit weights
//   col_scale: (N,) fp32
//   workspace: flat fp32 scratch buffer (>= 16*512*128 + 16*4096 + 1024 floats)
//   out_vals:  (1, M, k) fp32
//   out_idx:   (1, M, k) int64
void exl3_lmq_screen_rescore_topk(
    const at::Tensor& x_had,
    const at::Tensor& trellis,
    const at::Tensor& svh,
    const at::Tensor& w_q,
    const at::Tensor& col_scale,
    at::Tensor& workspace,
    at::Tensor& out_vals,
    at::Tensor& out_idx,
    int bits,
    bool mcg,
    bool mul1,
    int q_bits,
    int vocab_size,
    int top_b,
    float out_scale,
    float softcap
);

#endif
