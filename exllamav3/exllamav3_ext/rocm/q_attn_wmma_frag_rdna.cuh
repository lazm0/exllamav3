#pragma once

// RDNA WMMA fragment types and the 16x16x16 FP16 -> FP32 mma for q_attn_wmma_rdna.cu.
//
// dev's hipRTC port (Group 5A/5B) deleted rocm/rdna_wmma.cuh and rocm/rdna_wmma_emu.cuh with the
// rest of the pre-RTC kernel headers: the RDNA GEMM now carries its own fragment types inside
// rtc_kernels/wmma_gemm_rdna.cuh, which is hipRTC-only. The attention kernel needs just the f16
// operands, the mma and the C column mapping, so they live here rather than as a resurrected copy
// of the whole GEMM header. Nothing else in the extension includes this file.
//
// gfx11 / wave32:  A and B fragments are 16 halves per lane (A: one input row = lane & 15 across
// all 16 k of the tile; B: one output column = lane & 15), C is 8 floats with column
// 2*i + (lane >> 4). On gfx12 the operands are 8 halves per lane (k = 8*(lane/16)..+7) and C
// columns are i + 8*(lane >> 4).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__GFX12__) && !defined(EXL3_WMMA_EMULATED)
    #define RDNA_WMMA_GFX12 1
#else
    #define RDNA_WMMA_GFX12 0
#endif

typedef _Float16 half8_t  __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float    float8_t __attribute__((ext_vector_type(8)));

struct WmmaFragA
{
#if RDNA_WMMA_GFX12
    half8_t data;
    __device__ __forceinline__ void clear()
    {
        #pragma unroll
        for (int i = 0; i < 8; i++) ((_Float16*) &data)[i] = (_Float16) 0.0f;
    }
#else
    half16_t data;
    __device__ __forceinline__ void clear()
    {
        #pragma unroll
        for (int i = 0; i < 16; i++) ((_Float16*) &data)[i] = (_Float16) 0.0f;
    }
#endif
};

struct WmmaFragB
{
#if RDNA_WMMA_GFX12
    half8_t data;
    __device__ __forceinline__ void clear()
    {
        #pragma unroll
        for (int i = 0; i < 8; i++) ((_Float16*) &data)[i] = (_Float16) 0.0f;
    }
#else
    half16_t data;
    __device__ __forceinline__ void clear()
    {
        #pragma unroll
        for (int i = 0; i < 16; i++) ((_Float16*) &data)[i] = (_Float16) 0.0f;
    }
#endif
};

struct WmmaFragC
{
    float8_t data;

    __device__ __forceinline__ void clear()
    {
        #pragma unroll
        for (int i = 0; i < 8; i++) ((float*) &data)[i] = 0.0f;
    }

    __device__ __forceinline__ float& operator[](int i) { return ((float*) &data)[i]; }
    __device__ __forceinline__ const float& operator[](int i) const { return ((const float*) &data)[i]; }
};

namespace rdna_wmma
{

// Matrix multiply-accumulate. Operand order is (B, A, C) -- RDNA's v_wmma takes both operands as
// sources and the accumulator last, with the B operand first.
__device__ __forceinline__ void mma_sync
(
    WmmaFragC& c,
    const WmmaFragA& a,
    const WmmaFragB& b
)
{
#if RDNA_WMMA_GFX12
    c.data = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b.data, a.data, c.data);
#else
    c.data = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b.data, a.data, c.data);
#endif
}

// Output column within a 16x16 C fragment owned by lane `lane` at element `i` (0..7).
__device__ __forceinline__ int frag_c_col(int lane, int i)
{
#if RDNA_WMMA_GFX12
    return i + ((lane & 16) >> 1);
#else
    return (i << 1) + (lane >> 4);
#endif
}

// Wave-uniform readfirstlane, used to hoist loop-invariant addresses into SGPRs.
__device__ __forceinline__ int uni(int x)
{
    return __builtin_amdgcn_readfirstlane(x);
}

} // namespace rdna_wmma
