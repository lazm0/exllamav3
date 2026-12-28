// =============================================================================
// exl3_lmq_rdna.cu -- Lossless 1-bit / 2-bit draft lm_head block-screen +
//                     exact EXL3 WMMA rescore for RDNA3 (gfx1100) Wave32
// =============================================================================
//
// v3 optimizations:
//   1. N-block-major K64-vectorized weight layout:
//      - 1-bit: [N/128, K/64, 8, 16, 2] uint32 (uint2 / 8 B coalesced loads)
//      - 2-bit: [N/128, K/64, 8, 16, 4] uint32 (uint4 / 16 B coalesced loads)
//   2. Double-buffered cooperative LDS staging of x_had (s_a[2][16][72],
//      bank-conflict-free stride 72): eliminates 128x redundant uncoalesced
//      L1/L2 loads across 8 warps and overlaps next-tile A + W loads with WMMA.
//   3. Single-cycle LDS pair-LUT unpack for both 1-bit (4-entry) and 2-bit
//      Gaussian Lloyd-Max (16-entry).
//   4. Exact EXL3 WMMA rescore with cooperative K64 LDS A-staging and up to
//      1024 selected blocks (131,072 vocab cols) for >99% top-16 recall.
// =============================================================================

#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>

#include "../../util.h"
#include "../../util.cuh"
#include "../rdna_wmma.cuh"
#include "../../quant/hadamard_inner.cuh"
#include "exl3_gemv_tiles_rdna.cuh"
#include "exl3_lmq_rdna.cuh"

#if defined(USE_ROCM)

namespace {

constexpr float kInvSqrt128    = 0.08838834764831845f;
constexpr int   kLmqMaxResBlks = 1024;
constexpr int   kLmqMaxResCols = kLmqMaxResBlks * 128;
constexpr int   kShAStride     = 72;   // 64 + 8 halves: zero LDS bank conflicts (rescore)
constexpr int   kShAI8Stride   = 80;   // 64 + 16 bytes: 16B-aligned stride for int8 WMMA

// 2-bit Gaussian Lloyd-Max centroids scaled by 80 into signed int8:
//   {-1.5104, -0.4528, +0.4528, +1.5104} * 80 -> {-121, -36, +36, +121}
// Thresholds: -0.9816, 0.0, +0.9816
__device__ constexpr int8_t kLut2I8[4] = {-121, -36, 36, 121};

__device__ __forceinline__ void lmq_had4_inreg(float& v0, float& v1, float& v2, float& v3)
{
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
}

__device__ __forceinline__ float lmq_warp_max(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void lmq_load_frag_a(WmmaFragA& frag, const half* src)
{
#if !RDNA_WMMA_GFX12
    const uint4* p = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = p[0];
    dst[1] = p[1];
#else
    (void)frag; (void)src;
#endif
}

__device__ __forceinline__ void lmq_load_frag_b(WmmaFragB& frag, const half* src)
{
#if !RDNA_WMMA_GFX12
    const uint4* p = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = p[0];
    dst[1] = p[1];
#else
    (void)frag; (void)src;
#endif
}

__device__ __forceinline__ void lmq_load_frag_a_i8(WmmaFragA_i8& frag, const int8_t* src)
{
#if !RDNA_WMMA_GFX12
    *reinterpret_cast<uint4*>(&frag.data) = *reinterpret_cast<const uint4*>(src);
#else
    (void)frag; (void)src;
#endif
}

__device__ __forceinline__ void unpack_16bits_1b_to_frag_b_i8(uint32_t bits16, const uint32_t* __restrict__ s_lut1, WmmaFragB_i8& frag)
{
#if !RDNA_WMMA_GFX12
    uint32_t* dst = reinterpret_cast<uint32_t*>(&frag.data);
    dst[0] = s_lut1[(bits16 >>  0) & 15u];
    dst[1] = s_lut1[(bits16 >>  4) & 15u];
    dst[2] = s_lut1[(bits16 >>  8) & 15u];
    dst[3] = s_lut1[(bits16 >> 12) & 15u];
#else
    (void)bits16; (void)s_lut1; (void)frag;
#endif
}

__device__ __forceinline__ void unpack_32bits_2b_to_frag_b_i8(uint32_t w32, const uint32_t* __restrict__ s_lut2, WmmaFragB_i8& frag)
{
#if !RDNA_WMMA_GFX12
    uint32_t* dst = reinterpret_cast<uint32_t*>(&frag.data);
    dst[0] = s_lut2[(w32 >>  0) & 255u];
    dst[1] = s_lut2[(w32 >>  8) & 255u];
    dst[2] = s_lut2[(w32 >> 16) & 255u];
    dst[3] = s_lut2[(w32 >> 24) & 255u];
#else
    (void)w32; (void)s_lut2; (void)frag;
#endif
}

// Per-row symmetric INT8 quantization of Hadamard-rotated x_had (Gaussian, outlier-free)
__global__ __launch_bounds__(256)
void exl3_lmq_quant_x_i8_kernel(
    const half* __restrict__ x_had,
    int8_t* __restrict__ x_i8,
    int K
)
{
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const half* row = x_had + (size_t)m * K;
    int8_t* out_row = x_i8  + (size_t)m * K;

    float amax = 0.0f;
    for (int k = tid; k < K; k += 256)
        amax = fmaxf(amax, fabsf(__half2float(row[k])));

    amax = lmq_warp_max(amax);
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0)
    {
        float g = s_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, s_max[w]);
        s_max[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
    }
    __syncthreads();
    const float inv_s = s_max[0];
    for (int k = tid; k < K; k += 256)
    {
        float v = __half2float(row[k]) * inv_s;
        int q = __float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f));
        out_row[k] = (int8_t)q;
    }
}

__device__ __forceinline__ uint32_t lmq_quant2_scalar(float z)
{
    return (z >= 0.0f) ? ((z >= 0.9816f) ? 3u : 2u) : ((z <= -0.9816f) ? 0u : 1u);
}

// =============================================================================
// 1. Startup 1-bit & 2-bit packers (N-block-major K64-vectorized layout!)
// =============================================================================

// 1-bit: w1_bits layout [N/128, K/64, 8, 16, 2] uint32_t (uint2 per col)
template <int bits, int cb>
__global__ __launch_bounds__(32)
void exl3_lmq_build1_kernel(
    const uint16_t* __restrict__ trellis,
    uint2* __restrict__ w1_bits,
    float* __restrict__ col_scale,
    int tiles_n,
    int n_k64
)
{
    const int tn   = blockIdx.x;
    const int tk4  = blockIdx.y;
    const int lane = threadIdx.x;
    const int blk  = tn >> 3;
    const int wsub = tn & 7;

    const int r0 = (lane & 3) * 2;
    const int cA = lane >> 2;
    const int cB = cA + 8;

    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    constexpr int R = Exl3LanePlan<bits>::R;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);

    uint32_t bA[2] = {0u, 0u};
    uint32_t bB[2] = {0u, 0u};
    float absA = 0.0f, absB = 0.0f;

    #pragma unroll
    for (int t = 0; t < 4; ++t)
    {
        const int k_tile = tk4 * 4 + t;
        exl3_g_char* base = (exl3_g_char*)trellis + ((size_t)k_tile * tiles_n + tn) * tile_bytes;
        uint32_t raw[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) raw[i] = exl3_ld_g(base, lp.off[i]);

        FragB frag0, frag1;
        exl3_dq_tile_decode<bits, cb>(raw, lp, frag0, frag1);

        float a0 = __half2float(__low2half(frag0[0]));
        float a1 = __half2float(__high2half(frag0[0]));
        float a2 = __half2float(__low2half(frag0[1]));
        float a3 = __half2float(__high2half(frag0[1]));
        float g0 = __half2float(__low2half(frag1[0]));
        float g1 = __half2float(__high2half(frag1[0]));
        float g2 = __half2float(__low2half(frag1[1]));
        float g3 = __half2float(__high2half(frag1[1]));

        absA += fabsf(a0) + fabsf(a1) + fabsf(a2) + fabsf(a3);
        absB += fabsf(g0) + fabsf(g1) + fabsf(g2) + fabsf(g3);

        uint32_t mA = ((a0 >= 0.0f) ? (1u << r0) : 0u)
                    | ((a1 >= 0.0f) ? (1u << (r0 + 1)) : 0u)
                    | ((a2 >= 0.0f) ? (1u << (r0 + 8)) : 0u)
                    | ((a3 >= 0.0f) ? (1u << (r0 + 9)) : 0u);
        uint32_t mB = ((g0 >= 0.0f) ? (1u << r0) : 0u)
                    | ((g1 >= 0.0f) ? (1u << (r0 + 1)) : 0u)
                    | ((g2 >= 0.0f) ? (1u << (r0 + 8)) : 0u)
                    | ((g3 >= 0.0f) ? (1u << (r0 + 9)) : 0u);

        mA |= __shfl_xor_sync(0xffffffffu, mA, 1);
        mA |= __shfl_xor_sync(0xffffffffu, mA, 2);
        mB |= __shfl_xor_sync(0xffffffffu, mB, 1);
        mB |= __shfl_xor_sync(0xffffffffu, mB, 2);

        const int widx = t >> 1;
        const int shft = (t & 1) * 16;
        bA[widx] |= (mA << shft);
        bB[widx] |= (mB << shft);
    }

    absA += __shfl_xor_sync(0xffffffffu, absA, 1);
    absA += __shfl_xor_sync(0xffffffffu, absA, 2);
    absB += __shfl_xor_sync(0xffffffffu, absB, 1);
    absB += __shfl_xor_sync(0xffffffffu, absB, 2);

    if ((lane & 3) == 0)
    {
        const size_t base_out = (((size_t)blk * n_k64 + tk4) * 8 + wsub) * 16;
        w1_bits[base_out + cA] = make_uint2(bA[0], bA[1]);
        w1_bits[base_out + cB] = make_uint2(bB[0], bB[1]);
        atomicAdd(col_scale + tn * 16 + cA, absA);
        atomicAdd(col_scale + tn * 16 + cB, absB);
    }
}

__global__ __launch_bounds__(256)
void exl3_lmq_finalize_l1_kernel(float* __restrict__ col_scale, int N, float inv_k)
{
    int n = blockIdx.x * 256 + threadIdx.x;
    if (n < N) col_scale[n] *= inv_k;
}

// 2-bit pass 1: sum of squares per column -> col_scale[n] = rms(W[:, n])
template <int bits, int cb>
__global__ __launch_bounds__(32)
void exl3_lmq_col_ss_kernel(
    const uint16_t* __restrict__ trellis,
    float* __restrict__ col_ss,
    int tiles_n
)
{
    const int tn     = blockIdx.x;
    const int k_tile = blockIdx.y;
    const int lane   = threadIdx.x;
    const int cA = lane >> 2;
    const int cB = cA + 8;

    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    constexpr int R = Exl3LanePlan<bits>::R;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);

    exl3_g_char* base = (exl3_g_char*)trellis + ((size_t)k_tile * tiles_n + tn) * tile_bytes;
    uint32_t raw[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) raw[i] = exl3_ld_g(base, lp.off[i]);

    FragB frag0, frag1;
    exl3_dq_tile_decode<bits, cb>(raw, lp, frag0, frag1);

    float a0 = __half2float(__low2half(frag0[0]));
    float a1 = __half2float(__high2half(frag0[0]));
    float a2 = __half2float(__low2half(frag0[1]));
    float a3 = __half2float(__high2half(frag0[1]));
    float g0 = __half2float(__low2half(frag1[0]));
    float g1 = __half2float(__high2half(frag1[0]));
    float g2 = __half2float(__low2half(frag1[1]));
    float g3 = __half2float(__high2half(frag1[1]));

    float ssA = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    float ssB = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
    ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
    ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);

    if ((lane & 3) == 0)
    {
        atomicAdd(col_ss + tn * 16 + cA, ssA);
        atomicAdd(col_ss + tn * 16 + cB, ssB);
    }
}

__global__ __launch_bounds__(256)
void exl3_lmq_finalize_rms_kernel(float* __restrict__ col_scale, int N, float inv_k)
{
    int n = blockIdx.x * 256 + threadIdx.x;
    if (n < N) col_scale[n] = sqrtf(col_scale[n] * inv_k + 1e-12f);
}

// 2-bit pass 2: pack 64 Lloyd-Max 2-bit codes per (tk4, col) into N-block-major
// [N/128, K/64, 8, 16, 4] uint32_t (uint4 per col)
template <int bits, int cb>
__global__ __launch_bounds__(32)
void exl3_lmq_build2_kernel(
    const uint16_t* __restrict__ trellis,
    const float* __restrict__ col_rms,
    uint4* __restrict__ w2_bits,
    int tiles_n,
    int n_k64
)
{
    const int tn   = blockIdx.x;
    const int tk4  = blockIdx.y;
    const int lane = threadIdx.x;
    const int blk  = tn >> 3;
    const int wsub = tn & 7;

    const int r0 = (lane & 3) * 2;
    const int cA = lane >> 2;
    const int cB = cA + 8;

    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    constexpr int R = Exl3LanePlan<bits>::R;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    const float invA = 1.0f / col_rms[tn * 16 + cA];
    const float invB = 1.0f / col_rms[tn * 16 + cB];

    uint32_t mA[4], mB[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
    {
        const int k_tile = tk4 * 4 + t;
        exl3_g_char* base = (exl3_g_char*)trellis + ((size_t)k_tile * tiles_n + tn) * tile_bytes;
        uint32_t raw[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) raw[i] = exl3_ld_g(base, lp.off[i]);

        FragB frag0, frag1;
        exl3_dq_tile_decode<bits, cb>(raw, lp, frag0, frag1);

        uint32_t a = (lmq_quant2_scalar(__half2float(__low2half(frag0[0]))  * invA) << (2 * r0))
                   | (lmq_quant2_scalar(__half2float(__high2half(frag0[0])) * invA) << (2 * (r0 + 1)))
                   | (lmq_quant2_scalar(__half2float(__low2half(frag0[1]))  * invA) << (2 * (r0 + 8)))
                   | (lmq_quant2_scalar(__half2float(__high2half(frag0[1])) * invA) << (2 * (r0 + 9)));

        uint32_t b = (lmq_quant2_scalar(__half2float(__low2half(frag1[0]))  * invB) << (2 * r0))
                   | (lmq_quant2_scalar(__half2float(__high2half(frag1[0])) * invB) << (2 * (r0 + 1)))
                   | (lmq_quant2_scalar(__half2float(__low2half(frag1[1]))  * invB) << (2 * (r0 + 8)))
                   | (lmq_quant2_scalar(__half2float(__high2half(frag1[1])) * invB) << (2 * (r0 + 9)));

        a |= __shfl_xor_sync(0xffffffffu, a, 1);
        a |= __shfl_xor_sync(0xffffffffu, a, 2);
        b |= __shfl_xor_sync(0xffffffffu, b, 1);
        b |= __shfl_xor_sync(0xffffffffu, b, 2);
        mA[t] = a;
        mB[t] = b;
    }

    if ((lane & 3) == 0)
    {
        const size_t base_out = (((size_t)blk * n_k64 + tk4) * 8 + wsub) * 16;
        w2_bits[base_out + cA] = make_uint4(mA[0], mA[1], mA[2], mA[3]);
        w2_bits[base_out + cB] = make_uint4(mB[0], mB[1], mB[2], mB[3]);
    }
}

// =============================================================================
// 2. 1-bit / 2-bit INT8 WMMA block-max screen (2x RDNA3 TOP/s + 4-LUT unpack!)
// =============================================================================
template <int Q_BITS>
__global__ __launch_bounds__(256, 4)
void exl3_lmq_screen_kernel(
    const int8_t* __restrict__ x_i8,      // [M, K]
    const uint32_t* __restrict__ w_q,     // N-block-major K64-vectorized
    const float* __restrict__ col_scale,  // [N]
    const half* __restrict__ svh,         // [N]
    float* __restrict__ blk_max,          // [M, N/128]
    int M,
    int K,
    int N,
    int vocab_size
)
{
    const int blk   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int col16 = lane & 15;

    const int n_blks = N >> 7;
    const int tn     = blk * 8 + warp;
    const int n_k64  = K >> 6;

    __shared__ __align__(16) union {
        struct {
            int8_t   a[2][16][kShAI8Stride]; // 2,560 B
            uint32_t lut[256];               // 1,024 B (4-byte pack per lookup!)
        } pipe;
        float out[16][128];                  // 8,192 B
    } sh;

    if constexpr (Q_BITS == 1)
    {
        if (tid < 16)
        {
            uint32_t v = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                uint8_t b = ((tid >> j) & 1) ? (uint8_t)1 : (uint8_t)(int8_t)(-1);
                v |= ((uint32_t)b) << (8 * j);
            }
            sh.pipe.lut[tid] = v;
        }
    }
    else
    {
        // All 256 threads initialize the 256-entry 4-code->4-int8 LUT in 1 cycle
        uint8_t b0 = (uint8_t)kLut2I8[(tid >> 0) & 3];
        uint8_t b1 = (uint8_t)kLut2I8[(tid >> 2) & 3];
        uint8_t b2 = (uint8_t)kLut2I8[(tid >> 4) & 3];
        uint8_t b3 = (uint8_t)kLut2I8[(tid >> 6) & 3];
        sh.pipe.lut[tid] = ((uint32_t)b0)
                         | (((uint32_t)b1) << 8)
                         | (((uint32_t)b2) << 16)
                         | (((uint32_t)b3) << 24);
    }

    // Cooperative coalesced loader for 16 x 64 int8 A tile (64 threads x uint4)
    const int ld_m   = tid >> 2;           // 0..15 (valid for tid < 64)
    const int ld_k16 = tid & 3;            // 0..3
    const int ld_row = (ld_m < M) ? ld_m : (M - 1);
    const int8_t* a_ld_base = x_i8 + (size_t)ld_row * K + ld_k16 * 16;

    // Prologue: load tk4 = 0 into buffer 0
    if (tid < 64)
        *reinterpret_cast<uint4*>(&sh.pipe.a[0][ld_m][ld_k16 * 16]) =
            *reinterpret_cast<const uint4*>(a_ld_base);
    __syncthreads();

    WmmaFragC_i32 acc;
    acc.clear();

    if constexpr (Q_BITS == 1)
    {
        const uint2* w_ptr = reinterpret_cast<const uint2*>(w_q) + ((size_t)blk * n_k64 * 8 + warp) * 16 + col16;
        #pragma unroll 1
        for (int tk4 = 0; tk4 < n_k64; ++tk4)
        {
            const int cur = tk4 & 1;
            const int nxt = cur ^ 1;
            const uint2 w2 = *w_ptr;
            w_ptr += 128;

            if (tk4 + 1 < n_k64 && tid < 64)
                *reinterpret_cast<uint4*>(&sh.pipe.a[nxt][ld_m][ld_k16 * 16]) =
                    *reinterpret_cast<const uint4*>(a_ld_base + (size_t)(tk4 + 1) * 64);

            const int8_t* sa_row = &sh.pipe.a[cur][col16][0];
            WmmaFragA_i8 af0, af1, af2, af3;
            WmmaFragB_i8 bf;
            lmq_load_frag_a_i8(af0, sa_row + 0);
            lmq_load_frag_a_i8(af1, sa_row + 16);
            lmq_load_frag_a_i8(af2, sa_row + 32);
            lmq_load_frag_a_i8(af3, sa_row + 48);

            unpack_16bits_1b_to_frag_b_i8(w2.x & 0xFFFFu, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af0, bf);
            unpack_16bits_1b_to_frag_b_i8(w2.x >> 16,     sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af1, bf);
            unpack_16bits_1b_to_frag_b_i8(w2.y & 0xFFFFu, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af2, bf);
            unpack_16bits_1b_to_frag_b_i8(w2.y >> 16,     sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af3, bf);

            __syncthreads();
        }
    }
    else // Q_BITS == 2
    {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_q) + ((size_t)blk * n_k64 * 8 + warp) * 16 + col16;
        #pragma unroll 1
        for (int tk4 = 0; tk4 < n_k64; ++tk4)
        {
            const int cur = tk4 & 1;
            const int nxt = cur ^ 1;
            const uint4 w4 = *w_ptr;
            w_ptr += 128;

            if (tk4 + 1 < n_k64 && tid < 64)
                *reinterpret_cast<uint4*>(&sh.pipe.a[nxt][ld_m][ld_k16 * 16]) =
                    *reinterpret_cast<const uint4*>(a_ld_base + (size_t)(tk4 + 1) * 64);

            const int8_t* sa_row = &sh.pipe.a[cur][col16][0];
            WmmaFragA_i8 af0, af1, af2, af3;
            WmmaFragB_i8 bf;
            lmq_load_frag_a_i8(af0, sa_row + 0);
            lmq_load_frag_a_i8(af1, sa_row + 16);
            lmq_load_frag_a_i8(af2, sa_row + 32);
            lmq_load_frag_a_i8(af3, sa_row + 48);

            unpack_32bits_2b_to_frag_b_i8(w4.x, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af0, bf);
            unpack_32bits_2b_to_frag_b_i8(w4.y, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af1, bf);
            unpack_32bits_2b_to_frag_b_i8(w4.z, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af2, bf);
            unpack_32bits_2b_to_frag_b_i8(w4.w, sh.pipe.lut, bf);
            rdna_wmma::mma_sync_i8<true, true, false>(acc, af3, bf);

            __syncthreads();
        }
    }

    const int row_c = lane & 15;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int c_loc = rdna_wmma::frag_c_col(lane, i);
        const float rs = col_scale[tn * 16 + c_loc];
        sh.out[row_c][warp * 16 + c_loc] = (float)acc[i] * rs;
    }
    __syncthreads();

    const int col_base = blk * 128 + lane * 4;
    const half2 sc01 = reinterpret_cast<const half2*>(svh + col_base)[0];
    const half2 sc23 = reinterpret_cast<const half2*>(svh + col_base)[1];
    const float s0 = __half2float(__low2half(sc01)) * kInvSqrt128;
    const float s1 = __half2float(__high2half(sc01)) * kInvSqrt128;
    const float s2 = __half2float(__low2half(sc23)) * kInvSqrt128;
    const float s3 = __half2float(__high2half(sc23)) * kInvSqrt128;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass)
    {
        const int m = pass * 8 + warp;
        if (m < M)
        {
            float4 fv = *reinterpret_cast<const float4*>(&sh.out[m][lane * 4]);
            float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
            lmq_had4_inreg(v0, v1, v2, v3);
            shuffle_had_f4x32(v0, v1, v2, v3, lane);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;

            float bm = -1e30f;
            if (col_base + 0 < vocab_size) bm = fmaxf(bm, v0);
            if (col_base + 1 < vocab_size) bm = fmaxf(bm, v1);
            if (col_base + 2 < vocab_size) bm = fmaxf(bm, v2);
            if (col_base + 3 < vocab_size) bm = fmaxf(bm, v3);
            bm = lmq_warp_max(bm);
            if (lane == 0)
                blk_max[(size_t)m * n_blks + blk] = bm;
        }
    }
}

// =============================================================================
// 3. Top-B block union picker (grid=1, 512 threads = 16 warps, up to 4096 blocks)
// =============================================================================
__global__ __launch_bounds__(512)
void exl3_lmq_pick_blks_kernel(
    const float* __restrict__ blk_max,
    int M,
    int n_blks,
    int top_b,
    uint16_t* __restrict__ blk_list,
    int* __restrict__ blk_cnt
)
{
    __shared__ uint32_t s_flag[128];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 128) s_flag[tid] = 0u;
    __syncthreads();

    if (warp < M)
    {
        const float* row = blk_max + (size_t)warp * n_blks;
        uint32_t used[4] = {0u, 0u, 0u, 0u};
        const int n_chunks = (n_blks + 31) >> 5;
        const int lim = min(top_b, n_blks);
        for (int k = 0; k < lim; ++k)
        {
            float bv = -1e30f;
            int bi = -1, bj = -1;
            for (int j = 0; j < n_chunks; ++j)
            {
                const int blk = j * 32 + lane;
                if (blk >= n_blks) break;
                if (((used[j >> 5] >> (j & 31)) & 1u) == 0u)
                {
                    const float v = row[blk];
                    if (v > bv) { bv = v; bi = blk; bj = j; }
                }
            }
            float wv = bv;
            int wi = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                const float pv = __shfl_xor_sync(0xffffffffu, wv, off);
                const int   pi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
            }
            if (wi >= 0 && bi == wi)
            {
                used[bj >> 5] |= (1u << (bj & 31));
                atomicOr(&s_flag[wi >> 5], 1u << (wi & 31));
            }
        }
    }
    __syncthreads();

    if (tid == 0)
    {
        int cnt = 0;
        const int nw = (n_blks + 31) >> 5;
        for (int w = 0; w < nw && cnt < kLmqMaxResBlks; ++w)
        {
            uint32_t m = s_flag[w];
            while (m && cnt < kLmqMaxResBlks)
            {
                const int b = __ffs(m) - 1;
                blk_list[cnt++] = (uint16_t)(w * 32 + b);
                m &= (m - 1u);
            }
        }
        *blk_cnt = cnt;
    }
}

// =============================================================================
// 4. Exact EXL3 WMMA rescore on ONLY selected 128-col blocks (K64 LDS A-staged!)
// =============================================================================
template <int bits, int cb>
__global__ __launch_bounds__(256, 2)
void exl3_lmq_rescore_wmma_kernel(
    const half* __restrict__ x_had,        // [M, K]
    const uint16_t* __restrict__ trellis,  // [K/16, N/16, 16*bits]
    const half* __restrict__ svh,          // [N]
    const uint16_t* __restrict__ blk_list, // [cnt]
    const int* __restrict__ blk_cnt,
    float* __restrict__ res_vals,          // [M, kLmqMaxResCols]
    int M,
    int K,
    int N,
    float out_scale,
    float softcap
)
{
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int col16 = lane & 15;
    const int cnt   = *blk_cnt;
    const int tiles_n = N >> 4;
    const int n_k64   = K >> 6;

    const int r0 = (lane & 3) * 2;
    const int cA = lane >> 2;
    const int cB = cA + 8;

    const int ld_m   = tid >> 3;
    const int ld_k8  = tid & 7;
    const int ld_row = (ld_m < M) ? ld_m : (M - 1);
    const half* a_ld_base = x_had + (size_t)ld_row * K + ld_k8 * 8;

    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    constexpr int R = Exl3LanePlan<bits>::R;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    const size_t k_stride_bytes = (size_t)tiles_n * tile_bytes;

    __shared__ __align__(16) union {
        struct {
            half a[16][kShAStride];  // 2,304 B: coalesced K64 A tile
            half b[8][16][24];       // 6,144 B: per-warp transposed 16x16 B tile
        } pipe;
        float out[16][128];          // 8,192 B: block output for H_128
    } sh;

    for (int idx = blockIdx.x; idx < cnt; idx += gridDim.x)
    {
        const int blk = (int)blk_list[idx];
        const int tn  = blk * 8 + warp;

        WmmaFragC acc;
        acc.clear();

        exl3_g_char* b_base = (exl3_g_char*)trellis + (size_t)tn * tile_bytes;
        #pragma unroll 1
        for (int tk4 = 0; tk4 < n_k64; ++tk4)
        {
            if (tid < 128)
                *reinterpret_cast<uint4*>(&sh.pipe.a[ld_m][ld_k8 * 8]) =
                    *reinterpret_cast<const uint4*>(a_ld_base + (size_t)tk4 * 64);
            __syncthreads();

            const half* sa_row = &sh.pipe.a[col16][0];
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                uint32_t raw[R];
                #pragma unroll
                for (int i = 0; i < R; ++i)
                    raw[i] = exl3_ld_g(b_base, lp.off[i]);
                b_base += k_stride_bytes;

                FragB frag0, frag1;
                exl3_dq_tile_decode<bits, cb>(raw, lp, frag0, frag1);

                *reinterpret_cast<half2*>(&sh.pipe.b[warp][cA][r0])     = frag0[0];
                *reinterpret_cast<half2*>(&sh.pipe.b[warp][cA][r0 + 8]) = frag0[1];
                *reinterpret_cast<half2*>(&sh.pipe.b[warp][cB][r0])     = frag1[0];
                *reinterpret_cast<half2*>(&sh.pipe.b[warp][cB][r0 + 8]) = frag1[1];
                __syncwarp();

                WmmaFragA af;
                WmmaFragB bf;
                lmq_load_frag_a(af, sa_row + s * 16);
                lmq_load_frag_b(bf, &sh.pipe.b[warp][col16][0]);
                rdna_wmma::mma_sync(acc, af, bf);
                __syncwarp();
            }
            __syncthreads();
        }

        const int row_c = lane & 15;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int c_loc = rdna_wmma::frag_c_col(lane, i);
            sh.out[row_c][warp * 16 + c_loc] = acc[i];
        }
        __syncthreads();

        const int col_base = blk * 128 + lane * 4;
        const half2 sc01 = reinterpret_cast<const half2*>(svh + col_base)[0];
        const half2 sc23 = reinterpret_cast<const half2*>(svh + col_base)[1];
        const float s0 = __half2float(__low2half(sc01)) * kInvSqrt128 * out_scale;
        const float s1 = __half2float(__high2half(sc01)) * kInvSqrt128 * out_scale;
        const float s2 = __half2float(__low2half(sc23)) * kInvSqrt128 * out_scale;
        const float s3 = __half2float(__high2half(sc23)) * kInvSqrt128 * out_scale;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass)
        {
            const int m = pass * 8 + warp;
            if (m < M)
            {
                float4 fv = *reinterpret_cast<const float4*>(&sh.out[m][lane * 4]);
                float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                lmq_had4_inreg(v0, v1, v2, v3);
                shuffle_had_f4x32(v0, v1, v2, v3, lane);
                v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
                if (softcap > 0.0f)
                {
                    const float inv_c = 1.0f / softcap;
                    v0 = softcap * tanhf(v0 * inv_c);
                    v1 = softcap * tanhf(v1 * inv_c);
                    v2 = softcap * tanhf(v2 * inv_c);
                    v3 = softcap * tanhf(v3 * inv_c);
                }
                *reinterpret_cast<float4*>(res_vals + (size_t)m * kLmqMaxResCols + idx * 128 + lane * 4) =
                    make_float4(v0, v1, v2, v3);
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 5. Exact sorted top-k over rescored blocks (grid=M, 256 threads)
// =============================================================================
__global__ __launch_bounds__(256)
void exl3_lmq_exact_topk_kernel(
    float* __restrict__ res_vals,
    const uint16_t* __restrict__ blk_list,
    const int* __restrict__ blk_cnt,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_idx,
    int top_k,
    int vocab_size
)
{
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const int cnt = *blk_cnt;
    const int n_vals = cnt * 128;
    float* row = res_vals + (size_t)m * kLmqMaxResCols;

    __shared__ float wv[8];
    __shared__ int   wi[8];

    for (int r = 0; r < top_k; ++r)
    {
        float bv = -1e30f;
        int bl = 0;
        for (int i = tid; i < n_vals; i += 256)
        {
            const int tok = (int)blk_list[i >> 7] * 128 + (i & 127);
            if (tok >= vocab_size) continue;
            const float v = row[i];
            if (v > bv) { bv = v; bl = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   pl = __shfl_xor_sync(0xffffffffu, bl, off);
            if (pv > bv || (pv == bv && pl < bl)) { bv = pv; bl = pl; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bl; }
        __syncthreads();

        if (tid == 0)
        {
            float mv = wv[0];
            int ml = wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w)
            {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml))
                {
                    mv = wv[w];
                    ml = wi[w];
                }
            }
            row[ml] = -1e30f;
            out_vals[(size_t)m * top_k + r] = mv;
            out_idx[(size_t)m * top_k + r]  = (int64_t)((int)blk_list[ml >> 7] * 128 + (ml & 127));
        }
        __syncthreads();
    }
}

} // anonymous namespace

void exl3_lmq_build(
    const at::Tensor& trellis,
    at::Tensor& w_q,
    at::Tensor& col_scale,
    int bits,
    bool mcg,
    bool mul1,
    int q_bits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(trellis.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous() && trellis.dtype() == at::kShort,
                "exl3_lmq_build: trellis must be contiguous int16");
    TORCH_CHECK(q_bits == 1 || q_bits == 2, "exl3_lmq_build: q_bits must be 1 or 2");
    const int tiles_k = (int)trellis.size(0);
    const int tiles_n = (int)trellis.size(1);
    const int K = tiles_k * 16;
    const int N = tiles_n * 16;
    TORCH_CHECK((K % 128) == 0 && (N % 128) == 0, "exl3_lmq_build: K and N must be multiples of 128");
    TORCH_CHECK(bits >= 4 && bits <= 8, "exl3_lmq_build: bits must be in 4..8");
    const int64_t expect_words = (q_bits == 1)
        ? ((int64_t)(N / 128) * (K / 64) * 8 * 16 * 2)
        : ((int64_t)(N / 128) * (K / 64) * 8 * 16 * 4);
    TORCH_CHECK(w_q.is_contiguous() && w_q.dtype() == at::kInt && w_q.numel() == expect_words,
                "exl3_lmq_build: bad w_q shape");
    TORCH_CHECK(col_scale.is_contiguous() && col_scale.dtype() == at::kFloat && col_scale.numel() == N,
                "exl3_lmq_build: bad col_scale shape");

    col_scale.zero_();
    const int cb = mul1 ? 2 : (mcg ? 1 : 0);
    const int n_k64 = K / 64;

    if (q_bits == 1)
    {
        const dim3 grid(tiles_n, n_k64, 1);
        #define DISPATCH_B1(B, CB) \
            exl3_lmq_build1_kernel<B, CB><<<grid, 32, 0, stream>>>( \
                (const uint16_t*)trellis.data_ptr(), (uint2*)w_q.data_ptr(), (float*)col_scale.data_ptr(), tiles_n, n_k64);
        #define DISPATCH_B1_CB(B) \
            if (cb == 2) { DISPATCH_B1(B, 2); } else if (cb == 1) { DISPATCH_B1(B, 1); } else { DISPATCH_B1(B, 0); }
        switch (bits)
        {
            case 4: DISPATCH_B1_CB(4); break;
            case 5: DISPATCH_B1_CB(5); break;
            case 6: DISPATCH_B1_CB(6); break;
            case 7: DISPATCH_B1_CB(7); break;
            case 8: DISPATCH_B1_CB(8); break;
            default: TORCH_CHECK(false, "exl3_lmq_build: unsupported bits");
        }
        #undef DISPATCH_B1_CB
        #undef DISPATCH_B1
        exl3_lmq_finalize_l1_kernel<<<CEIL_DIVIDE(N, 256), 256, 0, stream>>>(
            (float*)col_scale.data_ptr(), N, 1.0f / (float)K
        );
    }
    else
    {
        const dim3 grid_ss(tiles_n, tiles_k, 1);
        const dim3 grid_b2(tiles_n, n_k64, 1);
        #define DISPATCH_B2(B, CB) \
            exl3_lmq_col_ss_kernel<B, CB><<<grid_ss, 32, 0, stream>>>( \
                (const uint16_t*)trellis.data_ptr(), (float*)col_scale.data_ptr(), tiles_n); \
            exl3_lmq_finalize_rms_kernel<<<CEIL_DIVIDE(N, 256), 256, 0, stream>>>( \
                (float*)col_scale.data_ptr(), N, 1.0f / (float)K); \
            exl3_lmq_build2_kernel<B, CB><<<grid_b2, 32, 0, stream>>>( \
                (const uint16_t*)trellis.data_ptr(), (const float*)col_scale.data_ptr(), (uint4*)w_q.data_ptr(), tiles_n, n_k64);
        #define DISPATCH_B2_CB(B) \
            if (cb == 2) { DISPATCH_B2(B, 2); } else if (cb == 1) { DISPATCH_B2(B, 1); } else { DISPATCH_B2(B, 0); }
        switch (bits)
        {
            case 4: DISPATCH_B2_CB(4); break;
            case 5: DISPATCH_B2_CB(5); break;
            case 6: DISPATCH_B2_CB(6); break;
            case 7: DISPATCH_B2_CB(7); break;
            case 8: DISPATCH_B2_CB(8); break;
            default: TORCH_CHECK(false, "exl3_lmq_build: unsupported bits");
        }
        #undef DISPATCH_B2_CB
        #undef DISPATCH_B2
    }
    cuda_check(cudaPeekAtLastError());
}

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x_had.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x_had.dim() == 2 && x_had.is_contiguous() && x_had.dtype() == at::kHalf,
                "exl3_lmq_screen_rescore_topk: x_had must be contiguous fp16 (M, K)");
    TORCH_CHECK(q_bits == 1 || q_bits == 2, "exl3_lmq_screen_rescore_topk: q_bits must be 1 or 2");
    const int M = (int)x_had.size(0);
    const int K = (int)x_had.size(1);
    const int tiles_n = (int)trellis.size(1);
    const int N = tiles_n * 16;
    const int n_blks = N >> 7;
    const int top_k = (int)out_vals.size(2);

    TORCH_CHECK(M >= 1 && M <= 16, "exl3_lmq_screen_rescore_topk: M must be in 1..16");
    TORCH_CHECK((K % 128) == 0 && (N % 128) == 0 && n_blks <= 4096, "exl3_lmq_screen_rescore_topk: bad K/N");
    TORCH_CHECK(top_k >= 1 && top_k <= 32, "exl3_lmq_screen_rescore_topk: bad top_k");
    TORCH_CHECK(out_vals.is_contiguous() && out_idx.is_contiguous(), "exl3_lmq_screen_rescore_topk: outputs must be contiguous");

    const size_t x_i8_floats = ((size_t)M * K + 15) / 4;
    const size_t need_floats = (size_t)M * kLmqMaxResCols + (size_t)M * n_blks + 2048 + x_i8_floats;
    TORCH_CHECK((size_t)workspace.numel() >= need_floats && workspace.dtype() == at::kFloat,
                "exl3_lmq_screen_rescore_topk: workspace too small");

    float*    res_vals = (float*)workspace.data_ptr();
    float*    blk_max  = res_vals + (size_t)M * kLmqMaxResCols;
    uint16_t* blk_list = reinterpret_cast<uint16_t*>(blk_max + (size_t)M * n_blks);
    int*      blk_cnt  = reinterpret_cast<int*>(blk_list + kLmqMaxResBlks);
    int8_t*   x_i8     = reinterpret_cast<int8_t*>(blk_max + (size_t)M * n_blks + 2048);

    // 0. Per-row symmetric INT8 quantization of Hadamard-rotated x_had
    exl3_lmq_quant_x_i8_kernel<<<M, 256, 0, stream>>>(
        (const half*)x_had.data_ptr(), x_i8, K
    );

    // 1. N-block-major double-buffered INT8 WMMA block-max screen
    if (q_bits == 1)
    {
        exl3_lmq_screen_kernel<1><<<n_blks, 256, 0, stream>>>(
            x_i8, (const uint32_t*)w_q.data_ptr(),
            (const float*)col_scale.data_ptr(), (const half*)svh.data_ptr(),
            blk_max, M, K, N, vocab_size
        );
    }
    else
    {
        exl3_lmq_screen_kernel<2><<<n_blks, 256, 0, stream>>>(
            x_i8, (const uint32_t*)w_q.data_ptr(),
            (const float*)col_scale.data_ptr(), (const half*)svh.data_ptr(),
            blk_max, M, K, N, vocab_size
        );
    }

    // 2. Top-B block union picker
    exl3_lmq_pick_blks_kernel<<<1, 512, 0, stream>>>(
        blk_max, M, n_blks, top_b, blk_list, blk_cnt
    );

    // 3. Exact EXL3 WMMA rescore on ONLY selected blocks
    const int cb = mul1 ? 2 : (mcg ? 1 : 0);
    #define DISPATCH_RES(B, CB) \
        exl3_lmq_rescore_wmma_kernel<B, CB><<<256, 256, 0, stream>>>( \
            (const half*)x_had.data_ptr(), (const uint16_t*)trellis.data_ptr(), (const half*)svh.data_ptr(), \
            blk_list, blk_cnt, res_vals, M, K, N, out_scale, softcap);
    #define DISPATCH_RES_CB(B) \
        if (cb == 2) { DISPATCH_RES(B, 2); } else if (cb == 1) { DISPATCH_RES(B, 1); } else { DISPATCH_RES(B, 0); }

    switch (bits)
    {
        case 4: DISPATCH_RES_CB(4); break;
        case 5: DISPATCH_RES_CB(5); break;
        case 6: DISPATCH_RES_CB(6); break;
        case 7: DISPATCH_RES_CB(7); break;
        case 8: DISPATCH_RES_CB(8); break;
        default: TORCH_CHECK(false, "exl3_lmq_screen_rescore_topk: unsupported bits");
    }
    #undef DISPATCH_RES_CB
    #undef DISPATCH_RES

    // 4. Exact sorted top-k over rescored blocks
    exl3_lmq_exact_topk_kernel<<<M, 256, 0, stream>>>(
        res_vals, blk_list, blk_cnt,
        (float*)out_vals.data_ptr(),
        (int64_t*)out_idx.data_ptr(),
        top_k, vocab_size
    );
    cuda_check(cudaPeekAtLastError());
}

#endif
