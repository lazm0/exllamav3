// Self-contained NVRTC / hipRTC kernels for DFlash2 speculative drafting:
//   KERNEL_KIND == 0: dflash2_dynconv_rtc       (K_TX_FP32, K_TB_BF16, K_TO_FP32, K_ACCUM)
//   KERNEL_KIND == 1: dflash2_selector_walk_rtc (K_TG_FP32, K_TC_BF16)
//   KERNEL_KIND == 2: dflash2_topk_rtc          (K_FP32, K_K, K_E)
//   KERNEL_KIND == 3: dflash2_tree_build_rtc    (K_TG_FP32, K_TC_BF16)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_philox.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: dflash2_dynconv_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_TX_FP32
#define K_TX_FP32 0
#endif
#ifndef K_TB_BF16
#define K_TB_BF16 0
#endif
#ifndef K_TO_FP32
#define K_TO_FP32 0
#endif
#ifndef K_ACCUM
#define K_ACCUM 0
#endif

#define DFLASH2_DC_THREADS 256

extern "C" __global__ __launch_bounds__(DFLASH2_DC_THREADS)
void dflash2_dynconv_rtc
(
    const void* __restrict__ x_ptr,
    const rtc_half* __restrict__ dyn,
    const void* __restrict__ base_ptr,
    void* __restrict__ out_ptr,
    const int seqlen,
    const int hidden,
    const int group_size,
    const int taps,
    const i64 ds_b,
    const i64 ds_t,
    const i64 ds_k,
    const i64 ds_g
)
{
    int c = (int) blockIdx.x * DFLASH2_DC_THREADS + (int) threadIdx.x;
    if (c >= hidden) return;
    int t = (int) blockIdx.y;
    int b = (int) blockIdx.z;
    int g = c / group_size;

    const rtc_half* dyn_bt = dyn + (i64) b * ds_b + (i64) t * ds_t + (i64) g * ds_g;
    const i64 x_off = ((i64) b * seqlen + t) * hidden + c;

    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < taps; ++k)
    {
        if (k > t) break;
#if K_TB_BF16
        float wb = rtc_bf16_to_f(((const u16*) base_ptr)[(i64) k * hidden + c]);
#else
        float wb = rtc_h_to_f(((const rtc_half*) base_ptr)[(i64) k * hidden + c]);
#endif
        float w = wb + rtc_h_to_f(dyn_bt[(i64) k * ds_k]);
        i64 x_idx = x_off - (i64) k * hidden;
#if K_TX_FP32
        float xv = ((const float*) x_ptr)[x_idx];
#else
        float xv = rtc_h_to_f(((const rtc_half*) x_ptr)[x_idx]);
#endif
        acc += w * xv;
    }

#if K_TO_FP32
    float* o = (float*) out_ptr + x_off;
#if K_ACCUM
    *o = *o + acc;
#else
    *o = acc;
#endif
#else
    rtc_half* o = (rtc_half*) out_ptr + x_off;
#if K_ACCUM
    *o = rtc_f_to_h(rtc_h_to_f(*o) + acc);
#else
    *o = rtc_f_to_h(acc);
#endif
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: dflash2_selector_walk_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_TG_FP32
#define K_TG_FP32 0
#endif
#ifndef K_TC_BF16
#define K_TC_BF16 0
#endif

#define DFLASH2_WALK_THREADS 256

RTC_INLINE float dflash2_load_gate(const void* p, i64 idx)
{
#if K_TG_FP32
    return ((const float*) p)[idx];
#else
    return rtc_h_to_f(((const rtc_half*) p)[idx]);
#endif
}

RTC_INLINE float dflash2_load_cb(const void* p, i64 idx)
{
#if K_TC_BF16
    return rtc_bf16_to_f(((const u16*) p)[idx]);
#else
    return rtc_h_to_f(((const rtc_half*) p)[idx]);
#endif
}

extern "C" __global__ __launch_bounds__(DFLASH2_WALK_THREADS)
void dflash2_selector_walk_rtc
(
    const float* __restrict__ unary,        // [bsz, rows, k]
    const i64* __restrict__ cands,          // [bsz, rows, k]
    const void* __restrict__ gate,          // [bsz, rows, rank]
    const void* __restrict__ pred_cb,       // [vocab, rank]
    const void* __restrict__ succ_cb,       // [vocab, rank]
    const i64* __restrict__ anchor,         // [bsz]
    i64* __restrict__ out,                  // [bsz, rows + 1]
    float* __restrict__ conf,               // [bsz, rows + 1] or nullptr
    const float* __restrict__ inv_temp,     // [bsz] or nullptr (<= 0 -> greedy row)
    const float* __restrict__ minp_log,     // [bsz] or nullptr (< 0 -> min_p cutoff)
    float* __restrict__ out_probs,          // [bsz, rows, k] or nullptr
    const u32 seed,
    const int rows,
    const int k,
    const int rank
)
{
    extern __shared__ float smem[];
    float* a_g = smem;                      // [rank]: A[pred] * gate[i]
    float* scores = smem + rank;            // [k]
    __shared__ i64 s_pred;

    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int warp = t / 32, lane = t % 32;

    if (t == 0)
    {
        s_pred = anchor[b];
        out[(i64) b * (rows + 1)] = s_pred;
        if (conf) conf[(i64) b * (rows + 1)] = 0.0f;
    }
    __syncthreads();

    for (int i = 0; i < rows; ++i)
    {
        const i64 pred = s_pred;
        const i64 a_base = pred * rank;
        const i64 g_base = ((i64) b * rows + i) * rank;
        for (int r = t; r < rank; r += DFLASH2_WALK_THREADS)
            a_g[r] = dflash2_load_cb(pred_cb, a_base + r) * dflash2_load_gate(gate, g_base + r);
        __syncthreads();

        const i64* c_row = cands + ((i64) b * rows + i) * k;
        const float* u_row = unary + ((i64) b * rows + i) * k;
        for (int c = warp; c < k; c += DFLASH2_WALK_THREADS / 32)
        {
            const i64 b_base = c_row[c] * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32)
                dot += a_g[r] * dflash2_load_cb(succ_cb, b_base + r);
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
                dot += rtc_shfl_xor(dot, offset);
            if (lane == 0) scores[c] = u_row[c] + dot;
        }
        __syncthreads();

        if (t == 0)
        {
            int best = 0;
            float max_s = scores[0];
            for (int c = 1; c < k; ++c)
                if (scores[c] > max_s) { max_s = scores[c]; best = c; }

            const float it = inv_temp ? inv_temp[b] : 0.0f;
            if (out_probs && it > 0.0f)
            {
                const float mp = minp_log ? minp_log[b] : 0.0f;
                const float thresh = mp < 0.0f ? (max_s + mp) : -RTC_INF;
                float* p_row = out_probs + ((i64) b * rows + i) * k;
                float sum_w = 0.0f;
                for (int c = 0; c < k; ++c)
                {
                    float w = (scores[c] >= thresh) ? expf((scores[c] - max_s) * it) : 0.0f;
                    p_row[c] = w;
                    sum_w += w;
                }
                if (sum_w > 0.0f)
                {
                    const float inv_sum = 1.0f / sum_w;
                    for (int c = 0; c < k; ++c) p_row[c] *= inv_sum;
                    float u = rtc_philox_uniform1((u64) seed, (u64) b * (u64) rows + (u64) i);
                    float cdf = 0.0f;
                    best = k - 1;
                    for (int c = 0; c < k; ++c)
                    {
                        cdf += p_row[c];
                        if (u <= cdf) { best = c; break; }
                    }
                    if (p_row[best] == 0.0f)
                    {
                        for (int c = k - 1; c >= 0; --c)
                            if (p_row[c] > 0.0f) { best = c; break; }
                    }
                }
            }
            else if (out_probs)
            {
                float* p_row = out_probs + ((i64) b * rows + i) * k;
                for (int c = 0; c < k; ++c) p_row[c] = 0.0f;
            }
            s_pred = c_row[best];
            out[(i64) b * (rows + 1) + i + 1] = s_pred;
            if (conf) conf[(i64) b * (rows + 1) + i + 1] = scores[best];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: dflash2_topk_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

#ifndef K_FP32
#define K_FP32 0
#endif
#ifndef K_K
#define K_K 16
#endif
#ifndef K_E
#define K_E 16
#endif

#define DFLASH2_TOPK_THREADS 256

template <int N, int K>
RTC_INLINE void dflash2_warp_topk(float (&x)[N], int (&id)[N], float* out_v, int* out_ix)
{
    const int lane = (int) threadIdx.x % 32;
    float cur = -RTC_INF;
    int arg = 0;
    RTC_UNROLL
    for (int i = 0; i < N; ++i)
        if (x[i] > cur) { cur = x[i]; arg = i; }
    for (int k = 0; k < K; ++k)
    {
        float best = cur;
        int best_lane = lane;
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset /= 2)
        {
            float o_best = rtc_shfl_xor(best, offset);
            int o_lane = rtc_shfl_xor(best_lane, offset);
            if (o_best > best || (o_best == best && o_lane < best_lane))
            {
                best = o_best;
                best_lane = o_lane;
            }
        }
        int best_id = -1;
        RTC_UNROLL
        for (int i = 0; i < N; ++i)
            if (i == arg) best_id = id[i];
        best_id = rtc_shfl(best_id, best_lane);
        if (lane == 0) { out_v[k] = best; out_ix[k] = best_id; }
        if (lane == best_lane)
        {
            RTC_UNROLL
            for (int i = 0; i < N; ++i)
                if (i == arg) x[i] = -RTC_INF;
            cur = -RTC_INF;
            arg = 0;
            RTC_UNROLL
            for (int i = 0; i < N; ++i)
                if (x[i] > cur) { cur = x[i]; arg = i; }
        }
    }
}

template <int N, int K>
RTC_INLINE void dflash2_block_topk(float (&x)[N], int (&id)[N], float* out_v, int* out_ix, float* s_wv, int* s_wix)
{
    constexpr int M = K / 4;
    const int t = (int) threadIdx.x, warp = t / 32, lane = t % 32;
    dflash2_warp_topk<N, K>(x, id, s_wv + warp * K, s_wix + warp * K);
    __syncthreads();
    if (warp == 0)
    {
        float y[M];
        int yid[M];
        RTC_UNROLL
        for (int i = 0; i < M; ++i) { y[i] = s_wv[lane * M + i]; yid[i] = s_wix[lane * M + i]; }
        dflash2_warp_topk<M, K>(y, yid, out_v, out_ix);
    }
    __syncthreads();
}

#if K_FP32
using Dflash2TopkT = float;
RTC_INLINE float dflash2_topk_to_f(float v) { return v; }
#else
using Dflash2TopkT = rtc_half;
RTC_INLINE float dflash2_topk_to_f(rtc_half v) { return rtc_h_to_f(v); }
#endif

extern "C" __global__ __launch_bounds__(DFLASH2_TOPK_THREADS)
void dflash2_topk_rtc
(
    const void* __restrict__ logits_ptr,
    const i64 stride_b,
    const i64 stride_r,
    const int rows,
    const int splits,
    const int vocab,
    const float scale,
    const float softcap,
    float* __restrict__ part_v,       // [bsz * rows, splits, K] scratch
    int* __restrict__ part_ix,        // [bsz * rows, splits, K] scratch
    int* __restrict__ counters,       // [bsz * rows], zero on entry, zero on exit
    float* __restrict__ values,       // [bsz, rows, K]
    i64* __restrict__ indices         // [bsz, rows, K]
)
{
    constexpr int VEC = 16 / (int) sizeof(Dflash2TopkT);
    constexpr int LOADS = K_E / VEC;
    constexpr int SPAN = DFLASH2_TOPK_THREADS * VEC;
    static_assert(K_E % VEC == 0, "E must be a multiple of the vector width");

    __shared__ float s_wv[(DFLASH2_TOPK_THREADS / 32) * K_K];
    __shared__ int s_wix[(DFLASH2_TOPK_THREADS / 32) * K_K];
    __shared__ bool s_last;

    const int row_id = (int) blockIdx.x / splits;
    const int split = (int) blockIdx.x % splits;
    const int b = row_id / rows, r = row_id % rows;
    const int t = (int) threadIdx.x;
    const Dflash2TopkT* row = (const Dflash2TopkT*) logits_ptr + (i64) b * stride_b + (i64) r * stride_r;
    const int c0 = split * (DFLASH2_TOPK_THREADS * K_E);

    float x[K_E];
    int id[K_E];
    RTC_UNROLL
    for (int l = 0; l < LOADS; ++l)
    {
        const int c = c0 + l * SPAN + t * VEC;
        if (c + VEC <= vocab)
        {
            int4 raw = *((const int4*) (row + c));
            const Dflash2TopkT* xs = (const Dflash2TopkT*) &raw;
            RTC_UNROLL
            for (int i = 0; i < VEC; ++i)
            {
                float xv = dflash2_topk_to_f(xs[i]) * scale;
                if (softcap > 0.0f) xv = tanhf(xv / softcap) * softcap;
                x[l * VEC + i] = xv;
                id[l * VEC + i] = c + i;
            }
        }
        else
        {
            RTC_UNROLL
            for (int i = 0; i < VEC; ++i)
            {
                float xv = -RTC_INF;
                if (c + i < vocab)
                {
                    xv = dflash2_topk_to_f(row[c + i]) * scale;
                    if (softcap > 0.0f) xv = tanhf(xv / softcap) * softcap;
                }
                x[l * VEC + i] = xv;
                id[l * VEC + i] = c + i;
            }
        }
    }

    float* pv = part_v + ((i64) row_id * splits + split) * K_K;
    int* pix = part_ix + ((i64) row_id * splits + split) * K_K;
    dflash2_block_topk<K_E, K_K>(x, id, pv, pix, s_wv, s_wix);

    rtc_threadfence();
    if (t == 0)
    {
        int arrived = rtc_atomic_add_i32(&counters[row_id], 1);
        s_last = arrived == splits - 1;
    }
    __syncthreads();
    if (!s_last) return;
    rtc_threadfence();

    constexpr int M = K_K / 4;
    float y[M];
    int yid[M];
    const float* rv = part_v + (i64) row_id * splits * K_K;
    const int* rix = part_ix + (i64) row_id * splits * K_K;
    RTC_UNROLL
    for (int i = 0; i < M; ++i)
    {
        int j = t * M + i;
        bool ok = j < splits * K_K;
        y[i] = ok ? rtc_ldcg_f32(rv + j) : -RTC_INF;
        yid[i] = ok ? rtc_ldcg_i32(rix + j) : -1;
    }
    __shared__ float o_v[K_K];
    __shared__ int o_ix[K_K];
    dflash2_block_topk<M, K_K>(y, yid, o_v, o_ix, s_wv, s_wix);
    if (t < K_K)
    {
        i64 o = (i64) row_id * K_K + t;
        values[o] = o_v[t];
        indices[o] = (i64) o_ix[t];
    }
    if (t == 0) counters[row_id] = 0;
}


// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: dflash2_tree_build_rtc (K_TG_FP32, K_TC_BF16)
// ---------------------------------------------------------------------------
// DFlash2 best-first speculative tree builder (greedy and without-replacement sampled trees).
// Expands up to W <= 16 nodes starting from anchor (node 0, depth 0), scoring each expanded
// node's k <= 32 candidates at depth d using the rank-R predecessor/successor selector.
// Produces:
//   out_toks[W]      (int64) : token id per tree node (node 0 = anchor)
//   out_depth[W]     (int32) : depth relative to anchor (0 .. rows)
//   out_parent[W]    (int32) : parent node index (-1 for root)
//   out_mask[W]      (int32) : 16-bit ancestor bitmask (bit j set iff j is ancestor of n or j == n)
//   out_pick[W]      (int32) : candidate slot index in 0..k-1 chosen for node n (0 for root)
//   out_q_weights[W, k] (fp32): unnormalized proposal weights q[n][c] for sampled trees
#elif KERNEL_KIND == 3

#ifndef K_TG_FP32
#define K_TG_FP32 0
#endif
#ifndef K_TC_BF16
#define K_TC_BF16 0
#endif

#define DFLASH2_TREE_THREADS 512
#define DFLASH2_TREE_MAX_W   16
#define DFLASH2_TREE_MAX_K   32

RTC_INLINE float dflash2_tree_gate(const void* p, i64 idx)
{
#if K_TG_FP32
    return ((const float*) p)[idx];
#else
    return rtc_h_to_f(((const rtc_half*) p)[idx]);
#endif
}

RTC_INLINE float dflash2_tree_cb(const void* p, i64 idx)
{
#if K_TC_BF16
    return rtc_bf16_to_f(((const u16*) p)[idx]);
#else
    return rtc_h_to_f(((const rtc_half*) p)[idx]);
#endif
}

RTC_INLINE float dflash2_tree_uniform(u64 seed, int step)
{
    u64 z = seed + (u64) (step + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float) (z >> 40) * (1.0f / 16777216.0f);
}

extern "C" __global__ __launch_bounds__(DFLASH2_TREE_THREADS)
void dflash2_tree_build_rtc
(
    const float* __restrict__ unary,        // [rows, k]
    const i64* __restrict__ cands,          // [rows, k]
    const void* __restrict__ gate,          // [rows, rank]
    const void* __restrict__ pred_cb,       // [vocab, rank]
    const void* __restrict__ succ_cb,       // [vocab, rank]
    const i64* __restrict__ anchor,         // [1]
    i64* __restrict__ out_toks,             // [W]
    i32* __restrict__ out_depth,            // [W]
    i32* __restrict__ out_parent,           // [W]
    i32* __restrict__ out_mask,             // [W]
    i32* __restrict__ out_pick,             // [W]
    float* __restrict__ out_q_weights,      // [W, k]
    const int rows,
    const int k,
    const int rank,
    const int W,
    const float beta,
    const float beta_slope,
    const float q_beta,
    const u64 seed,
    const float output_multiplier,
    const float softcap,
    const bool softcap_post,
    const bool linear
)
{
    extern __shared__ float key[];          // [rank]
    __shared__ float    score[DFLASH2_TREE_MAX_K];
    __shared__ float    front[DFLASH2_TREE_MAX_W * DFLASH2_TREE_MAX_K];
    __shared__ float    qw[DFLASH2_TREE_MAX_W][DFLASH2_TREE_MAX_K];
    __shared__ float    bv[DFLASH2_TREE_THREADS / 32];
    __shared__ int      bi[DFLASH2_TREE_THREADS / 32];
    __shared__ float    np[DFLASH2_TREE_MAX_W];
    __shared__ float    opt[DFLASH2_TREE_MAX_W];
    __shared__ i64      tok_sh[DFLASH2_TREE_MAX_W];
    __shared__ i32      depth_sh[DFLASH2_TREE_MAX_W];
    __shared__ i32      parent_sh[DFLASH2_TREE_MAX_W];
    __shared__ i32      pick_sh[DFLASH2_TREE_MAX_W];
    __shared__ u32      mask_sh[DFLASH2_TREE_MAX_W];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool sampled = (q_beta > 0.0f);

    if (tid == 0)
    {
        i64 a0 = anchor[0];
        tok_sh[0]    = a0;
        depth_sh[0]  = 0;
        parent_sh[0] = -1;
        pick_sh[0]   = 0;
        mask_sh[0]   = 1u;
        np[0]        = 1.0f;
        out_toks[0]  = a0;
    }
    __syncthreads();

    auto option_val = [&](int u) -> float
    {
        float w = 0.0f;
        float e = 0.0f;
        for (int c = 0; c < k; ++c)
        {
            float qv = qw[u][c];
            w += qv;
            e += qv * front[u * k + c];
        }
        return (w > 0.0f) ? (np[u] * e / w) : -1.0f;
    };

    for (int n = 0; n < W; ++n)
    {
        const int d = depth_sh[n];
        if (tid == 0)
        {
            out_depth[n]  = d;
            out_parent[n] = parent_sh[n];
            out_mask[n]   = (i32) mask_sh[n];
            out_pick[n]   = pick_sh[n];
        }

        if (n == W - 1)
        {
            if (tid < k) out_q_weights[n * k + tid] = 0.0f;
            break;
        }

        if (d < rows)
        {
            const i64 pred = tok_sh[n];
            const int64_t g_off = (int64_t) d * rank;
            for (int r = tid; r < rank; r += DFLASH2_TREE_THREADS)
                key[r] = dflash2_tree_cb(pred_cb, pred * rank + r) * dflash2_tree_gate(gate, g_off + r);
            __syncthreads();

            const i64* c_row = cands + (i64) d * k;
            const float* u_row = unary + (i64) d * k;
            for (int c = warp; c < k; c += DFLASH2_TREE_THREADS / 32)
            {
                const int64_t b_off = c_row[c] * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += 32)
                    dot += key[r] * dflash2_tree_cb(succ_cb, b_off + r);
                for (int off = 16; off > 0; off >>= 1)
                    dot += rtc_shfl_xor(dot, off);
                if (lane == 0)
                {
                    float u = u_row[c];
                    float s;
                    if (softcap > 0.0f)
                    {
                        if (softcap_post)
                            s = softcap * tanhf((u + dot) * (output_multiplier / softcap));
                        else
                            s = softcap * tanhf(u * (output_multiplier / softcap)) + dot * output_multiplier;
                    }
                    else
                    {
                        s = (u + dot) * output_multiplier;
                    }
                    score[c] = s;
                }
            }
            __syncthreads();

            if (tid < k)
            {
                const float bd = fmaxf(0.1f, beta + beta_slope * (float) d);
                int best = 0;
                for (int i = 1; i < k; ++i)
                    if (score[i] > score[best]) best = i;
                float sum = 0.0f;
                for (int i = 0; i < k; ++i)
                    sum += expf(bd * (score[i] - score[best]));
                const float pc = expf(bd * (score[tid] - score[best])) / sum;
                if (sampled)
                {
                    front[n * k + tid] = pc;
                    const float qv = expf(q_beta * (score[tid] - score[best]));
                    qw[n][tid] = qv;
                    out_q_weights[n * k + tid] = qv;
                }
                else
                {
                    front[n * k + tid] = (linear && tid != best) ? -1.0f : (np[n] * pc);
                    qw[n][tid] = 0.0f;
                    out_q_weights[n * k + tid] = 0.0f;
                }
            }
        }
        else if (tid < k)
        {
            front[n * k + tid] = -1.0f;
            qw[n][tid] = 0.0f;
            out_q_weights[n * k + tid] = 0.0f;
        }
        __syncthreads();

        if (sampled)
        {
            if (tid == 0)
            {
                opt[n] = option_val(n);
                int u = 0;
                for (int i = 1; i <= n; ++i)
                    if (opt[i] > opt[u]) u = i;
                float w = 0.0f;
                for (int c = 0; c < k; ++c) w += qw[u][c];
                float r = dflash2_tree_uniform(seed, n) * w;
                int k_pick = 0;
                for (int c = 0; c < k; ++c)
                {
                    if (qw[u][c] <= 0.0f) continue;
                    k_pick = c;
                    if (r < qw[u][c]) break;
                    r -= qw[u][c];
                }
                const int du = depth_sh[u];
                const i64 tok = cands[(i64) du * k + k_pick];
                tok_sh[n + 1]    = tok;
                out_toks[n + 1]  = tok;
                depth_sh[n + 1]  = du + 1;
                parent_sh[n + 1] = u;
                pick_sh[n + 1]   = k_pick;
                mask_sh[n + 1]   = mask_sh[u] | (1u << (n + 1));
                np[n + 1]        = np[u] * front[u * k + k_pick];
                qw[u][k_pick]    = 0.0f;
                opt[u]           = linear ? -1.0f : option_val(u);
            }
            __syncthreads();
            continue;
        }

        // Greedy best-first: find the highest cumulative probability across all open frontier slots
        const int total = (n + 1) * k;
        float v = (tid < total) ? front[tid] : -2.0f;
        int   idx = tid;
        for (int off = 16; off > 0; off >>= 1)
        {
            const float pv = rtc_shfl_xor(v, off);
            const int   pi = rtc_shfl_xor(idx, off);
            if (pv > v || (pv == v && pi < idx)) { v = pv; idx = pi; }
        }
        if (lane == 0) { bv[warp] = v; bi[warp] = idx; }
        __syncthreads();

        if (tid == 0)
        {
            int best_w = 0;
            for (int w = 1; w < DFLASH2_TREE_THREADS / 32; ++w)
            {
                if (bv[w] > bv[best_w] || (bv[w] == bv[best_w] && bi[w] < bi[best_w]))
                    best_w = w;
            }
            const int at     = bi[best_w];
            const int u      = at / k;
            const int k_pick = at % k;
            const int du     = depth_sh[u];
            front[at]        = -1.0f;
            const i64 tok = cands[(i64) du * k + k_pick];
            tok_sh[n + 1]    = tok;
            out_toks[n + 1]  = tok;
            depth_sh[n + 1]  = du + 1;
            parent_sh[n + 1] = u;
            pick_sh[n + 1]   = k_pick;
            mask_sh[n + 1]   = mask_sh[u] | (1u << (n + 1));
            np[n + 1]        = bv[best_w];
        }
        __syncthreads();
    }
}

#endif
