#pragma once

#include <ATen/Tensor.h>
#include "../graph.cuh"

#if defined(USE_ROCM)

// Native HIP gfx1100 WMMA Flash-Decoding for quantized KV caches (Q4 / Q8, head_dim == 128).
// Runtime kill-switch: EXL3_ROCM_HIP_QATTN=0 disables and falls back to Triton.
bool hip_q_attn_enabled();

bool hip_q_attn_eligible(
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int v_head_dim,
    int page_size,
    int k_bits,
    int v_bits,
    int q_len,
    int gate_mode,
    int window_right,
    float softcap,
    bool has_sinks,
    bool per_query,
    bool hot
);

// Launch split + combine kernels on `stream` (or `graph->capture_stream` if `graph != nullptr`),
// recording the exact same 5 GP_attn_* parameter patch sites as BC_Attention's Triton path.
void hip_q_attn_launch(
    const at::Tensor& q,               // (bsz, q_len, num_q_heads, 128) fp16
    const at::Tensor& cache_k,         // (num_pages, page_size, gpt * bits) int32
    const at::Tensor& cache_v,         // (num_pages, page_size, gpt * bits) int32
    const at::Tensor& cache_k_scales,  // (num_pages, page_size, gpt) fp16
    const at::Tensor& cache_v_scales,  // (num_pages, page_size, gpt) fp16
    const at::Tensor& block_table,     // (bsz, num_pages_per_seq) int32
    const at::Tensor& cache_seqlens,   // (bsz,) int32
    at::Tensor& partial_o,             // fp32 workspace
    at::Tensor& partial_ml,            // fp32 workspace
    at::Tensor& out,                   // (bsz, q_len, num_q_heads, 128) fp16
    const void* gate_ptr,              // nullable (bsz, q_len, num_q_heads, 128) fp16 when has_gate
    bool has_gate,
    int bsz,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int page_size,
    int bits,
    float sm_scale,
    int window_left,
    int splits_cap,
    int num_splits,
    int split_len,
    cudaStream_t stream,
    Graph* graph
);

// Standalone Python eager/test entry point (accepts pre-allocated partial_o / partial_ml + max_kv_len)
void hip_q_attn_decode(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& cache_k_scales,
    const at::Tensor& cache_v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& out,
    c10::optional<at::Tensor> gate,
    c10::optional<at::Tensor> partial_o_opt,
    c10::optional<at::Tensor> partial_ml_opt,
    int page_size,
    int bits,
    float sm_scale,
    int window_left,
    int num_splits,
    int max_kv_len
);

// Speculative tree attention metadata (fixed per-device pointer -> zero graph recapture)
void hip_q_attn_set_tree(
    const at::Tensor& depth,
    const at::Tensor& mask
);

void hip_q_attn_clear_tree(int device_index = -1);

// Batched in-place KV compaction along strictly ascending tree path [0, n_1, ..., n_{L-1}]
void hip_kv_compact_quant(
    const at::Tensor& qk_ptrs,
    const at::Tensor& qv_ptrs,
    const at::Tensor& sk_ptrs,
    const at::Tensor& sv_ptrs,
    const at::Tensor& block_table,
    int p0,
    const at::Tensor& path,
    int page_size,
    int k_row_words,
    int v_row_words,
    int s_row_elems
);

void hip_kv_compact_fp16(
    const at::Tensor& k_ptrs,
    const at::Tensor& v_ptrs,
    int slot,
    int kv_state_size,
    int swa_base,
    const at::Tensor& path,
    int row_elems
);

void hip_kv_compact_paged_fp16(
    const at::Tensor& k_ptrs,
    const at::Tensor& v_ptrs,
    const at::Tensor& block_table,
    int p0,
    const at::Tensor& path,
    int page_size,
    int row_elems
);

#endif
