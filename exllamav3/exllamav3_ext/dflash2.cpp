// Pure-C++ host launcher for DFlash2 speculative drafting kernels.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/dflash2.cuh.

#include "dflash2.cuh"
#include <ATen/ATen.h>
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int DFLASH2_DC_THREADS = 256;
constexpr int DFLASH2_WALK_THREADS = 256;
constexpr int DFLASH2_TOPK_THREADS = 256;

}  // namespace

void dflash2_dynconv
(
    const at::Tensor& x,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& out,
    int64_t group_size,
    bool accumulate
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(x, 3);
    TORCH_CHECK_DIM(dyn, 4);
    TORCH_CHECK_DIM(base, 2);
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && base.is_contiguous(), "dflash2_dynconv: x, out and base must be contiguous");
    TORCH_CHECK_SHAPES_FULL(x, out);
    TORCH_CHECK_DTYPE(dyn, kHalf);
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "dflash2_dynconv: x must be fp16 or fp32");
    TORCH_CHECK(out.dtype() == at::kHalf || out.dtype() == at::kFloat, "dflash2_dynconv: out must be fp16 or fp32");
    TORCH_CHECK(base.dtype() == at::kHalf || base.dtype() == at::kBFloat16, "dflash2_dynconv: base must be fp16 or bf16");
    TORCH_CHECK(!accumulate || out.dtype() == at::kFloat, "dflash2_dynconv: accumulate needs an fp32 residual");

    int bsz = (int) x.size(0);
    int seqlen = (int) x.size(1);
    int hidden = (int) x.size(2);
    int taps = (int) base.size(0);
    TORCH_CHECK(group_size > 0 && hidden % group_size == 0, "dflash2_dynconv: hidden must be a multiple of group_size");
    TORCH_CHECK(base.size(1) == hidden, "dflash2_dynconv: base width mismatch");
    TORCH_CHECK(dyn.size(0) == bsz && dyn.size(1) == seqlen && dyn.size(2) == taps && dyn.size(3) == hidden / group_size,
                "dflash2_dynconv: dyn must be (bsz, seqlen, taps, hidden / group_size)");
    TORCH_CHECK(seqlen <= 65535 && bsz <= 65535, "dflash2_dynconv: seqlen and bsz must be at most 65535 (grid y/z limit)");
    if (!bsz || !seqlen || !hidden) return;

    int tx_fp32 = x.dtype() == at::kFloat ? 1 : 0;
    int tb_bf16 = base.dtype() == at::kBFloat16 ? 1 : 0;
    int to_fp32 = out.dtype() == at::kFloat ? 1 : 0;
    int accum = accumulate ? 1 : 0;

    char key[64];
    snprintf(key, sizeof(key), "dflash2_dc_x%d_b%d_o%d_a%d", tx_fp32, tb_bf16, to_fp32, accum);
    auto kern = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/dflash2.cuh"},
        "dflash2_dynconv_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_TX_FP32", std::to_string(tx_fp32)},
            {"K_TB_BF16", std::to_string(tb_bf16)},
            {"K_TO_FP32", std::to_string(to_fp32)},
            {"K_ACCUM", std::to_string(accum)},
        },
        {},
        DFLASH2_DC_THREADS, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    const void* dyn_ptr = dyn.data_ptr();
    const void* base_ptr = base.data_ptr();
    void* out_ptr = out.data_ptr();
    int gs = (int) group_size;
    int64_t ds_b = dyn.stride(0);
    int64_t ds_t = dyn.stride(1);
    int64_t ds_k = dyn.stride(2);
    int64_t ds_g = dyn.stride(3);

    void* args[] =
    {
        &x_ptr, &dyn_ptr, &base_ptr, &out_ptr,
        &seqlen, &hidden, &gs, &taps,
        &ds_b, &ds_t, &ds_k, &ds_g
    };
    kern->launch(CEIL_DIVIDE(hidden, DFLASH2_DC_THREADS), seqlen, bsz, args, stream);
}

void dflash2_selector_walk
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    at::Tensor& out,
    const c10::optional<at::Tensor>& conf,
    const c10::optional<at::Tensor>& inv_temp,
    const c10::optional<at::Tensor>& minp_log,
    const c10::optional<at::Tensor>& out_probs,
    uint32_t seed
)
{
    const Exl3DeviceGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(unary, 3);
    TORCH_CHECK_DIM(cands, 3);
    TORCH_CHECK_DIM(gate, 3);
    TORCH_CHECK_DIM(pred_cb, 2);
    TORCH_CHECK_DIM(succ_cb, 2);
    TORCH_CHECK_DIM(anchor, 1);
    TORCH_CHECK_DIM(out, 2);
    TORCH_CHECK_DTYPE(unary, kFloat);
    TORCH_CHECK_DTYPE(cands, kLong);
    TORCH_CHECK_DTYPE(anchor, kLong);
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK_DTYPE_OPT(conf, kFloat);
    TORCH_CHECK_DTYPE_OPT(inv_temp, kFloat);
    TORCH_CHECK_DTYPE_OPT(minp_log, kFloat);
    TORCH_CHECK_DTYPE_OPT(out_probs, kFloat);
    TORCH_CHECK(gate.dtype() == at::kHalf || gate.dtype() == at::kFloat, "dflash2_selector_walk: gate must be fp16 or fp32");
    TORCH_CHECK(pred_cb.dtype() == succ_cb.dtype() && (pred_cb.dtype() == at::kHalf || pred_cb.dtype() == at::kBFloat16),
                "dflash2_selector_walk: codebooks must both be fp16 or both bf16");
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && gate.is_contiguous() && pred_cb.is_contiguous() &&
                succ_cb.is_contiguous() && anchor.is_contiguous() && out.is_contiguous(), "dflash2_selector_walk: inputs must be contiguous");

    int bsz = (int) unary.size(0);
    int rows = (int) unary.size(1);
    int k = (int) unary.size(2);
    int rank = (int) gate.size(2);
    TORCH_CHECK_SHAPES_FULL(unary, cands);
    TORCH_CHECK(gate.size(0) == bsz && gate.size(1) == rows, "dflash2_selector_walk: gate must be (bsz, rows, rank)");
    TORCH_CHECK(pred_cb.size(1) == rank && succ_cb.sizes() == pred_cb.sizes(), "dflash2_selector_walk: codebooks must be (vocab, rank)");
    TORCH_CHECK(anchor.size(0) == bsz, "dflash2_selector_walk: anchor must be (bsz,)");
    TORCH_CHECK(out.size(0) == bsz && out.size(1) == rows + 1, "dflash2_selector_walk: out must be (bsz, rows + 1)");
    TORCH_CHECK(!conf.has_value() || (conf.value().is_contiguous() && conf.value().sizes() == out.sizes()),
                "dflash2_selector_walk: conf must be (bsz, rows + 1), contiguous");
    TORCH_CHECK(!inv_temp.has_value() || (inv_temp.value().is_contiguous() && inv_temp.value().numel() == bsz),
                "dflash2_selector_walk: inv_temp must be (bsz,), contiguous");
    TORCH_CHECK(!minp_log.has_value() || (minp_log.value().is_contiguous() && minp_log.value().numel() == bsz),
                "dflash2_selector_walk: minp_log must be (bsz,), contiguous");
    TORCH_CHECK(!out_probs.has_value() || (out_probs.value().is_contiguous() && out_probs.value().sizes() == unary.sizes()),
                "dflash2_selector_walk: out_probs must be (bsz, rows, k), contiguous");
    TORCH_CHECK(k >= 1, "dflash2_selector_walk: argmax over an empty candidate list");
    if (!bsz) return;

    int tg_fp32 = gate.dtype() == at::kFloat ? 1 : 0;
    int tc_bf16 = pred_cb.dtype() == at::kBFloat16 ? 1 : 0;

    char key[64];
    snprintf(key, sizeof(key), "dflash2_walk_g%d_c%d", tg_fp32, tc_bf16);
    auto kern = rtc_get_or_compile(
        unary.get_device(),
        key,
        {"rtc_kernels/dflash2.cuh"},
        "dflash2_selector_walk_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_TG_FP32", std::to_string(tg_fp32)},
            {"K_TC_BF16", std::to_string(tc_bf16)},
        },
        {},
        DFLASH2_WALK_THREADS, 1, 1,
        0
    );

    size_t smem = (size_t) (rank + k) * sizeof(float);
    if (smem > 49152) kern->set_max_dynamic_smem(smem);

    const void* unary_ptr = unary.data_ptr();
    const void* cands_ptr = cands.data_ptr();
    const void* gate_ptr = gate.data_ptr();
    const void* pred_ptr = pred_cb.data_ptr();
    const void* succ_ptr = succ_cb.data_ptr();
    const void* anchor_ptr = anchor.data_ptr();
    void* out_ptr = out.data_ptr();
    void* conf_ptr = conf.has_value() ? conf.value().data_ptr() : nullptr;
    const void* it_ptr = inv_temp.has_value() ? inv_temp.value().data_ptr() : nullptr;
    const void* mp_ptr = minp_log.has_value() ? minp_log.value().data_ptr() : nullptr;
    void* prob_ptr = out_probs.has_value() ? out_probs.value().data_ptr() : nullptr;

    void* args[] =
    {
        &unary_ptr, &cands_ptr, &gate_ptr, &pred_ptr, &succ_ptr,
        &anchor_ptr, &out_ptr, &conf_ptr, &it_ptr, &mp_ptr, &prob_ptr,
        &seed, &rows, &k, &rank
    };
    kern->launch(bsz, 1, 1, args, stream, (int) smem);
}

void dflash2_topk
(
    const at::Tensor& logits,
    int64_t vocab,
    double scale,
    double softcap,
    at::Tensor& values,
    at::Tensor& indices
)
{
    const Exl3DeviceGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 3);
    TORCH_CHECK_DIM(values, 3);
    TORCH_CHECK_DIM(indices, 3);
    TORCH_CHECK_DTYPE(values, kFloat);
    TORCH_CHECK_DTYPE(indices, kLong);
    TORCH_CHECK(logits.dtype() == at::kHalf || logits.dtype() == at::kFloat, "dflash2_topk: logits must be fp16 or fp32");
    TORCH_CHECK(logits.stride(2) == 1, "dflash2_topk: logits must have unit stride along the vocab dim");
    TORCH_CHECK(values.is_contiguous() && indices.is_contiguous(), "dflash2_topk: outputs must be contiguous");
    TORCH_CHECK_SHAPES_FULL(values, indices);

    int bsz = (int) logits.size(0);
    int rows = (int) logits.size(1);
    int k = (int) values.size(2);
    TORCH_CHECK(values.size(0) == bsz && values.size(1) == rows, "dflash2_topk: output shape mismatch");
    TORCH_CHECK(vocab > 0, "dflash2_topk: top-k over an empty vocab");
    TORCH_CHECK(vocab >= k && vocab <= logits.size(2), "dflash2_topk: vocab out of range");
    TORCH_CHECK(k == 8 || k == 16 || k == 32, "dflash2_topk: k must be 8, 16 or 32");
    TORCH_CHECK(vocab <= 64 * DFLASH2_TOPK_THREADS * 32, "dflash2_topk: vocab too large (max 524288)");
    if (!bsz || !rows) return;

    int E = vocab <= 64 * DFLASH2_TOPK_THREADS * 16 ? 16 : 32;
    TORCH_CHECK(((uintptr_t) logits.data_ptr() & 15) == 0 && (logits.stride(0) * logits.element_size()) % 16 == 0 &&
                (logits.stride(1) * logits.element_size()) % 16 == 0, "dflash2_topk: logits rows must be 16-byte aligned");
    int splits = (int) CEIL_DIVIDE(vocab, DFLASH2_TOPK_THREADS * E);
    int num_rows = bsz * rows;
    auto opts_f = at::TensorOptions().dtype(at::kFloat).device(logits.device());
    auto opts_i = at::TensorOptions().dtype(at::kInt).device(logits.device());
    at::Tensor part_v = at::empty({(int64_t) num_rows * splits * k}, opts_f);
    at::Tensor part_ix = at::empty({(int64_t) num_rows * splits * k}, opts_i);
    at::Tensor counters = at::zeros({num_rows}, opts_i);

    int fp32 = logits.dtype() == at::kFloat ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "dflash2_topk_f%d_k%d_e%d", fp32, k, E);
    auto kern = rtc_get_or_compile(
        logits.get_device(),
        key,
        {"rtc_kernels/dflash2.cuh"},
        "dflash2_topk_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_FP32", std::to_string(fp32)},
            {"K_K", std::to_string(k)},
            {"K_E", std::to_string(E)},
        },
        {},
        DFLASH2_TOPK_THREADS, 1, 1,
        0
    );

    const void* logits_ptr = logits.data_ptr();
    int64_t stride_b = logits.stride(0);
    int64_t stride_r = logits.stride(1);
    int vocab_i = (int) vocab;
    float scale_f = (float) scale;
    float softcap_f = (float) softcap;
    void* pv_ptr = part_v.data_ptr();
    void* pix_ptr = part_ix.data_ptr();
    void* cnt_ptr = counters.data_ptr();
    void* val_ptr = values.data_ptr();
    void* idx_ptr = indices.data_ptr();

    void* args[] =
    {
        &logits_ptr, &stride_b, &stride_r, &rows, &splits, &vocab_i,
        &scale_f, &softcap_f, &pv_ptr, &pix_ptr, &cnt_ptr, &val_ptr, &idx_ptr
    };
    kern->launch(num_rows * splits, 1, 1, args, stream);
}

void dflash2_tree_build
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    at::Tensor& out_toks,
    at::Tensor& out_depth,
    at::Tensor& out_parent,
    at::Tensor& out_mask,
    at::Tensor& out_pick,
    at::Tensor& out_q_weights,
    int64_t width,
    double beta,
    double beta_slope,
    double q_beta,
    int64_t seed,
    double output_multiplier,
    double softcap,
    bool softcap_post,
    bool linear
)
{
    const Exl3DeviceGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(unary, 3);
    TORCH_CHECK_DIM(cands, 3);
    TORCH_CHECK_DIM(gate, 3);
    TORCH_CHECK_DIM(pred_cb, 2);
    TORCH_CHECK_DIM(succ_cb, 2);
    TORCH_CHECK_DIM(anchor, 1);
    TORCH_CHECK_DTYPE(unary, kFloat);
    TORCH_CHECK_DTYPE(cands, kLong);
    TORCH_CHECK_DTYPE(anchor, kLong);
    TORCH_CHECK_DTYPE(out_toks, kLong);
    TORCH_CHECK_DTYPE(out_depth, kInt);
    TORCH_CHECK_DTYPE(out_parent, kInt);
    TORCH_CHECK_DTYPE(out_mask, kInt);
    TORCH_CHECK_DTYPE(out_pick, kInt);
    TORCH_CHECK_DTYPE(out_q_weights, kFloat);
    TORCH_CHECK(gate.dtype() == at::kHalf || gate.dtype() == at::kFloat, "dflash2_tree_build: gate must be fp16 or fp32");
    TORCH_CHECK(pred_cb.dtype() == succ_cb.dtype() && (pred_cb.dtype() == at::kHalf || pred_cb.dtype() == at::kBFloat16),
                "dflash2_tree_build: codebooks must both be fp16 or both bf16");
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && gate.is_contiguous() &&
                pred_cb.is_contiguous() && succ_cb.is_contiguous() && anchor.is_contiguous() &&
                out_toks.is_contiguous() && out_depth.is_contiguous() && out_parent.is_contiguous() &&
                out_mask.is_contiguous() && out_pick.is_contiguous() && out_q_weights.is_contiguous(),
                "dflash2_tree_build: all tensors must be contiguous");

    int bsz  = (int) unary.size(0);
    int rows = (int) unary.size(1);
    int k    = (int) unary.size(2);
    int rank = (int) gate.size(2);
    int W    = (int) width;
    TORCH_CHECK(bsz == 1, "dflash2_tree_build: only bsz == 1 supported");
    TORCH_CHECK(W >= 1 && W <= 16, "dflash2_tree_build: width must be in 1..16");
    TORCH_CHECK(k >= 1 && k <= 32, "dflash2_tree_build: k must be in 1..32");
    TORCH_CHECK(rows >= 1, "dflash2_tree_build: rows must be >= 1");
    TORCH_CHECK_SHAPES_FULL(unary, cands);
    TORCH_CHECK(gate.size(0) == 1 && gate.size(1) == rows, "dflash2_tree_build: gate shape mismatch");
    TORCH_CHECK(pred_cb.size(1) == rank && succ_cb.sizes() == pred_cb.sizes(), "dflash2_tree_build: codebook shape mismatch");
    TORCH_CHECK(anchor.size(0) == 1, "dflash2_tree_build: anchor shape mismatch");
    TORCH_CHECK(out_toks.size(0) == W && out_depth.size(0) == W && out_parent.size(0) == W &&
                out_mask.size(0) == W && out_pick.size(0) == W &&
                out_q_weights.size(0) == W && out_q_weights.size(1) == k,
                "dflash2_tree_build: output tensor shape mismatch");

    constexpr int TREE_THREADS = 512;
    size_t smem = (size_t) rank * sizeof(float);

    int gate_f32 = gate.dtype() == at::kFloat ? 1 : 0;
    int cb_bf16 = pred_cb.dtype() == at::kBFloat16 ? 1 : 0;
    char key[80];
    snprintf(key, sizeof(key), "dflash2_tree_build_g%d_c%d_r%d_k%d_w%d", gate_f32, cb_bf16, rank, k, W);
    auto kern = rtc_get_or_compile(
        unary.get_device(),
        key,
        {"rtc_kernels/dflash2.cuh"},
        "dflash2_tree_build_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_TG_FP32", std::to_string(gate_f32)},
            {"K_TC_BF16", std::to_string(cb_bf16)},
        },
        {},
        TREE_THREADS, 1, 1,
        smem
    );

    const void* unary_p = unary.data_ptr();
    const void* cands_p = cands.data_ptr();
    const void* gate_p = gate.data_ptr();
    const void* pred_p = pred_cb.data_ptr();
    const void* succ_p = succ_cb.data_ptr();
    const void* anchor_p = anchor.data_ptr();
    void* toks_p = out_toks.data_ptr();
    void* depth_p = out_depth.data_ptr();
    void* parent_p = out_parent.data_ptr();
    void* mask_p = out_mask.data_ptr();
    void* pick_p = out_pick.data_ptr();
    void* qw_p = out_q_weights.data_ptr();
    float beta_f = (float) beta;
    float beta_slope_f = (float) beta_slope;
    float q_beta_f = (float) q_beta;
    uint64_t seed_u = (uint64_t) seed;
    float mult_f = (float) output_multiplier;
    float softcap_f = (float) softcap;

    void* args[] =
    {
        &unary_p, &cands_p, &gate_p, &pred_p, &succ_p, &anchor_p,
        &toks_p, &depth_p, &parent_p, &mask_p, &pick_p, &qw_p,
        &rows, &k, &rank, &W, &beta_f, &beta_slope_f, &q_beta_f, &seed_u,
        &mult_f, &softcap_f, &softcap_post, &linear
    };
    kern->launch(1, 1, 1, args, stream);
}
