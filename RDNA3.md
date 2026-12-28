# ExLlamaV3 — RDNA3 (`gfx1100`) Fork

This repository is a personal hardware-focused fork of [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) carrying AMD RDNA 3 (`gfx1100` / Radeon RX 7900 series) HIP/WMMA kernel optimizations on top of upstream releases. It is intentionally kept close to upstream rather than maintained as an independent project.

## Versioning & Branch Layout

- **Version scheme:** `<upstream_version>+rdna3.<rev>` (PEP 440 local version identifier, e.g. `1.7.6+rdna3.2` = upstream `v1.7.6` + RDNA 3 fork revision 2).
- **`upstream` branch:** Clean mirror of `turboderp-org/exllamav3` `master`.
- **`rdna3` branch:** Active fork branch with RDNA 3 patches rebased onto `upstream`.
- **`master` branch:** Tracks `rdna3` (default branch for builds and checkouts).

## Custom Patches Over Upstream (`v1.7.6` + `a7c9ade2`)

1. **Multi-row EXL3 GEMV (`M=5/6/16` WMMA, 32-bit `K=3`, `gfx1100` tuning)**
   - Extends RDNA3 multi-row EXL3 GEMV dispatch up to `M=16`, adds 32-bit `K=3` trellis unpacking, and tunes tile/warp parameters (`T=2`, `U=2`) for `gfx1100`.
2. **Fused Sandwich RMSNorm**
   - Fuses `post_norm + residual add + next pre_norm` across transformer sublayers and adjacent blocks for architectures using sandwich normalization (e.g. Muse-Glimmer 1.5).
3. **Native HIP `gfx11` WMMA Flash-Decoding (Q4 / Q8 KV Cache)**
   - Replaces Triton paged quantized-KV decode on `gfx11*` with a native HIP Wave32 WMMA Flash-Decoding kernel (`exllamav3/exllamav3_ext/rocm/q_attn_wmma_rdna.cu`), integrated with `BC_Attention` HIP graphs and `triton_paged.py` fallback.
4. **Fast RDNA3 `WMMA16` v3 (`warps=8`)**
   - Replaces 16 `ds_bpermute` + 8 `v_cndmask` per 16×16 tile with a 3-instruction conflict-free per-warp LDS transpose, coalesced 16B `global_load_b128` activation loads, zero scratch spill, and a parallelized split-K / Hadamard-128 epilogue.
5. **Extended Native HIP `q_attn_wmma_rdna` to `q_len=9..16` + Unified FP16 Paged Attention (`BITS=16`)**
   - Adds `blockIdx.z` query-group tiling (`Q_LEN=8`, `grid.z=2`) to keep speculative verification widths up to `M=16` (`k=15`) on the native HIP WMMA attention path at long contexts.
   - Adds native unrotated FP16 paged KV cache support (`BITS=16`) alongside Q4/Q8 so sliding-window FP16 layers and global quantized-KV layers share the same HIP WMMA attention path and HIP graph replay.
6. **16-Node Best-First DFlash-2 Speculative Tree Verification (`EXL3_DFLASH2_TREE=1`)**
   - Adds `dflash2_tree_build` (greedy best-first and without-replacement stochastic tree expansion with calibrated target `output_multiplier` / `softcap`) in `exllamav3_ext/dflash2.cu`.
   - Adds per-device stream-ordered `HipTreeMeta` (`hip_q_attn_set_tree` / `hip_q_attn_clear_tree`) and tree attention masking inside `q_attn_wmma_rdna.cu` for both global and sliding-window layers without HIP graph recapture.
   - Adds single-launch batched KV path compaction (`hip_kv_compact_quant`, `hip_kv_compact_fp16`, `hip_kv_compact_paged_fp16`) and exact greedy / lossless multi-round stochastic tree rejection sampling in `Generator` and `CustomSampler`.
7. **Lossless 1-Bit / 2-Bit INT8-WMMA Draft `lm_head` Block-Screen + Exact EXL3 Rescore (`EXL3_DRAFT_LM_SCREEN=1`)**
   - Adds `exl3_lmq_build` and `exl3_lmq_screen_rescore_topk` (`exllamav3_ext/rocm/quant/exl3_lmq_rdna.cu`): N-block-major K64-vectorized 1-bit sign / 2-bit Gaussian Lloyd-Max INT8-WMMA block-max screening followed by exact EXL3 WMMA rescore over selected 128-column blocks.

## Building for RDNA 3 (`gfx1100`)

Build in-place inside a ROCm PyTorch environment:

```bash
export PYTORCH_ROCM_ARCH=gfx1100
export EXLLAMA_ROCM_ARCH=gfx1100
export EXLLAMA_EXT_COMPRESS=1
export MAX_JOBS=8

# If your ROCm PyTorch environment does not ship rocThrust / rocRAND / hipRAND
# headers in the default include path, point CPATH/CPLUS_INCLUDE_PATH at them.

python setup.py build_ext --inplace
```

## Runtime Notes

- Native HIP `q_attn_wmma_rdna` is guarded to `gfx11*` architectures at both compile time and runtime.
- Set `EXL3_HIP_QATTN=0` to force fallback to upstream Triton paged decode for A/B testing; set `EXL3_ROCM_HIP_QATTN_FP16=0` to disable the unified FP16 path when tree drafting is off.
- **DFlash-2 Speculative Tree (opt-in):**
  - `EXL3_DFLASH2_TREE=1` enables 16-node best-first tree drafting and verification (default `0`). Works best with full-vocab draft head (`sparse_draft_head=0`) and static block size (`dynamic_draft=false`).
  - Optional tuning: `EXL3_DFLASH2_TREE_WIDTH` (default `16`, range `2..16`), `EXL3_DFLASH2_TREE_BETA` (default `4.0`), `EXL3_DFLASH2_TREE_QBETA` (default `9.0`).
- **Draft `lm_head` Block-Screen (opt-in):**
  - `EXL3_DRAFT_LM_SCREEN=1` enables low-bit INT8-WMMA block screening + exact EXL3 rescore for DFlash-2 draft top-k (default `0`).
  - Optional tuning: `EXL3_DRAFT_LM_SCREEN_BITS` (`1` or `2`, default `2`), `EXL3_DRAFT_LM_SCREEN_TOPB` (default `48`, achieving `>99%` top-16 recall at `2`-bit).
