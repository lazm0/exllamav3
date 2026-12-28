# ExLlamaV3 — RDNA3 (`gfx1100`) Fork

This repository is a personal hardware-focused fork of [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) carrying AMD RDNA 3 (`gfx1100` / Radeon RX 7900 series) HIP/WMMA kernel optimizations on top of upstream releases. It is intentionally kept close to upstream rather than maintained as an independent project.

## Versioning & Branch Layout

- **Version scheme:** `<upstream_version>+rdna3.<rev>` (PEP 440 local version identifier, e.g. `1.7.6+rdna3.1` = upstream `v1.7.6` + RDNA 3 fork revision 1).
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
5. **Extended Native HIP `q_attn_wmma_rdna` to `q_len=9..16`**
   - Adds `blockIdx.z` query-group tiling (`Q_LEN=8`, `grid.z=2`) to keep speculative verification widths up to `M=16` (`k=15`) on the native HIP Q4/Q8 WMMA attention path at long contexts.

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
- Set `EXL3_HIP_QATTN=0` to force fallback to upstream Triton paged decode for A/B testing.
