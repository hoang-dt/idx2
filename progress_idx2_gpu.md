# Progress: idx2 on the GPU (task `idx2_gpu`)

## Goal
A CUDA implementation of idx2 v1.1 that **beats cuSZ** (szcompressor/cuSZ, pSZ 0.19) in both speed and
rate-distortion on SDRBench data, **without losing rate-distortion relative to the CPU idx2 v1.1**
(branch `rd-brick-coder`). Bench GPU: marie GPU 1, RTX 6000 Ada (sm_89, 48 GB, 960 GB/s, 96 MB L2);
data resident on the GPU, timings without host<->device copies (same for cuSZ).
Branch: `gpu-codec` (off `rd-brick-coder`).

## Baseline: cuSZ 0.19 (bench/gpu/cusz_bench.cu, results/gpu_cusz.jsonl on marie)
Built with CUDA 13.1 (`-DCMAKE_DISABLE_FIND_PACKAGE_PORTABLE=ON`, submodules, CUPTI include path).
Timed: compress = process + archive on a reused context (abs error bound, range reduction not timed),
decompress = process; best of 5 after a warm-up.
| field | pipeline | compress GB/s | decompress GB/s | RD (example) |
|---|---|---|---|---|
| Nyx T (512 MB) | lrz (default) | 180-243 | 155-231 | 84.8 dB @ 1.78 bpv |
| Nyx T | spl | 97-153 | 104-147 | 90.4 dB @ 1.40 bpv |
| Nyx T | hicr (best ratio) | 64-78 | 83-94 | 90.4 dB @ 0.69 bpv |
| Nyx T | hitp | 155-170 | 111-122 | 90.4 dB @ 1.66 bpv |
| Hurricane TC (100 MB) | lrz | 113-244 | 149-200 | 84.8 dB @ 3.67 bpv |
| Hurricane TC | hicr | 52-65 | 49-78 | 85.4 dB @ 3.32 bpv |
| SCALE T (565 MB) | lrz | 118-232 | 154-204 | |
| Miranda vx (f64, 302 MB) | lrz | 262-350 | 207-234 | spl/hicr/hitp refuse f64 |
CPU idx2 v1.1 RD for reference: Nyx T 90.3 dB @ 0.30 bpv, Hurricane TC 89.1 dB @ 1.78 bpv.

## Constraints learned
- CPU v1.1 stores each (brick, subband, bit plane) stream byte-padded with a varint size; zstd on the chunks
  saves 3-10% (Nyx T: 10.4% at k=10, 7.3% at k=14, 3.9% at k=18; Hurricane TC 8.6/4.8/2.9%). Container
  metadata (brick sizes + deltas) is ~3.3% at low rate and 0.6% at high rate, so most of the zstd gain is
  redundancy in the coded bits. The GPU format needs a lossless stage too (or better coding) for parity.
- nvCOMP 6 (pip `nvidia-libnvcomp-cu13`, installed in ext/nvcomp) has batched GPU zstd/ANS/Cascaded/Bitcomp.
- The CPU stream order within a plane is depth-first, so a decoder must walk each stream serially. The GPU
  format reorders the same bits per plane (refinement, then significance depth by depth, implied bits last),
  which lets a warp decode a unit with prefix sums; the raw bit count is identical to the CPU's.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [~] G1. Reference harness: cuSZ timing/RD (done), idx2-gpu harness with the same timing rules.
- [ ] G2. GPU codec v0 (correctness first, same math as CPU v1.1):
  - [ ] G2a. Host plan from idx2 core: levels, subbands, units, octrees, per-axis weight tables (cached).
  - [ ] G2b. Forward/inverse CDF 9/7 lifting kernels (polynomial boundary extension), multi-level,
        separable axes (Mallat order), low-pass extraction.
  - [ ] G2c. Unit encoder: gather + weight + quantize + octree ORs + bit emission in GPU order, bit-plane words.
  - [ ] G2d. Unit decoder (warp per unit, prefix sums) + dequantize + scatter.
  - [ ] G2e. Container: per-unit/plane bit sizes, exponents; one device buffer.
  - [ ] G2f. Verify: per-unit bit counts == CPU coder; RD vs CPU v1.1 (zstd off) identical within float noise.
- [ ] G3. Lossless stage to reach CPU (zstd on) parity: nvCOMP zstd/ANS on chunks vs own entropy stage.
- [ ] G4. Speed: fused XY tiles, Z streaming, coding fused with the transform, L2 reuse, f32 everywhere.
- [ ] G5. Separable-axis trial on the GPU (CPU trial takes 0.05 s).
- [ ] G6. Full RD + speed comparison vs cuSZ (all pipelines) and CPU v1.1; dashboard update.

## Log

## Summary (kept up to date)
