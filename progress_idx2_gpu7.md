# Progress: stream v7 on the GPU (task `idx2_gpu7`, branch `gpu-v7`)

## Goal
Port stream v7 (progressive off, Source/Core/idx2V7Codec.cpp) to the GPU codec (Source/Cuda): a GPU encoder writing
v7 streams the CPU decodes, a GPU decoder reading v7 streams (the CPU's too), and GPU v7 encode and decode **at least
as fast as GPU v6** (idx2GpuBench, RTX 6000 Ada on marie, 4 fields x rel tol 1e-2 / 1e-4 / 1e-6), at the same PSNR
(v7 keeps v6's transform, weights and quantization) and v7's sizes.

## Method
- Builds: CUDA targets of a tree into build-gpucheck (`fast/gpucheck.sh <tree>`, never `src`); baseline = GPU v6 of
  master (`srcmaster/build-gpucheck`).
- Speed: `fast/gab.sh` (interleaved A/B, medians, bytes); kernel times `fast/et6.sh` (encoder, nsys).
- Correctness: GPU v7 streams decoded by the CPU v7 decoder and vice versa (decoded data equal to float rounding).

## Baseline (GPU v6, master build)
Encoder kernel time (nsys, Nyx 512^3): transform KLift3F ~1.93 ms at every rate; coding (KEncode5 + KRecordD +
KRansEncD + moves / gathers) 0.4 ms at 1e-2, 1.6 ms at 1e-4, 2.9 ms at 1e-6. Bench GB/s (enc / dec): Nyx 231 / 217,
155 / 124, 121 / 98; Hurricane 102 / 116, 82 / 82, 47 / 44; SCALE 170 / 195, 120 / 108, 50 / 48; Miranda 276 /
236, 249 / 202, 106 / 81 (1e-2, 1e-4, 1e-6).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [ ] G0. Map GPU v6 (entry points, kernels, buffers, what is generic transform / quantization vs v6 coding).
- [ ] G1. Host side: the v7 layout (unit order, trees, leaf raster maps) shared with the GPU; header / exponents /
      directory / model parsing for the decoder.
- [ ] G2. GPU v7 decoder (correctness first): symbol rounds (one CUDA warp per v7 warp), tails + values, the v6
      inverse transform.
- [ ] G3. GPU v7 encoder: unit coder (set T keys, raster tails), model, warps (sized for the GPU, at brick / column
      starts), rANS (one CUDA warp per v7 warp, bits-back), stream assembly.
- [ ] G4. Speed: >= GPU v6 on encode and decode at every point.

## Log

## Summary (kept up to date)
