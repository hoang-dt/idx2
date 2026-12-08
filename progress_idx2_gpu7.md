# Progress: stream v7 on the GPU (task `idx2_gpu7`, branch `gpu-v7`)

## Goal
Port stream v7 (progressive off, Source/Core/idx2V7Codec.cpp) to the GPU codec (Source/Cuda): a GPU encoder writing
v7 streams the CPU decodes, a GPU decoder reading v7 streams (the CPU's too), and GPU v7 encode and decode **at least
as fast as GPU v6** (idx2GpuBench, RTX 6000 Ada on marie, 4 fields x rel tol 1e-2 / 1e-4 / 1e-6), at the same PSNR
(v7 keeps v6's transform, weights and quantization) and v7's sizes.

## Method
- Builds: CUDA targets of the gpu-v7 tree (srcg7 on marie) into build-gpucheck: `bash g7/build.sh` (bench/g7, on
  Z:/idx2bench/g7); baseline = GPU v6 of master (`srcmaster/build-gpucheck`).
- Speed: `g7/ab7.sh [rounds]` (v6 master vs v7 srcg7 with IDX2GPU_V7=1, interleaved, medians, bytes, PSNR).
- Correctness: `g7/xdec.sh` (CPU v7 streams decoded by the GPU), `g7/enc.sh` (GPU v7 streams: GPU decode + CPU decode).
- Profiles: `g7/gk7.sh` (kernel sums of an encode / decode), `g7/tl7.sh <f> <tol> enc|dec` (timeline with gaps),
  `g7/wstatg.sh` (per-warp KBfs7 statistics of a GPU stream), `g7/hot.sh` (ncu stall samples per source line).

## Baseline (GPU v6, master build)
Encoder kernel time (nsys, Nyx 512^3): transform KLift3F ~1.93 ms at every rate; coding (KEncode5 + KRecordD +
KRansEncD + moves / gathers) 0.4 ms at 1e-2, 1.6 ms at 1e-4, 2.9 ms at 1e-6. Bench GB/s (enc / dec): Nyx 231 / 217,
155 / 124, 121 / 98; Hurricane 102 / 116, 82 / 82, 47 / 44; SCALE 170 / 195, 120 / 108, 50 / 48; Miranda 276 /
236, 249 / 202, 106 / 81 (1e-2, 1e-4, 1e-6).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] G0. Map GPU v6 (entry points, kernels, buffers).
- [x] G1. Host side: idx2V7Format.h (shared format pieces); flag 4 (state words in the directory: the GPU decoder finds
      the segments without a sequential pass).
- [x] G2. GPU v7 decoder: KSegTablesDec7, host directory/model parse into v6's decoding-table format, KBfs7, KRecon in
      raster order. CPU v7 streams decode on the GPU (same PSNR).
- [x] G3. GPU v7 encoder: KEncode5<Real, 2>, K7Prep/K7Warps/K7Order, KRecord7, exponent table, KMove7, device model
      (K7Model1-3), KRansEnc7, K7Tail, KGather7. GPU streams decode on GPU and CPU (same PSNR).
- [~] G4. Speed: >= GPU v6 on encode and decode at every point.
  - [x] G4a. KBfs7 straight-line steps, word ring (cp.async): 905 -> 681 clk/step (1 warp/scheduler).
  - [x] G4b. Warps: at bricks, then at any unit (balance: a dense coarse brick ~1000 steps).
  - [x] G4c. Encoder: device model (no host sync), pipelined KRansEnc7, KGather7 per block, K7Order per unit.
  - [ ] G4d. Low rates: fixed costs (K7Warps 13-25 us single block, scans, ~20 small kernels); decoder host parse.
  - [ ] G4e. KBfs7 per-step cost (690-890 clk/step: ~110 instructions, dependent chain).
  - [ ] G4f. KRecon / transforms: shared with v6 (no gap).
- [ ] G5. Sizes: warps vs size (more warps: +32..100 B each net of bits-back): 1e-2 +2.4..6.4% vs v6.

## Log
- Decoder first version: all 12 cases correct on CPU streams; KBfs7 1.75 ms on Hurricane 1e-4 (CPU warps: 311,
  32K symbols each, column cuts): 905 clk/step at 1 warp/scheduler, ~380 instructions/step.
- Per-step: straight-line, monotone LUT guess + 3 boundaries (chained: tables abut), ring: 681 clk/step.
- Encoder first version (host model): all 12 cases correct; Hurricane 1e-4 enc 45 GB/s (v6 82): KRansEnc7 0.79 ms
  with 340 column-cut warps.
- Brick cuts (the CPU decoder handles warps that split columns by its generic path): Hurricane 1e-4 66 / 73 GB/s.
- Device model + pipelined KRansEnc7 + KGather7: Hurricane 1e-4 enc 82 (= v6).
- A/B (2 rounds, brick cuts): enc 0.929, dec 0.913 geomean v7/v6.
- Unit cuts: Miranda 1e-4 466 -> 1510 warps, max warp 0.35 -> 0.11 ms; A/B enc 0.960, dec 0.963 (min 0.883 / 0.871,
  1e-2 and Miranda); sizes +0.2..+1.8% at 1e-4/1e-6, +2.4..6.4% at 1e-2.
- K7Order per unit: Nyx 1e-2 enc 207 -> 228.

## Summary (kept up to date)
GPU v7 encoder and decoder work (all 12 cases, CPU <-> GPU cross-decoding, PSNR equal to the CPU codec's). Speed
vs GPU v6: ~0.96 geomean both ways, best at high rates (decode up to 1.08), worst at 1e-2 and on Miranda. Sizes vs
GPU v6: +0.2..1.8% (1e-4, 1e-6), up to +6.4% at 1e-2 (per-warp state overhead with many warps).
