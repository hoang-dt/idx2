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
  - [x] G4d. Low rates: K7Order per unit, KNEList7 (warps of empty units), K7Cand (32-ary searches), side-stream
        table, device decoding tables (host 184 -> 78 us; v6's host parse 145 us).
  - [~] G4e. KBfs7: deeper frame prefetch, one-wave launch (up to 32 warps per block): Scale 1e-4 810 -> 622 us.
  - [~] G4g. KRansEnc7: entries two rounds ahead, 32-bit word index, branch-free entries, full-round path, closed
        form key base: Nyx 1e-6 909 -> ~650 us (v6 KRansEncD ~600).
  - [x] G4h. K7Ends instead of zeroing the payload (77 us at Scale 1e-6).
  - [ ] G4f. KRecon / transforms: shared with v6 (no gap).
- [x] G5. Sizes: 7200 lane steps per warp: 1e-2 +1.0..1.8% vs v6 (3600: up to +6.4%).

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
- 7200 lane steps per warp (sizes), KNEList7, staging of the used bytes only: dec Nyx 1e-2 193 -> 217.
- Device decoding tables (K7DTabs): A/B enc 0.988, dec 1.023.
- K7Warps split (K7Cand), payload-first layout with the table on the side stream, KRansEnc7 micro-optimizations:
  A/B enc 0.998, dec 1.028.
- KBfs7 one-wave launch: A/B enc 1.003, dec 1.031 (Scale 1e-6 dec swings 0.96-1.11 between runs: noise; the
  shared kernels differ up to 8% between runs).

## Summary (kept up to date)
GPU v7 encoder and decoder work (all 12 cases, CPU <-> GPU cross-decoding, PSNR equal to the CPU codec's). Speed
vs GPU v6 (3 rounds): encode geomean 1.003 (min ~0.98: Nyx / Scale 1e-6), decode 1.031. Sizes vs GPU v6:
+0.2..1.8%. Remaining: KRansEnc7 at high rates (~650 vs 600 us at Nyx 1e-6), the encoder's prep chain at low rates.
