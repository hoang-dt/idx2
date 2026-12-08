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
  - [x] G4g. KRansEnc7: entries two rounds ahead, 32-bit word index, branch-free entries, full-round path, closed
        form key base: Nyx 1e-6 909 -> ~650 us (v6 KRansEncD ~600); key records (16-byte records of keys).
  - [x] G4h. K7Ends instead of zeroing the payload (77 us at Scale 1e-6).
  - [x] G4i. KRansEnc7 steps at low rates (1 warp per scheduler: time = instructions x ~4 clk): Robison division
        (q = hi(x M + A) >> s, exact for all 32-bit x), zero entry at key 0x7FFF for absent children (no Act select),
        coded-children mask in the key records' spare bits, a round's words stored after its steps (the stores had
        sat on the states' chain: VOTE -> POPC -> address -> STG before the state update). Miranda 1e-2 slowest
        warp 98.7K -> 61.8K clk (KRansEnc7 40 -> 26 us).
  - [x] G4j. Prep chain: one CUB scan of (tail, cost) pairs (transform iterator + zip output) instead of K7Prep + 2
        scans; K7Cand zeroes the carried words and records candidate tail prefixes + count (K7Warps 9.5 -> 5.1 us);
        KMove7 part 1 on the side stream (EvCarry7); S's order / scan / records issued before the side stream's
        table. Coding phase at Miranda 1e-2: 130 -> 120 us (v6 129).
  - [x] G4k. KBfs7 table copy (offsets / cum / LUT to shared memory) by 16-byte cp.async: at low rates (4 warps per
        block) the dependent 4-byte copy loop was a third of the stall samples. Miranda 1e-2 KBfs7 93.8 -> 76.3 us.
        Full-frame fast path (8 unrolled steps): ~5%.
  - [ ] G4l. KBfs7 per step (~680 clk at 1 warp / scheduler; chain Off -> LUT -> Cum -> ring ~215 clk; ~70
        instructions per step).
  - [ ] G4m. KRecon<Real, true> (raster tails): Miranda 1e-2 96.6 us vs v6 85.8.
  - [x] G4n. KRecord7 at 1e-2: its time was the slowest unit (one warp, ~350-570 frames 32 at a time: Miranda 23 us
        of 27; rstat.sh). Rejected first: 32 units per atomic (one warp got runs of dense units: 383 us), a block-wide
        pass for big units (barriers: slower), a list of the non-empty units (list order: +10-30% at 1e-4; the
        atomics were not the cost). Kept: on sparse data the big units as 64-node chunks of a depth (each chunk's
        first record by ballots over the nodes before it), chunks first, the other units in plan order: Miranda
        27.6 -> 21.6, Nyx 45.3 -> 33.9, Scale 54.7 -> 47.6, Hurricane 40.3 -> 28.3 us; 1e-4 / 1e-6 +0..2.3%.
  - [x] G4o. K7Model1 codes in float (double only within 1e-3 of a rounding boundary: identical codes): 7.3 -> 3.5
        us; K7Model2's zeroing of the model words moved to K7Cand: 5.3 -> 3.0 us; the model bits copied by
        KGather7's blocks: K7Tail 7.6 -> 6.4 us (beb40a7). Coding phase at Miranda 1e-2: v7 102-111 us, v6 117-150.
  - [ ] G4p. K7Order + GS7 scan (~10 us on S at 1e-2: 3 kernels + 2 cub init kernels).
  - [~] G4q. KRecon<Real, true>: the leaf-index (InvLeaf) loads before the block barrier (beside W's load).
  - [ ] G4r. Decoder host parse (~35 us of codes, overlapped with KTopTableDec / KSegTablesDec7; under CPU load it
        can delay the table upload): a device-side model parse.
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
- Key records (3a0ad44): Miranda 5-round A/B enc 0.974 / 1.001 / 1.000 (1e-2 / 1e-4 / 1e-6).
- Smaller warps (IDX2GPU_V7WCOST=3600 / 5000) speed 1e-2 up but sizes +2.4..6.4% / +1.7..3.4% vs v6: rejected (7200
  stays: +1.0..1.8%). At 1e-2 Miranda has 104 warps (v6 202): each warp's chain is the time.
- Per-warp encoder statistics (estat.sh, IDX2GPU_V7ESTAT): a full round 2366 clk for ~470 instructions: issue
  bound at 1 warp per scheduler. ncu with default cache flush / clock lock showed long_sb (misleading: hotn.sh).
- G4i + G4j (2edd14c): streams byte-identical (same.sh); full A/B (5 rounds): enc 1.022 geomean (min 1.003 Miranda
  1e-2), dec 1.032 (min 1.005 Miranda 1e-2).
- G4k (98b75f2): KBfs7 76.3 us at Miranda 1e-2 (v6 KBfsD 91.8). Full A/B (5 rounds): enc 1.024 geomean (min 1.006
  Miranda 1e-2), dec 1.042 (min 1.012 Scale 1e-4).
- Debug code in a hot kernel (a runtime `if (Dbg)` branch, a NoHist flag) cost KRecord7 2-5% (registers 62 -> 64):
  statistics as a template instance only.
- G4n (86da21c). GPU spans (span.sh, nsys, median of 10) at Miranda 1e-2: encode v6 1160 / v7 1138 us; the bench's
  wall-clock minimum of 3 reps hides ~0.5% changes (v7 vs v7 A/B: ab77.sh).

## Summary (kept up to date)
GPU v7 encoder and decoder work (all 12 cases, CPU <-> GPU cross-decoding, PSNR equal to the CPU codec's). Speed
vs GPU v6 (5 rounds, 2edd14c): encode geomean 1.022 (min 1.003 Miranda 1e-2), decode 1.032 (min 1.005 Miranda
1e-2); every case >= 1. Sizes vs GPU v6: +0.2..1.8%. Since then: KBfs7 table copy (Miranda 1e-2 decode -17 us).
Remaining ideas: KBfs7 per-step cost, KRecon raster tails, KRecord7 / K7Order at low rates.
