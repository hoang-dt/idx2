# v7 partial decoding (branch v7-partial, from master 1fa57d4)

## Goal
Progressive off (stream v7) decodes a region (`--first` / `--last`) and a coarser resolution (`--downsampling`) on the
CPU and the GPU, as the v1.2 decoder does, without changing the stream format: decode only the warps that hold a
brick of the part, and on the CPU lift only the windows the part needs. Same output grid as the v1.2 decoder.

## Idea tree
1. [x] Shared plan (idx2V7Format.h / idx2V7Codec.cpp): `part` (idx2V7Codec.h), `PlanPart` (the v1.2 decoder's
   GetGrid / DecodeOutputLevel / windows with Margin 12, whole along separable axes, brick-aligned, coarsest level
   whole), `PartWarps` (a warp is decoded when one of its units' bricks meets its level's window).
2. [x] CPU (DecompressT with a part_plan): window-sized level arrays (the warps address them through a shifted base
   with the window's strides: no change to the placement paths), only the needed warps handed out, per warp only the
   runs of in-window units placed (their first tail bit from the units before; runs cut at the value-chunk starts and
   run as tasks), then FinishPart: per level the low pass from the coarser window (zero past it), the whole level's
   lifting kernels on the window, the separable axes, the output samples; the center where the whole decoder adds it.
   Column-order Z and the empty-brick skipping are off for parts.
3. [x] GPU (Decompress7 with a part): KBfs7 over a list of the needed warps, KZeroWarps7 empties the units of the
   others, DecodeFused's output grid (PR #14's v1.2 path: levels from the output level up, lifted whole, sampled).
4. [x] idx2App --decode (CPU and --gpu) takes --first / --last / --downsampling for v7; idx2V7Tool p (timing).
5. [x] Checks: bench/v7part.sh (4 fields x 1e-2/1e-4/1e-6, CPU and GPU; 2D and odd sizes).
6. [x] Times: bench/v7parttime.sh (whole / eighth / 64^3 / ds 1 1 1 / ds 2 2 2 / eighth + ds 1 1 1; CPU 1 and 16
   threads, GPU).
7. Speed follow-ups:
   7a. [x] GPU region at full resolution lifted the whole volume (DSample: KLift3J 1.75 ms of a 2.7 ms Nyx 1e-6 64^3
       box). DecodeWindows: KRecon over the window's units, KWinGather to a compact array, per-axis LiftLevel,
       KSample. Windows vs whole levels: -24..-73% at 0.01-0.07 of the level, mixed at 0.24-0.44, +5..+53% at 0.53+
       (the per-axis kernels pass once per axis and pass): windows below 0.35 of the output level.
   7b. [x] Lift only Ex +- margin (the lifting box, first position even) instead of the brick-aligned window: B / 2 is
       exactly the coarser level's Ex, so the low pass is exact (no zero fill). CPU (homer, quiet, 3 rounds x best
       of 5): -2..-21% at 1 thread, mostly -5..-29% at 16; a box Z / separable Z one call per row was +18% on
       Hurricane 64^3 at 16 threads (88-lane calls): lanes from the box's first to its last row in chunks (box2).
       8 rounds on the noisy 16-thread cases: box2 = box within noise, both below windows.
   7c. [x] GPU threshold again with the boxes: boxes -25..-74% at 0.005-0.1 of the output level, -3..-42% at
       0.13-0.36, -15..+49% at 0.51-0.53: boxes below 0.4. The boxes' separable Z by SepAll (all passes in one kernel,
       as the whole decoding's level 0) instead of SeparableLift (a kernel per pass): SCALE eighth +2/-6/-13% (1e-2 /
       1e-4 / 1e-6) vs whole levels (was +8% at 1e-4), SCALE 64^3..256^3 -57..-81%, Hurricane -4..-42% below 0.4.
   7f. [x] Whole decodes unchanged vs master: byte-identical (12 streams, CPU 1 / 16 threads, GPU: 36 / 36), speed
       GPU -1.0..+0.8% (best of 20, 3 rounds), CPU -2.2..+1.0% (homer, 3 rounds x best of 5).
   7d. CPU: 16-thread region decodes have few warps: a warp's symbols decode serially (nothing to split).
   7e. Warps that span many empty units outside the window: needs a format change (tiled brick order inside a
       level, a later format).

## Log
- Hurricane 1e-4 (marie): 59 / 59 CPU checks "same" (full resolution regions equal the whole decoder's samples at 1
  and 16 threads; coarser parts equal the whole volume's part at the same downsampling), 1 1 1 vs v1.2's
  downsampled output 116.7 dB. GPU: 83 / 83 "same" (region parts equal the GPU's whole part), GPU vs CPU 133-135 dB.
- Hurricane 1e-4 times (best of 5): 1 thread whole 129 ms, region 151x168x26 42 ms, ds 1 1 1 50 ms; 16 threads 16.0
  / 8.5 / 9.0 ms. The region decodes 81 of 311 warps.

- Checks: CPU 708 / 708 "same" (4 fields x 3 tolerances: full-resolution parts = the whole decoder's samples, coarser
  parts = the whole volume's part at the same downsampling, 1 and 16 threads, idx2App), 2D / odd sizes 249 / 249,
  GPU 996 "same" incl. GPU parts vs CPU parts >= 131 dB (window build). Final code: 4 fields x 3 tolerances 996 / 996,
  2D / odd sizes x 2 tolerances 498 / 498, GPU-encoded streams (warps starting inside bricks) 332 / 332; with SepAll in
  the GPU boxes: the separable fields x 3 tolerances 747 / 747, GPU-encoded 166 / 166 (2739 checks, 0 DIFF; GPU parts
  >= 131 dB vs the CPU's).
- CPU times (homer, best of 5; ratio to the whole decoding): 64^3 box 0.03-0.16x at 1 thread, 0.05-0.34x at 16;
  eighth 0.28-0.64x / 0.33-0.79x; ds 1 1 1 0.15-0.50x / 0.25-0.61x; ds 2 2 2 0.02-0.15x / 0.06-0.30x. The 1e-2 streams
  have 23-76 warps: a 64^3 box still decodes 16-20 of them.
- GPU times (final build, marie RTX 6000 Ada, best of 20; ratio to the whole decoding): 64^3 box 0.12-0.68x, eighth
  0.35-1.10x (SCALE 1e-2: 54 of 76 warps, 3.77 vs 3.44 ms: the slowest warp sets KBfs7), ds 1 1 1 0.22-0.75x, ds 2 2 2
  0.11-0.66x, eighth + ds 1 1 1 0.14-0.75x. A pinned upload of the box unit lists (no stream sync before the copy):
  -1.1..+1.7%, not kept. The GPU codec cannot set up basilisk (6.3 GB) on 48 GB (whole-volume scratch, 8-byte level
  arrays; master too).
- Basilisk 1024x1024x1501 (6.3 GB, 1e-4: 6.05 MB, 392 warps), marie: whole 298 ms at 16 threads / 2856 ms at 1;
  z-slice 40.5 / 149 ms; 256^3 32 / 108 ms; 64^3 20.5 / 27.7 ms; ds 1 1 1 121 / 705; ds 2 2 2 35 / 112; ds 3 3 3
  19.6 / 33 ms.

## Summary
Stream v7 now decodes parts (a region, a coarser resolution, or both) on the CPU and the GPU with the v1.2 decoder's
output grid and no format change. Only the warps holding a brick of a level's window decode; the CPU places only the
in-window bricks' values into window-sized arrays and lifts only the boxes the output needs (Ex +- 12, B / 2 = the
coarser Ex); the GPU decodes the listed warps, then lifts the boxes by the per-axis kernels (SepAll for separable
axes) when the output level's box is under 0.4 of the level, else the whole levels (PR #14's grid path). CPU parts are
bit-identical to the whole decoding's samples (or the whole volume's part at the same downsampling); GPU parts are
within float rounding (>= 131 dB vs the CPU). Whole decodes are unchanged (bytes and speed). Limits: a warp codes many
bricks, so small regions of 1e-2 streams (few, large warps) still decode most warps, and the GPU's rANS kernel lasts
as long as its slowest decoded warp; a tiled brick order inside levels (a format change) would make warps compact.
