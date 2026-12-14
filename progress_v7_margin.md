# progress_v7_margin

## Goal

Make v7 part decoding (region / coarser resolution, PR #16) faster by shrinking the work per part without changing the
stream format: the lifting boxes and brick windows are set by `PartMargin` (12 samples per side and level, inherited
from the v1.2 decoder "with slack"). Find the exact reach of the inverse 9/7 (as idx2V7Lift implements it, with its
order-2 extrapolation at the ends), plan the tightest boxes that are still exact, keep every part bit-identical to the
whole decode on the CPU (and the GPU parts as close as before), and measure part times on marie (CPU 1/16 threads, GPU).

Branch `v7-margin` from master c43157c.

## Idea tree

- [x] A. Exact margin per level (PlanPart only)
  - [x] A1. Dependency of the inverse 9/7 (4 steps of radius 1, the scale first): a box [lo, hi] (lo even) lifted on
        its own is exact on [lo + 4, hi - 4] (hi - 3 when hi is odd); the coarser level's exact positions are the box's
        even positions except its first (its error only reaches lo + 3)
  - [x] A2. Faces: the order-2 extrapolation reads the 3 nearest samples of the other parity (up to 6 back): a box at a
        face needs the samples it reads exact at the stage that reads them (box at the low face: hi >= 7; at the high
        face: lo <= LD - 9 (odd LD) / LD - 10 (even LD))
  - [x] A3. No margin along axes the levels do not lift
- [x] B. Checks: CPU parts bit for bit vs the whole decode (random small regions, faces, corners, odd / even level
      dims, downsamplings), GPU parts vs the old build's GPU parts and the CPU's
- [x] C. Times: CPU 1 / 16 threads and GPU, old vs new (v7parttime.sh)
- [ ] D. (measured, left as an option) If placement dominates after A: place only the box's samples of a window brick (CPU), the GPU threshold
      between DecodeWindows and DecodeFused (0.4 of the level) re-checked
- [ ] E. (option) Per-call setup of a part: BuildLayout depends on the stream's shape only (cacheable per shape),
      ParseModel, the coarsest level's whole multi-pass lifting (a box needs a margin per pass)
- [ ] F. (option) The v1.2 decoder's windows (idx2Decode.cpp Margin = 12, whole windows lifted): the same bound

## Log

- A1-A3 done (PlanPart; part_plan's comment has the derivation). The box from the exact positions [a, b] (a' = a
  rounded down to even, b' = b rounded up to even): [a' - 4, b' + 3]; the coarser level's exact positions
  [a'/2 - 1, b'/2 + 1] (the box's evens but its first; from 0 when the box starts at the low face). Faces: a box from
  the low face reaches sample 7 at least; a box to the high face starts at (LD - 9) & ~1 at most. Margin 12 gave
  B = Ex +- 12 and a coarser Ex = B / 2 (+-6 per level), converging to boxes of ~48 per axis; margin 4 converges to ~11.
- Tightness (bench/v7partstress.py, the CPU parts bit for bit vs the whole decode, random regions mostly at faces):
  margin 3: 120 of 120 regions differ (Nyx, Hurricane 1e-4); no face rule: 39 / 18 of 120 differ, all at faces; low
  face reach 6 instead of 7: 38 / 27 / 8 of 300 differ (Nyx, Hurricane, Miranda 1e-4); high face start 2 later:
  73 / 38 / 5 of 300. Margin 4 with the face rule: 0 differ. So every constant is the least that is exact.
- B done (marie, srcmg vs srcv7d = master): bench/v7partstress.py on 12 streams (Nyx, Hurricane, SCALE, Miranda x
  1e-2 / 1e-4 / 1e-6) x 6 downsamplings x 150 regions at 1 and 16 threads: every CPU part bit for bit equal to the
  whole decode's samples (21600 / 21600); GPU (8 streams x 3 downsamplings x 40 regions): every GPU part (960) bit for bit
  equal to master's GPU part of the same region (the boxes' kernels compute the exact samples the same way) and
  within 8.1e-6 of the range of the CPU part (as master); bench/v7part.sh with gpu: same 664 DIFF 0.
- C done (homer, best of 7 / 3 / 20; scratchpad mgab.sh; the 16-thread outliers re-measured in 4 alternating
  rounds of best-of-15: none slower). m12 -> m4:
  - CPU 1 thread: 16-64^3 boxes -23..-46% (Nyx 1e-4 box64 18.4 -> 10.5 ms, box16 10.4 -> 5.6 ms), one sample
    -3..-47%, x / y slices -6..-53%, z-slices -41..-61% (Nyx, Miranda; Hurricane / SCALE z-slices need every brick:
    +-1%), eighths -5..-18%, eighth at 1 1 1 -4..-18%, box64 at 1 1 1 -5..-38%.
  - CPU 16 threads: slices -23..-41%, small boxes 0..-34% (their ~2.5-4 ms is mostly fixed cost), eighths -0..-36%.
  - GPU (RTX 6000 Ada): slices -4..-27%, boxes -1..-11% (0.7-1.4 ms, mostly fixed cost), eighths -4..-9%.
  - Warps decoded: Nyx 1e-4 box64 72 -> 36 of 1478, y-slice 286 -> 148.
- Profile after A (homer perf, Nyx box64 1 thread; IDX2V7_PROF part line: symbols vs values Mcycles): the decode
  (symbols ~half, value placement ~half; Miranda 1e-2 values 5x symbols) 42-55%, per-call setup ~25-30%
  (BuildLayout 8-12%, ParseModel 7.5%, the coarsest level's whole multi-pass lifting ~6-8%, BStart / CStart
  push_backs 1-2%), box lifting ~15%.
- D (not done, measured potential): placement clipped to the box rows (window 96^3 vs box 72^3 at level 0, ~3x at
  levels 1-2): ~46% of the value cycles, ~-10..-13% of a small part at 1 thread; touches the pair, vector, scalar
  and f64 placement paths. Left as an option.
## Summary

The part planner (PlanPart, shared by the CPU and the GPU) used a 12-sample margin per side and level and took half of
each box as the coarser level's exact region, so boxes stayed ~48 samples wide on the coarse levels whatever the part.
From the lifting as implemented (the scale, then 4 steps of radius 1; the ends extended by an order-2 extrapolation
from 1, 3, 5 samples in), a box needs 4 samples before the exact region (from an even position) and 3 after (from the
next even), the coarser level needs exact only the box's even positions but its first, and a box at a face needs
the samples its extrapolation reads to be right (reach 7 from the low face, start at (LD - 9) & ~1 at most to the high
face). Each constant is the least that is exact (the stress test finds wrong samples with any of them one smaller).
Every CPU part stays bit for bit equal to the whole decode (21600 random parts), every GPU part bit for bit equal to
master's. Parts at 1 thread are 1.3-1.9x faster for small boxes and up to 2.5x for slices; at 16 threads and on the
GPU the gains are smaller (fixed costs). Next options: clip the value placement to the box (D, ~-10%), cut the
per-call setup (E, ~25-30% of a small part), the same bound for the v1.2 decoder (F).
