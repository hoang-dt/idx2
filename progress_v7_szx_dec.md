# Progress: beat SZx's decode speed, 1 and 16 threads (task `v7_szx_dec`, branch `v7-szx-dec`)

## Goal
idx2 progressive off (stream v7) decodes faster than SZx at the same PSNR, at 1 thread and at 16 threads, at every
comparison point of the figures (4 timed fields: Hurricane TC, Miranda velocityx, Nyx temperature, SCALE T; idx2 at
2^-8, 2^-12, 2^-16 of the range: 11 points with an SZx point within reach), without a worse compression ratio
(format changes allowed if no stream gets larger). Measured as in the figures (idx2Bench / cb_szx in memory on marie,
SZx interpolated to idx2's PSNR).

Starting point (v7 figures round, master 0f9f8fa, marie; ratio = idx2 MB/s / SZx MB/s at idx2's PSNR):
| point | 1 thread | 16 threads |
|---|---|---|
| Hurricane 2^-8 / 2^-12 / 2^-16 | 0.99 / 0.81 / 0.77 | 0.83 / 0.70 / 0.67 |
| Miranda 2^-8 / 2^-12 | 1.76 / 1.78 | 0.88 / 0.85 |
| Nyx 2^-8 / 2^-12 / 2^-16 | 1.61 / 1.23 / 0.89 | 1.07 / 0.89 / 0.67 |
| SCALE 2^-8 / 2^-12 / 2^-16 | 1.53 / 1.10 / 0.81 | 1.25 / 0.85 / 0.70 |
(1 thread: 6/11 won, median 1.10; 16 threads: 2/11, median 0.85.) Master b3f54d4 (PR #12) decodes the same; its
session vs SZx is results/fig (the fig8 run's cpu step, Dec 9-10).

## Method
- Develop on homer (same CPU as marie: Threadripper PRO 3975WX; idx2 1-thread decode times equal marie's within
  ~2%, 16 threads ~10% slower under its load) while marie runs the fig8 comparison: tree srcszx
  (`bash bench/sync.sh homer /home/scratch.duongh_ent/idx2bench/srcszx`), build `Z:/idx2bench/one/hbuild.sh srcszx
  <tag>` (homer has no system cmake: venv-cmake 3.28.3 = marie's), -> bin/idx2V7Tool-<tag>.
- Stage profiles: `one/hprof.sh <tool> f:k:th ...` (best-of-5 `dr` time + IDX2V7_PROF lines); perf:
  `one/hdperf.sh <tool> f k th` (symbols + source lines through inline chains).
- Targets per point: the idx2 decode time at which idx2 = SZx (raw MB / SZx MB/s at idx2's PSNR, marie):
  1t Hurricane 2^-8 82 ms, 2^-12 97, 2^-16 116; Nyx 2^-16 542; SCALE 2^-16 590 (homer ~ marie at 1t).
  16t Hurricane 8.2 / 8.7 / 10.2 ms; Miranda 16.1 / 16.0; Nyx 2^-12 38.2, 2^-16 40.1; SCALE 2^-12 44.9, 2^-16 45.8.
- Speed-only changes: decoded output identical to the reference at the same thread count (or, for arithmetic
  reorderings such as folded scales, PSNR equal and max |diff| at float rounding level: stated per change).

## Baseline profiles (homer, szx0 = b3f54d4)
1 thread (ms): Hurricane 2^-16 151 = warps 102.5 (symbols 225 Mc, values 133 Mc) + lifting 32 + separable Z 16;
Nyx 2^-16 605 = warps 415 (symbols 815 Mc: leaf steps 472 for 88.6 M symbols, inner 155 for 16.8 M; values 634 Mc)
+ L0 lifting 180 (XY 400 Mc, Z 231 Mc) + L1 23; SCALE 2^-16 704 = warps 442 (symbols 928, values 614 Mc) + L0 122
+ L1 29 + separable Z 102. perf (Nyx 2^-16 1t): lifting ~29% (Z 11, XY 10, row X 5, row steps 4, the K scale pass
4), Vals8 ~19%, the leaf-step gather 7%, leaf byte scatter 4%, low-pass insertion (PutEven) 2%.
16 threads (ms): Nyx 2^-16 65 = warps 45 (per thread 154 Mc vs 90 at the 1-thread rate: values 2x, symbols 1.5x)
+ L0 23 (XY 13 + Z 10: ~80-107 GB/s, memory bound) + L1 5.7; SCALE 2^-16 79 = warps 49 (column Z 337 + copy 684 Mc
of it) + L0 12; Hurricane 2^-16 21.5 = warps 15.8 + L0 3.5; Miranda 2^-8 20.6 = warps 2.4 + lifting 8.4 + float ->
double output 8.1.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [ ] A. Values (Vals8 15-19% of the 1-thread decode at 2^-16; 2x slower per value at 16 threads: memory)
  - [ ] A1. fold the inverse lifting's K97 scales into the dequantization weights (per subband parity) and into the
        low pass's insertion: no ScaleRowV passes (4% at Nyx 2^-16 1t)
  - [ ] A2. Vals8: fewer instructions per 8 values (prefix sum, two-window extraction, magnitude, sign)
  - [ ] A3. leaf byte scatter / PutEven / row placement costs
- [ ] B. Symbols (leaf steps 5.3 cycles / symbol, inner 9.2)
  - [ ] B1. slow-path vectors (5% of vectors, ~74 cycles each: ~3% of the decode)
  - [ ] B2. the gathers (7%): table size vs L2 (1087 contexts x 2 KB)
  - [ ] B3. the per-step context bookkeeping (effects): table-driven
- [ ] C. Lifting (30-35% at 1 thread)
  - [ ] C1. (= A1) no scale passes
  - [ ] C2. X lifting of a row: fewer passes over E / O (deinterleave, 4 steps, interleave)
  - [ ] C3. separable Z sweep at 1 thread (Hurricane / SCALE 10-15%)
- [ ] D. 16 threads: memory passes
  - [ ] D1. fused XY + Z of level 0 for 3D plans (one pass over the 537 MB instead of two)
  - [x] D2. Miranda (float64 data, float transform): the float -> double output conversion fused into the last pass
        (level 0's Z writes double(v) + center to the output; streaming stores from 4 threads): 16 t x0.81, same bits
  - [ ] D3. separable Z in column order: the column copies (SCALE 2^-16: 18 of 79 ms)
  - [ ] D4. value writes (RFO): values placed into the array's lines once
- [ ] E. Format changes that keep sizes (only if A-D are not enough)

## Log
- 2026-12-09: branch v7-szx-dec from master b3f54d4; homer build setup (venv cmake); baseline profiles above.
- Tools (Z:/idx2bench/one): hid.sh <ref> <new> "<threads>" f:k ... (decoded outputs identical? else max diff and
  PSNRs), hab.sh <A> <B> <rounds> f:k:th ... (decode A/B on one stream, alternated; OWN=1 each its own stream).
- D2: the float transform of float64 data (Miranda) worked in the output's first half and widened it in place at the
  end (log2 N halving ranges: ~750 MB of traffic, 8 ms at 16 t). Now a pooled float scratch array; level 0's Z
  lifting (3D plans) writes double(v) + center to the output as its final rows leave (same values); other plans
  convert from the scratch in one loop. Streaming stores for that output: 16 t -4..8%, 1 t +10% (write combining
  at 1 thread): from 4 threads only. Identical outputs (1 / 4 / 16 threads). Miranda decode vs master: 16 t x0.81
  (2^-8 20.6 -> 16.6 ms, 2^-12 21.6 -> 17.4), 1 t x0.99 (homer; marie 18.4 / 18.8 ms x0.81 ~ 14.9 / 15.2 vs
  SZx's 16.1 / 16.0).
- [-] Passive wake-up cost: an empty 16-thread passive region ~100 us median (p90 130-220, max 1.3-2.8 ms) on homer
  (one/ompwake.cpp); a short spin (GOMP_SPINCOUNT=20000 via an invalid OMP_WAIT_POLICY) is 1.07-1.7x SLOWER at 16 t
  (as the earlier default-policy finding); finer Z tasks for small levels (1024 lanes) and small levels on 1 thread:
  no gain within homer's 16-thread noise (+-10%).
- Bit-exact fusions (1 thread, homer, each vs the previous build):
  - 16^3 leaf byte scatter without per-lane reloads of the thread_local buffers' pointers + inverse X lifting: the
    halves scaled in the deinterleave, the center added in the interleave: x0.967..0.973.
  - inverse Y scale at row arrival (with the low pass insertion), inverse Z scale in the XY lifting's final
    interleave (the Z pipe skips its scale stage): x0.91..0.99 (Nyx 2^-8 x0.91).
  - leaf bytes W | lead << 5 (decoder internal; plane 0: 0x21): Vals8 ~53 -> ~44 instructions per 8 values,
    x0.974..0.988.
  - [-] software prefetch in Lift97Z (2..8 rows ahead) and 1024-lane chunks: no gain (the 1-thread Z is not DRAM
    latency bound); [-] streaming stores for the placed values: 1 t ~-1.5%, 16 t within noise (as before).
  - lean leaf step: per-lane state and effects in 16-bit lanes (two vectors of 16; the state times the table stride:
    no vpmulld in the lookup index): x0.976..0.991 (less than its instruction count: the gathers and the X chains).
  - partial units' existing children per shape (a byte per node) instead of ExistMask per frame: Hurricane / SCALE
    x0.98..0.99.
  Cumulative 1 thread (homer, ms, master -> now): Hurricane 2^-12 120 -> 107.6 (target 97), 2^-16 151.5 -> 133.4
  (116); Nyx 2^-16 605 -> 563 (542); SCALE 2^-16 704 -> 637 (594); Hurricane 2^-8 83 -> 75 (82: won).
  perf stat (Nyx 2^-16 1 t): IPC 1.76, ~34 instructions per value (Hurricane: 2.0, ~52); instruction bound.
- [-] Column mode (separable Z in the warps' columns) for lower fills (ColFill 0 / never): 16 t +1.6..7% worse: 0.65
  stays.
- [x] Coarse levels' lifting as work items inside the warp phase (their warps first): Nyx 16 t x0.93..0.97 (the L1..L3
  phases' region overheads gone), others within noise; identical outputs. [-] Level 0's XY too (planes ready per
  brick layer, level 0's warps layer by layer): the warp phase grew by the XY's time (both memory bound).
- [-] D1, level 0's XY + Z in one pass over memory (bit-exact: each plane's window = tile + 8-sample margin XY-lifted
  in a buffer, the tile's rows into a ring of 20 planes walked by the Z pipe; coefficients in a scratch array, the
  output written once): identical outputs, but 2-D tiles 128 x 128 (16, + margins) made level 0's lifting 2.3-2.6x
  slower at 4 threads (4x the X lifting calls on 144-sample rows, the Y pipe's per-row costs on short rows); with the
  Z steady state by 512-lane blocks (L1) no better; whole-row bands (16 x 32 rows + 8-row margins): 4 t equal, 16 t
  31.6 vs ~21 ms (one band per thread: a late passive thread holds up the phase; the current XY / Z have 512 / 64
  tasks). Reverted.
- [x] Lean (16-bit) step for full internal frames too + the 16^3 leaf scatter with one unit base per round (a unit's
  frames are consecutive in the list): 1 t x0.982..0.995.
- [-] Separable Z sweep: prefetch 4 / 8 rows ahead, chunks of 160 / 640 lanes: no gain (the current 2 rows and L2
  sized chunks are best). [~] Value chunk target total / (NT x 8) instead of x 4: 16 t -5..8% on Hurricane / Nyx /
  Miranda 2^-8, SCALE neutral (homer noise): to measure on marie.
- Hurricane 2^-16 1 t by region (szx15, perf): lifting 27.6%, lean leaf step 19.2%, Vals8 16.2%, values other 8.7%,
  non-lean steps 6.5%, leaf scatter + inner compaction 6.4%.
- marie session (one/fig8hold.sh): fig8's driver stopped after its cpu step, results/szx/vs1.jsonl (SZx, master
  idx2Bench-cpu, branch idx2Bench-szx26 = d615e89; 2 rounds), then fig8's rd and figures (one/fig8b.sh).
- [x] Streaming stores for the placed values (the earlier "no gain" tries used 32-byte streaming stores only: level
  0's array is the caller's output, 16-byte aligned from malloc, so it never streamed): 16-byte streaming stores on
  16-byte aligned rows. 1 t x0.915..0.986 (Nyx 2^-16 559 -> 528 ms: under SZx's 542), 16 t x0.85..0.96. [x] The
  column mode's copy streamed too: 16 t x0.89..0.94 (Hurricane 2^-12 / 2^-16, SCALE 2^-16).
- [x] Slow symbol lookups (8-slot buckets of several symbols: 10% of Hurricane's vectors) without branches (the next 3
  cumulative entries counted; 2 more sentinels): Hurricane / SCALE 1 t x0.987..0.992.
- [-] Zeroing only the carried part of the tails buffer: neutral. [-] Y pipe stages in 512-lane blocks for long rows
  (SCALE's 4.8 KB rows overflow L1 by a little): +0.6..1.3%. [-] Scalar table loads through the stack instead of
  vpgatherdd: +2.5%. [-] Column mode at 1 thread (now with streaming copies): +5..6%.
  1 thread now (homer, ms vs the SZx targets): Nyx 2^-16 522 (542, won), Hurricane 2^-12 100.4 (97), 2^-16 126.7
  (116), SCALE 2^-16 625 (594).
- [x] Unused contexts' tables not refilled (a per-slot flag, the tables kept per thread): 1 t x0.995.
- [x] 16^3 leaf scatter of 32 consecutive nodes (a 4 x 4 x 2 node block) by 4 x 4 transposes of byte pairs: 1 t
  x0.987..0.999.
- [x] Step4V: the inverse pipeline's 4 stages of an even iteration in one pass (6 loads instead of 12 per vector; all
  the decoder's pipes skip their scale stage): 1 t Nyx x0.96..0.98, SCALE x0.98, Hurricane x0.99. (The X lifting's
  stages cannot be fused that way without cross-lane shifts.)
- Streams byte-identical to master's (15 points, one/hencid.sh): sizes unchanged. The marie session now times
  idx2Bench-szx34 (86e7568).

## Summary (kept up to date)
- Decoder only so far (no format change), every step with identical outputs at 1 / 16 threads. 1 thread vs master
  (homer): x0.88 (Hurricane 2^-16) .. x0.93 (Nyx 2^-16); Miranda 16 threads x0.81 (output conversion fused).
  Still behind SZx (estimated): 1 t Hurricane 2^-12 / 2^-16, Nyx 2^-16, SCALE 2^-16; 16 t most points but Miranda,
  Nyx / SCALE 2^-8.
