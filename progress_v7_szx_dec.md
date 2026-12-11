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
  - [-] A1. fold the inverse lifting's K97 scales into the dequantization weights (per subband parity) and into the
        low pass's insertion: no ScaleRowV passes (4% at Nyx 2^-16 1t). Changes the output's last bits (rounding
        order); the scale multiplies ride in passes that move the data anyway (DeintScale 3.2 %, PutEvenScale 2.3 %,
        the Z arrivals' ScaleToV 3.5 % at Hurricane 2^-16 1 t): ~1-2 % at best. Not done.
  - [ ] A2. Vals8: fewer instructions per 8 values (prefix sum, two-window extraction, magnitude, sign)
  - [ ] A3. leaf byte scatter / PutEven / row placement costs
- [ ] B. Symbols (leaf steps 5.3 cycles / symbol, inner 9.2)
  - [x] B1. slow-path vectors (5% of vectors, ~74 cycles each: ~3% of the decode; Hurricane 2^-16: 10 %, 0.31 M of
        3.0 M per decode): [-] x63 4-slot buckets (BS 2: 4.7 MB of tables instead of 2.5): slow vectors halved
        (0.31 -> 0.14 M) but inner steps slower (table misses), table fill +0.6 ms: 1 t x1.003..1.019, 16 t
        x1.009..1.027. [x] x64 the corrected lanes blended in registers (no scalar stores reloaded as vectors):
        1 t x0.996..1.000, 16 t x0.982..1.005, same bits: kept. The slow path is not where the time goes.
- Profile after 77f9f24 (Hurricane 2^-16, 1 t, perf -F 20000, samples by the nearest idx2 source line: one/plines.sh,
  regions by scratchpad bucket.py): lifting 32 %, lean16 symbol steps 20 % + scalar gathers 6.8 %, pair-path values
  (Vals8 14.8 % + rows / stores 4.8 %), other value paths 7.6 % (edge bricks: brick buffer, 10-wide scalar rows),
  leaf scatter 4.5 %, round prologue / epilogue 3.9 %. Flat: no line above 1.7 %.
  - [-] x65: the pair path for bricks full in x / y but cut in z (Hurricane's last 4 planes): identical, values
    114.7 -> 113.7 Mc only, 1 t x0.996..1.003, 16 t x0.989..1.002: neutral (not kept alone).
  - [x] x66 (x65 +): rows whose width is not a multiple of 8 (Hurricane's 10-wide edge units: 0.16 M rows) in vectors
    of 8 then one value at a time (magnitudes below 2^31: same floats), instead of all one at a time: identical
    outputs; values Hurricane 2^-16 114 -> 110 Mc; vs x64 1 t x0.988..0.996 (Hurricane 2^-8 / 12 / 16 x0.989 / 0.988 /
    0.989, SCALE x0.995), 16 t x0.990..0.998 (Hurricane 2^-8 x1.010, noise). Kept (with x65).
  - [-] x67: the same vector prefix in the non-brick value path (levels not on whole bricks / columns, coarse levels):
    identical, 1 t x0.996..1.003 on Hurricane / SCALE / Nyx but Miranda 2^-8 / 2^-12 x1.019 / 1.011, 16 t up to
    x1.016: not kept (short rows of coarse levels: the 8-vector setup costs more than it saves).
  - [-] x68: the tails buffer zeroed only over the carried bytes (the stored tails and the padding overwrite the rest):
    identical, 1 t x0.999..1.007, 16 t x0.996..1.004: neutral, not kept. Miranda 2^-8 read x1.014 slower again
    (also in x67) on a change that only removes work: code-layout noise of ~1.5 % on that point.
  - [-] x69: the inverse separable Z sweep's final rows (Lift97ZSep, float) by 16-byte streaming stores (no read for
    ownership of the array's lines: ~300 -> 200 MB of DRAM traffic at Hurricane 1 t): identical, but 1 t x1.017..1.028
    (Hurricane / SCALE), 16 t x1.03..1.24 (the coarse levels' sweeps): streaming stores from row-wise passes lose on
    Zen 2 (as for x52 / Miranda's double output). Reverted.
  - [-] x70: the lean16 steps' lane states in registers through a round (no store / reload per child step):
    identical, 1 t x1.003..1.006 (leaf steps 108.8 -> 111.3 Mc at Hurricane 2^-16: register spills), 16 t noise.
- marie session vs2 (one/vs2now.sh, 08:34-08:45, load 7-12; every program bound: vs.sh BIND=close; results/szx/vs2.jsonl):
  v7t = 4465ba9 (idx2Bench-szx68) vs SZx at idx2's PSNR: 1 t wins 10 / 11 (median x1.35; Hurricane 2^-16 x0.96 behind,
  Hurricane 2^-12 x1.02, SCALE 2^-16 x1.01), 16 t wins 10 / 11 (median x1.30; Nyx 2^-16 x0.90 behind: SZx bound 12.8
  GB/s; SCALE 2^-16 x1.04). v7s = 616d4c5: 1 t 9 / 11, 16 t 9 / 11 (Nyx 2^-16 x0.86). SZx gains much from binding at 16 t.
- [-] x71: Lift97ZSep's prefetch distance (rows ahead) 0 / 1 / 3 / 4 / 6 vs 2: 0 x1.025..1.038, the others x0.999..1.007:
  2 kept.
- Nyx 2^-16 16 t (homer, x66): 44.0 ms = warps 26.1 (balanced: 75 Mc per thread, the 1-thread total) + level 0's lifting
  17.6 (XY 8.7 + Z 8.9: each a read + write of the 537 MB array at ~120 GB/s): memory bound, two passes.
  [~] x72 (D1): level 0's inverse XY + Z in one sweep over z (IDX2V7_ZSLAB=S knob): slabs of S planes XY-lifted, then each
  Z task's pipelines advanced through the ready planes (Pipe's inverse in resumable segments: PipeInvSeg / Lift97ZPart,
  the same operations per lane), so the Z pass reads the slab from cache. Identical outputs at slabs 1 / 16 / 32 (1 / 4 / 16 threads).
  16 t: SLOWER at every slab size (Nyx 2^-16: S 4 x2.27, 16 x1.26, 32 x1.19, 64 x1.14; Nyx 2^-8 up to x3.1): a slab's
  planes are XY-lifted on one CCX and read by Z tasks on all of them (remote-L3 latency ~ DRAM), two barriers per
  slab, per-slab imbalance. 1 t: faster: slab 2 Nyx 2^-16 / 2^-12 / 2^-8 x0.993 / 0.979 / 0.976, Miranda 2^-8 / 2^-12
  x0.890 / 0.911 (slab 3-4 best for Nyx x0.96-0.99, 1-2 for Miranda): to keep at 1 thread, slab 2.
  [-] x74 / x75 (D7): level 0's XY planes as work items of the warp phase (level-0 warps handed out by z slab of
  bricks; a plane once its slab's warps and level 1 are done): identical outputs, every plane lifted during the
  warps, but 16 t Nyx 2^-16 x1.13, 2^-8 x4.6, Miranda x2.8: the warp phase's busy time grows by the XY work (all 16
  threads busy: memory-bound items take thread time, nothing is hidden) plus an end tail; the slab order alone
  (IDX2V7_XYOV=2) costs nothing. Overlap only pays with idle threads / SMT siblings (not in the 16-CPU benchmark mask).
  [-] x76: Lift97Z's lanes per pipeline (512 -> 1024 / 2048 / 4096) and software prefetch of rows ahead (2 / 4): Nyx 16 t
  x0.992..1.014, 1 t x0.997..1.006: bandwidth bound as it is. Not kept.
  [x] x77 / x78 / x80 / x82: the 1-thread fused sweep as constant code (slabs of 2 planes). x77 (in the codec) and x78
  (in idx2V7Lift.cpp) cost Hurricane / SCALE 1 t x1.008..1.015 on paths they do not touch: the new code changed gcc's
  inlining in idx2V7Lift.cpp (Pipe no longer inlined into Lift97XY, parts of Lift97ZSep / Lift97Z out of line:
  one/nmdiff.sh lists symbols whose size differs between two builds); 64-byte function alignment alone (x79) is
  neutral (x0.997..1.005) and did not fix it (x80); forcing Pipe inline moved other decisions. x82: the new code in a
  translation unit of its own (idx2V7LiftSeg.cpp includes idx2V7Lift.cpp under IDX2V7_LIFT_SEG_TU, new code in
  idx2V7LiftSeg.inl, extern template for Lift97XY): idx2V7Lift.cpp's symbols identical to x79. x82 vs x79: identical
  outputs (10 points x 1 / 4 / 16 threads + 2 Hurricane fields); 1 t Nyx 2^-8 / 12 / 16 x0.957 / 0.965 / 0.990, Miranda
  2^-8 / 12 x0.888 / 0.896, Hurricane / SCALE x1.001..1.005 (noise); 16 t x0.997..1.007. Kept (with -falign-functions=64
  for the v7 sources).
  - [ ] B2. the gathers (7%): table size vs L2 (1087 contexts x 2 KB)
  - [ ] B3. the per-step context bookkeeping (effects): table-driven
- [ ] C. Lifting (30-35% at 1 thread)
  - [ ] C1. (= A1) no scale passes
  - [ ] C2. X lifting of a row: fewer passes over E / O (deinterleave, 4 steps, interleave)
  - [ ] C3. separable Z sweep at 1 thread (Hurricane / SCALE 10-15%)
- [ ] D. 16 threads: memory passes
  - [x] D1. fused XY + Z of level 0 for 3D plans (one pass over the 537 MB instead of two): at 1 thread only (x82); with
        threads slower (x72); [-] D7 overlap with the warps (x74)
  - [x] D2. Miranda (float64 data, float transform): the float -> double output conversion fused into the last pass
        (level 0's Z writes double(v) + center to the output; streaming stores from 4 threads): 16 t x0.81, same bits
  - [ ] D3. separable Z in column order: the column copies (SCALE 2^-16: 18 of 79 ms)
  - [ ] D4. value writes (RFO): values placed into the array's lines once
  - [x] D5. serial setup before the warp phase (layout, per-unit geometry, state bits): cached / moved into the warps
  - [ ] D6. exps + model tables (+ the model's own parallel region) into one region / the warp phase's region
  - [ ] D7. level 0's lifting (memory bound, Nyx 20 of ~52 ms at 16 t) overlapped with the compute-bound warps
- [ ] C4. lifting kernels compute bound at 1 thread (5.5..7 GB/s vs 19 GB/s rmw): [x] vector tails; [-] Z sweep
      fusions / ring / per-column (see log); [ ] per-column Z with a padded chunk copy + straight-line ends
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
- Broader identity check (one/hid2.sh: any field of the shared data dir; one/hid2run.sh): szx34 vs master on 15
  more fields (Nyx baryon / dark matter / velocity, Hurricane QCLOUD / P / U / CLOUD log10, SCALE PRES / QV / U,
  Miranda density / pressure / viscosity, QMCPack 69 x 69 x 33120) x 1 / 4 / 16 threads: all identical.
- 16-thread profiles (homer, szx34; one/hp16.sh): per-symbol / per-value cost at 16 t is 1.3..2x the 1-thread one on
  Hurricane; perf stat: 4.06 vs 4.14 GHz, IPC 1.82 vs 2.12, CPU time x1.26, 8.2 of 16 CPUs used over the run.
  [-] Column mode vs final Z sweep at 16 t again (now with streaming stores; knob build): x0.99..1.03 per round
  (homer noise +-15%): kept. At 1 thread column mode stays slower (SCALE 670 vs 614 ms): its in-cache column Z costs
  as much as the DRAM final sweep.
- Lifting kernels at 1 thread are compute bound: inverse XY 5.4..6.9 GB/s and the separable Z 5.8 (DRAM) .. 7.3 GB/s
  (in L2) vs a 19 GB/s one-core read-modify-write (idx2V7Tool `zsep nx ny nz passes [reps] [threads] [chunks]`, `lift
  ... [phase mask]`: new micro-benchmarks).
- [x] Vector tails (e98f7c9): the X lifting steps run on NO - 1 lanes (199 for a 400-wide row: a 7-lane scalar tail
  per step, 35% of StepRowV's samples); one full vector overlapping the loop's end instead (after the loop: computed
  before it, a row's first touch at its end broke the hardware prefetcher on rows from memory, x1.11; tail vectors
  kept live across Step4V's loop spilled). Lift micro-benchmark x0.92..1.00, decode 1 t x0.995..0.999, identical.
- [-] Separable Z sweep restructures (all identical values, none faster): the pipeline's even iterations fused with
  the arrivals and finals (one pass instead of three: x0.98..1.00: the loop is store-port bound, 7 stores per 2 rows
  either way); the last pass's rows in a 16-row ring in L1 (no change); per 8-lane column, all passes in L1 column
  buffers with the pipeline in registers (x0.75: the pipeline ends' fixed costs per column); hybrid (ends per chunk,
  steady state per column in registers reading the array directly: x0.5..1.0: L1 set conflicts of the plane-strided
  rows, e.g. every row of a 160 x 160 plane in one set). A per-column design needs the chunk copied into a padded
  buffer and straight-line end code; its two extra copies eat most of the gain.
- [x] Serial setup at 16 threads (IDX2V7_PROF marks): BuildLayout 0.4 (Hurricane) .. 2.9 ms (Nyx 512^3) per call,
  then exps / model / the warps' state bits (a cache miss per warp: 0.43 ms at 3214 warps) / per-shape existing
  children / empty bricks through the 10 MB unit array: 1.0 (Hurricane) .. 5.6 ms (Nyx) of a 12 .. 56 ms decode.
  Now: the layout and the decoder's per-unit geometry (existing-children tables, brick indices, level starts) kept
  per shape (last 4) across calls; the segment offsets from the directory's state words (each warp checks its own);
  left: exps + model (+ its parallel region) 0.25 .. 0.55 ms.
- [x] Exponent segments and the model's tables decoded in one parallel region (was: exps serial, then the tables'
  own region: one passive wake-up less).
  616d4c5 (setup changes): identical outputs (8 points + 15 fields x 1 / 4 / 16 threads), streams identical to
  master (12 points); 16 threads vs szx34 (homer, 9 alternated rounds, per-round medians): Hurricane 2^-8 / -12 /
  -16 x0.90 / 0.91 / 0.88, Nyx 2^-8 / -12 / -16 x0.90 / 0.91 / 0.95, SCALE 2^-12 / -16 x0.94 / 0.97, Miranda 2^-8
  x0.95. The marie session (fig8hold.sh, restarted 04:14) times idx2Bench-szx48 = 616d4c5 instead of szx34.
- Output alignment: idx2Bench's output is a std::vector (malloc: 16 bytes past a 64-byte line); level 0 is lifted in
  place there, so every other 32-byte access splits a line and every brick row's streaming stores are two partial
  lines. `dr` with IDX2V7_TOOL_OUTOFS=16 (malloc's) vs 0 (aligned), x48 (one/t48al.sh), aligned / malloc'd:
  1 t Nyx 2^-16 x0.975, SCALE 2^-16 x0.965 (587 ms: under SZx's 594), Hurricane x1.00; 16 t Nyx x0.99..1.01,
  SCALE x0.91..0.96, Hurricane x1.08..1.13 (slower aligned: unexplained). [ ] An aligned (2 MB page, pooled)
  scratch for level 0 with the last pass writing the output would get SCALE's gain (and fewer TLB misses: the
  output buffer has 4 KB pages) at +1 output size of memory; Hurricane's 16 t loss to understand first.
- [~] x50: level 0 in a pooled scratch (64-byte aligned, 2 MB pages) when the output is not 64-byte aligned and
  level 0's rows are whole lines (NX * 4 % 64 == 0: SCALE, Nyx, Miranda; not Hurricane's 2000-byte rows), the last
  pass writing the output (Lift97XY / Lift97Z / Lift97ZSep take an output array: LiftRowX's interleave, the Z
  finals). +1 output size of pooled memory. Identical outputs (9 timed points + 15 fields, 1 / 4 / 16 threads).
  But slower vs x47 (homer, alternated): 1 t SCALE 2^-16 / 2^-12 x1.013 / 1.025, Nyx 2^-16 / 2^-12 x1.036 / 1.065;
  16 t SCALE x1.10..1.21, Nyx x1.15..1.22 (the out-of-place last pass reads each output line for ownership: a third
  memory stream; the aligned-output gain was measured in place). x52 = x50 + streaming stores for those writes:
  1 t SCALE 2^-16 x1.005, Nyx 2^-16 x1.15 (streaming at 1 thread: slow, as for Miranda's double output); 16 t
  x1.00..1.12. [-] Both reverted.
- Where the aligned-output gain comes from (one/alperf.sh: perf of 1-thread decodes, malloc offset 16 vs aligned,
  cycles per symbol): SCALE 2^-16 16.30 -> 15.86 G: the warps' lambda (value placement) -0.26 G, Step4V -0.13 G,
  LiftRowX + Inter -0.10 G; Nyx 2^-16 13.69 -> 13.38 G: value placement -0.37 G. So mostly the placed values'
  streaming stores: a 64-byte brick row 16 bytes past a line is two partial lines (partial write-combining flushes:
  read-modify-write in memory, ECC). [ ] In place: carry each row's last (offset) bytes to the x-adjacent brick written
  next (consecutive bricks of a warp), so the shared line goes out whole: 2 partial lines per row per run of bricks
  instead of per brick. [-] x54 (the pair path, level 0, a per-thread table of carried 16-byte pieces keyed by row
  and plane, checked by line address, flushed at the end of the thread's warps / of a chunk task): identical outputs,
  but SCALE 2^-16 1 t x1.065: the per-row table work (~25 cycles per 128-byte row) costs more than the partial lines
  (~9 ms of 606 per decode by the perf comparison). Reverted (scratchpad idx2V7Codec.x54.cpp).
- [-] NormCodes' 64-bit divisions as 32-bit ones (exact: numerators < 2^32): the exps + model tables phase at 1 t
  unchanged (Hurricane 0.85 ms, SCALE 1.2, Nyx 1.1): its cost is writing ~2.5 MB of decode tables. Reverted.
- [-] x51: the row kernels force-inlined (always_inline): lift micro-benchmark XY x0.965..0.989 but Z x1.013..1.029;
  decode 1 t x0.992..1.003. [-] x53: only the X lifting's functions (StepEOV, deinterleave / interleave, LiftRowX and
  an always-inline copy of StepRowV for StepEOV): micro-benchmark XY x0.96..0.995, Z x0.99; decode 1 t x0.996..1.005
  (Hurricane 2^-12 98.1 ms): not kept.
- [-] Per-column separable Z, second try (x49: padded chunk copy, straight-line ends, the last pass into the copy):
  identical values; zsep in cache +10%, from DRAM -6% (the copy-in / copy-out phases expose the memory latency the
  pipeline's interleaved arrivals hid). Reverted (scratchpad idx2V7Lift.x49.cpp).
- Incident (2026-12-10 ~03:58 PST): a debug command `idx2V7Tool d s.bin <data>/100x500x500/Pf48.bin.f32` (`d` WRITES
  its second argument) overwrote the shared Hurricane P field with a 2^-8 decode. Restored ~04:10 from the SDRBench
  archive (get_sdrbench.sh's URL, `tar -xz --occurrence=1 100x500x500/Pf48.bin.f32`): PSNR restored vs damaged =
  72.2813 dB, max error 66.70 = what the encoder reported for that stream; timestamp 2018-09-20 kept. Nothing but my
  own decoder checks read it meanwhile (marie's cpu step times Hurricane TC; its rd step, which uses P, starts later).

- marie session (one/fig8hold.sh -> results/szx/vs1.jsonl, 05:07-05:14, load 12-14; master idx2Bench-cpu = v7m,
  idx2Bench-szx48 = 616d4c5 = v7s, SZx; 2 rounds): decode vs SZx at idx2's PSNR, v7s: 1 t wins 8 / 11 (median x1.32;
  Hurricane 2^-12 x0.93, 2^-16 x0.91, SCALE 2^-16 x0.98 behind), 16 t wins 10 / 11 (median x1.45; SCALE 2^-16 x0.92
  behind; SZx's 16-thread numbers lower than the earlier session's: load); v7m: 6 / 11 and 6 / 11.
- Threading model (user question: is OpenMP right?). OpenMP runtime knobs (one/envmulti.sh, 16 t, 6 rotated rounds):
  short spins x0.97..1.09, libgomp's default spin x1.16..2.30, OMP_PROC_BIND=close / spread (passive) x0.68..0.90.
  Timelines (IDX2V7_TL=1, per region wall / wake-up / busy / tail / idle): unpinned, the warp phase's per-thread busy
  time is x1.2..1.5 the pinned one (threads stacked two on a CPU of the 16-CPU taskset mask until the scheduler moves
  one), wake-ups up to 9.7 ms late; pinned ~20 us, idle 0..1 %. SZx gains as much from OMP_PROC_BIND=close.
  [x] x57: the decoder pins its threads itself (thread_binding: one CPU each of the process's mask, distinct cores
  first, restored after the decode; off under OMP_PROC_BIND / OMP_PLACES / GOMP_CPU_AFFINITY / IDX2_NO_BIND):
  x0.71..0.91 at 16 t on all 9 points (= OMP_PROC_BIND=close), identical outputs.
- SIMD / ISPC: Zen 2 has AVX2 only; the decoder's hot loops are AVX2 intrinsics already; ISPC would emit the same
  instruction set. Bounds: lifting store-port bound (load-cutting fusions: no gain); symbols: table gathers missing
  L2 (the most L2-missing lines after the lifting's DRAM traffic) plus the per-lane serial rANS chain; 1.5 M branch
  mispredictions per Hurricane 2^-12 decode (~7 % of cycles). Not a SIMD-width problem: no ISPC port.
- bench (1026449): speed.sh's 16-thread settings default / passive / default+close / passive+close for every codec,
  export_csv keeps each codec's fastest. Smoke test (homer, Hurricane, 1 round): SZx / SPERR / idx2 progressive off
  pick default+close; idx2 progressive ON is 2-4x slower bound (its BS::thread_pool std::threads, created after
  libgomp bound the main thread to one CPU, inherit that mask: every worker on one core): it picks default.
- Two warps per thread (user request: more independent lookups in flight). Probe first (one/smt.sh, x57, 1 thread
  vs 2 threads on the two hardware threads of one core; per-thread TSC cycles, so throughput = 2 x 1-thread cycles /
  2-thread sum): leaf steps 1.14..1.19x (Hurricane 2^-12 / 2^-16, Nyx 2^-16, SCALE 2^-16), values 1.30..1.35x, warp
  phase x0.87..0.91. Symbol decoding is mostly throughput bound (Zen 2's microcoded gathers), ~15-19 % latency left;
  SMT halves the reorder window per thread, two warps in one thread keep all of it.
  [-] x58 / x59 prototype (IDX2V7_PAIR=1: at 1 thread, 2: always; IDX2V7_NOFUSE=1: alternate whole rounds only): the
  warp body split into Init / Round / Finish over a per-warp state (wsym); a thread takes two warps, alternates their
  rounds; when both next rounds are lean 16-bit ones of the same kind (leaf / inner), Lean2 runs their 8 child steps
  together (per step: 4 + 4 gathers issued, then each warp's renormalization and effects); then each warp's values.
  Identical outputs (9 points x 1 / 4 / 16 threads, 3 more Hurricane fields). 70-87 % of the paired rounds fused.
  The split alone: x58 1 t x1.04..1.06 (gcc kept the round body, a lambda in a lambda, out of line: 15 KB function,
  locals through the closure); x59 with it always_inline: x1.014 Hurricane, x1.00 Nyx / SCALE. Pairing vs off (x59,
  one binary, rotated, alone on homer): 1 t fused x1.025 / 1.028 / 1.013 / 1.011 (Hurricane 2^-12 / 2^-16, Nyx 2^-16,
  SCALE 2^-16), alternated rounds x1.012 / 1.010 / 1.002 / 0.999; 16 t (pairs) x1.038 / 1.022 / 1.011 / 1.017.
  SLOWER: the steps are micro-op bound (8 gathers in flight add register spills, no latency to hide), and two warps'
  leaf bytes / tails between their symbols and values double the L2 footprint. Prototype kept in the scratchpad
  (idx2V7Codec.x59pair.cpp), not committed.
- [x] B2'. x60 / x61: the symbol steps' gathers as 8 scalar loads (Gather8: vpgatherdd is microcoded on Zen 2):
  vs x59 1 t x0.976..0.989, leaf steps x0.94..0.96 (Hurricane 2^-16 145 -> 140 Mc, SCALE 2^-16 616 -> 581),
  identical outputs. x61 = 1026449 + Gather8 at the 3 gather sites (no pairing code): identical outputs (9 points x
  1 / 4 / 16 threads + 4 Hurricane fields); vs x57 (homer, hab.sh, per-round medians) 1 t x0.984..0.995 (Hurricane
  2^-12 98.8 -> 97.5 ms, 2^-16 123.5 -> 121.8, Nyx 2^-16 503 -> 496, SCALE 2^-16 608 -> 598; Miranda 2^-8 x0.998),
  16 t x0.979..0.997 (Hurricane 2^-16 10.8 -> 10.5, Nyx 2^-16 45.6 -> 44.5, SCALE 2^-16 49.0 -> 47.7). Kept. [-] x62 = x61 with the lean steps' odd vectors by vpgatherdd (microcode
  sequencer and decoders in parallel?): vs x61 1 t x1.003..1.009: all scalar.
- PR sessions (marie, 2026-12-10 19:16-19:39, load 5-8, one/vs3.sh + vs4.sh -> results/szx/vs3.jsonl, vs4.jsonl; master
  b3f54d4 = idx2Bench-cpu, branch 59b5abd = idx2Bench-szx82 (built on homer, same binary as x82), every program bound,
  3 rounds each). Branch vs master (best of both sessions): decode 1 t x1.15..1.33 faster (median x1.26), 16 t
  x1.21..1.52 (median x1.37); encode x0.95..1.08 (same code: noise). Branch vs SZx, per session vs3 / vs4: 1 t wins 9 / 8
  of 11 (Hurricane 2^-12 x0.97 / 0.99, 2^-16 x0.94 / 0.95, SCALE 2^-16 x1.02 / 0.99), 16 t wins 10 / 10 (SCALE 2^-16
  x0.94 / 0.96; Nyx 2^-16 x1.06 / 1.08). SZx was faster than in the morning's vs2 (1 t Hurricane +5 %, 16 t SCALE
  +14 %): the close points flip with SZx's session-to-session swing. Identity (homer, one/t83id.sh, szx0 = master vs
  szx82): 12 streams byte-identical, 36 decodes (12 points x 1 / 4 / 16 threads) byte-identical.

## Summary (kept up to date)
- Decoder only (no format change: streams byte-identical to master's), every step with identical decoded outputs at
  1 / 4 / 16 threads (9 timed points + 15 more fields). Branch v7-szx-dec, latest code 59b5abd.
- 1 thread vs master (homer): x0.81 (Hurricane 2^-16, 151.5 -> 122.9 ms) .. x0.83 (Nyx 2^-16, 605 -> 502 ms) at
  616d4c5; since then (e967aab scalar gathers, 77f9f24 slow-path blends, 4465ba9 edge rows): Hurricane 2^-12
  98.8 -> 96.0 ms, 2^-16 123.5 -> 119.8, Nyx 2^-16 503 -> 489, SCALE 2^-16 608 -> 595 (homer, hab.sh).
- 16 threads: Miranda x0.81 (output conversion fused), serial setup x0.88..0.97, thread pinning (195f34e)
  x0.71..0.91, then e967aab / 77f9f24 / 4465ba9 x0.96..0.99 (Hurricane 2^-16 10.8 -> 10.4 ms, SCALE 2^-16 49.0 -> 47.4).
- Against SZx, marie session vs2 (every program bound, results/szx/vs2.jsonl; 4465ba9): 1 t wins 10 / 11 (median
  x1.35; behind: Hurricane 2^-16 x0.96; close: Hurricane 2^-12 x1.02, SCALE 2^-16 x1.01), 16 t wins 10 / 11 (median
  x1.30; behind: Nyx 2^-16 x0.90; close: SCALE 2^-16 x1.04). 59b5abd since: 1 t Nyx x0.96..0.99, Miranda x0.89 (won
  points). PR sessions vs3 / vs4 at 59b5abd (evening, SZx faster than in vs2): 1 t wins 9 / 8 of 11 (Hurricane 2^-12
  x0.97 / 0.99, 2^-16 x0.94 / 0.95, SCALE 2^-16 x1.02 / 0.99), 16 t 10 / 10 (SCALE 2^-16 x0.94 / 0.96, Nyx 2^-16 x1.06 /
  1.08); vs master decode x1.15..1.33 (1 t), x1.21..1.52 (16 t), encode unchanged, streams and decodes identical.
  Left (behind in some or all sessions): Hurricane 2^-16 1 t (x0.94..0.96: no cheap idea left, the profile is flat),
  Hurricane 2^-12 1 t (x0.97..1.02), SCALE 2^-16 (1 t x0.99..1.02, 16 t x0.94..1.04), Nyx 2^-16 16 t (x0.90..1.08: level
  0's two lifting passes are DRAM bound; fusing them or overlapping them with the warps loses at 16 threads; option:
  column-ordered units for 3D plans with level 0's Z lifted in the warps' columns, as for separable-Z plans: a format
  change for the CPU and GPU codecs, the decoded output's last bits change).
- Two warps per thread (user request): slower (1 t x1.011..1.028 fused, 16 t x1.011..1.038); the symbol steps are
  micro-op bound (SMT: x1.15..1.19 leaf-step throughput only), not latency bound. Prototype not committed.
- Tried without gain: Z sweep fusions / ring / per-column (store-port and latency bound), column mode at 1 t, level 0
  in an aligned scratch with the last pass out of place (x50: 1 t x1.01..1.07 slower: the output's reads for
  ownership), alignment-sensitive (aligned output buffers: SCALE / Nyx 1 t x0.965 / 0.975, not reachable in place
  from a malloc'd buffer), 4-slot decode buckets (x63), mixed hardware / scalar gathers (x62), the vector row prefix
  in the non-brick path (x67), a smaller tails memset (x68), FMA (changes bits; store-port bound anyway).
