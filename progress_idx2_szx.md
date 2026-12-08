# Progress: beat SZx's speed (task `idx2_szx`, branch `fast-cpu`)

## Goal
idx2 (progressive off, the speed mode) faster than SZx at the same PSNR, for compression and decompression, at 1 and
16 threads, on the four timed fields (Hurricane TC, Miranda velocityx, Nyx temperature, SCALE T) at the comparison
points of PR #6 (idx2 at 2^-8, 2^-12, 2^-16 of the range; SZx at 1e-2..1e-5 interpolated to idx2's PSNR). Allowed:
files up to 2% larger than today's progressive-off streams, another threading model than OpenMP, a new
SIMD-friendly format.

Starting point (PR #6 data, idx2 progressive off / SZx, median): 1 thread compress 0.64x, decompress 0.55x;
16 threads compress 2.1x, decompress 0.29x.

## Method
- `Z:/idx2bench/fast/vs.sh <out.jsonl> "<tag>:<idx2Bench>[:modes]" ...`: SZx (cb_szx, mode 2 at 1 thread, OpenMP
  mode 4 at 16 threads) and idx2 builds in one session, in memory, cores picked per invocation, rounds rotated;
  `vssum.py <out.jsonl> --points`: idx2 MB/s / SZx MB/s at idx2's PSNR, per point, medians and minima.
  **Run sessions on marie** (the PR #6 host): on homer SZx is ~20% slower (memory bound), idx2 the same.
- Stage profiles on marie: `IDX2V7_PROF=1` (fast/run1.sh, r2.sh, encst.sh, envsweep2/3.sh). perf on homer (same CPU):
  skill idx2-v7-perf (hsrc.sh, hinline.py: samples by source line through inline chains, hann2.sh: asm).
- Identity: `fast/refbuild.sh` (bin/idx2V7Tool-ref from a git archive in srcref) + `fast/refid.sh <tool>`: streams
  byte-identical to the reference? (speed-only changes must keep them).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] S0. Baseline: v6 vs SZx today (marie has 8 GB free: fresh allocations fault slowly) + stage profiles.
- [x] S1. Cost floors: memory bandwidth (1 thread: read 24, in-place r+w 37.5 GB/s; 16 threads: read 114, in-place
      132, malloc + first touch 12.8 GB/s); Zen 2 gathers ~16 TSC per vpgatherdd ymm (scalar loads 1-1.7).
- [x] S2. Coding-efficiency study (bench/fast/study.cpp on IDX2V6_DUMPQ dumps): one symbol per child of a significant
      node (set T) with the previous sibling + siblings-at-Ps context is within +-1% of v6; contexts without sibling
      information (children decodable in parallel lanes) cost +1..4.5%: rejected.
- [~] S3. Stream v7 (idx2V7Codec.cpp): v6's transform / weights / quantization (same PSNR), brick-major units, set T,
      32-lane warps with per-warp bits-back. Sizes -0.05 .. +1.65% vs v6.
  - [x] S3.1 decoder: raster-order tails, table-driven branch-free values, AVX2 symbol rounds (one tree per round).
  - [~] S3.2 decoder symbols (nyx 2^-16: 307 ms of 750): [x] no zero-fill of frame vectors (-55 ms); [-] exact
        lookup tables (BS=0, 1087 contexts used: L2 misses, slower); BS=3 ~3% better (not default yet);
        [-] scalar general path for all rounds (3x slower); [ ] lean AVX2 leaf step for full frames (~-15% steps);
        [ ] leaf scatter / round setup (4% of profile).
  - [ ] S3.3 decoder values (230 ms, 6 TSC / coefficient; values 7.5% + interleave 3% of the profile):
        [-] streaming stores for the brick interleave (no gain).
  - [~] S3.4 encoder: [x] SIMD rANS (two passes: frequency|cumulative per lane, then 4 x 8 lanes with an exact double
        division): 1.8x (nyx 2^-16 367 -> 202 ms; pass 1's table lookup now the limit); [x] AVX2 statistics and
        low-pass extraction; [x] one packing of the byte rows; [x] two tail writers (498 -> 430 Mcycles; still ~11
        instructions per coefficient); [ ] 64-bit pair-combined tail fields; [ ] frames (686 Mcycles nyx 2^-16);
        [ ] the 16^3 path for partial units (Hurricane: 1/3 of units take the generic path); [x] rolling prefetch of
        the next plane's rows in the 16^3 quantize loop (+2..5%); [x] rANS quotients by a double reciprocal from pass 1
        (exact, same streams; ~2% of rANS: pass 1's key -> frequency lookups are the limit, not the divider);
        [~] tail fields paired in 64-bit lanes (8 writer steps per row instead of 16).
  - [ ] S3.5 default (trained) model to cut the model bytes of small streams (Hurricane / SCALE 2^-8: +1.3%).
- [~] S4. Transform: [x] idx2V7Lift: lag-1 pipeline (7-row window) with precomputed boundary extrapolations, X of a
      row as it enters / leaves the Y pipeline, center fused (encoder input conversion, decoder float add), inverse XY
      before Z (identical streams; decode identical with IDX2V7_INVZFIRST=1); per value: forward XY 8.6 instructions
      3.9 cycles, inverse XY 7.6 / 3.3, Z 3.1-3.8 / 1.8-2.0. [ ] register-pipelined XY (column strips in bands, ~3x
      fewer instructions); [x] separable Z version 2 (S8); [-] software prefetch in Z (no gain).
  - [-] S4.1 register column pipeline for Y / Z (each vector of lanes walks the rows with its stages in registers,
        rows in bands; bit-identical): 1.1-3x SLOWER on 512^3 (power-of-two row / plane strides: a band of rows maps
        to the same L1 / L2 sets; the 7-row window of the lag-1 pipeline just fits). [-] S4.2 X lifting of 8 rows at
        once (8x8 transposes into an L1 buffer + the register pipeline along x): bit-identical, no faster (7.9 -> 8.0
        instructions / value: the per-pair edge conditionals). The XY lifting stays at ~8 instructions, ~3.5 cycles
        per value.
- [~] S5. Threading / memory traffic at 16 threads: [x] all levels' warps in one loop, LL inserted during the
      lifting; [x] per-warp profile counters (shared atomics per round: 1.5x at 16 threads); [x] parallel model
      tables; [-] streaming stores (no gain). SCALE 16 threads: the L0 XY and the separable Z run at ~90-98 GB/s
      (memory bound, 12 ms each). [x] scratch buffers >= 4 MB on 2 MB pages (madvise; neutral..+6% encode at 16 t;
      the caller's output on 2 MB pages would give +5..12% decode at 16 t, not ours to change). [-] LPT warp order:
      per-warp profile (IDX2V7_WARPSTAT) shows ~3.1 / 6.3 ms outliers = preemption on the shared host, not cost.
- [x] S8. Separable Z (Hurricane / SCALE: 26% of the 1-thread decode): version 2 (chunks sized to L2, lag-1 pipeline
      per pass, scale fused into the arrival / final write, center add fused, prefetch of array rows 2 ahead) and Pipe
      without end windows (staircase prologue in place, stage-by-stage epilogue): same bits; SCALE sweep 148 -> 115 ms
      (microbenchmark `idx2V7Tool sepz`: one pass 84 ms = memory + arithmetic poorly overlapped, ~7 instructions /
      value). [-] column Z writing the level array directly (5-9% slower: rows of a plane written in several visits);
      [-] column Z at 1 thread (in-cache, still slower than the final sweep).
- [x] S9. Empty bricks not written by the decoder (brick-path levels lifted by Lift97XY first; column order: whole
      empty columns), zero-filled by the XY lifting as rows enter: decode +21% Nyx / Miranda 2^-8 and +12% Miranda
      2^-12 at 16 t, +4..10% at 1 t at 2^-8, SCALE 2^-8 +8% at 16 t (same output).

## Log
- S0 (stage profile, 1 thread, Hurricane 2^-16, 431 ms decode): symbols 189 ms, recon (tails + dequantize + scatter
  in double) 167 ms, lifting 34 ms, separable + output 38 ms. SZx decodes that point in ~115 ms. Encoder 500 ms:
  center+sep 42, lifts 40, units ~310 (gather 14 cycles / coefficient, frames, tails 12 cycles / coefficient),
  rANS 84. Nyx / SCALE: each level allocates a new array and memsets it (single thread): under today's memory
  pressure the finest level's recon takes 1-2 s (page faults), at 16 threads too.

- S3 (v7 first working version, d81de5c): PSNR identical to v6 at 4 fields x 2^-8..2^-16; sizes -0.05 .. +1.65%.
  1 thread decode Nyx 2^-16: symbols 48 TSC / symbol (32 lanes decoded and renormalized one after another),
  values 15-18 TSC / coefficient (branches on the sign and the significance: mispredicted).
- S3.1 (6b99466): decode 1 thread / 16 threads vs v6: Hurricane 2^-16 343 / 2911 MB/s (v6 226 / 1470), Nyx 2^-16
  485 / 4272 (v6 248 / 580), SCALE 2^-16 396 / 4021 (v6 158 / 298). vs SZx (baseline session) at 16 threads:
  decode 0.32-0.46x, encode 0.68-1.46x.

- S3.2/3.3 (f03e42b, cf9784e): coarse levels back in compact arrays (strided in-place lifting of level 1 was as slow
  as level 0), scratch pool, warps of whole bricks, AVX2 values (8 leaves: widths, prefix sum, fields by vpermd +
  shifts from a 32-byte window), brick-assembled level arrays. Symbol step: 32-slot lookup buckets sent 19% of the
  8-lane steps to a mispredicted slow path (~74 TSC each): 16-slot buckets (10%). Zen 2 gathers ~16 TSC each,
  scalar loads instead: same speed (not the limit). Leaf rounds: steps ~8 TSC / symbol, setup + leaf-byte scatter
  another ~3.
- S3.4 encoder (~): per-thread arenas, AVX2 gather / quantize / planes; stage profile Nyx 2^-16 (Mcycles): frames
  1800 (17 / symbol), tails 1250-1390 (a mispredicted branch per coefficient, then ~20 instructions per coefficient
  even branch-free), gather + quantize 650, planes 185 (537 with the refinement-bit gather); rANS 405 ms. Next:
  16^3 fast path (raster pyramid of plane maxima, frames by coordinates, 8 keys per SSE vector, tails over the
  significant positions only).

- 2026-12-07 session v7a (marie, 6b..cf9784e + arenas): 1t enc median 0.61 / dec 0.68, 16t enc 2.13 / dec 0.56.
- ca15525..8c7c485: one-sweep separable lifting, 16^3 encoder path, new lifting kernels (S4), no frame zero-fill,
  SIMD rANS encoder, AVX2 stats / low pass, packing + two tail writers. Nyx 2^-16 1 thread: decode 863 -> ~750 ms,
  encode 1300 -> ~940 ms; Hurricane 2^-16 1 thread encode 347 -> ~265 ms. Session v7b ran on homer by mistake
  (SZx 20% slower there): 1t enc 1.24 / dec 1.01, 16t enc 4.99 / dec 0.85 (homer numbers, optimistic).
- Profile (nyx 2^-16, encode + decode, inline-attributed): decoder AVX2 steps 9.2%, values 7.5%, interleave 3%, leaf
  scatter 2.3%, round setup 1.7%; encoder rANS 9%, tails 6.7%, frames 5.7%, quantize 5.6%; lifting 17.8%.

- 2026-12-07 session v7c (marie, 3aa81c2 + model): 1t enc median 1.09 (min 0.69) / dec 0.84 (min 0.61); 16t enc
  3.54 / dec 0.96 (min 0.64). Then: lean leaf step (steps -13%), 8-slot buckets (symbols -5..8%), separable Z with
  the lag-1 kernels (small gain), AVX2 input rows.

- Sessions (marie): v7d (22:10, lean step + BS=3 + sep Z kernel + parallel model): 1t enc 1.13 / dec 0.87, 16t enc
  3.44 / dec 1.04. v7e (22:45, + rows16 values, column order for separable-Z plans): 1t enc 1.14 / dec 0.93, 16t enc
  3.59 / dec 0.95 (SZx 20-35% faster than in v7d at 16 threads: session noise of the reference).
- S6 column order (9df1418, d6c223b): plans with a separable Z and XY levels order each level's bricks column by column
  (streams 0.07-0.4% smaller); from 4 threads the decoder lifts each column's separable Z in cache in the warps
  (single-pass levels commute with it; the multi-pass coarsest level lifts a lattice strided along z: its Z after
  its lifting): +4..15% at 16 threads on the same stream; 1 thread keeps the final sweep (the in-cache column with
  its copies was slower). 3D plans: column order -11% decode at 1 thread (brick writes lose locality): off; the 3D
  streaming column Z (lift_stream) no gain (per-level barriers, few warps at low rates): off.
- S7 decoder values: [x] rows of 16 leaves in one loop with a signed conversion (values -12%); [x] x-pair units
  written straight to the level array / column buffer (no brick buffer, no interleave pass: +1..6%); [-] prefetch
  for write of a brick's rows, streaming stores (no gain: the level array's DRAM write bandwidth at 1 thread).

- 2026-12-08: session v7f (d6c223b; ROUNDS=2): same as v7e (1t enc 1.13 / dec 0.93, 16t enc 3.38 / dec 0.95).
  Stage profiles: Nyx 2^-16 1 thread decode = symbols 1032 + values 715 + lifting 657 Mcycles (L0); Hurricane /
  SCALE: the separable Z sweep 26% of the decode; 16 threads: values ~2x their 1-thread cycles (memory), the
  decode phase = the busiest thread (10-13% imbalance at low rates: few warps, and preemption on the shared host).
  426bdf4 (S8), d9cd958 (S9, huge scratch), encoder prefetch + reciprocal quotients.

- Sessions (marie): v7g (00:35): 1t enc 1.12 / dec 1.01, 16t enc 3.48 / dec 0.95. v7h (01:09, + fill rule): 1t enc
  1.18 / dec 1.07, 16t enc 3.62 / dec 0.93. v7i (+ full units first, LPT warp order, column copy prefetch): 1t enc
  1.17 / dec 1.07, 16t enc 3.51 / **dec 1.03** (7/11; Hurricane 16t +10..13%): every median above 1. SZx's 16-thread
  decode numbers swing +-20% between sessions: against SZx's median over v7e..v7i the 16t decode median is ~1.01.
- S10 decoder rounds: [x] WUni (warps of full units of one tree: no per-round scan, lean setup); [x] 16^3 leaf bytes
  transposed in AVX2 before the scatter (Nyx 2^-16 +5..6%); [x] stream flag 2: a warp's frames with its full units
  first (Hurricane / SCALE: every column ends with a partial brick; +3..4% 1t, +5..11% 16t at 2^-16); [x] frames as
  structure of arrays, inner children pushed by an 8 x 8 transpose + compress table (inner rounds -18%);
  [x] LPT warp order at 16 t (+3..7%); [-] overlap of L0's XY with its warps (3D): no gain (shared bandwidth);
  [-] FMA in the lifting steps (load/store bound); [-] vector partial-width value rows (slower); [-] streaming stores
  (values, column copy): no clear gain; [x] column copy with prefetchw two planes ahead (copy -10%).

- v7j (+ brick-row prefetchw from 4 threads, split column layout): 1t enc 1.14 / dec 1.06, 16t enc 3.77 / dec 1.06
  (6/11): every median above 1 in two sessions in a row.
- [-] S4.3 inverse X lifting in registers (one row, 16 values per step, the 4 steps lagged by chunks, neighbors by
  permute2f128 + alignr): same bits, 5% slower (XY 112 -> 118 ms on 512^3): the shuffle pipes, not the L1 loads, are
  the limit on Zen 2 (IDX2V7_REGX=1).

## Summary (kept up to date)
- v7 stream (same PSNR as v6, sizes -0.4 .. +1.6% vs v6). vs SZx on marie (session v7i): 1 thread compress median
  1.17 (7/11 wins), decompress 1.07 (6/11); 16 threads compress 3.51 (11/11), decompress 1.03 (7/11). Still losing:
  the high rates at 1 thread (2^-16 and Hurricane 2^-12: decode 0.71-0.83, encode 0.71-0.87) and at 16 threads
  Nyx / SCALE 2^-16 (0.71-0.73), SCALE / Nyx 2^-12 (0.93-0.95).
