# v7 decoder: split large warps' value placement across threads, then drop the encoder's 64-warp floor

## Goal
Stream v7's encoder makes at least 64 rANS warps (`NWt = max(ceil(symbols / 32768), min(64, non-empty units))`,
idx2V7Codec.cpp "the warps"), so that the multi-threaded decoder has enough warps to share out. At low rates each of
those warps is nearly empty and costs ~110-146 B (32 states that carry no tails): 6-9 KB per stream, 3x on Nyx
baryon_density at 84 dB (4.4 KB v6 -> 13.4 KB v7). Without the floor the lowest-rate files are 5-77% smaller, but the
16-thread decode got ~7-14% slower on Miranda velocityx (k = 4..8) and Nyx baryon_density (k = 6..10) (1 thread:
unchanged). Make the decoder's parallelism independent of the warp count, then remove the floor, keeping the decode
speed at every point (1 and 16 threads) and decoding to identical bytes.

## Measurements so far (master 0f9f8fa, scratch build srcwarp: WOV_MIN / WOV_SYMS env for the encoder's floor and
symbols per warp; results/warpfloor.jsonl)
- Bytes: floor 64 -> 1 at each field's lowest RD point: Nyx baryon_density 13360 -> 4464, SCALE PRES 74663 -> 67326,
  Nyx temperature 60637 -> 53348, Hurricane QGRAUP 52747 -> 47036, Miranda pressure 126591 -> 119929.
- A full warp costs ~26-33 B (32768 symbols per warp -> 65536: -0.11..-0.17% at Nyx baryon_density's high rates).
- Decode profile (IDX2V7_PROF, 16 threads, passive): the difference is the warp phase ("decode": Miranda k8 2.8 ->
  4.4 ms, Nyx baryon k8 5.1 -> 8.1 ms); the lifting is unchanged. In the warp phase the values (coefficients placed
  in the level arrays) take 55-80 Mcycles, the symbols 12-35. Even at floor 64 the warps are unbalanced (Nyx baryon
  k8: max 17.5, avg 9.2 Mcycles per thread) and only 9-10 of 16 threads take a warp (passive threads wake late on the
  shared machine; the active policy is 4-6x slower there).

## Idea tree
- [x] A. Split the value placement of large warps into chunks (whole bricks; whole columns in column order) run as
      OpenMP tasks: chunk boundaries planned before the warp phase from the exponents (value cost per unit), the
      chunks' tail offsets from the leaf bytes after the warp's symbols (LeafTailBits + LeafTab().Nb). Threads that
      run out of warps pick the chunks up at the barrier. 1 thread / small warps: unchanged path.
  - [x] A1. value cost model per unit: 8 per non-empty unit, 1 per empty one (v1) -> A3
  - [x] A2. chunk target: total value cost / (NT x 4); split warps above 2 x target
  - [x] A3. cost per group (column / brick / unit-brick), see the log (v2: x0.974 vs v1)
- [x] B. Encoder: drop the 64-warp floor (keep at least one warp per level).
- [x] E. Encoder: warp cut on symbols at low rates (coefficient term scaled to the symbols' total)
- [x] C. Checks: decoded bytes identical to master's decoder (master's and the new encoder's streams; 1 / 8 / 16
      threads; k = 4..20; 4 fields + Nyx baryon_density). [x] GPU decode of the new CPU streams (splitgpu.sh: 25
      streams, 4..3214 warps, PSNR = the CPU decode's within 0.0031 dB; the k16 streams are master's bytes).
- [x] D. Timing: master vs new, 1 and 16 threads, low rates (k 4..12) and the speed figure's points (k 8..20),
      interleaved rounds (final: splitab2, 5 rounds, load-gated). [x] RD sweep of the 31 fields (sizes, BD-rates).
- [x] G. GPU decode time of the CPU streams, master's vs new, one binary (splitgput.sh; the GPU encoder and decoder
      code are unchanged, its own streams too).
- [ ] F. (not tried) The owner of a split warp waits at its taskgroup for chunks other threads run while warps may
      remain queued; a help-first scheme (per-warp atomic chunk counter, thieves only once out of warps) would avoid
      it. The warp phase is now 1-8 ms of 8-40 ms at low rates.

## Log
- 2026-12-09: branch v7-dec-split from master 0f9f8fa. Values(UA, UB, Pr0) lambda = the old value block (re-indented:
  review with `git diff -w`); the running thread's BrickBuf / ColBuf (thread_local Dw), the owner's leaf bytes / tails
  / units (captured). Chunk plan before the parallel region (ChLo / ChU); a split warp computes its chunks' tail
  offsets (LeafTailBits on the 32-multiple part + LeafTab().Nb for the rest; single-coefficient units: E bits) and
  runs chunks 1.. as `omp task` in a taskgroup, chunk 0 itself. Generic path: chunk-level WarpSafe (Vec only for whole
  bricks). Encoder: `NWt = ceil(symbols / 32768)` (the GPU encoder never had the floor: K7LevelWarps clamps
  cost / MinCost to [1, MaxW]). srcsplit build: clean.
- Tools: bench/fast/splitid.sh (decode identity: master vs new decoder, floor-64 and floor-1 streams, 1 / 8 / 16
  threads), bench/fast/splitab.sh + splitab.py (idx2Bench A/B timing, rounds, rotated order), splitdab.sh (decode
  only, ref / new alternated N times with IDX2V7_PROF: warp phase + chunk counts; OWN=1: each its own stream).
- splitid: 35 streams (5 fields x k 4..20) x {master floor 64, floor 1} decoded identically by master and new at 1, 8
  and 16 threads; the new encoder's streams = master's with WOV_MIN=1. Pitfall: master's own 1-thread and 16-thread
  decodes differ in the last bits on fields with a separable Z (below 4 threads the Z is one final sweep): compare at
  the same thread count.
- Profiles (16 threads, single runs): warp phase Miranda k8 2.5 ms (master: 2.8 floor 64 / 4.4 floor 1), Nyx baryon
  k8 3.5 (5.1 / 8.1); chunk counters: e.g. Nyx baryon k10 20 warps -> 75 chunks, Miranda k4 9 -> 63 (39 run by other
  threads). Miranda k4 also has one warp with most symbols (the encoder cuts warps on symbols + leaves / 4, and the
  leaves term dominates at low rates): its symbols stay serial.
- splitab1 (idx2Bench, 3 rounds, load 20-25): 1 thread new / master median x0.991 (0.97..1.02); 16 threads median
  x0.992 (0.92..1.10): Nyx / SCALE / baryon low rates 4-8% faster, Hurricane k4-k8 x1.09-1.10 (k8: identical stream
  and no split -> noise). splitdab at load 5-8 (8 alternations): identical streams new / master x0.91..1.00;
  each its own stream (OWN=1) x0.93..0.99 at Hurricane k4/k6, Miranda k4/k6, Nyx k4, baryon k6, SCALE k4.
- sdaball (OWN=1, 16 threads, all 35 points, N=6, load ~5-10): median x0.988 (0.942..1.064); 1 thread x0.94..1.01.
  No warp is split at k >= 16 (old path). Consistent losses only at Miranda k4 (x1.064, best-of x1.013; warp phase
  2.10 -> 2.45 ms) and Hurricane k4 (x1.040; 1.70 -> 2.15 ms). IDX2V7_WARPSTAT: Miranda k4's 7 level-0 warps hold
  no symbols at all (wasted states) and one coarse warp 3.5 Mcycles of serial symbols; Hurricane k4 likewise.
- [x] E. Encoder cut: with fewer symbols than coefficients / 4, the coefficient term is scaled to the symbols' total
  (cost = symbols x C4 + coefs / 4 x S); unchanged (same streams) when symbols >= coefficients / 4. splitid: 0
  failures (master and new streams, 1 / 8 / 16 threads); sizes vs no floor: -0.0..-1.5% more at low rates, -0.1..-0.4%
  at mid rates (Miranda k10-k16, Nyx k10-k12, SCALE k8-k12, baryon k10-k16: fewer empty warps), Hurricane k8 +19 B.
- sdab2 (scaled cut vs master): unusable (marie's load 115-140 over 5-15 min: absolute times 2x). sdab3 (load-gated,
  1-min load < 12 at the start, 9-20 during): scaled vs unscaled cut (both new decoder) median x0.982 (0.93..1.09);
  master vs new x1.000 (0.93..1.10), warp-phase medians mostly lower (Miranda k4 2.0 -> 1.3 ms, SCALE k6 4.65 ->
  2.95, baryon k8 5.9 -> 4.55), a few +0.1..0.4 ms (Hurricane k4, Miranda k10, SCALE k8).
- [x] A3. Chunk work estimate per group (column in column order, brick on the brick path, else a brick of units): a
  skipped brick / column ~1, else 4 per unit + 4 per non-empty unit on the brick path (the whole group is written,
  then interleaved / lifted along Z), 1 per empty unit + 8 per non-empty one elsewhere. (Per unit, a column-order
  column with one non-empty unit was valued 8 + n - 1 while it costs the whole column's write, Z and copy.)
  sdab4 (same streams, v1 = bin/idx2V7Tool-split1 vs v2): median x0.974 (0.89..1.06; the 1.06: Hurricane k8, no
  split, identical code path); splitid (k 4 6 8 12 20): 0 failures.
- RD sweep (splitrd.sh, bench.py's sweep k = 5..32 step 3, 31 fields, 216 points; results/split/rd_off.jsonl vs
  results/fig): PSNR identical everywhere, no point larger; lowest points new / master median 0.965 (Nyx
  baryon_density 13360 -> 4464 B, dark_matter 0.826, temperature 0.873, Hurricane QGRAUP 0.889, SCALE PRES 0.893,
  Miranda 0.94-0.96); BD new vs master median -0.30%, mean -0.78%; BD progressive off vs on: master +2.40% (on
  smaller on 31/31) -> new +1.78% (29/31; v6 was +1.3%), Nyx baryon_density +6.0% -> -6.9%.
- splitab2 (idx2Bench, 5 rounds, rotated, load 10 -> 10): 1 thread new / master decode median x0.996 (0.966..1.024),
  16 threads x0.998 (0.904..1.101). Nyx temperature 16t read x1.03-1.10 in every round (encode too, k16-k20 streams
  identical, no split): re-run alone (results/nyxt.jsonl, 8 alternations, with a copy of master as a control): new
  x0.99 / 1.02 / 1.03 (k8 / 16 / 20), control x1.01 / 1.01 / 1.02: session noise.
- PR #12 opened. GPU: no CUDA code changed and the GPU encoder never had the floor, so GPU-encoded streams and their
  decode are unchanged; only CPU streams decoded on the GPU change. idx2App `--decode --gpu` got IDX2GPU_V7REPS
  (timed repeats, device stream -> device array). splitgput.sh (5 fields x k 4..20, 5 rounds x best of 20, one
  binary decodes master's and the new streams) on the RTX A6000 (GPU 0, build-gpu86; GPU 1 was taken by another
  user's job; results/split/gpudec_a6000.txt): 35 points median x0.995; the 25 changed streams median x0.948, geomean
  x0.914, 14 points faster than x0.95 (SCALE k6 9.58 -> 6.61 ms, Nyx k8 7.65 -> 5.43, baryon k12 6.56 -> 5.32,
  Miranda k6 2.94 -> 2.43). Slower: baryon k8 x1.039 (+0.19 ms, 65 -> 7 warps), baryon k6 x1.019 (+0.08, 65 -> 4),
  SCALE k12 x1.009 (+0.08, same longest warp: placement noise). IDX2GPU_V7STAT (one/sgstat.sh): the GPU decode
  follows KBfs7's longest warp; master's low-rate streams had one coarse warp with most steps (Nyx k8 11240 steps of
  mean 1006, SCALE k6 12520 of 669), the scaled cut balances them (3344, 3382); at baryon k6 / k8 the 4 / 7 warps are
  longer than master's longest (640 vs 456, 2040 vs 1632 steps; ~0.7k clocks per step).
- Same on the RTX 6000 Ada (GPU 1 once free; results/split/gpudec_ada.txt): 35 points median x0.993 (0.620..1.047);
  the 25 changed streams median x0.945, geomean x0.899 (SCALE k6 5.51 -> 3.42 ms, Nyx k8 4.71 -> 3.16, baryon k12
  3.94 -> 3.07); slower only baryon k6 x1.024 (+0.06 ms) and k8 x1.047 (+0.13 ms); SCALE k12 x0.993 here.
  Possible follow-up (not done, costs bytes): a GPU-friendly minimum such as 16 warps once each would hold a few
  thousand symbols (~30 B per extra full warp: ~+0.9% at baryon k8's 31 KB) would shorten those few long warps.

## Summary
Goal: drop v7's 64-warp minimum (6-9 KB of nearly empty rANS warps per stream at low rates) without slowing the
multi-threaded decode, which relied on those warps for balance.
- Decoder (no format change): a large warp's value placement (most of the warp phase at low rates) is cut into
  chunks at column / brick starts, planned before the warp phase from the exponents; the owner decodes the symbols,
  finds the chunks' tail offsets from the leaf bytes and runs the chunks as OpenMP tasks that idle threads take.
  1 thread and high rates (k >= 16 on the test fields) take the old path.
- Encoder: no minimum warp count (one per 32768 symbols); at low rates (fewer symbols than coefficients / 4) the cut
  weighs symbols more (the coefficient term scaled to the symbols' total), so no warp gets most of the symbols.
  Streams are unchanged where symbols >= coefficients / 4 (high rates).
- Correctness: master's and the new decoder decode master's and the new streams to identical bytes at 1, 8 and 16
  threads (5 fields x k 4..20); the GPU decodes the new CPU streams (4..3214 warps) with the CPU's PSNR.
- Sizes (31 fields, 216 RD points, PSNR identical): no point larger; lowest points -3.5% median, Nyx baryon_density
  at 84 dB 13360 -> 4464 B (v6: 4.4 KB); BD vs master -0.30% median; progressive off vs on +2.40% -> +1.78%.
- Speed (idx2Bench, 5 rounds): decode 1 thread x0.996, 16 threads x0.998 median vs master (noise +-5-10% on the
  shared host); decode-only A/Bs on the low-rate points (warp phase, 16 threads): mostly 0.2-1.7 ms shorter
  (Miranda k4 2.0 -> 1.3 ms, SCALE k6 4.65 -> 2.95, baryon k8 5.9 -> 4.55).
- GPU: its code and its own streams are unchanged. CPU streams decoded on the GPU (35 points): RTX 6000 Ada median
  x0.993, the 25 changed streams geomean x0.899 (up to x0.62: the balanced cut shortens KBfs7's longest warp); A6000
  x0.995 / x0.914. Slower only at baryon_density k8 (x1.047 Ada / x1.039 A6000, +0.13 / +0.19 ms) and k6 (x1.024 /
  x1.019) where the 4-7 warps are longer than master's longest.
- Not done: F (help-first chunk scheduling instead of the owner waiting at its taskgroup).
