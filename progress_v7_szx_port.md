# Port of PR #13 (v7 CPU decoder speedups) onto master after #14-#18

## Goal
Land PR #13's decoder-only speedups for stream v7 (1 thread x1.15..1.33, 16 threads x1.21..1.52 faster whole
decodes on b3f54d4, same streams, same outputs) on today's master (296f0d5: #14-#18, region / resolution parts,
box-clipped value placement, per-call setup caches, warp cache), as a new branch `v7-szx-port` and a new PR that
replaces #13. Constraints:
- No format change: streams byte-identical to master's; whole decodes byte-identical to master's at 1 / 4 / 16 threads.
- Parts unchanged in results (the poisoned stress: CPU parts bit for bit vs the whole decode, 21,600 / 21,600 at reps
  1 / 2 / 3; ASan clean; GPU parts as master's) and not slower (first calls, repeated small parts, slices).
- No behaviour env switches in the library (diagnostics only): #13's IDX2_NO_BIND is not ported.

## Idea tree
- [x] A. Replay #13's 34 commits onto master (cherry-pick one by one, resolve per commit; scratchpad pick.sh).
  - [x] f7bc15a float transform of f64 data converts in level 0's Z: OutZ / scratch for whole decodes only (parts
        keep master's arrays).
  - [x] c028af6 fused scale stages: LiftLevel only (LiftBox / Lift97XYThin keep the unfused calls: defaults).
  - [x] affecf0 leaf bytes W | lead << 5: also ported to master's new readers (UnitRows' two loops, the pair path,
        LeafTailBits8); LeafBits / Lt follow the table.
  - [x] f2aae85 coarse lifting overlap: whole decodes only (`Overlap = !Pp && ...`; parts keep cost order).
  - [x] 93f50e8 streaming stores: whole decodes only (`VStream = !Pp`; the Clip instance keeps plain stores; parts'
        windows are read by FinishPart right after).
  - [x] 026403f invalid-table flags: dropped, master's E32St (#18) does the same and more.
  - [x] 616d4c5 setup: re-done on master's setup (#18): dec_geo with the shared layout (also fixes the per-call loop
        over all units that edb8262 added, a part regression), exps + model tables in one region (model_fill on top of
        the per-thread tables), per-warp state check for whole decodes, SWords range check; no tool env knob.
  - [x] 195f34e pinning: whole decodes only, no IDX2_NO_BIND (OMP_PROC_BIND / OMP_PLACES / GOMP_CPU_AFFINITY still
        turn it off); IDX2V7_TL kept (diagnostic); TlReset only when on (race).
  - [x] 4465ba9 edge rows / z-cut pairs: master's PairRows rows bounded by NZu, UnitRows' NxV.
  - [x] 59b5abd 1-thread single sweep: CMake flags merged (-falign-functions=64 on all v7 sources).
- [x] B. Checks on marie (build port / master / #13 head; then the final tree).
  - [x] B1. Encodes byte-identical to master: 24 + 39 streams. Found #13's encoder bug on odd planes (e98f7c9), fixed.
  - [x] B2. Whole decodes byte-identical to master and to #13 at 1 / 4 / 16 threads (24 + 39 streams, 2D, odd sizes).
  - [x] B3. Parts: poisoned stress full 21600 / 21600 at reps 1 and 3, quick at reps 2; ASan clean; v7part.sh 2D /
        odd 531 same, with gpu 996 same.
  - [x] B4. CUDA build; GPU part stress 480 / 480, equal to master's GPU build.
- [x] C. Timing.
  - [x] C1. Whole decodes (homer): port = #13; vs master 1 thread x0.72..0.88, 16 threads x0.54..0.75 of the time.
  - [x] C2. Parts (homer): 1 thread faster everywhere; 16 threads at parity (+-5% noise, checked with a control).
  - [x] C3. SZx comparison session on marie (one/vs5.sh): decode ahead of SZx at 8 / 11 points at 1 thread (master 6),
        11 / 11 at 16 threads (master 8).
- [ ] D. Follow-ups (only if cheap and measured):
  - [x] D1. LiftBox with c028af6's fused Z scale (ZScale / PreScaled) for parts: kept (81e2f0c; same products,
        stress clean; part of the final tree's 1-thread part times).
  - [ ] D2. Streaming stores / pinning for large parts (eighths, slices: whole-level-sized windows): not tried; a
        part's pinning costs two system calls per thread per call and its windows are read by FinishPart right after.

## Log
- A (2026-12-14). Replayed #13's 34 commits on 296f0d5 one by one; 33 kept (026403f superseded). Conflicts in 11
  commits; the decoder file was syntax-checked locally after each (MinGW g++ 16 `-fsyntax-only -iquote Source/Core`:
  only Windows' aligned_alloc error, which master has too). Semantic merges beyond the text:
  - leaf bytes: master's #18 code that reads them (UnitRows' 16-wide and generic loops, PairRows through Vals8,
    LeafTailBits8, LeafBits via Lt) moved to W | lead << 5 with affecf0; the old format's bit tests grepped away.
  - setup: master's file kept for 616d4c5, then on it: model_fill (ParseModel's Defer; LastModel set before the
    caller's fill, E32 null on a hit), dec_geo built in SharedLayout (dec_layout), the whole decode's exps + tables
    region, per-warp state check (the serial check stays for parts and their sessions), SWords in 16..31.
  - 4465ba9's z-cut pairs: master's PairRows takes its rows from [0, NZu) (InRange over NZu) instead of SB2.
  - TlReset raced between concurrent decodes (unconditional writes to a static log): returns unless IDX2V7_TL.
- B (marie, builds srcport / srcm296 = master / src13 = #13 head, all Release, pbuild.sh):
  - B1 + B2 (pid.sh): 4 fields x 6 tolerances (2^-8, 2^-12, 2^-16, 1e-2, 1e-4, 1e-6): streams of the port and master
    byte-identical; master's streams decoded by port / master / #13 at 1, 4, 16 threads: identical md5 (see Summary).
  - B3 (pst.sh): poisoned quick stress (12 streams x 6 downsamplings x 10 regions x 1 / 16 threads) 1440 / 1440 at
    reps 1, 2 and 3.
  - B3 ASan (exact scratch sizes, no pool) quick stress reps 3, 1 / 4 threads: 864 / 864, no report.
  - B4: CUDA build OK; GPU part stress (8 streams x 0_0_0 / 1_1_1 / 2_2_2 / 12_12_12 x 15 regions): CPU parts 480 /
    480 same, GPU parts 480 ok (max 8.1e-6 of the range) and 480 / 480 equal to master's GPU build (srccl22g).
  - B2 on more fields (pid2.sh: 2D 384 x 384 x 1, nyxodd 301 x 257 x 199, hurodd 489 x 333 x 97, more fields):
    decodes identical everywhere, but **hurodd's streams differed from master's** (all 3 tolerances).
- **Bug in #13 found by the odd field** (B2): bisected on marie (bis.sh, 8 builds of #13's history, the odd field
  encoded at 1e-2 / 1e-4): identical streams through 86e7568, from e98f7c9 (vector tails) on: 151760 vs 151669 bytes,
  max error 28.39 vs 2.431 (1e-2), 27.62 vs 0.0256 (1e-4). Cause: Lift97ZSep's forward passes after the first write
  their low band's row 0 in place (ScaleToV(B, B)); e98f7c9's vector tail recomputes the last vector from the input
  the loop had scaled: lanes scaled twice when a chunk's lane count is not a multiple of 8 (489 x 333 = 162837 lanes
  per plane; the benchmark fields' planes are multiples of 8). Fix (5e93937): ScaleToV / AddToV take the vector tail
  only when Dst and Src are apart, else the scalar loop. Decoding was never affected (the inverse is out of place).
  Note: v7's tolerance is not an L-infinity bound (master's own max error on that field is 2.4x the tolerance).
- Final tree (port + 5e93937 + 81e2f0c = srcfin), marie (fin.sh):
  - the odd field's streams equal master's again (1e-2: 151669 bytes, max error 2.431; 1e-4: 4395434, 0.0256).
  - pidf.sh (4 fields x 6 tolerances): 96 / 96 same (streams and decodes at 1 / 4 / 16 threads vs master and #13).
  - pidf2.sh (2D 384 x 384 x 1, nyxodd, hurodd, Hurricane QCLOUD / W, Nyx baryondensity / velocityx, Miranda
    density / pressure, SCALE QC, s3d CH4, qmcpack 69 x 69 x 33120, cesm3d T; 1e-2 / 1e-4 / 1e-6): 152 same, 0 decode
    differences; the 4 "stream DIFF" are cases both master and the port refuse (s3d 1e-6: more than 32 bit planes
    in a unit; cesm3d 3600 x 1800 x 26: BuildPlan failed), no stream from either. bench/v7part.sh on the 2D / odd
    fields (parts vs the whole decode, 1e-2 / 1e-4 / 1e-6): 531 same, 0 DIFF.
    (pidf2.sh's total 152 counts the refused cases' 3 decodes each as "same" on a stale output: the meaningful counts
    are 35 / 35 streams and 105 / 105 decodes.)
  - GPU (srcfing, CUDA 13.1 sm_89): part stress CPU 480 / 480 same, GPU 480 ok (max 8.09e-6 of the range), 480 / 480
    equal to master's GPU build; bench/v7part.sh gpu (4 fields x 1e-2 / 1e-4 / 1e-6): 996 same, 0 DIFF.
  - Poisoned stress (12 streams x 6 downsamplings x 150 regions x 1 / 16 threads): 21600 / 21600 at reps 1 and at reps
    3 (run in parallel: par.sh), quick at reps 2 1440 / 1440; ASan quick at reps 3 (1 / 4 threads): 864 / 864, no
    report.
- D1 (81e2f0c): LiftBox with ZScale / PreScaled (not for Lift97XYThin boxes). Poisoned quick stress reps 1 and 3:
  1440 / 1440 each.
- C1 (homer, hab3.sh: 6 rounds rotated, best of 5 `dr` each, idlest cores), A master, B #13, C port, medians:

  | field | 1t 2^-8 | 1t 2^-12 | 1t 2^-16 | 16t 2^-8 | 16t 2^-12 | 16t 2^-16 |
  |---|---|---|---|---|---|---|
  | Hurricane | 83.7 / 68.5 / 68.3 (x0.817) | 121.9 / 96.4 / 96.0 (x0.789) | 152.9 / 119.7 / 119.7 (x0.784) | 12.25 / 7.83 / 7.83 (x0.639) | 15.21 / 8.75 / 8.62 (x0.568) | 18.94 / 10.43 / 10.27 (x0.544) |
  | Miranda | 91.7 / 68.7 / 67.1 (x0.733) | 101.3 / 76.7 / 76.5 (x0.755) | 117.2 / 89.1 / 88.8 (x0.757) | 19.45 / 12.77 / 12.66 (x0.645) | 21.70 / 12.61 / 12.23 (x0.575) | 23.26 / 13.69 / 13.21 (x0.577) |
  | Nyx | 270.8 / 197.7 / 194.6 (x0.716) | 395.9 / 303.3 / 302.9 (x0.768) | 610.6 / 485.3 / 488.6 (x0.799) | 35.85 / 26.96 / 26.76 (x0.751) | 50.88 / 34.48 / 34.30 (x0.676) | 67.48 / 44.52 / 44.46 (x0.662) |
  | SCALE | 334.1 / 293.3 / 285.5 (x0.854) | 483.2 / 417.1 / 425.9 (x0.883) | 694.4 / 593.7 / 589.8 (x0.850) | 37.56 / 28.37 / 28.23 (x0.751) | 60.30 / 38.39 / 38.58 (x0.635) | 71.11 / 47.33 / 47.46 (x0.679) |

  (ms, master / #13 / port; x = port / master, per-round medians). The port equals #13 within noise.
- C2 (homer, pab.sh: best of 5 first calls, best of 3 x 10 repeats, 3 sequences, master vs port): 1 thread faster
  everywhere (first calls x0.87..1.0 except Nyx 1e-2 box64 x1.05; repeated x0.85..0.95; sequences x0.87..0.99); 16
  threads mixed within homer's noise (repeated x0.77..1.12, sequences x0.89..1.12): re-measured with 8 alternated
  rounds (pab16.sh, master vs the final build = port + D1 + the tail fix, medians of per-round ratios): sequences
  x0.86..0.98 in all 10 cases; repeated parts x0.82..1.04 except Nyx 1e-2 box16 x1.12 / box64 x1.18 whose minima were
  faster (0.578 vs 0.728, 0.873 vs 0.894 ms). Those two with 16 rounds (pabn.sh): x0.834 / x0.928 (repeated), x1.035 /
  x0.967 (sequences), and master against a copy of itself (pabn_ctl): x1.050 / x1.043, x0.979 / x1.047: noise of
  +-5%, no regression. 1 thread (pab16.sh TH=1, 6 rounds, final): repeated x0.83..0.94, sequences x0.85..0.95.
  First calls (pab.sh best of 5, port): x0.87..1.05, Nyx 1e-2 box64 x1.047 and Miranda box16 x1.021 slower; with 15
  alternated fresh processes (first.sh, final): Nyx 1e-2 box64 x0.967, Miranda box16 x0.979, Nyx 1e-4 box16 x0.979,
  Hurricane box16 x0.955 (per-pair medians): no regression.

- C3 (marie, one/vs5.sh 03:10-03:21, load 4.5-6, every program bound OMP_PROC_BIND=close: the port's own pinning is
  off then, 3 rounds, best of 3 reps): decode vs SZx at idx2's PSNR, master (v7m) vs the final tree (v7):

#### Decode, 1 thread (MB/s of raw data, marie, every program bound)

| field | tol | SZx | master | branch | branch / master | master / SZx | **branch / SZx** |
|---|---|---|---|---|---|---|---|
| Hurricane TC | 2^-8 | 1,255 | 1,173 | 1,453 | x1.24 | x0.93 | **x1.16** |
| Hurricane TC | 2^-12 | 1,062 | 806 | 1,035 | x1.28 | x0.76 | **x0.97** (behind) |
| Hurricane TC | 2^-16 | 878 | 637 | 828 | x1.30 | x0.73 | **x0.94** (behind) |
| Miranda velocityx | 2^-8 | 1,962 | 3,334 | 4,410 | x1.32 | x1.70 | **x2.25** |
| Miranda velocityx | 2^-12 | 1,721 | 2,943 | 3,875 | x1.32 | x1.71 | **x2.25** |
| Miranda velocityx | 2^-16 | (no point) | 2,538 | 3,317 | x1.31 | | |
| Nyx temperature | 2^-8 | 1,333 | 2,046 | 2,732 | x1.34 | x1.53 | **x2.05** |
| Nyx temperature | 2^-12 | 1,131 | 1,392 | 1,757 | x1.26 | x1.23 | **x1.55** |
| Nyx temperature | 2^-16 | 1,005 | 884 | 1,102 | x1.25 | x0.88 | **x1.10** |
| SCALE T | 2^-8 | 1,101 | 1,683 | 1,969 | x1.17 | x1.53 | **x1.79** |
| SCALE T | 2^-12 | 1,006 | 1,120 | 1,319 | x1.18 | x1.11 | **x1.31** |
| SCALE T | 2^-16 | 953 | 776 | 935 | x1.20 | x0.81 | **x0.98** (behind) |

branch / master: median x1.27, min x1.17, max x1.34
(encode, same session: branch / master x0.98..x1.03)

#### Decode, 16 threads (MB/s of raw data, marie, every program bound)

| field | tol | SZx | master | branch | branch / master | master / SZx | **branch / SZx** |
|---|---|---|---|---|---|---|---|
| Hurricane TC | 2^-8 | 8,093 | 8,783 | 11,631 | x1.32 | x1.09 | **x1.44** |
| Hurricane TC | 2^-12 | 7,485 | 8,558 | 9,834 | x1.15 | x1.14 | **x1.31** |
| Hurricane TC | 2^-16 | 6,539 | 7,398 | 9,012 | x1.22 | x1.13 | **x1.38** |
| Miranda velocityx | 2^-8 | 11,729 | 16,610 | 20,434 | x1.23 | x1.42 | **x1.74** |
| Miranda velocityx | 2^-12 | 11,780 | 15,328 | 21,146 | x1.38 | x1.30 | **x1.80** |
| Miranda velocityx | 2^-16 | (no point) | 14,264 | 20,698 | x1.45 | | |
| Nyx temperature | 2^-8 | 14,846 | 18,824 | 20,413 | x1.08 | x1.27 | **x1.37** |
| Nyx temperature | 2^-12 | 12,978 | 13,345 | 15,725 | x1.18 | x1.03 | **x1.21** |
| Nyx temperature | 2^-16 | 11,563 | 9,131 | 12,279 | x1.34 | x0.79 | **x1.06** |
| SCALE T | 2^-8 | 12,197 | 17,257 | 20,003 | x1.16 | x1.41 | **x1.64** |
| SCALE T | 2^-12 | 12,112 | 10,910 | 14,794 | x1.36 | x0.90 | **x1.22** |
| SCALE T | 2^-16 | 11,609 | 8,826 | 11,887 | x1.35 | x0.76 | **x1.02** |

branch / master: median x1.28, min x1.08, max x1.45
(encode, same session: branch / master x0.86..x1.06)

  Encode in that session x0.86..x1.06 at 16 threads (Hurricane 2^-12 / 2^-16 x0.86 / x0.87): re-measured on homer with
  8 alternated rounds (encab.sh): Hurricane 2^-8 / 2^-12 / 2^-16 x0.963 / x0.949 / x0.887, Nyx 2^-12 x0.980, SCALE
  2^-12 x1.029 (16 threads), Hurricane 2^-12 x1.000 (1 thread): the encoder is unchanged (session noise).

## Summary
- #13's 34 commits replayed onto master 296f0d5 (33 kept; 026403f superseded by #18's per-thread model tables), with
  11 conflicting commits redone on master's code: the leaf-byte format in #18's clipped value readers; #13's setup
  work rebuilt on #18's (per-unit geometry kept with the shared layout, which also avoids a per-call loop over all
  units for parts; exponents + model tables in one region; per-warp state checks); the whole-decode-only paths
  (coarse lifting during the warps, streaming stores, OutZ, the 1-thread single sweep, pinning) kept off for parts;
  pinning without #13's IDX2_NO_BIND.
- A bug in #13 found and fixed (5e93937): e98f7c9's vector tails double-scaled lanes of the forward separable Z sweep's
  in-place row on planes whose size is not a multiple of 8, so the encoder's streams differed from master's on such
  fields (489 x 333 x 97: max error 28.4 instead of 2.43). Bisected over #13's history; the benchmark fields never hit
  it. Odd fields are now in the identity checks (skill idx2-v7, pitfalls).
- New: LiftBox applies the Z scale in the XY lifting's last writes (81e2f0c), as #13 does for whole levels.
- Checks (final tree): streams and whole decodes byte-identical to master's (and decodes to #13's) on 4 fields x 6
  tolerances and 13 more fields incl. 2D and odd sizes at 1 / 4 / 16 threads; parts: poisoned stress 21600 / 21600 at
  reps 1 and 3, ASan clean, v7part.sh 531 + 996 same; GPU parts equal to master's GPU build.
- Speed vs master: whole decodes 1 thread x1.13..1.40 (homer) / x1.17..1.34 (marie), 16 threads x1.33..1.84 (homer,
  pinned) / x1.08..1.45 (marie, OMP_PROC_BIND=close); vs SZx ahead at 8 / 11 (1 thread) and 11 / 11 (16 threads)
  points. Parts: 1 thread faster in every case (0.83..0.99 of the time), 16 threads at parity; encode unchanged.
- Not done: D2 (streaming stores / pinning for large parts).
