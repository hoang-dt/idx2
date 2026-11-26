# Progress: idx2 lossy rate-distortion (task `idx2_rd`)

## Goal
Improve idx2's lossy compression ratio / rate-distortion (PSNR vs bits-per-value) **without regressing
encode/decode speed**, measured on SDRBench data (Miranda, Hurricane Isabel, Nyx, SCALE-LETKF, QMCPack)
on a workstation (marie: Threadripper PRO 3975WX, single core pinned, data in page cache).
Targets:
- RD as close as possible to (or better than) **tthresh** (rballester/tthresh @ 2dbad4e).
- RD better than **SZx** (szcompressor/SZx @ 3a0f875) **and faster** than SZx.
- Keep idx2's features: bricks, multi-resolution levels/subbands, bit-plane-progressive chunks.
- Deliverable: a Claude artifact summarizing results.

## Setup (see .claude/skills/idx2-bench)
- Source synced to `marie:/home/scratch.duongh_ent/idx2bench/src` via `bench/sync.sh` (tar over ssh).
- Data: `/home/scratch.duongh_ent/idx2bench/data`, refs built in `/home/scratch.duongh_ent/idx2bench/ext`.
- Harness: `bench/bench.py` (JSONL: bytes, bpv, PSNR, RMSE, max err, enc/dec wall s), `bench/analyze.py`
  (BD-rate), `bench/run_jobs.py` (job pool), `bench/rd_model.py` (idealized whole-volume DWT + entropy model).
- Branch: `rd-brick-coder`.

## Baseline observations (Miranda velocityx, f64 384x384x256)
| codec | bpv | PSNR | enc s | dec s |
|---|---|---|---|---|
| idx2 base tol=2.75e-4 | 1.00 | 90.9 | 0.90 | 0.68 |
| tthresh p=110 | 0.79 | 118.4 | 19.0 | 4.3 |
| SZx eb=4.5e-2 | 3.61 | 53.3 | 0.32 | 0.35 |
- idx2 bit budget at ~1 bpv: bit-plane payload 88%, block exponents 9.5% (16-bit/blk, zstd), brick metadata 2.5%.
- BD-rate vs idx2-base on the 8-field dev set: tthresh -34.7% (but -77% on Miranda, +90% on QCLOUD), SZx +300%.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] A. Understand the gap
  - [x] A1. Idealized model (rd_model.py): with ideal 0th-order entropy a plain 5/3 DWT reaches 50 dB at
        0.016 bpv on Miranda vx vs idx2 0.158 -> the coder was ~10x off at low rate; 9/7 needs ~45% fewer
        bits than 5/3 at high PSNR.
  - [x] A2. Time breakdown (IDX2_PROF): extrapolation 0.36 s (full fwd+inv transform per brick!), copy,
        block coding; decoder msync(MS_SYNC) of the output = 0.6 s.
- [x] B. Coefficient coder (format v1.1, idx2BrickCoder.{h,cpp})
  - [x] B2. Per-(brick,subband) octree set-partitioning bit-plane coder (SPECK-like), 1 exponent per
        brick-subband, bits of plane B -> channel of plane group B (progressive decoding kept), single DFS in
        encoder and decoder, midpoint reconstruction. Huge low-rate win.
  - [x] B1/B3 (subsumed): no zfp transform, sign-magnitude.
  - [-] B4. Adaptive entropy coding: measured ideal gain with good contexts only 7% (13% on sparse
        QCLOUD); not worth the speed now.
  - [x] B5. Leaf-level speedups: first bit of each leaf at plane B = bit B of the magnitude; nibble tables.
- [x] C. Transform
  - [x] C0. 32^3 bricks without the 33rd extrapolated plane; lifting on the valid region (partial bricks).
  - [x] C1. CDF 9/7 (default) and 5/3 (--wavelet). 9/7: -41.5% vs -32% BD-rate (dev set).
  - [x] C3. Polynomial boundary extrapolation inside lifting steps (order 2 for predict and update) +
        exact per-position boundary basis norms in the weights: -20..27% bits on Miranda.
  - [x] C2. More levels: level guess uses the brick-order limit (SCALE 1->5 levels: -47% at low rate).
  - [x] C4. Coarsest level fully decomposed inside each brick.
  - [~] C5. Wavelet packets on low-pass axes of detail subbands (IDX2_PKT=1): -10% at mid/high rate,
        worse at low rate, +60% encode time -> off by default. Could be made adaptive.
  - [~] C6. Brick size 64: -11% (-16% at low rate) vs 32. Kept 32 default (layout granularity), reported both.
  - [x] C7. Global (whole-level) transform, bricks only as coding/storage units; region decode with
        lifting margins (JPEG2000-precinct style). Controlled test: at equal chunk size idx2 beats SPERR
        (32^3: +17.6% vs +162%; 128^3: -16% vs +26%); global transform took Miranda from +37% to +1.6%
        vs SPERR(256^3 chunks).
  - [x] C8. Separable axes (SPERR-like packets): an axis with a much shallower wavelet depth (z in
        Hurricane 100, SCALE 98) is decomposed alone (1D, Mallat order) before the xy hierarchy.
        Interleaved order was worse (scales mixed in octrees); Mallat order: SCALE T +83% -> +6%,
        Hurricane TC +26% -> +13.5% vs SPERR, but sparse QCLOUD worse -> chosen by a cost estimate on
        a central crop. [~] estimator flips to dyadic at low rate; checking if that is right.
  - [-] C9. Minimum lifting length (skip short lines): no effect. Brick shapes 32x32x8..64x64x32 for
        separable data: no gain.
- [x] D. Side info: Bpc 2/4 only -1..-3%; metadata 1.7-4.6% of the stream; RecOffset 0.375-0.5 ~no effect.
  - [x] D2. Quantizer rounding offset theta=21/64 (from new-codec: theta~0.33): -1.4%.
  - [-] D3. Context-adaptive entropy coding: ideal gain 7-14%, but per-unit AC termination conflicts
        with idx2's small random-access units; SPERR has none either. Not pursued.
- [x] E. Speed
  - [x] E0. Removed msync(MS_SYNC) on output unmap (decode 1.12 -> 0.44 s).
  - [x] E1. Row copies, X-lifting vectorized via 8-line transpose, table-driven leaf coding, fast int<->double.
  - [x] E3. Multi-threaded encode (subtree tasks, ordered replay, byte-identical) and v1.1 parallel decode.
  - [x] E2. Fused lifting sweep (bit-identical): no gain (compute bound, not memory bound).
  - [x] E4. Task level K with >= 4*threads bricks (brick-local mode); global mode: parallel bricks per
        level + OpenMP lifting/copies; multi-thread output byte-identical to single-thread.
  - [x] E5. Octree splits the longest axes first: non-cubic subbands get 2x2x2 leaf groups (2x faster coding).
  - [x] E6. Local brick copies for gather/scatter (small gain).
  - [ ] E7. f32 working arrays for f32 inputs when the quantization step allows (halves memory traffic).

## Log
- Baselines (dev set): tthresh/SZx/idx2-base. Gap analysis with rd_model.py.
- v1.1 coder + 5/3: low rate huge win, high rate worse than base (base's zfp transform added decorrelation).
- 9/7: fixed high rate. Boundary effects with 32^3 bricks cost ~25% (128^3 bricks) -> polynomial extension +
  exact boundary norms recovered most of it.
- Auto levels for thin dims. Dev set: v1.1 = -41.5% BD-rate vs base (tthresh -34.7%); vs tthresh +25% mean
  (better on Nyx and QCLOUD, worse on Miranda/SCALE).
- Speed (Miranda vx, ~1 bpv, 1 thread): enc 0.90 -> ~0.40 s, dec 0.68 -> ~0.45 s; 16 threads enc 0.07 s, dec 0.17 s.
  SZx CLI: ~0.41 s / 0.40 s (its OpenMP mode does not scale through the CLI here).
- Full-dataset run (31 fields) launched: tthresh, SZx, idx2-base, v11 (b32), v11-b64.

## Summary (kept up to date)
- New format v1.1 (default) in branch rd-brick-coder: brick-local CDF 9/7 with polynomial boundary
  extension, octree bit-plane coder, auto levels, parallel encode/decode. Old v1.0 files still decode.
- Dev set: -41.5% bits vs original idx2 at equal PSNR; faster encode (2x) and decode; 5-6x with 16 threads.
