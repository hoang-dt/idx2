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
  - [-] C10. Bigger coding units with the global transform: 64^3 bricks +20% on SCALE QV, -0.4% on T,
        -0.7% on QMCPack (BD vs 32^3); 128^3 is refused for z = 98. Kept 32^3.
  - [-] C11. QMCPack (SZ3 was 8% better, 5% after D4): B-spline orbitals stacked along z
        (69x69x(115*288)). Fewer levels (4, 6): no change; CDF 5/3 +2.1%; separable z +1.6%. Left as is.
  - [-] C13. Miranda vs tthresh (tthresh needs ~35-40% fewer bits on density at all rates; SPERR is
        behind tthresh there too): the Tucker/HOSVD basis captures the smooth global structure better than
        any wavelet here. Structural, not pursued.
  - [-] C12. Sparse fields (Hurricane QCLOUD 95% exact zeros, CLOUD 88%): SZ3 needs 30-60% fewer bits
        (its cost tracks the nonzero samples only; cloud edges ring through the wavelet). Experiment with
        the binary as is (mask_exp.py): an exact-zero mask (zstd, 0.041 bpv on QCLOUD) re-applied after
        decoding gives +4..+7 dB (~10-20% bits at mid/high rate, a loss at low rate); a push-pull smooth
        fill of the masked samples is much worse (the fill spreads data over the empty 95%). Not enough
        to reach SZ3 here; left as a known limitation (would need a sparse-aware coder).
- [x] D. Side info: Bpc 2/4 only -1..-3%; metadata 1.7-4.6% of the stream; RecOffset 0.375-0.5 ~no effect.
  - [x] D2. Quantizer rounding offset theta=21/64 (from new-codec: theta~0.33): -1.4%.
  - [-] D3. Context-adaptive entropy coding: ideal gain 7-14%, but per-unit AC termination conflicts
        with idx2's small random-access units; SPERR has none either. Not pursued.
  - [x] D4. zstd (level 1) on each whole bit plane chunk, kept only if it saves >= 2% (order-0 entropy
        prefilter skips hopeless chunks); flagged by a leading zero byte, so old files still decode.
        -3..-10% bits (SCALE QV -10.3%, Hurricane TC -2.3..-5.8%, Miranda vx -2.8..-5.5%), decoded
        data unchanged. Flushed chunks are compressed in parallel; the parallel decoder decompresses
        outside the file cache lock. xz/bzip2 gain only 0.1-0.3% more: byte-level redundancy exhausted.
  - [x] D5. Size accounting: bench.py left out the .idx2 metadata file (~0.6 KB S-expression, plus a
        statistics text the decoder ignores); export_csv.py now adds it (idx2_meta_bytes.json).
- [x] E. Speed
  - [x] E0. Removed msync(MS_SYNC) on output unmap (decode 1.12 -> 0.44 s).
  - [x] E1. Row copies, X-lifting vectorized via 8-line transpose, table-driven leaf coding, fast int<->double.
  - [x] E3. Multi-threaded encode (subtree tasks, ordered replay, byte-identical) and v1.1 parallel decode.
  - [x] E2. Fused lifting sweep (bit-identical): no gain (compute bound, not memory bound).
  - [x] E4. Task level K with >= 4*threads bricks (brick-local mode); global mode: parallel bricks per
        level + OpenMP lifting/copies; multi-thread output byte-identical to single-thread.
  - [x] E5. Octree splits the longest axes first: non-cubic subbands get 2x2x2 leaf groups (2x faster coding).
  - [x] E6. Local brick copies for gather/scatter (small gain).
  - [x] E7. f32 working arrays for float32 inputs when the tolerance is >= 2^-15 of the value range:
        lifting kernels templated on the sample type, f32 level arrays (encoder) and windows (decoder).
        1 thread: Hurricane TC enc 0.53 -> 0.40 s, dec 0.52 -> 0.40 s; Nyx temperature enc 1.66 -> 1.26 s,
        dec 1.84 -> 1.40 s; sizes and PSNR unchanged (at 2^-16 the f32 noise cost 0.13 dB, hence 2^-15).
        A sparse sample of the input rules f32 out before the copy (no widening pass). Also fixed the
        metadata parser: (min-max) floats were read through the int member of a union.
  - [x] E8. Memory-side speedups after the final timing run (all bit-identical: same bytes, same decoded data).
        Per-stage profile (IDX2_PROF=1, 1 thread) showed the transform at 30-35% of encode time, the X axis
        costing 2.4x Y or Z (8-line transpose), and the separable axis (1D multi-level, Mallat order) 0.5 s
        on SCALE because lifting and deinterleave were separate passes (Deinterleave copies through a temp).
    - [x] E8a. X lines lifted on their even/odd halves (split, 4 contiguous lifting steps, merge): X cost
          ~= Y cost; transform -19..-33%.
    - [x] E8b. X and Y lifted plane by plane in one parallel region (half the barriers, plane in cache).
    - [x] E8c. Separable axis: lift + deinterleave fused per tile of lines through a buffer in even/odd
          order (one sweep instead of ~3): transform -18..-27% on SCALE/Hurricane.
    - [x] E8d. Transparent huge pages (madvise) on buffers >= 8 MB + MAP_POPULATE on mapped files: copy
          stage 2-3x faster (first-touch faults), low-pass extraction 2.5x, decoder output -40%.
    - [x] E8e. With huge pages, Nyx (1 MiB planes) Z lifting got slower: Z lines one plane apart land in the
          same DRAM bank/cache sets. Z lifting now runs on chunks of whole X rows (32 KB contiguous per
          plane) instead of 256-wide tiles: Nyx transform back below the 4 KB-page number.
    - [ ] Buffering Y/Z tiles through a contiguous even/odd buffer: slower (step-by-step over an L2-sized
          buffer loses to the fused in-place sweep). Rejected.
    - [ ] Dynamic OpenMP schedule alone: no effect on the 16-thread Hurricane anomaly (that one is other
          users' load on the timing cores: a preempted thread stalls every lifting barrier; 8 threads on
          the same 16-core set ran 2-4x faster).
    1 thread, vs the final timing binary: SCALE T enc -24% dec -19%, Nyx enc -18% dec -12%,
    Miranda vx enc -27% dec -17%, Hurricane TC (loose) enc -31% dec -27%.
    Re-timed on idle cores (bench/pick_cores.sh): 1-thread encode +45..58% MB/s, decode +18..47% vs the
    final run. At matched PSNR (speedcmp.py), idx2 1t now beats SZx encode on Miranda, Nyx/SCALE up to
    ~90 dB, and SZ3 encode almost everywhere; still slower than SZx at >= ~105 dB and on Hurricane (small
    field: fixed costs) and than SZ3 decode at >= ~108 dB.
  - [x] E9. Remaining gaps (high precision = coder bound; Hurricane = fixed costs; 16 threads).
    - [ ] E9a. Encoder: weight + gather + quantize + max in one loop. f32 -2..-3% but f64 +3% (the separate
          quantize/max loops vectorized, the fused one does not): net neutral, reverted.
    - [x] E9b. Refinement bits of leaf groups whose leaves are all significant, 8 planes at a time through an
          8x8 bit transpose: decoder -1.5..-3% at high precision (kept, IDX2_REFINE_T); encoder no gain (dropped).
    - [x] E9c. Separable layout trial: 0.05 s at 1 thread (17% of a loose Hurricane encode) but 0.2 s at 16
          threads. Cost proxy now uses a fast log2 (err < 2e-7) and per-brick partial sums costed in parallel,
          summed in a fixed order (thread-count independent). Same decisions on all 31 fields.
    - [x] E9d. The 16-thread slowness was libgomp's spinning wait policy: idle OpenMP threads keep all 16 cores
          busy, so any other process (or idx2's own brick thread pool) on one core preempts a thread the next
          barrier waits for. OMP_WAIT_POLICY=passive: 16 threads enc -14..-68%, dec -13..-54% (Hurricane
          0.31 -> 0.10 s). libgomp reads the policy before main, so idx2App re-executes itself once with it set
          when --threads > 1 and the user has not set a policy. SPERR gains nothing from passive (coarse tasks).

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
- Branch `rd-brick-coder` (master untouched): new default format v1.1. CDF 9/7 lifting over whole levels
  (global transform, bricks are only coding/storage units; region and resolution decoding kept through
  lifting margins), polynomial boundary extension with exact basis norms, per-dataset separable axes,
  octree (SPECK-like) bit-plane coder per brick subband with one exponent each, quantizer rounding offset,
  zstd on stored chunks, f32 transform for float32 data at moderate precision, multi-threaded encode and
  decode (byte-identical output). v1.0 files still decode.
- Final RD (31 SDRBench fields, BD-rate of each codec vs idx2 v1.1, PSNR 40-140 dB, idx2 sizes include
  the metadata file; positive = the codec needs more bits; wins = fields where idx2 v1.1 needs fewer bits):
  | codec | mean BD | idx2 v1.1 wins |
  |---|---|---|
  | idx2 original (master) | +188.5% | 31/31 |
  | SPERR | +17.7% | 27/31 (loses Hurricane TC -4.7%, QVAPOR -4.4%, W -1.3%, SCALE QV -2.5%) |
  | SZ3 | +58.9% | 24/31 (loses sparse Hurricane: QCLOUD -55%, CLOUD -42%, QICE -24%, QRAIN -20%, QGRAUP -4%, PRECIP -1.5%; QMCPack -5%) |
  | tthresh | +120.8% | 23/30 (loses all Miranda fields, -2..-34%) |
  | MGARD | +194.6% | 30/31 (loses QCLOUD -8%) |
  | SZx | +1104.6% | 29/29 |
- Not closed: sparse fields vs SZ3 (C12), Miranda vs tthresh (C13), a few % vs SPERR on 4 fields.
- Speed (final timing: idx2 c1d0d88, SZx, SZ3, SPERR back to back on the least busy cores; MGARD and tthresh from
  the earlier run; 4 fields x 4 settings; compared at equal PSNR by log-linear interpolation of the other
  codec's MB/s, speedcmp.py / dashboard "speed_vs"). Points where idx2 v1.1 is faster:
  | vs | 1t compress | 1t decompress | 16t compress | 16t decompress |
  |---|---|---|---|---|
  | SPERR | 9/9 | 9/9 | 9/9 | 9/9 |
  | tthresh | 12/12 | 12/12 | 12/12 | 12/12 |
  | MGARD | 12/12 | 12/12 | - | - |
  | SZ3 | 11/12 | 9/12 | - | - |
  | SZx | 6/11 | 7/11 | 11/11 | 11/11 |
  1 thread, idx2 still slower than SZx on Hurricane TC (all 3 points; small field) and at ~108 dB on Nyx and
  SCALE (coder bound), and than SZ3 decode at ~108-111 dB. 16 threads: idx2 1-2.5 GB/s compress, 0.5-1.1 GB/s
  decompress; SZx's CLI does not scale with threads, SPERR does (0.14-0.48 GB/s).
- vs the original idx2 (master 0ce4423), timed back to back on one idle core (best of 3, 4 fields x 4 settings,
  results/speed_orig.jsonl on marie): at equal PSNR v1.1 compresses 1.8-3.7x faster and decompresses 1.4-3.1x
  faster (median 2.4x both, 12 points); bits at equal PSNR -59% on average (-34..-90%, 31/31 fields). The
  dashboard section "How idx2 v1.1 differs from the original idx2" lists the method and implementation changes.
- Region decoding with the global transform (bench/roi_study.py, final binary, 1 thread, tol = range*2^-16):
  region output == crop of the full decode bit for bit on Miranda vx, Nyx T, Hurricane TC, SCALE T at 32^3,
  64^3, 128^3 (separable z included); feature_tests.sh all pass. Cost: 32^3 region 0.07-0.19 s vs original
  0.02-0.03 s (margins: 3x3x3 bricks at the finest level, whole coarsest level, whole separable columns);
  128^3 0.15-0.28 s vs 0.08-0.11 s. Bytes read are ~the same as a full decode in both versions with the
  default 4096 bricks per chunk (one chunk per level/subband/plane on these sizes).
- Not closed: separable-layout trial on a smaller crop (64x64) would save ~0.03 s on Hurricane but its cost
  margins move a lot with the crop size (TC 14% -> 1.5%): not safe, kept at 128.
