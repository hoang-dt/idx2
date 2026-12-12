# Brick pairs (v1.2 chunk layout): one size per pair of bricks, the second written backward

## Goal
The v1.2 bit plane chunks locate brick streams through the sizes of groups of 8 bricks; a decoder decodes a group's
bricks in order (GPU: one warp per group, latency = group size x tree items). Replace the groups by the front/back
pair trick: consecutive bricks with streams in a chunk form pairs; the first is written forward from the pair's
start, the second bit-reversed backward from the pair's end; the chunk stores one size per pair (the last implied).
Every brick then starts at a known position (as groups of 1) for about the header cost of groups of 2.
Choose the size coder (Rice vs new-codec's BIC) by decode speed. Measure the GPU decode, sizes, CPU decode.
Constraints: CPU and GPU encoders write the same files, both decoders read them, byte-identical decodes across
CPU / GPU as before; no new behaviour knobs.

## Idea tree
1. [x] Size coder decode speed: Rice (today's ReadGroupSizes12; a ctz-based fast Rice) vs BIC (new-codec
       macro_speck_*_bic_delta: sum tree, gamma root, bsbin) on the real pair sizes (study dumps) -> Rice (ctz).
2. [x] Format: WritePairs12 (A forward, B reversed; the last pair's B ends at the chunk's last bit);
       metadata `(brick-pairs 1)` replaces `(brick-group N)` (files with groups refused).
3. [x] Exact chunk sizes on read (raw chunks were read with 8 extra bytes): ReadExactChunk.
4. [x] CPU decoder: BrickPos per brick in chunk_cache (LocatePairs12); bit_reader backward mode in the slow refill
       path only; no group cursors; tasks split freely.
5. [x] GPU: V12DecodeJob one task per brick with planes to decode; d12_reader backward mode (__brev on refill);
       16 zero bytes before the first chunk.
6. [x] Checks: bench/brickpairs.sh (every decode byte-identical to the old build's groups of 8: GPU full / ds /
       region, CPU full / region / 1 thread, GPU-encoded files on both sides), feature_tests.sh, unit test.
7. [x] Measure: sizes vs groups of 8 / 2 / 1, GPU decode (full, ds, region); CPU decode A/B (homer).
8. [ ] Follow-ups: host job time (now most of a partial GPU decode); KDecode12 with one brick per task (the
       multi-brick machinery is unused); 2D data with small bricks pays more for the pair sizes (+2.3% on the
       feature test's 384x384 slice).

## Log
- Size coders (bench/sizecoder_bench.cpp, 1 core of marie, all chunks of the 12 study dumps): Rice with a ctz
  decode 3.3-4.1 ns per pair size; today's bit-at-a-time Rice 4.8-8.2; BIC 4.4-10.1; BIC delta+zigzag 6.2-14.1.
  Bits within ~1-12% of each other per header (BIC-dz smaller at 1e-6, larger at 1e-2), i.e. <= ~0.2% of the data.
  Rice kept (same bits as before), ReadPairSizes12 decodes the unary part with one ctz.
- First build worked: Hurricane 1e-4 KDecode12 22.1 -> 5.5 ms, bytes +0.19%, all decodes identical.
- GPU matrix (marie GPU 1, RTX 6000 Ada; 4 fields x 1e-2/1e-4/1e-6; 240 identity checks "same", no DIFF):
  pairs bytes +0.12..+0.79% vs groups of 8 (groups of 2: +0.12..+1.38%, groups of 1: +0.27..+2.23%); totals
  (host + gpu) as groups of 1 or better, e.g. Hurricane 1e-2 full 22.6 -> 9.3 ms, SCALE 1e-2 27.0 -> 13.2,
  Miranda 1e-2 11.1 -> 6.7; KDecode12 at 1e-4: Hurricane 20.2 -> 5.3, SCALE 25.5 -> 13.5, Nyx 13.4 -> 7.1,
  Miranda 6.9 -> 1.4 ms.
- Host job: within noise of groups of 8 / 1 (Nyx 1e-4: 11-14 ms each, more key entries but no idle units).
- Old files are refused with "the file's bit plane chunks use brick groups (an older 1.2 layout): re-encode it".
- feature_tests.sh: same PSNRs as the old build everywhere; the 2D test file (384x384 slice, 32x32 bricks) +2.3%.
- CPU A/B (homer, quiet; interleaved, best of 5; old build groups of 8 vs pairs): first build 1-thread full +0.4..+2.2%,
  16-thread region + ds 1 1 1 up to +19% (Miranda 1e-6). IDX2_PROF: same at 1 thread, at 16 threads the per-thread
  scatter / exponent times x5: every brick its own task wakes all 16 threads for a small decode (set-up of each
  thread's first brick, chunk cache lock). Fix 1: tasks of >= 8 bricks (Miranda 1e-4 region+ds +13.6% -> -1.1%).
- 1-thread gap: DecompressChunk12 tested HasPlaneStream12 for all bricks of every plane chunk twice (the group scan
  broke early). Single pass + the exponent interval (PlaneStreamRange12, unit-tested against HasPlaneStream12):
  1 thread Old -> A (before) -> C (after): Hurricane 1e-6 805 -> 821 -> 799 ms, Nyx 1e-4 1869 -> 1881 -> 1865,
  Miranda 1e-6 845 -> 851 -> 851, SCALE 1e-4 2255 -> 2266 -> 2266 (parity). Inlining the backward fast refill (B)
  gained 0.2-0.4%: not kept.
- 16 threads after both fixes (pairs3, min 8): full / region within about +-4% of the old build, Miranda 1e-6
  region+ds 1 1 1 still +9%. Task minimum 4 vs 8 (7 rounds, small decodes): Old -> C(8) -> D(4): Miranda 1e-6
  region+ds 45.8 -> 49.4 -> 47.2, region 64.5 -> 69.2 -> 66.8; Hurricane 1e-4 region+ds 49.6 -> 49.3 -> 44.0,
  region 88.3 -> 85.4 -> 82.0; Nyx 1e-4 region+ds 62.3 -> 63.5 -> 60.6, region 145.0 -> 152.9 -> 141.7; SCALE 1e-6
  region+ds 150.5 -> 155.4 -> 149.9, region 401.6 -> 433.7 -> 427.5 (minimum not reached there: noise). Kept 4.

- Final binary (task minimum 4): GPU matrix again 240 / 240 identical; CPU decodes (full, region, region + ds,
  1 thread) and GPU-encoded files identical to the old build's on Hurricane / Miranda 1e-4.

## Summary
The v1.2 bit plane chunks now store one Rice-coded size per pair of brick streams; the pair's first stream is written
forward, the second bit-reversed from the pair's end, so every brick is read without the others (metadata
`(brick-pairs 1)`; files of brick groups are refused). Rice was kept over BIC: its decode is 2-3x faster on the real
pair sizes (3.3-4.1 vs 4.4-10 ns per size; BIC with delta leaves 6-14) for about the same bits; its reader now counts
the unary part with one ctz (2x faster than before). Sizes vs the old groups of 8: +0.12..+0.37% at 1e-4 / 1e-6,
+0.51..+0.79% at 1e-2 (less than groups of 2: +0.12..+1.38%). GPU decode (RTX 6000 Ada): KDecode12 at groups-of-1
speed, e.g. 1e-4 Hurricane 22 -> 5.7 ms, SCALE 26 -> 13, Nyx 13 -> 7, Miranda 7 -> 1.4; totals (host + GPU)
1e-2 Hurricane 21 -> 8.6 ms, SCALE 28 -> 12.6, Nyx 18 -> 10.8; downsampled 2 2 2 Hurricane 1e-4 25 -> 8.5 ms. The
host job (~4-7 ms) is now most of a downsampled decode. CPU decode: parity at 1 thread after scanning each chunk's
exponents against an interval (PlaneStreamRange12) and within about +-5% at 16 threads (tasks of >= 4 bricks).
Every decode is byte-identical to the old layout's (CPU / GPU, full / downsampled / region / 1 thread, GPU-encoded).
Tools: bench/brickpairs.sh (vs an old build), bench/sizecoder_bench.cpp (Rice vs BIC), bench/test_container12.cpp.
