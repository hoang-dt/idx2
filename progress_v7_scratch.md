# v7: aligned lifting scratch

## Goal

Put the v7 CPU lifting's remaining scratch buffers on aligned blocks, as PR #20 did for Lift97XY's even / odd row
scratch (`row_scratch EO`: up to 2% of a 1-thread whole decode, depending on where the heap put a std::vector). Bits
must not change (streams and decodes byte-identical to master 321db34); no speed regression; ideally less run-to-run /
build-to-build variance and a gain where a buffer used to sit on a split-line offset.

Buffers (master 321db34):
- Pipe's `Buf` (LE / RE: the extrapolated rows left / right of a line), `std::vector<Real>` per instantiation and thread,
  RE = LE + Na (Na = 500 floats on Hurricane's Y lifting: RE 16 mod 64 whatever LE is).
- PipeInvSeg's `Buf` (the same, the 1-thread XY + Z single sweep).
- Lift97ZSep's `Buf` (T / B: the separable Z sweep's working rows, 2 x NZ x Chunk lanes, ~256 KB on Hurricane level 0:
  above glibc's mmap threshold = 16 mod 4096 when mmapped, any 16-byte offset when it comes from an arena). Used by
  the 1-thread final Z sweep, encodes (forward), LiftBox (parts) and the column path (16 threads, ColLanes 256).
- Lift97XYThin's `TB` (an x-slice box's plane transposed, rows NY apart: 500 floats on Hurricane = 2000 B, rows at
  every 16-byte offset whatever the base).
- The decoder's column buffer `dec_ws::ColBuf` (a column of bricks whose Z is lifted in place by Lift97ZSep, rows CPl =
  1024 floats apart: all rows at the vector's offset mod 64).

## Idea tree

1. [x] Aligned blocks (row_scratch) and 64-byte row strides (RowLanes) for all five; arithmetic per lane unchanged
   (srcal1). Bits identical; 1 thread 1-2% slower on SCALE / Hurricane 2^-8 / 2^-12: gcc's inlining, see 1d.
   1a. [x] Checks (marie, run12): streams and decodes identical to master; part stress, ASan, v7part, big windows.
   1b. [x] Timing (homer, hrun17): 16 threads and parts unchanged; 1 thread see above.
   1c. [x] Where each buffer sat in master (srctl9d, IDX2V7_DIAG_AL): Lift97ZSep's buffer at 48 mod 64 on SCALE /
       Hurricane 2^-16 at 1 thread, 32 or 0 elsewhere; at 16 threads every offset across the threads.
   1d. [x] What each buffer's offset costs (one binary, IDX2V7_DIAG_ZOFF / POFF): only Lift97ZSep's, only at 1 thread
       (+0.3..2.3% at 16 / 48 mod 64); the 4 KB position nothing; Pipe's LE / RE nothing.
   1e. [x] Without the Pipe / PipeInvSeg change (srcal3): equal to master where its buffer was well placed, x0.987..0.989
       where it was not (SCALE / Hurricane 2^-16). Final tree srcal5 = srcal3 + comments.
   1f. [x] Final checks (run13) and timing (hrun18) of srcal5: all identical / same, timing as in the summary.
2. [-] Other scratch that 256-bit loops touch (dec_ws::BrickBuf of the value placement): not taken; 1d found only the
   Z sweep's working rows mattering, nothing points at BrickBuf.

## Log

- srcal1 (Z:/idx2bench/v7tiled/srcal1.tgz; row_scratch moved before Pipe, RowLanes; Pipe / PipeInvSeg LE, RE on a block
  with RE at LE + RowLanes(Na); Lift97ZSep's T / B rows NaS = RowLanes(Na) apart; Lift97XYThin's T rows RowLanes(NY)
  apart (PlaneToT takes the stride); ColBuf's CB rounded up to 64 bytes, the vector 32 floats longer).
  - run12 (marie) sid.sh vs srctl9: streams 76 / 76 identical (16 threads; 1- and 4-thread encodes at 1e-4), decodes
    200 / 200 identical (1, 2, 4, 16 threads; 13 fields incl. the edge fields, qmcpack, s3d).
  - ASan (exact-size row_scratch too) whole encode / decode: nyxodd, hurodd, Hurricane, qmcpack clean and identical;
    m2d-s aborted in EncodeUnit (a 256-bit load 4 bytes past a level array). master's ASan build (srctl9a) aborts at
    the same place: the scratch pool's 64 bytes of slack ("vector loads read past the end") cover it; the ASan copy
    allocated exact sizes. asanb.sh (pool slack kept, posix_memalign(Bytes + 64)): m2d-s 1e-2 / 1e-4 / 1e-6, 1 and 4
    threads clean and identical.
  - hrun17 (homer) master's offsets (srctl9d, IDX2V7_DIAG_AL=1): 1 thread, zsep (Lift97ZSep's Buf) @32 / @0 / @48 mod
    64 on Hurricane 2^-8 / -12 / -16, @32 / @32 / @48 on SCALE; Pipe's LE @0..48 by instance; the X lifting's eo @0
    (PR #20). 16 threads: zsep and colbuf at all four 16-byte offsets across the threads.
  - Whole decodes master vs srcal1 (8 rounds): 16 threads x0.991..1.007 (no gain where half the threads' zsep / colbuf
    used to split lines: the 16-thread decode is not bound there); 1 thread x0.992..1.008 except SCALE 2^-8 x1.022,
    2^-12 x1.017, Hurricane 2^-8 x1.014 (all three had zsep at a non-splitting offset in master).
  - hperf17 (perf, SCALE 2^-8 / 2^-12 1 thread): not the buffers: gcc inlined ScaleToV into Lift97ZSep's arrival
    lambda (0x177 -> 0x3af bytes) and left Pipe<Lift97ZSep> out of line; ScaleToV 7.4% -> 2.5% of the samples,
    Lift97ZSep's symbols 10.0% -> 15.9% (sum +1 point). The kernels' addresses moved too (Lift97XY 256 -> 3648 mod 4096).
  - srcal2 = srcal1 + ScaleToV `noinline`: its callers back to small lambdas (0xe2); Lift97ZSep itself 0x35a3 ->
    0x3b77 (Pipe inlined differently). hab18: master vs srcal2 SCALE 2^-8 / -12 / -16 x1.014 / 1.009 / 0.992,
    Hurricane x1.013 / 1.007 / 1.003, Nyx / Miranda x0.999 / 0.996; srcal1 vs srcal2 x0.995..1.001: the noinline
    changed nothing (the perf shares moved, not the time).
  - Parts (hrun17 tpab3, master vs srcal1, the same streams): all shapes x0.97..1.04 first calls (x-slices too), no
    change. Encodes: 16 threads noisy (x0.94..1.02), 1 thread x0.981..1.011.
  - One binary (srcal1o: srcal1 + IDX2V7_DIAG_ZOFF / POFF byte offsets into the blocks, idx2V7Lift_offS.cpp; zoff.sh,
    zoff2.sh): offsets 0 / 32 / 64 / 512 .. 3104 (all multiples of 32): no difference (SCALE 2^-8 290.6 .. 292.5,
    master 286.1; Hurricane 2^-8 69.7 .. 70.1, master 68.8): the 4 KB position does not matter, srcal1's 1-thread gap
    to master is code. Offsets 16 / 48 (256-bit accesses split lines) cost at 1 thread: SCALE 2^-8 +1.8..2.0%, 2^-16
    +1.2..1.5%, Hurricane 2^-8 +2.3%, 2^-16 +0.3..0.9%; 16 threads nothing (SCALE 2^-8, Hurricane 2^-8); Nyx / Miranda
    nothing (no separable Z). Pipe's LE / RE at 16 / 48: nothing anywhere. So only Lift97ZSep's buffer matters, at 1
    thread, and master had it at 48 on SCALE / Hurricane 2^-16.
  - srcal3 = srcal1 without the Pipe / PipeInvSeg change (the change that moved Pipe<Lift97ZSep> out of line), noinline
    undone: Lift97ZSep 0x35a3 -> 0x36e2, no other hot symbol changed. srcal4 = master + only Lift97ZSep's base rounded
    up to 64 bytes inside its vector (stride Na unchanged): Lift97ZSep 0x35a3 -> 0x36ca only. hab19 (8 rounds) vs
    master: srcal3 SCALE 2^-8 / -12 / -16 x1.000 / 0.998 / 0.989, Hurricane x0.998 / 1.002 / 0.987, Nyx 2^-8 x0.995,
    16 threads x0.992..0.997; srcal4 x1.002 / 1.001 / 0.992, x0.999 / 1.002 / 0.990, Nyx x1.004, 16 threads
    x0.994..0.995. Both gain where master's buffer sat at 48 (2^-16) and match it elsewhere: the Pipe change was srcal1's
    1-1.4% loss. srcal3 kept (the Thin plane and ColBuf aligned too, cost nothing).
  - srcal5 = srcal3 + comments (row_scratch: the ZSep numbers, why Pipe's LE / RE stay a vector): the final tree.
    run13 (marie) checks; hrun18 (homer) timing (binary srcal5t: the same tarball, built apart so the timing did not wait
    for run13's builds).
  - run12's remaining srcal1 checks: poisoned stress 21600 / 21600 (reps 1 / 3), 1440 quick, ASan 864: all same;
    v7part gpuenc 664, cpu 996, edge 531 same.
  - hrun18 srcal5t vs master, whole decodes (8 rounds): 1 thread x0.988..1.002 (SCALE 2^-16 x0.988, Hurricane 2^-16
    x0.993, Nyx 2^-8 x0.991, the rest x0.993..1.002); 16 threads x0.981..1.012 (Miranda 2^-8 x1.012, Miranda runs no
    changed code). Encodes 1 thread x0.980..1.004 (SCALE 2^-12 x0.980); 16 threads x0.977..1.050 with quartiles
    +-5..13% (SCALE 2^-16 x1.050, q1 1.009). Parts (box64 / x-slice / z-slice, 8 field-tolerances): first calls
    x0.97..1.01, repeated / sequences x0.90..1.07 (noise, both ways).
  - encab24 (24 rounds, 16-thread encodes): SCALE 2^-16 x0.985, 2^-12 x1.008, Hurricane 2^-12 x1.089 (q1 0.961, q3
    1.280), 2^-16 x1.005, Nyx x1.000: noise. zoffenc (one binary, ZOFF 0 / 16 / 32 / 48, 16 rounds, 16-thread encodes):
    medians within each other's quartiles in no order (SCALE 2^-16 128.7 .. 131.1, Hurricane 2^-12 27.7 .. 30.6, SCALE
    2^-12 101.0 .. 103.0): the buffer's offset does not matter for 16-thread encodes.
  - run13 (marie, srcal5 = the committed tree): builds exit 0 (CPU, poisoned, ASan with exact-size row_scratch and the
    pool's slack, CUDA sm_89); sid.sh streams 76 / 76 and decodes 200 / 200 identical to master, ASan whole (m2d-s,
    nyxodd, hurodd, Hurricane, qmcpack; 1 and 4 threads) clean and identical; poisoned stress 21600 / 21600 / 1440, ASan
    stress 864; v7part gpuenc 664, cpu 996, edge 531; big windows 2304: all same, 0 DIFF.

## Summary

Of the five remaining lifting scratch buffers, only one's alignment matters: Lift97ZSep's working rows (T / B, the
separable Z sweep of SCALE / Hurricane-like fields, decodes and encodes). At 16 or 48 mod 64 its 256-bit accesses split
cache lines and a 1-thread whole decode is 0.3-2.3% slower (one binary, offsets from the environment); the 4 KB
position does not matter; nothing at 16 threads. master had it at 48 on SCALE / Hurricane 2^-16 (1 thread), 32 or 0
elsewhere; where it lands depends on the heap layout, i.e. on the stream. Pipe's / PipeInvSeg's edge rows (LE / RE)
did not matter at any offset; Lift97XYThin's plane (x-slice parts) and the decoder's column buffer (16-thread column
path) showed nothing measurable either way.

Final tree (srcal5): Lift97ZSep's T / B and Lift97XYThin's T on row_scratch blocks with 64-byte row strides
(RowLanes), ColBuf rounded up to 64 bytes in its vector; Pipe / PipeInvSeg unchanged. Moving Pipe's LE / RE onto
row_scratch too (srcal1) made gcc leave Pipe<Lift97ZSep> out of line and cost 1-1.4% at 1 thread on SCALE / Hurricane
2^-8 / 2^-12 (code, not data: slower at every offset); without it (srcal3 / srcal5) the build equals master wherever
master's buffer was well placed. Results vs master: 1-thread whole decodes x0.988..1.002 (SCALE 2^-16 x0.988,
Hurricane 2^-16 x0.993), 16 threads x0.981..1.012 (noise), 1-thread encodes x0.980..1.004, 16-thread encodes noise
(one-binary check: offset-insensitive), parts unchanged. Bits: streams and decodes identical to master (sid.sh), part
stress, ASan with exact-size scratch (pool slack kept), v7part, big windows (run12 on srcal1, run13 on srcal5).
