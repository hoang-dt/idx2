# v7 units in v1.2's brick order (branch v7-tiled, from PR #19's head f8e539f)

## Goal
Stream v7 orders the bricks of each level the way v1.2 does (the user: v7 and v1.2 share the design as much as
possible, only the low-level compression scheme differs). Shared code, not a copy: v7's plan is built from a v1.2
idx2_file (BuildPlanB -> Finalize), so it keeps v1.2's per-level brick order strings (BricksOrderStr) and v7 numbers its
bricks with v1.2's GetLinearBrick. One variant: a new header flag; streams of the old order are refused with
"re-encode". No regression vs the base (PR #19's head) after the optimization: whole decode / encode on the CPU (1 and
16 threads, homer) and the GPU (marie), parts (first call / repeated / sequences, 1 and 16 threads, every shape
including y / z slices and central boxes), stream sizes. Decoded samples identical to the base's.

## Idea tree
1. [x] Implement: host_plan.BrickOrder (v1.2's BricksOrderStr per level), idx2::GetLinearBrick(Order, Len, Brick3)
   shared by v1.2 and v7; BuildLayout numbers a level's bricks by it (bucket fill over 2^Len slots, no sort); column
   order (separable Z, XY levels): v1.2's bits without the z ones (which v1.2 puts first) order the columns, a column's
   bricks along z stay together (the 16-thread decoder lifts a column's Z in cache); Flags 15 (+ 8), Flags 7 refused.
2. [x] Verify: decodes equal the base's (CPU 1 / 4 / 16 threads, the 4 fields x 3 tolerances, odd / 2D / qmcpack,
   GPU encode and decode, CPU <-> GPU), v1.2 files byte-identical (GetLinearBrick refactor), parts stress (poisoned,
   ASan, reps 1-3), bench/v7part.sh gpu.
3. [x] Measure vs base: sizes, whole decode / encode 1 / 16 threads (homer, alternated), parts (pab-style + y-slices
   and central boxes: first / repeated / sequences, 1 / 16 threads), GPU whole and parts (marie).
4. [ ] Remove regressions:
   4a. [x] Whole decode locality: v1.2's lowest bit is z (consecutive bricks are z neighbours, not x neighbours: new 4 KB
       pages per brick on the level arrays; the old 3D column order cost -11% at 1 thread for that reason). If slower:
       place a warp's bricks in x-major order (each brick's first tail bit from the leaf bytes, LeafTailBits8), or
       huge pages for the arrays the warps write.
   4b. [x] Parts: warps straddling tile boundaries: cut warps at aligned blocks of the order (encoder only, within a
       balance tolerance): a box touches fewer warps.
   4c. [x] Central boxes / z-slices (the simulator: +7..+22% / +4..+20% at today's warp sizes): whatever 4b leaves.
   4d. [x] GPU encoder / decoder gathers in the new order.
   4e. [x] The cost per touched warp that is not symbol decoding (a part touches more warps now): a cache hit copied
       the warp's whole leaf bytes, every call counted the tail bits of all its units -> read the cached leaf bytes in
       place, cache the units' first tail bits, count only up to the last unit in the window.
   4f. [x] The 1-thread whole-decode difference on SCALE / Hurricane 2^-8 that the new code shows with the old order
       too (code / heap placement): perf by symbol, alignment. -> code placement of the unchanged lifting kernels.
   4g. [x] GPU: KBfs7 lasts as long as the longest warp -> per level min-max warp cuts (srctl5).
   4h. [x] 1 thread, parts: a warp's window bricks in x-fastest order (srctl6): no gain (srctl7b): removed.
   4i. [x] Hurricane 1e-2 z-slices +5% with the same warps: shared partial lines re-read from memory with plain stores
       -> streaming stores for a part's level windows of 32 MB or more (srctl7): x1.00, big windows x0.78 .. x0.97.
   4j. [x] Nyx 2^-8 1 thread +1.7% / SCALE 2^-8 +1.0% from the order alone (one binary): Lift97XY's E / O row scratch
       (a thread_local vector placed by the heap, which the stream's sizes move) -> a 4 KB-aligned block (srctl9).
   4c'. [x] Smaller warps for the first-call y / z-slice and centred parts: bytes vs speed, the user's decision ->
       not taken (2026-12-14: keep today's warp size, accept the slice and small-box slowdowns of the tiled order).

## Log
- 1 done (srctl): host_plan.BrickOrder, idx2::GetLinearBrick(Order, Len, B3) (the idx2_file version calls it),
  V12BrickOrder in BuildLayout, StreamFlags 15 + StreamRefusal / StreamError (idx2App, idx2V7Tool, the GPU codec).
- 2 (marie): v1.2 files byte-identical to the base's (4 fields; decodes too). v7: 150 / 150 decodes equal to the
  base's (50 streams: 4 fields x 6 tolerances, odd / 2D, more fields of the data sets, s3d, qmcpack; 1 / 4 / 16
  threads), every base stream refused with the re-encode message, encodes at 1 thread = 16 threads; sizes -0.23 ..
  +0.15% (exponent segments and warp cuts move). Full poisoned part stress reps 1: 21600 / 21600 (the base's whole
  decodes as references: decoded samples do not depend on the order).
- 3 (homer, srctl vs srcfin, each on its own streams):
  - whole decodes (6 rounds): 16 threads within +-1% (Hurricane 2^-8 +2.2%); 1 thread Nyx / Miranda within +-1.5%,
    Hurricane +1.5..2.5%, SCALE +0.9..3.4%. A diagnostic build with the new code but the old order (srctlr, never
    committed) is as slow on SCALE 2^-8 (+3.2%) / Hurricane 2^-8 (+1.9%): code or heap placement, not the order (the
    profile: the decode phase equal, the lifting phases slower; the lifting does not see the order).
  - encodes (6 rounds): within noise (16 threads -6..+4%, 1 thread -3..-1%).
  - parts, first calls at 1 thread (tpab.sh, 5 rounds): x-slices 0.79..1.01, y-slices up to 1.19 (Nyx 1e-4), z-slices
    up to 1.37 (Nyx 1e-4: 142 -> 266 warps), centred 64^3 boxes up to 1.15 (Nyx 1e-2: 14 -> 23 warps), centred
    eighths up to 1.12; Hurricane / SCALE 1e-4 within +-6% (warps of whole columns). The time follows the warps a part
    decodes: v1.2's lowest bit is z, so a 3-4 brick warp at 1e-4 holds two z layers (a z-slice decodes twice the
    symbols), and at 1e-2 a warp of ~200 bricks is a cube that a slice or a centred box crosses many times.
  - repeated parts slower too (Nyx 1e-2 z-slice 1.79 -> 3.32 ms decode): per touched warp a hit copied the warp's whole
    leaf bytes (MBs at 1e-2) and every call recounted the tail bits of all its units.
- 2, srctl (marie): CPU part stress against the base's whole decodes: full poisoned reps 1 and 3 21600 / 21600 each,
  quick reps 2 1440 / 1440, AddressSanitizer reps 3 864 / 864 (no report). GPU (tgid.sh): 92 / 92 equal to the base
  build's GPU (whole and 6 parts of 4 fields x 3 tolerances; GPU-encoded streams: sizes +-0.02%, CPU and GPU decodes
  equal). bench/v7part.sh gpu first reported 0 same / 72 DIFF: it copied the base's cached streams from
  /tmp/idx2bench/v7part, which the new decoder refuses (re-encode); v7part.sh now keeps a cached stream only if the
  tested build reads it.
- 4e (srctl2): warp cache hits read the entry's leaf bytes in place (stored with their 8 bytes of 0xFF padding) and
  take the units' first tail bits from the entry (UTail, filled when the warp is stored); an uncached warp counts tail
  bits only up to the end of its last unit in the window.
- 3, order alone vs code alone (homer, 8 rounds, 1 thread; srctlr = the new code with the old order):
  - code (srcfin vs srctlr): SCALE 2^-8 +3.2%, Hurricane 2^-8 +1.9%, the rest within +-1.3%.
  - order (srctlr vs srctl): Hurricane 2^-12 / 2^-16 +2.4 / +2.3%, SCALE 2^-12 +1.4%, Nyx / Miranda / the other
    cases within +-0.3%. Column order: a Hurricane column of bricks writes ~1600 4 KB pages of the level array (100
    planes x 16 pages); in raster order the next warp held the x neighbour column (the same pages, still in the 2048
    entry L2 TLB), in v1.2's order a y / z neighbour (new pages). At 2^-12 a warp holds about one column, so the warps'
    processing order is what matters.
- 4a (srctl3): one thread, whole volume: the warps handed out per level in x-fastest order of their first brick (any
  order is valid at 1 thread; the stream order of the base was that order).
- srctl3 vs base (homer, 8 rounds; control base vs a copy of itself: within +-0.3% on the 1-thread cases): whole
  decodes 1 thread geomean x1.003 (Hurricane 2^-12 x1.000 now, was x1.025; the rest +2.0 .. -1.7%), 16 threads
  geomean x1.009 (Miranda 2^-8 +3.2%, Hurricane 2^-8 +2.7%, best runs within 1.5%).
- 4f: the remaining 1-thread differences are code placement. perf (SCALE 2^-8 srctlr, 2^-16 srctl3): the extra
  samples are in Step4V / StepRowV / ScaleToV, lifting kernels of idx2V7Lift.cpp whose code did not change; they
  start on 64-byte boundaries in every build, but at other offsets mod 4096 (Step4V: base 0x48be40, srctl3 0x96680,
  srctlr 0x92f00), i.e. other L1i / op-cache sets next to the decoder's hot loops. The same code moved SCALE 2^-8
  from +3.2% (srctlr) to +0.1% (srctl3). Not pursued further (padding whole TUs to 4096 is not worth it).
- parts, srctl3 (cache hits in place, cached tail starts): repeated parts as fast or faster than the base (Nyx 1e-2
  box16 x0.54, centred box64 x0.95 (srctl x1.40), z-slice x1.08 (srctl x1.41), y-slice x0.78; Nyx 1e-4 z-slice
  x1.03 (srctl x1.23)); sequences better (Nyx z-slices x1.21 / x1.24, srctl x1.37 / x1.33); first calls unchanged.
  Hurricane 1e-2 z-slices (all 45 warps) still +4..5% at 1 thread: parts too took the warps in stream order.
- 4a' (srctl4): the 1-thread spatial warp order for parts too.
- 2 / 3, srctl3 (marie): 150 / 150 decodes equal to the base's; full poisoned stress 21600 / 21600 at reps 1 and 3,
  1440 / 1440 at reps 2, ASan 864 / 864. GPU (tgab.sh, idx2Bench gpu7, 5 rounds): whole encodes within +-1%, whole
  decodes within -2.5 .. +1.8% but SCALE 2^-12 +4.9%; GPU parts within +-6% except Nyx 1e-2, every shape +10..26%
  (x-slices too, with half the warps). gstat.sh (IDX2GPU_V7STAT): Nyx 1e-2's longest warp 3056 lane steps (1.90 M
  clocks, a coarse level) vs the base's 2160 (1.35 M), the same total steps: KBfs7 lasts as long as the longest
  warp. The cut at equal-cost targets (the first brick start past each) splits a coarse level's few large bricks
  unevenly, and how unevenly depends on the brick order.
- 4g (srctl5): per level the warp cuts that minimize the largest warp (binary search on the bound, greedy packing of
  bricks / columns; the same warp count per level). Encoder only. Simulated (bench/v7ordersim.py now cuts that way;
  "!eq" = the older cuts): the work a part decodes moves by 0-2 points of the stream; SCALE 1e-4 1757 -> 1835 warps
  (the older cuts merged duplicate targets).
- 4c, smaller warps (diagnostic encoder copy srctlw, never committed: IDX2V7_WSYM symbols per warp, IDX2V7_WMAXB
  bricks per warp at most; any cut decodes to the same samples): bytes vs the default cut
  - 2x warps (WSYM=16384): 1e-2 +0.7..1.1%, 1e-4 +0.3% (Nyx, Miranda), Hurricane / SCALE 1e-4 / 1e-6 unchanged.
  - one brick per warp (WMAXB=1): Nyx 1e-4 +0.85% (4017 warps), Miranda 1e-4 +2.5%, 1e-6 +0.4%; at 1e-2 +8% (Hurricane)
    .. +220% (Nyx): out of the question. Hurricane / SCALE 1e-4 / 1e-6 already have a column per warp.
- 4c measured (tpabw.sh, homer, 5 rounds; srctl4 decoding the diagnostic encoder's streams vs the base on its raster
  stream; first calls at 1 thread): Nyx 1e-4 z / y / x-slice, centred eighth: default cuts 1.32 / 1.17 / 0.78 / 1.12,
  2x warps (+0.3% bytes) 1.14 / 1.02 / 0.75 / 1.02, a brick per warp (+0.85%) 1.05 / 0.99 / 0.74 / 1.01 (whole decode
  1 thread +2.8%, 16 threads +1.4%). Miranda 1e-4 z-slices 1.29 / 1.24 / 1.11 (the last +2.5% bytes). Nyx 1e-2 2x warps
  (+1.1%): z-slices 1.23 -> 1.12, centred box 1.12 -> 0.97, centred eighth 1.13 -> 1.11. Smaller warps shrink the
  first-call regressions about in proportion to the bytes they cost: the user's call (compression vs part speed).
- srctl5 GPU (marie): 92 / 92 equal to the base's GPU, v7part gpu 996 same; idx2Bench gpu7: encodes within +-1%,
  decodes -4.4 .. +2.0%; GPU parts all within -4.7 .. +4.6% (Nyx 1e-2 now -1.4 .. -2.4%, was +10 .. +26%).
- srctl4 16-thread whole decodes, 16 rounds: x1.002 .. x1.027 vs the control (base vs a copy) x0.992 .. x1.016.
- 4h (srctl6): one thread, a part: the window's bricks of a warp placed in x-fastest order, each from its first tail
  bit (UTail); a GPU-encoded warp that starts inside a brick gives its first units on their own. Hurricane 1e-2
  z-slices (all 45 warps, column order) were still +4-5% with the warps in x-fastest order: at 1e-2 a warp holds ~10
  columns, consecutive in v1.2's order as y neighbours.
- 4b, 4c simulated (bench/v7ordersim.py gains order "v12" = v1.2's GetLinearBrick, checked against the decoder's warp
  counts: Nyx 1e-2 centred 64^3 box 23 and eighth 35 warps, Hurricane 1e-4 315 and SCALE 1e-4 1757 warps in all;
  "v12a<p>" = cuts at the most aligned brick start within p% of a warp's cost; "@2" = 2x warps):
  - aligned cuts within 50%: Nyx 1e-4 z-slices 19.4 -> 17.2% of the stream (raster 10.3%), x-slices 14.3 -> 11.0%,
    Miranda 1e-4 z-slices 55 -> 46% (raster 24%); within 25% almost nothing. The longest warp grows up to 1.5x (the
    GPU's KBfs7 lasts as long as the longest warp; 16-thread balance): not taken.
  - 2x warps: Nyx 1e-4 z-slices 14.2%, Miranda 1e-4 43%: still above raster. v1.2's lowest bit is z: a z-slice of a
    1e-4 stream decodes about twice the symbols until warps are single bricks.
- 2, srctl6 (marie): 150 / 150 decodes equal to the base's; poisoned stress 21600 / 21600 at reps 1 and 3, 1440 / 1440
  at reps 2, ASan 864 / 864; bench/v7part.sh GPU-encoded streams 664 same, CPU streams (gpu) 996 same, edge fields
  (2D, odd sizes) 531 same, 0 DIFF.
- 3, srctl6 vs base (homer, hrun6): whole decodes (8 rounds, own streams): 1 thread x0.987 .. x1.022, 16 threads x0.996
  .. x1.025 (Miranda 2^-12 16t); parts as srctl4 / srctl5 within noise (the per-brick order changed no case clearly);
  Hurricane 1e-2 z-slices still x1.05 first / x1.06 repeated with the same 45 warps.
- 4i, Hurricane 1e-2 z-slice (column order: the part is the whole volume): IDX2V7_PROF: symbols and lifting equal, the
  values phase 123.5 vs 108 Mcycles (first call), 87 vs 74 (cached warps). Counters over 21 calls (perf stat): fewer L2
  misses (100 M vs 125 M), but L1 refills from DRAM 31.7 M vs 21.2 M and from L3 13 M vs 38 M: parts place with plain
  stores, Hurricane's rows are 2000 bytes (16 mod 64), a brick row of 128 bytes shares a line with each x neighbour; in
  raster order the neighbour writes it while it is in L3, in v1.2's order after it went back to memory. Not the TLB
  (the part's level arrays are scratch on 2 MB pages; 4 KB / 2 MB L2 TLB misses ~0.1 M). SCALE (4800-byte rows), Nyx,
  Miranda: aligned rows, no such cost. The whole decode of the same stream (streaming stores) has equal symbols /
  values; its lifting phase is 1.3 ms slower (perf by symbol: the unchanged lifting kernels +-1.6% each way: code
  placement, 4f).
- 4i (srctl7): a part's level whose window is 32 MB or more takes the whole decode's streaming stores (FinishPart reads
  such a window back from memory anyway): no reads for ownership, so no order dependence. Unclipped bricks only (the
  pair path's streaming stores are in its unclipped instance; clipped rows keep plain stores). The stress regions (1-96
  per axis) never reach 32 MB: bigck.sh decodes whole volumes, eighths, slices (4 downsamplings, 1 / 16 threads,
  reps 1 / 3) by srctl6 and by srctl7 and its poisoned copy, by md5.
- 3, srctl7 vs base (homer, hrun8, parts 5 rounds): Hurricane 1e-2 z-slice x1.00 first / x0.99 repeated (was x1.05 /
  x1.06); the big windows faster than the base: SCALE z-slices x0.84 .. x0.89 first, x0.78 .. x0.86 repeated, SCALE
  eighths x0.91 .. x0.97, Nyx 1e-2 eighths x0.89 .. x0.90 repeated. The rest as srctl6.
- 4i threshold (hrun9: srctl6 vs srctl7 on the same streams, 8 rounds; level-0 windows from IDX2V7_PROF: Nyx slices
  32 MB, Miranda eighths 31 / 48, Hurricane centred eighths 32, Nyx eighths 91 / 125, Hurricane z-slices 95, SCALE
  eighths 138, z-slices 538): windows at 30-48 MB x0.96 .. x1.04 (noise), 91 MB and up x0.86 .. x0.97. 32 MB kept.
- 4h measured (hrun8: srctl7b = srctl7 without the per-brick order, same streams): every part x0.97 .. x1.03 at 1
  thread: no gain -> removed (srctl8).
- 4f again: srctl7 whole decodes 1 thread x1.000 .. x1.022 (Nyx 2^-8 +2.2%, SCALE 2^-16 +2.1%, Hurricane 2^-16 +1.9%),
  16 threads x0.994 .. x1.021.
  - Not the 4 KB pages of the caller's output (v1.2's tiles touch more pages per warp than raster rows): perf stat on
    Nyx 2^-8: 4 KB L2 TLB misses +1.0% (41 K, ~2 M of the +110 M cycles), instructions -2.5%, cycles +2.0%.
  - perf by symbol (Nyx 2^-8): DecompressT (symbols + placement, the only code that sees the order) +0.26% of the
    total; StepRowV +1.5%, LiftRowX +0.95%, ScaleRowV +0.7%, Step4V / StepEOV -0.35%: unchanged lifting kernels.
  - heap placement: with GLIBC_TUNABLES=glibc.malloc.mmap_threshold=4096 (every block of 4 KB or more page aligned)
    SCALE 2^-16 x1.000 (base 585.7 -> 596.0 ms: the base's default heap layout was the lucky one), Hurricane 2^-16
    x0.998, Nyx 2^-8 x1.015.
- srctl7 checks (marie, run9): 150 / 150 decodes equal, poisoned stress 21600 / 21600 (reps 1, 3), quick 1440, ASan
  864, v7part gpuenc 664 / cpu 996 / edge 531 same, big windows (bigck: whole, eighths, slices at 4 downsamplings, 1 /
  16 threads, reps 1 / 3, srctl6 vs srctl7 and its poisoned copy) 2304 same, 0 DIFF.
- srctl8 checks (marie, run10): 150 / 150 decodes equal, poisoned stress 21600 / 21600 (reps 1, 3), quick 1440, ASan
  864, v7part gpuenc 664 / cpu 996 / edge 531 same, big windows 2304 same, 0 DIFF.
- order vs code (hrun14, homer, 1 thread, 9 rounds; srctl8r = srctl8 with the old x-fastest / column order, a
  diagnostic build, each build on its own stream): vs base srctl8r x1.000 .. x1.016, srctl8 x1.003 .. x1.022; order
  alone (srctl8 / srctl8r): Nyx 2^-8 x1.021, SCALE 2^-8 x1.009, SCALE 2^-16 / Hurricane 2^-16 / Miranda 2^-8 x0.994 ..
  x0.995. So SCALE / Hurricane 2^-16 +1.2% is the code (placement, 4f), Nyx 2^-8 +2.1% is the order.
- final, srctl8 vs base (hrun15, homer): whole decodes (8 rounds) 1 thread x0.985 .. x1.024 (Nyx 2^-8 x1.024, SCALE
  2^-16 x1.012, Hurricane 2^-16 x1.011, the other 9 x0.985 .. x1.008), 16 threads x0.979 .. x1.020 (Hurricane 2^-8 /
  2^-16 x1.016, Miranda 2^-8 x1.020 with equal bests 12.40 / 12.38); encodes (6 rounds) 1 thread x0.971 / x0.994, 16
  threads x0.951 .. x1.060 (noisy: Hurricane medians 33.3 / 32.9 ms). Parts (5 rounds) as hrun8: big windows x0.78 ..
  x0.97 (SCALE z-slices, eighths), x-slices x0.78 .. x1.01; first calls slower where more warps touch the window: Nyx
  1e-4 z-slice x1.39 (142 -> 272 warps), Miranda 1e-4 z x1.29 / y x1.21, Nyx 1e-2 z x1.20, Nyx 1e-4 y x1.16,
  Hurricane 1e-2 y x1.14, Nyx 1e-2 box64c x1.13, SCALE 1e-2 y x1.10, Miranda 1e-2 z x1.10; small-box sequences at 1
  thread Miranda box16 x1.35 / x1.43 (0.20 -> 0.27 ms).
- encodes again (encab, homer, 16 rounds at 16 threads, 6 at 1 thread, median of the per-round ratios): 16 threads
  x0.940 .. x0.998 (quartiles x0.88 .. x1.07: noisy, no regression), 1 thread Nyx x0.971, Hurricane x0.994, SCALE
  x1.003, Miranda x1.007.
- Nyx 2^-8 at 1 thread, srctl8r vs srctl8 (nyx8ph, IDX2V7_PROF, 3 alternations): decode 39.3 -> 39.5 .. 40.1 ms
  (symbols 21.7 -> 22.8 Mcycles: inner rounds 4.1 -> 4.5; values equal), level-0 inverse lifting i0 144.5 .. 145.0 ->
  146.4 .. 147.8 ms (+1 .. 2%), i1 15.6 -> 15.8; perf stat: cycles +1.2 .. 1.7%, instructions +0.2%, DRAM refills
  -6%, L2 refills +3%, 4 KB TLB equal. The lifting code is the same: either code placement of two binaries or the
  memory state the warps leave -> one binary with a diagnostic order switch (srctl8e, IDX2V7_DIAG_ORD, never
  committed), oeab.sh.
- order alone with one binary (oeab, homer, srctl8e = srctl8 + IDX2V7_DIAG_ORD, a diagnostic switch never committed;
  9 rounds): Nyx 2^-8 x1.017 (q1 1.015, q3 1.023), SCALE 2^-8 x1.010, Nyx 2^-12 x1.003, SCALE 2^-16 x0.996, Hurricane
  2^-16 x0.997, Miranda 2^-8 x0.995. Phases (Nyx 2^-8): symbols +1.2 Mcycles, i0 lifting +1.6 .. 2.4 ms (+7.7 once).
  perf (oeperf): kernel cycles and page faults equal, user instructions equal (-0.004%), user cycles +1%; by symbol
  only StepEOV clearly grows (1.22% -> 1.61 .. 1.74%): LiftRowX's passes over Lift97XY's E / O scratch.
- 4j (oeoff, homer, srctl8f = srctl8e + IDX2V7_DIAG_EOOFF: E / O on a 4 KB-aligned block at a given offset, diagnostic;
  5 rounds per offset): the order's ratio with E at 0, 512, .. 3584: Nyx 2^-8 x0.995 .. x1.003 (193.0 .. 194.2 ms both,
  default vector 193.5 old order / 197.6 v1.2's), SCALE 2^-8 x0.998 .. x1.003 (281.1 .. 282.3; default 281.0 / 283.8),
  Hurricane 2^-16 x0.997 .. x1.004 (120.0 .. 121.1; default 122.0 / 121.2). The vector's E mod 4096 were e.g. 240
  (SCALE) and 4016 / 3568 (Hurricane): not 32-byte aligned, 256-bit accesses split lines. -> srctl9: row_scratch, a
  thread_local 4 KB-aligned block for E / O (O on a 64-byte boundary).
- srctl9 vs base (hrun16, homer): whole decodes (8 rounds) 1 thread x0.982 .. x1.007 (Nyx 2^-8 x0.997, was x1.024;
  SCALE 2^-16 x1.007, the rest <= x1.000), 16 threads x0.992 .. x1.025 (Miranda 2^-8 x1.025 / 2^-12 x1.019, Hurricane
  2^-8 x1.019 / 2^-16 x1.012; 8-13 ms decodes); srctl8 -> srctl9 at 1 thread x0.971 .. x0.994 (every case faster: the
  scratch alone). Encodes: 1 thread x0.960 .. x0.997, 16 threads x0.89 .. x1.024 (quartiles x0.83 .. x1.12, noisy).
  Parts as hrun15. 16-thread Hurricane / Miranda: h16t.sh (16 rounds; the order alone with srctl9e).
- srctl9 checks (marie, run11): 150 / 150 decodes equal, poisoned stress 21600 / 21600 (reps 1, 3), quick 1440, ASan
  864, v7part gpuenc 664 / cpu 996 / edge 531 same, big windows 2304 same, 0 DIFF.
- 16 threads again (h16t, homer, 16 rounds): base vs srctl9 Hurricane 2^-8 x1.019 (bests 7.35 / 7.45 ms), 2^-12
  x0.999, 2^-16 x1.015 (bests 10.09 / 10.22), Miranda 2^-8 x1.011, 2^-12 x0.997, 2^-16 x1.009, Nyx 2^-8 x0.984, SCALE
  2^-8 x1.002. Order alone (srctl9e, one binary): Hurricane 2^-8 x1.010 (q1 1.003, q3 1.021), 2^-16 x0.994, Miranda
  2^-8 x1.018 (q1 0.998, q3 1.033), 2^-12 x1.014 (q1 1.000), Nyx 2^-8 x1.002, SCALE 2^-8 x1.000.
  - Phases (hprof16 / hprof16b, IDX2V7_PROF): Hurricane 2^-8 (separable Z final sweep, no column path): the values
    Mcycles of all threads 96.4 -> 102.4 (+6%) by the order alone, symbols +0.4, lifting equal: decode +0.1 ms of
    ~7.8. Whole decodes stream their values; Hurricane's 2000-byte rows put a 128-byte brick row over 2 partial lines
    shared with its x neighbours, which v1.2's order writes later (the streamed partial lines no longer meet in the
    memory controller: a guess, not measured). Hurricane 2^-16 vs base: avg Mcycles per thread 26.05 -> 26.55, max
    28.35 -> 27.75 (min-max cuts), decode +0.09 ms; not the order. Miranda 2^-8: values +2.5, symbols -3.3, i0 -0.24
    ms: noise.
  - Left as is: <= 0.15 ms on 8-10 ms decodes. Writing the partial lines with plain stores would read 2 of 3 lines of
    every row for ownership (2000-byte rows), likely slower in both orders.
- 4c' decided (the user, 2026-12-14): keep today's warp size; the first-call y / z-slice and small / centred box
  slowdowns (Nyx 1e-4 z-slice x1.40, Miranda 1e-4 z x1.32, y-slices up to x1.17, Miranda box16 x1.36 .. x1.42) are the
  price of v1.2's order (v1.2 pays the same: a z plane of bricks is spread over the order). Half-size warps would have
  cost +0.3% bytes at 1e-4, +0.7 .. 1.1% at 1e-2 (Nyx 1e-4 z-slice x1.32 -> x1.14).

## Summary

Stream v7 now numbers each level's bricks in v1.2's order (StreamFlags 15; older v7 streams are refused with a
re-encode message). The code is shared, not copied: v7's plan keeps the v1.2 idx2_file's per-level BricksOrderStr and
numbers bricks with idx2::GetLinearBrick, the function v1.2 uses (refactored out of idx2_file; v1.2 files are byte
identical). Column order (separable Z on XY levels) uses v1.2's bits without the z ones, so a column's z bricks stay
together. Decoded samples equal the base's everywhere (CPU 1 / 4 / 16 threads, GPU, CPU <-> GPU, parts stress with
poisoned buffers and ASan); sizes move by -0.21 .. +0.15%.

What it took to keep the speed:
- warp cache hits read the cached leaf bytes in place and keep the units' first tail bits (4e): repeated parts at or
  below the base;
- at 1 thread, warps are handed out per level in x-fastest order of their first brick (4a / 4a'): new 4 KB pages per
  y / z neighbour cost Hurricane 2^-12 2.5%;
- per level min-max warp cuts (4g): the GPU's KBfs7 waits for the longest warp (Nyx 1e-2 GPU parts +10..26% -> -2%);
- streaming stores for a part's level windows of 32 MB or more (4i): Hurricane's 2000-byte rows share lines between
  x neighbour bricks; big parts now x0.78 .. x0.97 of the base;
- Lift97XY's even / odd row scratch on a 4 KB-aligned block (4j): a heap-placed vector made 1-thread whole decodes vary
  by up to 2% with the stream's buffer sizes (Nyx 2^-8 +1.7% by the order alone; this was also much of what 4f had
  put down to code placement). Every 1-thread whole decode got 0.6 .. 2.9% faster than the previous build.

Final (srctl9 vs the base, homer): whole decodes 1 thread x0.982 .. x1.007, 16 threads x0.984 .. x1.019 (16 rounds;
Hurricane 2^-8 / 2^-16 +1.9 / +1.5% = 0.1-0.15 ms, half of 2^-8's from the order's value stores, 2^-16's not the
order); encodes 1 thread x0.960 .. x0.997, 16 threads within noise; GPU (srctl5, the GPU code since): encodes +-1%,
decodes -4.4 .. +2.0%, parts -4.7 .. +4.6%. Parts: big windows and x-slices faster (x0.77 .. x0.97); first calls of
y / z-slices and centred / small boxes slower where they touch more warps (Nyx 1e-4 z-slice x1.38, Miranda 1e-4 z
x1.29 / y x1.18, Nyx 1e-2 z x1.22, Miranda box16 sequences x1.39 .. x1.45 at 0.2 ms): the tiled order spreads a z
plane of bricks over more warps, as in v1.2. Smaller warps would trade bytes for these (4c); the user chose to keep
today's warp size.

