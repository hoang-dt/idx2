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
1. [ ] Implement: host_plan.BrickOrder (v1.2's BricksOrderStr per level), idx2::GetLinearBrick(Order, Len, Brick3)
   shared by v1.2 and v7; BuildLayout numbers a level's bricks by it (bucket fill over 2^Len slots, no sort); column
   order (separable Z, XY levels): v1.2's bits without the z ones (which v1.2 puts first) order the columns, a column's
   bricks along z stay together (the 16-thread decoder lifts a column's Z in cache); Flags 15 (+ 8), Flags 7 refused.
2. [ ] Verify: decodes equal the base's (CPU 1 / 4 / 16 threads, the 4 fields x 3 tolerances, odd / 2D / qmcpack,
   GPU encode and decode, CPU <-> GPU), v1.2 files byte-identical (GetLinearBrick refactor), parts stress (poisoned,
   ASan, reps 1-3), bench/v7part.sh gpu.
3. [ ] Measure vs base: sizes, whole decode / encode 1 / 16 threads (homer, alternated), parts (pab-style + y-slices
   and central boxes: first / repeated / sequences, 1 / 16 threads), GPU whole and parts (marie).
4. [ ] Remove regressions:
   4a. Whole decode locality: v1.2's lowest bit is z (consecutive bricks are z neighbours, not x neighbours: new 4 KB
       pages per brick on the level arrays; the old 3D column order cost -11% at 1 thread for that reason). If slower:
       place a warp's bricks in x-major order (each brick's first tail bit from the leaf bytes, LeafTailBits8), or
       huge pages for the arrays the warps write.
   4b. Parts: warps straddling tile boundaries: cut warps at aligned blocks of the order (encoder only, within a
       balance tolerance): a box touches fewer warps.
   4c. Central boxes / z-slices (the simulator: +7..+22% / +4..+20% at today's warp sizes): whatever 4b leaves.
   4d. GPU encoder / decoder gathers in the new order.
   4e. [ ] The cost per touched warp that is not symbol decoding (a part touches more warps now): a cache hit copied
       the warp's whole leaf bytes, every call counted the tail bits of all its units -> read the cached leaf bytes in
       place, cache the units' first tail bits, count only up to the last unit in the window.
   4f. [ ] The 1-thread whole-decode difference on SCALE / Hurricane 2^-8 that the new code shows with the old order
       too (code / heap placement): perf by symbol, alignment.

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
- 4b, 4c simulated (bench/v7ordersim.py gains order "v12" = v1.2's GetLinearBrick, checked against the decoder's warp
  counts: Nyx 1e-2 centred 64^3 box 23 and eighth 35 warps, Hurricane 1e-4 315 and SCALE 1e-4 1757 warps in all;
  "v12a<p>" = cuts at the most aligned brick start within p% of a warp's cost; "@2" = 2x warps):
  - aligned cuts within 50%: Nyx 1e-4 z-slices 19.4 -> 17.2% of the stream (raster 10.3%), x-slices 14.3 -> 11.0%,
    Miranda 1e-4 z-slices 55 -> 46% (raster 24%); within 25% almost nothing. The longest warp grows up to 1.5x (the
    GPU's KBfs7 lasts as long as the longest warp; 16-thread balance): not taken.
  - 2x warps: Nyx 1e-4 z-slices 14.2%, Miranda 1e-4 43%: still above raster. v1.2's lowest bit is z: a z-slice of a
    1e-4 stream decodes about twice the symbols until warps are single bricks.

## Summary
