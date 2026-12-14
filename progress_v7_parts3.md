# progress_v7_parts3

## Goal

Two follow-ups to progress_v7_parts2.md (branch `v7-clip`):
1. A stream's first part: its coarsest level (multi-pass, InverseBrickLift) was decoded and lifted whole. Lift (and
   decode) only what the part needs: box logic for the level's passes.
2. Repeated small parts: after the caches of parts2, most of a repeated small part is the symbol decoding of its warps
   (rANS, 32 lanes interleaved per warp: a warp is decoded whole). Cut it.
Keep every part bit for bit equal to the whole decode (poisoned stress at 1, 2 and 3 decodes per process: each path
of the caches), whole decodes unchanged.

## Idea tree

- [x] 1. Coarsest level by boxes
  - [x] 1a. PlanPart: per pass of the coarsest level (lattice of stride 2^K along every axis) its box, by the levels'
        margin and face rules along the axes it lifts (the next pass's exact positions: the box's evens but its first,
        halved), its exact positions along the others (the next: their evens, halved); their span (CULo..CUHi) and
        bricks (CWLo..CWHi). CPU-only fields: the GPU keeps the level whole.
  - [x] 1b. idx2::InverseBrickLiftBoxes: InverseBrickLift's order (Z, then Y and X plane by plane) and line kernels on
        each pass's box
  - [x] 1c. The decoder: the coarsest level's warps of the bricks under the span, its rows inside the span placed,
        lifted by boxes, at a stream's first part (the coarsest-level cache marks the stream: its second part decodes
        the level whole and stores it, the next ones hit) and when the part's level is the coarsest
- [x] 2. Repeated small parts: symbols
  - [x] 2a. A warp cache: per stream (header + model region, exact) the decoded warps (leaf bytes, the lanes' final
        states), keyed by the units' exponents and the symbol segment (exact); a stream's first part only marks it;
        256 MB, LRU; a hit clears the warp's frames (no round runs) and skips its word copy
  - [x] 2b. idx2V7Tool ps: a sequence of shifted parts in one process (a viewer's moves)
  - [x] 2d. Per-call overheads of a repeated part: a session per stream (directory, exponents, offsets, warp boxes),
        the reciprocal weights in the layout
  - [ ] 2c. (left) the symbol decoder itself: a warp is decoded whole (its units interleaved by depth over 32 lanes)
- [x] 3. Checks: poisoned quick stress at reps 1 / 2 / 3, ASan, then full; GPU unchanged
- [x] 4. Times: first part, repeated part, sequences, 1 / 16 threads

## Log

- 1a-1c (cl17): PlanPart's coarsest-level boxes (part_plan CPasses / CBLo / CBHi / CULo / CUHi / CWLo / CWHi; the GPU
  ignores them), idx2::InverseBrickLiftBoxes (idx2BrickCoder.cpp), the decoder's box path (the warps of the bricks under
  the span, its rows inside the span placed, FinishPart lifting by boxes) at a stream's first part (the coarsest-level
  cache stores a marker: no array) and when the part's level is the coarsest; a marked stream's next part decodes the
  level whole and stores it. Poisoned quick stress at 1 / 2 / 3 decodes per process (box path / whole and store / hit):
  1440 / 1440 each; ASan (2 decodes per process) 864 / 864 clean. IDX2V7_PROF: Nyx 1e-4 16^3 box, first part lift+out
  1.2 -> 0.2 ms.
- 2a (cl18): the warp cache (warp_stream / warp_entry, WarpStreamOf / WarpGet / WarpPut); a hit copies the leaf bytes
  and the lanes' final states, clears the frames (the depth loop runs no round) and skips the word copy. Poisoned quick
  stress at 1 / 2 / 3 decodes per process: 1440 / 1440 each. Nyx 1e-4 16^3 box, 3rd decode: decode 0.9 -> 0.1 ms,
  0.27 ms in all.
- 2b: idx2V7Tool ps (n parts in one process, part k shifted by k (sx, sy, sz): the first's time, the others' mean).
- Times (homer, 1 thread; cl15s = HEAD + ps, cl17s = 1 + ps, cl19 = 1 + 2): first part (best of 5 processes):
  cl15s -> cl17s Nyx 16^3 boxes -11%, 64^3 -6..-7%, Miranda -8..-20% (16^3 8.94 -> 7.19 ms), Hurricane / SCALE
  -2..-5%. Repeated identical part (best of 10) cl15s -> cl19: Nyx 1e-4 16^3 0.93 -> 0.25 ms, 64^3 2.95 -> 1.14,
  z-slice 18.5 -> 8.0, Hurricane 16^3 1.28 -> 0.55, SCALE 2.60 -> 1.07, z-slices Hurricane 122 -> 85, SCALE 677 ->
  540. Sequences (mean after the first part; 16^3 boxes moved by 8 along x, 64^3 by 16, z-slices by 1): -19..-55%
  but Miranda 16^3 0.11 -> 0.30 ms, Miranda 64^3 +8%, Nyx 1e-2 64^3 +5%: the second part decoded the coarsest level
  whole (the policy moved that from the first part to the second) - its first part's coarse work done twice.
- cl20: a stream's first part stores its coarsest level's warps in the warp cache (only those): the second part's
  whole decode of the level reuses them (Nyx 1e-4 16^3: its decode 2.5 -> 1.4 ms). Poisoned quick stress 1 / 2 / 3:
  1440 / 1440 each.

- cl20 times (homer): sequences -3..-58% but Miranda 16^3 0.11 -> 0.22 ms (its large coarsest level decoded whole
  once, at the second part: +1.4 ms over a 24-part sequence); first parts -1..-13% except the SCALE z-slice +2.5%:
  not the cache's work (cl20 with the cache lookup off: 749 ms; a dummy 20 KB allocation at the same place reproduces
  766 ms; page-aligned scratch buffers do not change it): some buffer's heap placement. Whole decodes +-1%.
- Sequences profiled (Nyx 1e-4, 120 parts of 16^3 moved by 3): per call PartWarps 8% (every unit of every warp), the
  directory parse 2%, the exponent table, the plan weights' reciprocals (a division per weight, every call) and the
  warp cache's key compares were a quarter of a 0.3 ms part; the symbols of new warps ~16%.
- 2d (cl22): the reciprocal weights kept in the layout (RWf / RWd, the same expression); the whole decoder's level-0
  fill not computed for parts; the warp cache's stream key adds the exponent table and the stream gets a session at its
  second part (filled once: the directory and the model codes' offset, every exponent, the warps' segment / payload
  offsets and state lengths, per warp its level and its bricks' bounding box): later parts copy it and test each warp's
  box against its level's window before the exact per-brick test. Poisoned quick stress at 1 / 2 / 3 decodes per
  process 1440 / 1440 each, ASan at 3 decodes 864 / 864 clean.
- Times (homer, 1 thread), cl15s (HEAD) -> cl22: first part Nyx -1..-12%, Miranda -6..-12%, Hurricane / SCALE
  -2.5..+1%; repeated identical part 16^3 boxes 1.4-5.5x (Nyx 1e-4 0.93 -> 0.17 ms, SCALE 2.57 -> 0.92), 64^3
  1.6-3x, z-slices 1.25-2.4x; sequences -12..-63% (Nyx 1e-4 16^3 1.09 -> 0.40 ms, z-slices 20.9 -> 10.6 ms) except
  Miranda 16^3 0.11 -> 0.19 ms; 16 threads mostly faster (noisy). Whole decodes -3.5..+2% (code placement band).

- Final checks (marie): full poisoned stress (12 streams x 6 downsamplings x 150 regions x 1 / 16 threads) at 1 and 3
  decodes per process: 21600 / 21600 same each; CUDA build (sm_89); GPU parts bit for bit equal to the previous GPU
  build's (480 regions); bench/v7part.sh with gpu: same 996, DIFF 0.
- The "GPU / CPU difference at the coarsest resolution" (downsampling 12_12_12 flagged at up to 0.4% of the range,
  master's build too) was the stress script's metric: a 12_12_12 part is one sample, its reference's range is 0, and
  the script then divided by nothing (an absolute 0.0039 on a value of 9565 read as 0.39% of the range). Sample by sample
  (Nyx 1e-2 at 2 / 3 / 4 / 12 per axis): GPU vs CPU <= 4e-7 of the range, a few float ulps, as at every resolution
  (the GPU's per-axis kernels round differently from InverseBrickLift). bench/v7partstress.py now divides by the data's
  range (the full-resolution reference's; else the reference's own, its largest magnitude, 1): 8 streams x 0_0_0 /
  1_1_1 / 2_2_2 / 12_12_12 x 15 regions, GPU vs CPU <= 7.2e-6 of the range, 0 flagged; GPU parts bit for bit equal to
  master's GPU build's.

## Summary

Goal: a stream's first part faster (its coarsest level by boxes) and repeated small parts faster (their symbols).
Done on `v7-clip`:
- First part: the coarsest level's passes planned as boxes (PlanPart, CPU only) and lifted by boxes
  (idx2::InverseBrickLiftBoxes), only its warps under the boxes decoded: first parts -1..-20% (Miranda -6..-20%,
  Nyx -1..-12%). The coarsest-level cache now stores at a stream's second part (the first only marks it).
- Repeated parts: a warp cache (decoded leaf bytes and final lane states, exact keys, 256 MB LRU) and a per-stream
  session (directory, exponents, offsets, warp boxes) from the second part; the reciprocal weights in the layout.
  Repeated identical small parts 1.4-5.5x faster, sequences of shifted parts -12..-63% per part (Miranda 16^3
  +0.08 ms per part: its large coarsest level decoded whole once, at the second part).
- idx2V7Tool ps times sequences; bench/v7partstress.py --reps covers every cache path.
Checks: poisoned stress at 1 / 2 / 3 decodes per process, ASan, GPU parts unchanged, whole decodes -3.5..+2%.
The stress script's GPU / CPU metric fixed (one-sample references had no range): no GPU / CPU discrepancy remains.
Left: the symbol decoder itself (a warp decodes whole: its units interleaved by depth over 32 lanes).
