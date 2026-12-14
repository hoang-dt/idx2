# progress_v7_clip

## Goal

Make v7 part decoding (region / coarser resolution) faster on the CPU by writing only the values a part's lifting
needs: today the decoder places every value of every brick of a level's window (whole bricks), but FinishPart reads
only the level's lifting box (BLo..BHi; levels LiftBox lifts) and the coarser box's low pass. Skip the other rows'
values (advance their tail bits in bulk), keep every part bit for bit equal to the whole decode (bench/v7partstress.py,
plus window arrays poisoned with NaN in a scratch build so that a read outside the box would show), keep the whole
decode's speed, and measure part times (CPU 1 / 16 threads) against v7-margin (PR #17).

Branch `v7-clip` from `v7-margin` (1b73496). Profile before (progress_v7_margin.md): a small part at 1 thread is ~half
decode (symbols ~half, value placement ~half), placement clipped to the box estimated at ~46% of the value cycles.

## Idea tree

- [x] A. Rows (y, z) outside the level's box not computed or stored (box on levels LiftBox lifts, else the window); the
      skipped leaves' tail bits summed in bulk (LeafTailBits); units whose rows all miss the box skipped whole
  - [x] A1. Pair path (full bricks of 16-wide subbands, AVX2)
  - [x] A2. Brick-buffer path (other brick-path bricks: per unit rows to the brick buffer, the interleave to the level)
  - [x] A3. Generic path (f64 transforms, non-brick levels, no AVX2)
  - [x] A4. The whole decode's loops kept as they were: each clipped loop a generic lambda instanced twice
        (std::false_type / std::true_type), always_inline
- [x] B. x clipping: the pair path's 16-sample halves outside the box (8 leaves per side skipped)
- [x] C. Checks: stress test (CPU parts vs the whole decode) with NaN-poisoned windows (scratch build), whole decode
      unchanged (bit for bit and time)
- [x] D. Times: v7-margin vs v7-clip, CPU 1 / 16 threads (homer)
- [ ] E. (measured, left) GPU: KRecon placement clipped to the box: nsys (marie, RTX 6000 Ada, Nyx 1e-4, margin-4
      build): KBfs7 (the slowest touched warp) 514 us = 55-69% of a part's kernel time, KRecon 7-13% (y-slice 125 us,
      64^3 box 55 us per part): clipping it saves at most ~5%
- [ ] F. Thin boxes (x-slices are lifting-bound: perf Nyx 1e-2 x-slice: LiftRowX + its steps ~30%, Lift97Z 14%, the
      Y pipe ~13%, FinishPart's low-pass loops ~7%)
  - [x] F2. LiftBox's X lifting of boxes < 32 wide with lanes along Y (Lift97XYThin): x-slices -13..-34%
  - [ ] F1. (left) LiftBox's Z lifting on the box's lanes only (it sweeps the window's full rows: 4x an 8-wide box's
        lanes; Lift97Z ~12% of an x-slice after F2). Per-row calls cost as much in Pipe overhead (8-lane rows); the way
        is window arrays sized to the box (x rounded out to the 16-sample halves; y, z exact), which needs x clipping
        in the brick-buffer interleave and the generic path: ~-5..-10% on x-slices only
  - [x] F3. FinishPart's low-pass insertion: per row the run inside the coarser box (PutEvenRow), zeros around
  - [x] F4. Lift97XYThin's transposes in 8 x 8 register blocks (AVX2)

## Log

- A (srccl): DecompressT keeps per level CLo / CHi (the box where NewLiftLevel, else the window); Values places only
  the rows (y, z) inside it: pair path per (y, z) parity pair, brick-buffer path per unit (and its interleave), generic
  path per unit; the skipped rows' leaves give their tail bits in bulk (LeafBits: LeafTailBits on 32-leaf runs + the
  table). Out-of-box window samples are left unwritten (FinishPart's low pass, LiftBox and the output read only the
  box; the separable sweeps over the whole window lift those lines independently).
- C, poison: scratch builds with the window arrays filled with NaN (std::fill_n after their allocation, never
  committed) so that any read of an unwritten sample shows; negative control (srcclx: box one sample short at its low
  end) gives 16-46 DIFF of every 72 regions. srcclp (A + poison): 12 streams x 6 downsamplings x 12 regions at 1
  thread: 864 / 864 same; then 150 regions x 1 / 16 threads (stcpu.sh).
- Times A (homer, best of 5 / 7, 1 / 16 threads, vs v7-margin): 1 thread y-slices -20..-36%, z-slices -24..-37% (Nyx,
  Miranda; Hurricane / SCALE z-slices need the whole level: +-1%), 64^3 boxes -4..-17%, eighths -1..-11%; x-slices
  +-1%. But whole decodes +1% at 1e-4 (Nyx, SCALE, alternating rounds).
- B (srccl2): the pair path's x halves (16 samples) outside the box: the 8 leaves per side give only their tail bits
  (LeafTailBits8, SSE). Parts: x-slices, eighths, central boxes -2..-6% more; whole decodes +2.5..3.3% (Nyx / SCALE
  1e-4): the per-row tests in the hot loop.
- cl3: the pair loop as a generic lambda instanced twice (std::false_type: the whole decode's loop as before, the tests
  folded; std::true_type: a part's). Whole decodes: bytes same (Nyx, SCALE, Hurricane, Miranda); Nyx 1e-4 -3.5%,
  Nyx 1e-2 -1%, Miranda +-0.3%, but SCALE +0.8..1.3%, Hurricane +1.8% (8 alternating rounds): their partial edge
  bricks take the brick-buffer path, still with per-row tests.
- cl4: the brick-buffer and generic paths' unit rows also instanced twice. Poisoned quick stress 2880 / 2880 same.
- An x-slice is lifting-bound: Nyx 1e-2 x-slice at 1 thread ~30 of 42 ms in FinishPart (IDX2V7_PROF lift+out); its
  boxes are ~8 x 512 x 512 (L0), LiftBox's Z lifting takes the lanes from the box's first to its last row with the
  window's columns between (4x the box's for a 8-wide box in a 32-wide window). -> idea F.
- Whole-decode regressions chased (homer, 6-8 alternating rounds of best-of-5 at 1 thread): cl4 still +1..2.7%
  on Hurricane / SCALE. perf: the lifting functions (unchanged, in idx2V7Lift.cpp) took the extra time; their
  addresses mod 64 moved by 16 bytes in cl3 / cl4 (idx2V7Codec.o grew). Builds with -falign-functions=64 (both
  sides, diagnostic): SCALE / Nyx +-0.3%, Miranda -1%, Hurricane still +1.8..2.6%: its brick-buffer lambda was left
  out of line (perf: a `.isra` clone of the false_type instance), the tail position Pr in memory in the scalar rows
  of its 20-wide edge bricks. cl5: the three lambdas `__attribute__((always_inline))` (the file is GCC / Clang only:
  __builtin_prefetch). Aligned builds cl5a vs m4a: Hurricane -1.0 / +0.4%, SCALE -0.2%, Nyx 1e-4 -3.4%, Miranda
  -1..-1.7%. Normal builds cl5 vs m4: Nyx -2.5%, Miranda -1.6..-2%, SCALE +0.5%, Hurricane +0.6..2.8% (code
  placement of the lifting functions, not this change).
- Full poisoned stress (12 streams x 6 downsamplings x 150 regions x 1 / 16 threads): srcclp (A) 21600 / 21600,
  srccl2p (A + B) 21600 / 21600 same.
- F2 (cl6): LiftBox of a box < 32 wide (and >= 8 rows): per plane the Y lifting (Pipe, no Final), then the X lifting
  on the plane transposed (Pipe over NX rows with NY lanes: the short-line path, the same scale / steps /
  extrapolations in the same order as LiftRowX, bit for bit), then AddC (Lift97XYThin in idx2V7Lift.cpp). Poisoned
  quick stress 2880 / 2880 same. 1 thread, cl5 -> cl6: x-slices Nyx 1e-2 43.6 -> 28.9 ms (-34%), Nyx 1e-4 65.6 ->
  55.1 (-16%), SCALE 43.2 -> 34.2 (-21%), Hurricane 18.6 -> 15.4 (-17%), Miranda 29.1 -> 25.3 (-13%); 16-wide
  x-slabs at 1 1 1 -7..-15%; boxes, y / z slices, eighths unchanged (+-2%); 16 threads within noise.
- F3 + F4 (cl7): FinishPart's low-pass loop computed Cx with a division and two tests per sample: now per row the
  run [K0, K1) of the coarser box's samples (PutEvenRow, AVX2 blend into the even positions, never past the row's last
  even) and zeros around; Lift97XYThin's plane transposes in 8 x 8 blocks (Tr8x8). Poisoned quick stress 2880 / 2880.
  1 thread, cl6 -> cl7 (homer, alternating): z-slices of the whole-level fields Hurricane 155.9 -> 128.5 ms (-18%),
  SCALE 868.5 -> 700.6 (-19%), Nyx 1e-2 z-slice -15%; eighths -4..-18%; y-slices -5..-10%; x-slices -1..-9%; boxes
  0..-7%; 16 threads within noise.

- Final A/B (homer, 1 thread best of 5 / 16 threads best of 7, order alternating per case), v7-margin -> cl7, 1
  thread: x-slices -17..-35% (Nyx 1e-2 42.2 -> 27.8 ms), y-slices -19..-40%, z-slices -17..-41% (SCALE 1e-2 582 ->
  377 ms, Hurricane 1e-4 156 -> 129 ms), 64^3 boxes -8..-23%, 32^3 boxes -2..-14%, 16^3 boxes -13..+2% (Nyx 1e-2
  +6% was noise: re-measured 4.29 -> 4.23 ms), single samples -4..-17%, eighths -15..-30%, parts at 1 1 1 -2..-25%; 16 threads mostly
  -0..-34% with +-10% noise (re-measured outliers: none slower).
- Whole decodes of cl7 vs v7-margin read -2..+4% at 1 thread: placement again (cl7 inserted functions into
  idx2V7Lift.cpp). 4-way (5 rotated rounds): with idx2V7Lift.cpp alone built with -falign-functions=64 on both sides
  (m4f, cl8f): Hurricane 1e-4 +1.2%, Hurricane 1e-2 -1.1%, Nyx 1e-2 -1.2%, Nyx 1e-4 -2.3%, SCALE -0.3%, Miranda
  -1.0%; cl8f vs v7-margin as it is: -1.7..+1.8% (cl8 without the flag: -0.8..+3.5%). The flag is kept (the lifting
  kernels' alignment set by their file alone); bytes same (Nyx, Hurricane, Miranda), quick stress 1440 / 1440.
- The IDX2V7_INLINE_LAMBDA macro (empty outside GCC / Clang) carries the always_inline attribute.

- Final checks (marie): full poisoned stress of srccl7p (cl7 = the final code but the macro / flag) 21600 / 21600 same;
  the final tree built with CUDA (sm_89, idx2App + idx2V7Tool: no errors), bench/v7part.sh with gpu on Nyx,
  Hurricane, SCALE, Miranda x 1e-2 / 1e-4 / 1e-6: same 996, DIFF 0.

## Summary

Goal: decode v7 parts faster on the CPU by writing only the values their lifting reads. Done on branch v7-clip (on
v7-margin, PR #17):
- Value placement clipped to each level's lifting box: rows (y, z) outside it skipped in every placement path (pair,
  brick buffer, generic), the pair path's x halves too; skipped leaves give their tail bits in bulk. The whole
  decode's loops are kept as they were by instancing each clipped loop twice (std::false_type / std::true_type,
  always inlined).
- Thin boxes (< 32 wide: x-slices) lifted along X on the plane transposed (Pipe with a lane per row: LiftRowX's
  arithmetic bit for bit), its transposes in 8 x 8 register blocks; FinishPart's low-pass insertion by row runs.
- idx2V7Lift.cpp built with -falign-functions=64: its kernels' alignment no longer follows the codec's size.
Checks: bench/v7partstress.py with NaN-poisoned window arrays (scratch builds; a box one sample short is caught):
21600 / 21600 parts bit for bit equal to the whole decode for each of the row, x-half, inline, thin-lifting and
low-pass / transpose steps; whole decodes byte-identical; bench/v7part.sh with gpu 996 same, 0 DIFF.
Times vs v7-margin (homer, 1 thread): slices -17..-41%, 64^3 boxes -8..-23%, eighths -15..-30%, 16-32^3 boxes
-2..-14%; 16 threads within noise or faster; whole decodes -1.7..+1.8% (code placement, see the log).
Left: E (GPU KRecon clipping, <= ~5% of a GPU part), F1 (window arrays sized to the box: Z lifting of x-slices,
~-5..-10% on x-slices only), the per-call setup (BuildLayout, ParseModel, the coarsest level's lifting: 10-20% of a
small part), the rANS symbols of the touched warps (the largest share of small 1e-4 parts).
