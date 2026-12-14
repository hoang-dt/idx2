# progress_v7_parts2

## Goal

Make v7 part decoding faster in three directions the user asked for (after progress_v7_clip.md, branch `v7-clip`
rebased on master 3efd1bf = PR #17 merged):
1. Per-call setup on the CPU: a 16^3 box at 1 thread is 4-7 ms, of which BuildLayout 3-21%, ParseModel 10-14%, the
   coarsest level's whole multi-pass lifting 8-26% (+ its warps' decoding), exponents / PartWarps / LevelStarts 3-5%
   (homer perf, cl8 build).
2. Narrower window arrays on the CPU: a level's window array sized to its lifting box (x out to the 16-sample halves,
   y / z exact) instead of whole bricks: less memory, and the Z lifting of thin boxes (x-slices) on fewer lanes.
3. GPU value placement: KRecon writes every value of a window brick's units; write only the box's (7-13% of a GPU
   part's kernel time, nsys).
Keep every part bit for bit equal to the whole decode (CPU: bench/v7partstress.py, NaN-poisoned scratch builds for
changes to what is written / read; GPU: bit for bit vs the previous build's GPU parts), whole decodes unchanged.

## Idea tree

- [x] P. Per-call setup (CPU)
  - [x] P1. BuildLayout leaner (reserve the per-unit vectors, no per-unit divisions, LevelStarts kept in the layout)
  - [x] P2. A process-wide layout cache per stream shape (Dims, F64, SepAxes, NLevels, SepBrick; a few entries, mutex):
        every call after the first on a shape skips BuildLayout (fields / time steps / parts share shapes)
  - [x] P3. ParseModel per thread: contexts already holding the "invalid" table not refilled; the same model bytes as
        the thread's last model: no rebuild
  - [x] P4. The coarsest level (decoded and lifted whole by every part): a process-wide cache of its lifted array,
        keyed by the exact bytes it depends on (header, its units' exponents, the model, its warps' segments); a hit
        skips its warps and its multi-pass lifting
  - [x] P5. Exponents: only the segments of the decoded warps' units
  - [x] P7. The plan's line norms (once per process: 24-35% of a one-part process) by impulse windows
  - [ ] P6. (if cold calls still matter) the coarsest level's lifting restricted to what the part needs (per pass)
- [x] N. Narrower window arrays (CPU)
- [x] G. GPU: KRecon places only the box's values of a window brick's units
- [x] C. Checks after each: poisoned stress (quick, then full at the end), bench/v7part.sh with gpu, whole decodes
- [x] T. Times: cold (one part per process) and warm (repeated parts) vs v7-clip, CPU 1 / 16 threads; GPU parts

## Log

- P1-P3 (cl10): BuildLayout without per-unit divisions, its vectors reserved, the levels' first units kept in the layout
  (ULo; LevelStarts per call gone); SharedLayout: the 2 most recent stream shapes' layouts per process (mutex), used by
  Decompress, PartGrid and DecompressPart (idx2V7Tool p / idx2App call PartGrid then DecompressPart: one layout instead
  of two); ParseModel per thread: a context's table state (unknown / invalid fill / model table) and the last model's
  bytes kept, the same model rebuilds nothing, another refills only the contexts it does not use that held a table.
- P4 (cl11 -> cl13): the coarsest level's lifted array in a process cache (2 entries, 256 MB per entry at most) keyed by
  the exact bytes it depends on (the header, the model region = warp directory + model, the exponents of its units,
  its warps' symbol segments and tails), used when the part is finer than the coarsest level (then that array is only
  read after its lifting): a hit drops its warps from the decode and FinishPart skips it. The part's own array of the
  level goes into the cache (no copy: cl11's copy into fresh pages cost 0.5-1.4 ms on a first call).
  bench/v7partstress.py --reps r (decoded r times per process, the last compared; idx2V7Tool p fills the output with
  NaN between repetitions): hits checked.
- P5 (cl12): the warp directory first, then only the exponent segments of the decoded warps' units and of the coarsest
  level's (0.3 -> 0.1 ms of a small part); the warps' segment offsets from the directory (the stream's state lengths
  read only for the decoded warps: 0.1 ms -> ~0); PartWarps checks one unit per brick and skips the levels below Sl;
  the value-chunk cost estimate over the part's warps only (16 threads).
- The model tables: allocated without a zero fill (every context's table is written before use).
- Plan norms (cl14, idx2BrickCoder.cpp GetLineNorms): a one-part process spent 24-35% of its samples in FusedLift<double>
  computing the subband weights' line norms (an impulse lifted along the whole line per position, outside the timed
  call: PartGrid builds the layout first). Now each impulse lifts a window of +-16 2^D around it (ends at multiples of
  2^D or the line's): the synthesis spreads < 4 2^D, the window's ends read zeros as the whole line's samples there,
  zeros add exactly 0 to the sum, so the same norms bit for bit; checked at runtime against the whole line at 2-4
  positions per (N, D) (any difference: all from the whole line), and exhaustively in a scratch build (every position,
  N = 1..300 and 14 larger, D = 0..8: 0 of 544572 differ). v1.2 and v7 encodes byte-identical to master (Nyx,
  Hurricane, Miranda).
- Times (homer, 1 thread; warm = best of 10 decodes in one process, cold = the first decode of a process, best of 5
  processes), cl8f (v7-clip) -> cl13: warm 16^3 boxes Nyx 1e-2 4.21 -> 0.65 ms, Nyx 1e-4 5.27 -> 0.94, Hurricane
  6.06 -> 1.28, SCALE 7.21 -> 2.62, Miranda 5.01 -> 0.10; 64^3 boxes 1.9-3x, slices 1.2-2.3x, eighths -3..-17%; 16
  threads 2-6x on small parts. Cold (the timed call after PartGrid): -3..-22%. Whole process (one part per process,
  wall, best of 7): cl8f -> cl14 Nyx box16 39.2 -> 34.6 ms, SCALE 55.3 -> 46.9, Hurricane 34.3 -> 32.5, Miranda
  31.3 -> 29.0.
- N (cl15): a part's level array = its lifting box (y / z exactly, x out to the 16-sample halves) on the levels LiftBox
  lifts, the window elsewhere (WinO: the array's origin, FinishPart / LvA / Values use it). Writers kept inside: the
  pair path (box rows and halves), the brick-buffer interleave (x clipped to the array: Bx0 / Bx1), the generic path
  (columns outside the array give only their tail bits; vector rows only when all columns are inside; a single
  coefficient written only inside). Poisoned quick stress (reps 2) 1440 / 1440; ASan scratch build (exact-size
  buffers, no pool) 864 / 864 clean, its negative control (arrays one row short in y) caught at the first part. Warm,
  cl14 -> cl15: x-slices -13..-29% (Nyx 1e-2 24.4 -> 17.4 ms; 16 threads -20..-28%), y-slices -2..-23%, eighths
  -2..-8%, boxes -1..-6%, z-slices +-2%.

- G (cl16, CUDA sm_89): KRecon / ReconUnit take a box (BLo..BHi, level coordinates; BHi.x < 0: none): the write-out
  computes per unit the subband grid's index range inside the box once and skips the values outside it (zeros of
  empty units too); DecodeWindows passes each level's lifting box (KWinGather reads nothing else of the level array),
  the whole decode passes none (through its function pointer, explicitly). GPU parts vs srcmg's (v7-clip's GPU code):
  600 / 600 bit for bit (bench/v7partstress.py --gpu --gpu-ref, 8 streams x 3 downsamplings x 25 regions; CPU parts
  600 / 600). Times (marie RTX 6000 Ada, IDX2GPU_V7REPS=20, 3 alternating rounds): parts -0.1..-9% (Nyx z-slices
  -9%, eighths -3..-9%, boxes -3..-6%, Hurricane ~-0.5%), whole decodes +-0.4%.

- Final checks (marie): full poisoned stress of the final CPU code with 2 decodes per process (12 streams x 6
  downsamplings x 150 regions x 1 / 16 threads): 21600 / 21600 same; the final tree with CUDA (sm_89):
  bench/v7part.sh with gpu on 4 fields x 3 tolerances: same 996, DIFF 0.

## Summary

Goal: faster v7 parts in three directions (per-call setup, narrower CPU arrays, GPU value placement). Done on
`v7-clip` (rebased on master 3efd1bf):
- Per-call setup (CPU): shared layouts per stream shape, per-thread model tables reused, the coarsest level's lifted
  array cached by exact bytes, only the needed exponent segments, warp offsets from the directory, the plan's line
  norms by impulse windows (bit for bit). Repeated parts (one process, 1 thread): 16^3 boxes 2.8-50x faster (Nyx 1e-2
  4.21 -> 0.65 ms), 64^3 boxes 1.9-3x, slices 1.2-2.3x; a one-part process 5-15% shorter (wall).
- Narrower arrays (CPU): the level arrays are the lifting boxes (x out to 16): x-slices -13..-29% more.
- GPU: KRecon writes only the box's values: GPU parts -0.1..-9%, whole decodes unchanged.
Checks: CPU parts bit for bit vs the whole decode with NaN-poisoned arrays and 2 decodes per process (quick runs per
step, a full run at the end), an AddressSanitizer build with exact-size buffers (and its negative control), GPU parts
bit for bit vs the previous GPU build, v1.2 / v7 encodes byte-identical, the norms exhaustively.
Left: P6 (the first call's coarsest-level lifting restricted per pass), the rANS symbols of the touched warps (the
largest share of a repeated small part now), GPU table decodes (KTopTableDec / KSegTablesDec7 ~80 us per part).
