---
name: idx2-v7
description: Work on the idx2 v7 CPU stream (progressive off, the speed mode: Source/Core/idx2V7Codec.cpp, idx2V7Lift.cpp, idx2V7Tool) - build, check bit-identity, profile, compare with SZx. Use when the user mentions "v7", "beat SZx", "idx2V7Tool", "fast CPU codec", "column order", "brick order", "tiles or stripes", "region of interest decodes too many bricks", "lift97", or changes idx2V7*.{h,cpp}.
---

# idx2 v7 (branch fast-cpu, worktree C:\Users\duongh\Desktop\idx2-fast, progress_idx2_szx.md)

Stream: v6's transform / weights / quantization (same PSNR), units brick-major, the bricks of a level in v1.2's
order (progress_v7_tiled.md; header Flags 15, older streams of the x-fastest order (Flags 7) refused with "re-encode
it"): v7's plan is built from a v1.2 idx2_file, which keeps BricksOrderStr per level (host_plan.BrickOrder);
BuildLayout (V12BrickOrder) numbers bricks with idx2::GetLinearBrick(Order, Len, B3), the same function the v1.2 files
use: tiles at every scale, the lowest bit z. Column order (separable Z, XY levels): a column's bricks stay together,
the columns in v1.2's order of (x, y) (its bits without z). Symbol set T (one symbol per existing child of a
significant node, sibling contexts), 32-lane warps with per-warp bits-back, rANS 32-bit / 16-bit words / 12-bit freqs,
raw tails per unit in raster order. Sizes vs v6: -0.4 .. +1.6% (Miranda 2^-8 the worst).

Warps (progress_v7_dec_split.md): one per 32768 symbols, no minimum count (the old floor of 64 warps cost ~140 B per
nearly empty warp: 6-9 KB per stream, 3x on Nyx baryon_density at 84 dB). The cut weighs symbols + coefficients / 4,
the coefficient term scaled down to the symbols' total at low rates (a warp's symbols decode serially). Per level its
share of the warps, cut at the brick (column) starts that make the largest warp the smallest (binary search on the
bound, greedy packing): equal-cost targets had left a coarse level's warps up to 1.4x the mean under v1.2's order
(Nyx 1e-2: GPU parts +10..26%, KBfs7 lasts as long as the longest warp; gstat in Z:/idx2bench/v7tiled). The decoder
splits a large warp's value placement (work estimated per group, column / brick / unit-brick, from the exponents;
split above 2 x total / (4 threads)) into chunks at group starts, run as `omp task`s: the owner decodes the symbols,
computes the chunks' tail offsets (LeafTailBits) and runs chunk 0; threads out of warps take the rest.
IDX2V7_PROF prints "value chunks: N warps split into M chunks, K run by other threads". 1 thread / high rates: no
split, the old path.

## Build / run (marie; tree srcfast)
- `bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srcfast`, then on marie
  `bash /home/scratch.duongh_ent/idx2bench/fast/build.sh idx2V7Tool idx2Bench` -> bin/idx2V7Tool-srcfast (built
  with -g; flags -mavx2 -mbmi2 -mlzcnt -mprfchw, no -mfma: FMA would change the lifting's rounding).
- `idx2V7Tool c <raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]` (JSON: bytes, psnr, enc/dec MB/s),
  `d <bin> <OUT raw> [threads]` (WRITES the decoded array to its second argument: never give it an input data file;
  on 2026-12-10 `d s.bin <data>/100x500x500/Pf48.bin.f32` overwrote the shared Hurricane P field, restored from the
  SDRBench archive: `tar -xz --occurrence=1 100x500x500/Pf48.bin.f32`, exact member name, a `*Pf48*` wildcard also
  matches QGRAUPf48), `dr <bin> [threads] [reps]` (repeated decodes), `lift nx ny nz f32|f64 [reps] [threads]
  [phase mask: 1 fxy 2 fz 4 ixy 8 iz]` (lifting kernels), `zsep nx ny nz passes [reps] [threads] [chunk,...]`
  (inverse separable Z sweep alone + a read-modify-write pass: the memory ceiling).
- homer (same CPU as marie, idx2 1-thread times within ~2%): build with Z:/idx2bench/one/hbuild.sh <tree> <tag>
  (venv cmake); its 16-thread times are ~10% slower and noisy: A/B by alternated rounds (one/hab.sh).
- Comparison with SZx: `fast/vs.sh <out.jsonl> "v7:<bin/idx2Bench-snapshot>:cpu7"` ON MARIE (SZx is ~20% slower on
  homer), `python -I fast/vssum.py <out.jsonl> --points`. Snapshot the bench binary first (bin/idx2Bench-v7x).

## Checks (speed changes must not change bits)
- `fast/refbuild.sh` (git archive of a commit in srcref -> bin/idx2V7Tool-ref), `fast/refid.sh <tool> [ks] [fields]
  [threads]` (streams identical? sizes, PSNR, speeds), `fast/decid.sh` (decodes of a ref stream identical?).
  Whole set vs a reference binary: Z:/idx2bench/one/csame.sh (40 streams + decodes, 1 and 16 threads), cpuid.sh,
  cpuspeed.sh / cpuspeed2.sh (interleaved, pinned; 16-thread outliers need 8-12 rounds), enc3.sh (with a copy of
  the reference binary as a noise control).
- homer scripts (Z:/idx2bench/one, run through ssh with `bash <script>`; streams cached in /tmp/idx2bench/hprof):
  `hid.sh <ref> <new> "<threads>" f:k ...` (4 timed fields: decodes identical? else max diff / PSNRs), `hid2.sh
  <ref> <new> "<threads>" relpath:nx:ny:nz:f32|f64:k ...` (any field of the shared data dir; hid2run.sh: 15 fields),
  `hab.sh <A> <B> <rounds> f:k:th ...` (alternated decode A/B, medians, per-round ratios), `habe.sh` (env A/B),
  `hprof.sh <tool> f:k:th ...` (best-of-5 dr + IDX2V7_PROF lines; "v7 dec pre ms" = layout, "v7 dec ms" phases incl.
  the serial setup marks), `hdperf.sh <tool> f k th` + `hdann.sh <sym>` (perf), `liftab.sh` / `liftperf.sh` (lift
  micro-benchmark A/B / perf), `hpstat.sh` (perf stat GHz / IPC at 1 vs 16 threads), `hencid.sh` (streams vs master).
- Stage profiles: IDX2V7_PROF=1 (`fast/run1.sh`, `prof2.sh <tool> f:k:th ...` all lines, `encprof.sh` encoder unit
  stages, `encstab.sh <tool> f k th "ENV=a" ...`, `sepab.sh` dec/enc ms per env set, `scal.sh <tool> f k 1 2 4 8 16`
  thread scaling). Decoder lines: "dec ms" (phases), "dec balance" (busiest vs average thread), "level 0: fill".
- A/B: `envab.sh <tool> "ENV=a" "ENV=b" f:k:th ...` (alternated, best of ROUNDS=3; envab5.sh: 5), `decab.sh <tool>
  <th> f:k ...` (vs bin/idx2V7Tool-ref built by refbuild.sh from `git archive <commit>` into srcref), `decvar.sh
  <tool> VAR <th> f:k ...` (decodes with VAR=0 vs default identical?), `psnrab.sh` (bytes / PSNR per env).
  marie is shared (load 5-7 from other users): +-3% noise per A/B, SZx's 16-thread numbers swing +-20% between
  sessions (compare medians over sessions).
  perf: skill idx2-v7-perf (homer).
- Decoder A/B vs master (bin/idx2V7Tool-m0f9; scratch tree srcwarp = master + env WOV_MIN / WOV_SYMS for the old
  encoder's floor and symbols per warp): `fast/splitid.sh <tool>` (identity at 1 / 8 / 16 threads, sizes),
  `fast/splitdab.sh <tool> <th> f:k ...` (decode only, ref / new alternated N times, medians + warp phase; OWN=1: each
  tool its own stream), `fast/splitab.sh` + `splitab.py` (idx2Bench rounds, rotated), `fast/splitgpu.sh <tree>` (CPU
  streams decoded on the GPU: PSNR), `fast/splitgput.sh <tree>` (GPU decode time of master's vs <tree>'s CPU streams,
  one binary, `IDX2GPU_V7REPS=N idx2App --decode <stream> --gpu` prints best / median; GB=build-gpu86 ARCH=86
  IDX2BENCH_GPU=0 runs on an A6000 when GPU 1 is taken: check `nvidia-smi` first, other users run jobs on it).
  Run detached with `fast/bg.sh <name> <cmd>` (log + .done marker in Z:/idx2bench/one).
- A CPU encoder change that moves warp boundaries changes the GPU decode time of its streams: the GPU's rANS
  kernel (KBfs7, one CUDA warp per stream warp) lasts as long as the longest warp (~0.7k clocks per step on the
  A6000); IDX2GPU_V7STAT=<csv> prints per-warp steps / clocks.

## Knobs (env): diagnostics only
IDX2V7_PROF=1 (stage times), IDX2V7_WARPSTAT=<file> (per-warp dump). Everything else is constant code since
progress_idx2_onecodec.md (the ~50 IDX2V7_* A/B knobs and their alternative paths are gone: 3D column order, the
overlapped level-0 lift, inverse Z first, the old separable Z / register X lifting, scalar / division rANS encoders,
...; get them from git history before gpu-v7 15152a6 to re-run an old experiment). Stream: Version 7, Flags 7
(idx2v7::StreamFlags) only; Decompress / Peek refuse anything else. New experiments: a branch + an A/B of two
builds (fast/refid.sh, envab-style scripts need a knob, which the codec no longer has).

## Parts (region / resolution decoding, progress_v7_partial.md)
- API (idx2V7Codec.h): `part` {First, Last (inclusive), Down (levels per axis)}, `PartGrid` (the v1.2 decoder's
  output grid: GetGrid's rounding), `DecompressPart` (the whole volume at full resolution goes to `Decompress`).
  idx2App --decode takes --first / --last / --downsampling for v7 (CPU and --gpu); `idx2V7Tool p <bin> <out|-> fx fy
  fz lx ly lz dx dy dz [threads] [reps]` prints the grid and the best time.
- Plan (idx2V7Format.h, shared with the GPU): `PlanPart` = v1.2's Decode windows (output level Sl = least downsampling
  of the halved axes, capped at the coarsest; per level the exact positions Ex, whole along separable axes; the
  lifting box B = [Ex's first even - 4, Ex's last rounded up to even + 3] (PartMargin 4, the least that is exact:
  the inverse 9/7 = 4 steps of radius 1), a box at a face reaching 7 / starting at (LD - 9) & ~1 at most (the
  order-2 extrapolation reads 1, 3, 5 samples in); the coarser level's Ex = B's even positions but its first; the
  window = the bricks meeting B; the coarsest level whole); `PartWarps` = the warps with a unit whose brick meets its
  level's window. Warps never straddle levels. Margin 12 (until progress_v7_margin.md) gave boxes ~4x larger at the
  coarse levels and up to 2.5x slower small parts (1 thread). `bench/v7partstress.py` (random regions at faces /
  corners, CPU bit for bit vs the whole decode, GPU vs the CPU and vs another build's GPU) caught margin 3 and every
  face constant minus one: run it after any change to PlanPart, FinishPart, LiftBox or DecodeWindows.
- The brick order sets which warps a part decodes (progress_v7_tiled.md). v1.2's order (since v7-tiled): x-slices
  decode fewer warps than the old x-fastest order, y / z slices and centred boxes / eighths more (v1.2's lowest bit is
  z: a 3-4 brick warp at 1e-4 spans two z layers; at 1e-2 a ~200-brick warp is a cube that slices cross). First calls
  at 1 thread vs the x-fastest order: x-slices 0.79..1.0x, y-slices up to 1.19x, z-slices up to 1.37x (Nyx 1e-4),
  centred 64^3 / eighths up to 1.13x; Hurricane / SCALE 1e-4 within +-5% (a column per warp). Only smaller warps buy
  that back: 2x warps +0.3% bytes at 1e-4 / +0.7..1.1% at 1e-2, one brick per warp +0.85% (Nyx 1e-4) / +2.5%
  (Miranda 1e-4), impossible at 1e-2 (+8..220%); simulate first (bench/v7ordersim.py: orders "v12", "v12@2",
  "ideal" = a warp per brick, "!eq" = the older equal-target cuts; it matches the decoder's warp counts).
  At 1 thread the decoder takes warps (whole decodes and parts) per level in x-fastest order of their first brick:
  consecutive y / z neighbours write other 4 KB pages (column order: a Hurricane column writes ~1600 pages of the
  caller's output; the stream order cost 2.5% on Hurricane 2^-12 whole decodes). Placing a part's bricks inside a warp
  in x-fastest order too (srctl6) gained nothing measurable: not kept.
- 1-thread whole-decode differences of +-2% between two builds are usually placement, not the change: check with
  perf by symbol (unchanged lifting kernels moving +-1.5% each way), `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=4096`
  (a neutral heap layout: SCALE 2^-16 +1.4% -> 0.0%, the base's default layout was the lucky one), and a placebo
  build of the base with an unused padding function (`asm volatile(".skip N")`) before the codec's code.
  To tell a stream property (e.g. the brick order) from placement, use ONE binary for both streams: a diagnostic copy
  with an env switch (IDX2V7_DIAG_ORD in Z:/idx2bench/v7tiled/idx2V7Codec_ordenv8.cpp, never committed), same-length
  env values in both runs (the env size moves the stack).
- Lifting scratch on 4 KB-aligned blocks (`row_scratch`, rows `RowLanes` = 64-byte multiples apart): Lift97XY's even
  / odd halves (EO), Lift97ZSep's working rows T / B, Lift97XYThin's transposed plane; the decoder's column buffer
  (dec_ws::ColBuf) is rounded up to 64 bytes inside its vector. As thread_local std::vectors they were 16-byte aligned
  wherever the heap put them (the heap layout depends on the stream's buffer sizes): EO cost Nyx 2^-8 1 thread 193.5 vs
  197.6 ms (oeoff.sh); Lift97ZSep's rows at 16 / 48 mod 64 (256-bit accesses split lines) cost SCALE 2^-8 +2%,
  Hurricane 2^-8 +2.3%, 2^-16 +0.5..1.3% at 1 thread, nothing at 16 threads (progress_v7_scratch.md, zoff2.sh).
  Pipe's / PipeInvSeg's LE / RE stay vectors: no effect at any offset, and moving them to row_scratch made gcc leave
  Pipe<Lift97ZSep> out of line (SCALE / Hurricane 2^-8 1 thread +1.4%: code, not data).
  Method for "does this buffer's placement matter": ONE binary with a diagnostic byte offset into the block from the
  environment (IDX2V7_DIAG_ZOFF / POFF in Z:/idx2bench/v7tiled/idx2V7Lift_offS.cpp, never committed), same-length
  values ("0016", "0048"), offsets that split lines (16 / 48 mod 64) AND ones that only move the 4 KB position
  (0 / 32 / 1024 ...): offsets that are multiples of 32 alone say nothing about alignment. Where a buffer sat in a given
  build: a print of address mod 64 / 4096 per buffer when its pointer changes (idx2V7Lift_diagal.cpp, IDX2V7_DIAG_AL).
  A build that is slower at every offset than the base is slower by its code (nmdiff: which symbols changed size or
  went out of line), not its data.
- Stores of the value placement: whole decodes stream (`VStream`: no read for ownership, the level array is read
  back only by the lifting), parts store plainly (FinishPart reads the window right after) except a level whose
  window is >= 32 MB (`LvStream`, StreamWinBytes): with plain stores into a big window the brick order decided the
  time. Hurricane's rows are 2000 bytes (16 mod 64): a 128-byte brick row shares a 64-byte line with each x
  neighbour; in x-fastest order the neighbour found it in L3, in v1.2's order it was re-read from DRAM (+5% on
  Hurricane 1e-2 z-slices, the same 45 warps). Fields with 64-byte aligned rows (Nyx 512, SCALE 1200, Miranda 384)
  never showed it. The pair path streams only in its unclipped instance (clipped rows keep plain stores).
- Counters on homer (Zen 2, `perf stat -e ...`): `ls_refills_from_sys.ls_mabresp_lcl_dram` / `_lcl_cache` (L3) /
  `_lcl_l2`, `l2_cache_req_stat.ic_dc_miss_in_l2`, `ls_l1_d_tlb_miss.tlb_reload_4k_l2_miss` / `_2m_l2_miss`,
  `l2_request_g1.rd_blk_x`. The generic `LLC-*` / `ls_dmnd_fills_from_sys.*` names do not exist there. A cost that
  moved with the order but not the miss count: look at where the misses are served (L3 vs DRAM), not how many.
- Where a small part's time goes now (homer perf, 1 thread, after progress_v7_clip.md): the symbols of the touched
  warps (rANS, the largest share at 1e-4), value placement (only the box's rows now), per-call setup (BuildLayout
  3-8%, ParseModel 2-7%, the coarsest level's whole multi-pass lifting ~5-8%), FinishPart. An x-slice is lifting-bound
  (Lift97XYThin + Lift97Z). `IDX2V7_PROF=1` prints "v7 dec part units Mcycles" (symbols vs values) and whether the
  coarsest level came from the cache, but inflates large
  parts several-fold: compare its ratios, not its times. At 16 threads / on the GPU small parts are mostly fixed cost
  (GPU: KBfs7, the slowest touched warp, 55-69% of the kernel time; KRecon 7-13%).
- Value clipping (progress_v7_clip.md): DecompressT keeps per level CLo / CHi (the lifting box on NewLiftLevel levels,
  else the window); Values places only the box's rows (y, z) and, in the pair path, the x halves meeting it; the
  skipped leaves give their tail bits in bulk (LeafBits / LeafTailBits8). Out-of-box window samples stay unwritten:
  FinishPart, LiftBox and the output must read nothing outside the box (the separable sweeps lift whole lines
  independently). Each clipped loop is a generic lambda instanced with std::false_type (the whole decode's loop as it
  was) and std::true_type, `__attribute__((always_inline))`. LiftBox lifts boxes < 32 wide with Lift97XYThin (Y
  first, then X on the plane transposed: Pipe's short-line path = LiftRowX's arithmetic bit for bit).
- Per-call state kept across calls (progress_v7_parts2.md): SharedLayout (the 2 most recent stream shapes' layouts per
  process; PartGrid and DecompressPart share one), ParseModel's per-thread tables (each context's state + the last
  model's bytes), the coarsest level's lifted array (CoarseFind / CoarseStore: 2 entries, keyed by the exact bytes it
  depends on; used when the part is finer than the coarsest level). Only the exponent segments of the decoded warps
  (and of the coarsest level) are decoded for a part. Timing with `idx2V7Tool p ... threads reps`: reps > 1 measures
  repeated parts (the caches hit from the second; the output is NaN-filled between reps), reps 1 in fresh processes
  the first call (PartGrid already built the layout and the plan's norms: time the whole process for a one-shot).
- More per-process state for parts (progress_v7_parts3.md): the coarsest level of a stream's first part is decoded and
  lifted by boxes (PlanPart's CPasses / CBLo / CBHi / CWLo..; idx2::InverseBrickLiftBoxes; the GPU ignores them), the
  coarsest-level cache then holds a marker and the second part decodes the level whole and stores it. The warp cache
  (warp_stream / warp_entry: 256 MB LRU, 2 streams, keyed exactly by header + model region + exponent table, then per
  warp by its exponents + symbol segment) gives repeated parts their warps' leaf bytes and lanes' final states (a hit
  clears the frames: no round runs; the leaf bytes are read in place from the entry, stored with 8 bytes of 0xFF
  padding, and the units' first tail bits (UTail) come from it: a hit no longer copies MBs of leaf bytes or counts
  the tail bits of a warp's other units); an uncached warp counts tail bits only up to its last unit in the window;
  from a stream's second part a session (directory, exponents, offsets, warp boxes)
  skips the per-call parsing. Test every cache path: bench/v7partstress.py --reps 1, 2 and 3 (stcpu.sh REPS=...);
  `idx2V7Tool ps` times a sequence of shifted parts in one process (a viewer). A first call's time can move 2-3% with
  an unrelated small heap allocation (traced on SCALE's z-slice): re-measure such single cases in alternating rounds.
- A part's level arrays are its lifting boxes on the levels LiftBox lifts (y / z exactly, x out to the 16-sample
  halves; WinO = each array's origin), the window elsewhere: any new writer must stay inside (pair path: box rows and
  halves; brick-buffer interleave: Bx0..Bx1; generic path: columns outside give only tail bits). Check new writers
  with an AddressSanitizer scratch build whose `scratch` allocates exact sizes without the pool (posix_memalign / free):
  the pool hands out larger buffers that hide overruns. Keep the pool's documented 64 bytes of slack in that copy
  (posix_memalign(Bytes + 64), Z:/idx2bench/v7tiled/idx2V7Codec_asanS2.cpp): EncodeUnit's 256-bit loads read up to 28
  bytes past a level array by design, and without the slack ASan aborts the encoder on m2d-s (2D) in master too. Lifting
  changes: give the ASan copy an exact-size row_scratch as well (idx2V7Lift_asanS5.cpp: posix_memalign(N), a fresh
  block per size), or the 4 KB rounding hides row overruns.
- Poison check for any change to what a part writes or reads: a scratch copy with `std::fill_n(LvW[L], ..., NaN)`
  after the window allocation in DecompressT (never committed), then `bench/v7partstress.py` (via stcpu.sh-style
  loops); a box one sample short gives 16-46 DIFF of 72 regions, so a clean run means no unwritten sample is read.
- CPU (DecompressT with a part_plan): window-sized level arrays; the warps address them through a shifted base
  (`LvA` = window - offset of its first position) and the window's strides (`LvRow`), so the placement paths are
  unchanged; per decoded warp only the runs of in-window units are placed (their first tail bit = the tail bits of
  the units before, as the value chunks compute them; runs cut at the chunk starts, run as tasks); FinishPart inserts
  the coarser box's low pass by row runs (PutEvenRow) and lifts each level's box in place in its window (LiftBox:
  Lift97XY per plane of the box, Lift97XYThin when it is < 32 wide, Lift97Z over the lanes from the box's first to its
  last row in 4096-lane chunks: one call per row was +18% on small boxes), the separable Z the same
  way (Lift97ZSep chunks), then samples the grid. Column-order Z (PerLevelZ), the fused center and the empty-brick
  skips are off for parts.
  A full-resolution part equals the whole decoding's samples bit for bit (decodes below 4 threads on separable-Z
  fields; at 4+ threads the whole decoder lifts Z per level: last-bit differences); a coarser part equals the whole
  volume's part at the same downsampling.
- Check: `bench/v7part.sh <idx2App> <idx2V7Tool> [fields] [tols] [gpu]` (fields also `path:nx:ny:nz:f32|f64`;
  V7PART_DIR work dir; GPUENC=1 GPU-encoded streams): 708 / 708 "same" on 4 fields x 3 tolerances, 249 on 2D / odd
  sizes. Times: `bench/v7parttime.sh <idx2App> <idx2V7Tool> [fields] [tols] [cpu|gpu|both] [reps]` (env
  V7PART_STREAMS, PIN="taskset -c 32-47"; CPU A/Bs on homer: stage binaries and streams on the shared scratch).
  Homer, best of 5, ratio to the whole decoding: 64^3 box 0.03-0.16x (1 thread) / 0.05-0.34x (16), eighth
  0.28-0.64x / 0.33-0.79x, ds 1 1 1 0.15-0.50x / 0.25-0.61x; basilisk 6.3 GB 1e-4: whole 298 ms (16 threads), one
  z-slice 40 ms, 64^3 box 20 ms (2856 / 149 / 28 ms at 1 thread). Small parts of 1e-2 streams decode most of their
  few, large warps.

## Pitfalls
- A stream format change makes cached streams stale everywhere: bench/v7part.sh copied the base's
  /tmp/idx2bench/v7part streams into its work dir (now only if the tested build reads them), Z:/idx2bench/v7p holds
  x-fastest (Flags 7) streams, v7t / v7t6 the v1.2-order ones. Compare an order change by decoded samples (each build
  decodes its own stream: equal md5), never by stream bytes. The part stress (v7partstress.py) can keep the base's
  whole-decode references (the samples do not depend on the order).
- Even with -falign-functions=64, a change elsewhere in idx2V7Codec.cpp moves the lifting kernels to other offsets mod
  4096 (L1i / op-cache sets next to the warps' hot loops): 1-thread whole decodes of SCALE / Hurricane swing by
  +-2-3% between builds of unchanged kernels (perf: the extra samples in Step4V / StepRowV / ScaleToV; SCALE 2^-8 +3.2%
  in one build, +0.1% in the next). Check `nm -C <bin> | grep Step4V` (address % 4096) and a base-vs-copy control
  before blaming a change.
- The four benchmark fields have plane sizes that are multiples of 8 (500^2, 384^2, 512^2, 1200^2) and even row
  widths: kernel tails and odd extents are never exercised by them. Check encodes AND decodes against master on odd
  fields too: /tmp/idx2bench/v7edge on marie (hurodd-tc 489 x 333 x 97, nyxodd-t 301 x 257 x 199, m2d-s 384 x 384 x
  1) and qmcpack 69 x 69 x 33120 (progress_v7_szx_port.md pidf2.sh). #13's vector tails (e98f7c9) recomputed the last
  vector of a row from the input: the forward separable Z sweep scales a row in place (ScaleToV(B, B)), lanes were
  scaled twice and the odd field's stream decoded with max error 28.4 instead of 2.43, unnoticed by #13's checks.
  A vector-tail kernel must say whether its output may be its input, and handle that case.
- thread_local buffers read inside an OpenMP region are the WORKER's (empty) copies: pass raw pointers in.
- Shared std::atomic profile counters updated per round cost 1.5x at 16 threads: count per warp, publish once.
- The coarsest multi-pass level lifts a lattice strided along z too (v6 coefficients): it does not commute with a
  separable Z; single-pass levels do.
- Register-pipelined column walks (Y / Z lifting) lose to the lag-1 row window: power-of-two row / plane strides
  alias a band of rows into the same L1 / L2 sets.
- Python patch scripts through a bash heredoc turn backslash-n in C strings into newlines: use the Write tool for
  patch files, or fix with Edit.
- csh on marie: loops / $VAR / env prefixes (`ROUNDS=3 bash ...`) / redirects in the ssh string fail: put them in a
  script on Z: (a background session launched with an env prefix dies at once: "ROUNDS=3: Command not found").
- Lifting kernels: power-of-two chunk rows (1024 floats) of the separable Z overflow L2 (2 buffers x NZ rows): size
  chunks to L2 (SepChunk); the Pipe's 16-row end windows cost 33-65% extra on short passes (49-98 rows): gone.
- A streaming separable Z at 1 thread is limited by DRAM latency of its short strided row runs (prefetch 2 rows
  ahead helps); per-column Z in cache at 1 thread is still slower than the final sweep (arithmetic, not memory).
- Writing a column's Z output straight to the level array chunk by chunk is 5-9% slower than the bulk copy (each
  plane's rows written in several visits).
- 16-thread per-warp profiles show ~3.1 / 6.3 ms outliers (preemption on the shared host), not cost-model errors.
- Decodes below 4 threads differ in the last bits from decodes at 4+ threads on fields with a separable Z (one final
  Z sweep vs per-level Z in the warps' columns): compare a new decoder with the reference at the same thread count.
- At load 20+ on marie, 16-thread idx2Bench rounds swing +-10% even on byte-identical streams and code paths; decoder
  A/Bs: alternate ref / new many times (splitdab.sh) and read the warp phase ("decode" in "v7 dec ms") too.
- IDX2V7_WARPSTAT is filled only with IDX2V7_PROF=1 (all zeros otherwise).
- A difference "of the range" over a coarse reference can be meaningless: at downsampling 12_12_12 a part is one sample
  and its reference's range is 0 (bench/v7partstress.py divided an absolute 0.004 by nothing and flagged GPU parts at
  "0.4% of the range"). Normalize by the data's range (the full-resolution reference's), as the script now does.
- Code placement swings whole decodes by +-2-3.5% at 1 thread (Hurricane / SCALE / Nyx): a change to idx2V7Codec.cpp
  moved the unchanged lifting kernels of idx2V7Lift.cpp (next in the link). Since progress_v7_clip.md idx2V7Lift.cpp
  is built with `-falign-functions=64` (Source/Core/CMakeLists.txt), so its kernels' alignment depends on that file
  only. Before blaming a change for a whole-decode slowdown: perf by symbol (which function took the time), `nm -C
  <bin> | grep Lift97` (address % 64 on both sides), and both sides rebuilt with `-DCMAKE_CXX_FLAGS=-falign-functions=64`
  (diagnostic only).
- A generic lambda over a hot loop that GCC leaves out of line (perf: an `.isra` clone named after the lambda) keeps
  the captured tail position Pr in memory: +2% on Hurricane's whole decode. Mark such lambdas
  `__attribute__((always_inline))` (idx2V7Codec.cpp is GCC / Clang only).
- A wait loop that greps ssh output for a marker file's name matches the "cannot access" error too: test with
  `test -e <file> && echo PRESENT`.
- Only 9-12 of 16 passive OpenMP threads take a warp in a ~3 ms warp phase (they wake late on the shared host); the
  active policy is 4-6x slower there: balance work that late threads can pick up (tasks), not per-thread shares.
- Never add ISA flags to idx2Core's PUBLIC compile options: they reach the GPU library's host code (idx2Gpu links
  idx2Core) and changed GPU v6 decode by up to -4%. Scope them with set_source_files_properties (v7 sources only).
  Check GPU speed vs master after touching shared code: `fast/gpucheck.sh <tree>` (CUDA build into
  build-gpucheck, never `src`), then `fast/gab.sh [rounds] [fields]` (idx2GpuBench, A = srcmaster, B = srcfast;
  GPU 1; bytes must match; geomean B/A).
- Serial setup before a decode's warp phase was 5-10% of 16-thread decodes (BuildLayout 0.4-2.9 ms, per-unit
  tables through the 10 MB unit array, a cache miss per warp for its state bits): SharedLayout keeps the layout and the
  decoder's per-unit geometry (dec_layout: layout + dec_geo, the existing-children tables and brick indices) for the
  2 most recent shapes, parts and whole decodes alike; a whole decode decodes the exponents with the model's tables in
  one parallel region and its warps check their own state words; time new setup work with IDX2V7_PROF's marks.
- Whole-decode-only paths (off for parts, `Pp` set): the coarse levels' lifting as work items in the warp phase
  (Overlap), streaming stores of placed values (VStream), thread pinning (thread_binding), OutZ (float transform of
  float64 data converted in level 0's Z), the 1-thread XY + Z single sweep (Lift97XYZInv1, inside LiftLevel), the
  fused scale stages (LiftLevel's ZScale / PreScaled; LiftBox keeps the unfused calls). A change to one of them needs
  only the whole-decode identity check; a change to shared code (leaf bytes, Vals8, the symbol steps) needs both that
  and bench/v7partstress.py.
- Lifting kernels at 1 thread are compute / store-port bound (5.5-7 GB/s vs a 19 GB/s read-modify-write): fusing
  passes that keep the store count (the Z sweep's arrival + Step4V + final) gains nothing; a row's first access at its
  end (a vector tail computed before the loop) defeats the hardware prefetcher (x1.11 on rows from memory).
- Stopping a detached run (one/bg.sh) on homer / marie: `ssh host "bash -c 'true; pkill -f one/t58.sh; ...'"` kills
  its own `bash -c` wrapper first (its command line holds the pattern) and nothing else runs: put the kill commands
  in a script file (one/psx.sh lists the bench processes) and check with ps afterwards. one/envmulti.sh writes
  /tmp/idx2bench/hprof/envmulti.txt: two envmulti runs on one host at once corrupt each other's tables (a leftover
  run showed up as impossible minima, e.g. 76 ms for a 1-thread Nyx 2^-16 decode).
- A big lambda inside a lambda (a round body run as `[&] { ... }()` inside a per-warp lambda) was NOT inlined by
  gcc 13 (a 15 KB function): its locals became closure references in memory, 1 thread x1.04..1.06. Mark such inner
  lambdas `[&]() __attribute__((always_inline)) { ... }` and check `nm -C --size-sort -S <bin> | grep lambda`.
- Detached runs (one/bg.sh, nohup bash -c) on marie get PATH with /home/scratch.duongh_ent/miniforge3/bin first: its
  python3 has no matplotlib (bench/figures/make_figures.py fails); a direct ssh shell gets /usr/bin/python3 (matplotlib
  3.6.3). Run figure steps from a direct ssh shell or call /usr/bin/python3 explicitly.
- Code-layout / inlining sensitivity (~1-1.5 % at 1 thread): new code in idx2V7Lift.cpp changed gcc's inlining of
  the existing kernels (Pipe out of line from Lift97XY, Lift97ZSep / Lift97Z split) and slowed Hurricane / SCALE on
  paths it did not touch. Check two builds with one/nmdiff.sh <tool A> <tool B> (idx2v7 symbols whose size differs);
  put new lifting code in idx2V7LiftSeg.inl (its own translation unit: idx2V7LiftSeg.cpp includes idx2V7Lift.cpp
  under IDX2V7_LIFT_SEG_TU; extern template for the kernels it calls). The v7 sources build with
  -falign-functions=64. A change that only removes work can still read +-1.5 % on one point (Miranda 2^-8): repeat.
