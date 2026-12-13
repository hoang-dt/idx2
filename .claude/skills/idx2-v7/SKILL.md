---
name: idx2-v7
description: Work on the idx2 v7 CPU stream (progressive off, the speed mode: Source/Core/idx2V7Codec.cpp, idx2V7Lift.cpp, idx2V7Tool) - build, check bit-identity, profile, compare with SZx. Use when the user mentions "v7", "beat SZx", "idx2V7Tool", "fast CPU codec", "column order", "lift97", or changes idx2V7*.{h,cpp}.
---

# idx2 v7 (branch fast-cpu, worktree C:\Users\duongh\Desktop\idx2-fast, progress_idx2_szx.md)

Stream: v6's transform / weights / quantization (same PSNR), units brick-major (column order of bricks for plans
with a separable Z and XY levels), symbol set T (one symbol per existing child of a significant node, sibling
contexts), 32-lane warps with per-warp bits-back, rANS 32-bit / 16-bit words / 12-bit freqs, raw tails per unit in
raster order. Sizes vs v6: -0.4 .. +1.6% (Miranda 2^-8 the worst).

Warps (progress_v7_dec_split.md): one per 32768 symbols, no minimum count (the old floor of 64 warps cost ~140 B per
nearly empty warp: 6-9 KB per stream, 3x on Nyx baryon_density at 84 dB). The cut weighs symbols + coefficients / 4,
the coefficient term scaled down to the symbols' total at low rates (a warp's symbols decode serially). The decoder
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
  `d <bin> <raw> [threads]`, `dr <bin> [threads] [reps]` (repeated decodes), `lift nx ny nz f32|f64 [reps] [threads]`
  (lifting kernels, all phases). (The sepz / comm subcommands and the LB_PHASE / LB_ZCH / IDX2V7_HUGE tool knobs are
  gone.)
- homer has no cmake: build on marie only (wait for a running vs.sh session to finish first).
- Comparison with SZx: `fast/vs.sh <out.jsonl> "v7:<bin/idx2Bench-snapshot>:cpu7"` ON MARIE (SZx is ~20% slower on
  homer), `python -I fast/vssum.py <out.jsonl> --points`. Snapshot the bench binary first (bin/idx2Bench-v7x).

## Checks (speed changes must not change bits)
- `fast/refbuild.sh` (git archive of a commit in srcref -> bin/idx2V7Tool-ref), `fast/refid.sh <tool> [ks] [fields]
  [threads]` (streams identical? sizes, PSNR, speeds), `fast/decid.sh` (decodes of a ref stream identical?).
  Whole set vs a reference binary: Z:/idx2bench/one/csame.sh (40 streams + decodes, 1 and 16 threads), cpuid.sh,
  cpuspeed.sh / cpuspeed2.sh (interleaved, pinned; 16-thread outliers need 8-12 rounds), enc3.sh (with a copy of
  the reference binary as a noise control).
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
- Where a small part's time goes now (homer perf, 1 thread): decode 42-55% (symbols ~half, value placement ~half:
  `IDX2V7_PROF=1` prints "v7 dec part units Mcycles"), per-call setup 25-30% (BuildLayout, ParseModel, the coarsest
  level's whole multi-pass lifting), box lifting ~15%. At 16 threads / on the GPU, small parts are mostly fixed cost.
- CPU (DecompressT with a part_plan): window-sized level arrays; the warps address them through a shifted base
  (`LvA` = window - offset of its first position) and the window's strides (`LvRow`), so the placement paths are
  unchanged; per decoded warp only the runs of in-window units are placed (their first tail bit = the tail bits of
  the units before, as the value chunks compute them; runs cut at the chunk starts, run as tasks); FinishPart lifts
  each level's box in place in its window (LiftBox: Lift97XY per plane of the box, Lift97Z over the lanes from the
  box's first to its last row in 4096-lane chunks: one call per row was +18% on small boxes), the separable Z the same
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
- Only 9-12 of 16 passive OpenMP threads take a warp in a ~3 ms warp phase (they wake late on the shared host); the
  active policy is 4-6x slower there: balance work that late threads can pick up (tasks), not per-thread shares.
- Never add ISA flags to idx2Core's PUBLIC compile options: they reach the GPU library's host code (idx2Gpu links
  idx2Core) and changed GPU v6 decode by up to -4%. Scope them with set_source_files_properties (v7 sources only).
  Check GPU speed vs master after touching shared code: `fast/gpucheck.sh <tree>` (CUDA build into
  build-gpucheck, never `src`), then `fast/gab.sh [rounds] [fields]` (idx2GpuBench, A = srcmaster, B = srcfast;
  GPU 1; bytes must match; geomean B/A).
