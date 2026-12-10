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
- Serial setup before a decode's warp phase was 5-10% of 16-thread decodes (BuildLayout 0.4-2.9 ms, per-unit
  tables through the 10 MB unit array, a cache miss per warp for its state bits): Decompress keeps the layout and the
  decoder's per-unit geometry (dec_geo) for the last 4 shapes; time new setup work with IDX2V7_PROF's marks.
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
