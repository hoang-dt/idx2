---
name: idx2-v7
description: Work on the idx2 v7 CPU stream (progressive off, the speed mode: Source/Core/idx2V7Codec.cpp, idx2V7Lift.cpp, idx2V7Tool) - build, check bit-identity, profile, compare with SZx. Use when the user mentions "v7", "beat SZx", "idx2V7Tool", "fast CPU codec", "column order", "lift97", or changes idx2V7*.{h,cpp}.
---

# idx2 v7 (branch fast-cpu, worktree C:\Users\duongh\Desktop\idx2-fast, progress_idx2_szx.md)

Stream: v6's transform / weights / quantization (same PSNR), units brick-major (column order of bricks for plans
with a separable Z and XY levels), symbol set T (one symbol per existing child of a significant node, sibling
contexts), 32-lane warps with per-warp bits-back, rANS 32-bit / 16-bit words / 12-bit freqs, raw tails per unit in
raster order. Sizes vs v6: -0.4 .. +1.6% (Miranda 2^-8 the worst).

## Build / run (marie; tree srcfast)
- `bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srcfast`, then on marie
  `bash /home/scratch.duongh_ent/idx2bench/fast/build.sh idx2V7Tool idx2Bench` -> bin/idx2V7Tool-srcfast (built
  with -g; flags -mavx2 -mbmi2 -mlzcnt -mprfchw, no -mfma: FMA would change the lifting's rounding).
- `idx2V7Tool c <raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]` (JSON: bytes, psnr, enc/dec MB/s),
  `d <bin> <raw> [threads]`, `dr <bin> [threads] [reps]` (repeated decodes), `lift nx ny nz f32 [reps] [threads]`
  (lifting kernels; LB_PHASE bits), `sepz nx ny nz passes [reps] [threads]` (separable multi-pass Z, forward /
  inverse), `comm nx ny nz [passes]` (commutation / per-level Z test). IDX2V7_HUGE=1|2|3 (tool only): the decode
  output / encode input on 2 MB pages.
- homer has no cmake: build on marie only (wait for a running vs.sh session to finish first).
- Comparison with SZx: `fast/vs.sh <out.jsonl> "v7:<bin/idx2Bench-snapshot>:cpu7"` ON MARIE (SZx is ~20% slower on
  homer), `python -I fast/vssum.py <out.jsonl> --points`. Snapshot the bench binary first (bin/idx2Bench-v7x).

## Checks (speed changes must not change bits)
- `fast/refbuild.sh` (git archive of a commit in srcref -> bin/idx2V7Tool-ref), `fast/refid.sh <tool> [ks] [fields]
  [threads]` (streams identical? sizes, PSNR, speeds), `fast/decid.sh` (decodes of a ref stream identical?),
  `fast/encid.sh <tool> <VAR>` (VAR=0 vs default).
- Stage profiles: IDX2V7_PROF=1 (`fast/run1.sh`, `prof2.sh <tool> f:k:th ...` all lines, `encprof.sh` encoder unit
  stages, `encstab.sh <tool> f k th "ENV=a" ...`, `sepab.sh` dec/enc ms per env set, `scal.sh <tool> f k 1 2 4 8 16`
  thread scaling). Decoder lines: "dec ms" (phases), "dec balance" (busiest vs average thread), "level 0: fill".
- A/B: `envab.sh <tool> "ENV=a" "ENV=b" f:k:th ...` (alternated, best of ROUNDS=3; envab5.sh: 5), `decab.sh <tool>
  <th> f:k ...` (vs bin/idx2V7Tool-ref built by refbuild.sh from `git archive <commit>` into srcref), `decvar.sh
  <tool> VAR <th> f:k ...` (decodes with VAR=0 vs default identical?), `psnrab.sh` (bytes / PSNR per env).
  marie is shared (load 5-7 from other users): +-3% noise per A/B, SZx's 16-thread numbers swing +-20% between
  sessions (compare medians over sessions).
  perf: skill idx2-v7-perf (homer).

## Knobs (env)
IDX2V7_LIFT=0 (old idx2BrickCoder lifting), IDX2V7_INVZFIRST=1, IDX2V7_ADDD=1 (center add in double), IDX2V7_ZLANES,
IDX2V7_SEPLANES (1024), IDX2V7_BS (decoder lookup buckets 2^BS slots, 3), IDX2V7_LEAN=0, IDX2V7_ROWS16=0,
IDX2V7_VECENC=0 (scalar rANS encoder), IDX2V7_COLS=0 (no column order: a format change), IDX2V7_COLDBG=1/2,
IDX2V7_COLTHREADS (4: per-level Z in the warps' columns from this many threads), IDX2V7_COLFILL (0.65: columns only
when that fraction of level 0's units is non-empty, else the final sweep), IDX2V7_NT, IDX2V7_DSTPF,
IDX2V7_SEPV2 / PIPE2 / SEPPF2 (separable Z version 2, Pipe without end windows, its prefetch distance 2),
IDX2V7_SKIPEMPTY (empty bricks not written, zero-filled by the XY lifting), IDX2V7_HUGESCR (scratch on 2 MB pages),
IDX2V7_WUNI, IDX2V7_ENCPF, IDX2V7_RCPENC, IDX2V7_PAIRTAILS, IDX2V7_FULLFIRST (stream flag 2: a warp's full units'
frames first), IDX2V7_LPT (warps by decreasing estimated work), IDX2V7_VPUSH (vector push of inner children),
IDX2V7_SPLITCOL (column buffer with the LL lanes apart), IDX2V7_COLPF (column copy prefetchw, 2 planes) (all default
on; =0 for A/B), IDX2V7_DSTPF (brick rows prefetched for writing from this many threads, 4), opt-in: IDX2V7_COLOUT,
IDX2V7_COLNT, IDX2V7_VALNT (streaming stores: no gain), IDX2V7_VALPF (rolling prefetch), IDX2V7_ZTASK, IDX2V7_FMA
(no gain: load/store bound), IDX2V7_VECPART, IDX2V7_OVL=<threads> (L0 XY overlapped with its warps: no gain),
IDX2V7_WARPSTAT=<file> (per-warp dump).
Stream flags: 1 (unit order of frames) or 3 (full units first, default); both decode.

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
- Never add ISA flags to idx2Core's PUBLIC compile options: they reach the GPU library's host code (idx2Gpu links
  idx2Core) and changed GPU v6 decode by up to -4%. Scope them with set_source_files_properties (v7 sources only).
  Check GPU speed vs master after touching shared code: `fast/gpucheck.sh <tree>` (CUDA build into
  build-gpucheck, never `src`), then `fast/gab.sh [rounds] [fields]` (idx2GpuBench, A = srcmaster, B = srcfast;
  GPU 1; bytes must match; geomean B/A).
