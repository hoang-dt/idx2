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
  (lifting kernels; LB_PHASE bits), `comm nx ny nz [passes]` (commutation / per-level Z test).
- Comparison with SZx: `fast/vs.sh <out.jsonl> "v7:<bin/idx2Bench-snapshot>:cpu7"` ON MARIE (SZx is ~20% slower on
  homer), `python -I fast/vssum.py <out.jsonl> --points`. Snapshot the bench binary first (bin/idx2Bench-v7x).

## Checks (speed changes must not change bits)
- `fast/refbuild.sh` (git archive of a commit in srcref -> bin/idx2V7Tool-ref), `fast/refid.sh <tool> [ks] [fields]
  [threads]` (streams identical? sizes, PSNR, speeds), `fast/decid.sh` (decodes of a ref stream identical?),
  `fast/encid.sh <tool> <VAR>` (VAR=0 vs default).
- Stage profiles: IDX2V7_PROF=1 (`fast/run1.sh`, `dst.sh`, `encst.sh`, `envsweep3.sh <tool> <f> <k> <th> VAR v...`).
  perf: skill idx2-v7-perf (homer).

## Knobs (env)
IDX2V7_LIFT=0 (old idx2BrickCoder lifting), IDX2V7_INVZFIRST=1, IDX2V7_ADDD=1 (center add in double), IDX2V7_ZLANES,
IDX2V7_SEPLANES (1024), IDX2V7_BS (decoder lookup buckets 2^BS slots, 3), IDX2V7_LEAN=0, IDX2V7_ROWS16=0,
IDX2V7_VECENC=0 (scalar rANS encoder), IDX2V7_COLS=0 (no column order: a format change), IDX2V7_COLDBG=1/2,
IDX2V7_COLTHREADS (4: per-level Z in the warps' columns from this many threads), IDX2V7_NT, IDX2V7_DSTPF.

## Pitfalls
- thread_local buffers read inside an OpenMP region are the WORKER's (empty) copies: pass raw pointers in.
- Shared std::atomic profile counters updated per round cost 1.5x at 16 threads: count per warp, publish once.
- The coarsest multi-pass level lifts a lattice strided along z too (v6 coefficients): it does not commute with a
  separable Z; single-pass levels do.
- Register-pipelined column walks (Y / Z lifting) lose to the lag-1 row window: power-of-two row / plane strides
  alias a band of rows into the same L1 / L2 sets.
- Python patch scripts through a bash heredoc turn backslash-n in C strings into newlines: use the Write tool for
  patch files, or fix with Edit.
- csh on marie: loops / $VAR / env prefixes in the ssh string fail: put them in a script on Z:.
