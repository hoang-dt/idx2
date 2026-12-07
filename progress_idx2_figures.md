# Progress: comparison figures for master (task `idx2_figures`)

## Goal
Redo the PR #1 comparison figures (CPU: cpu_bits, cpu_speed, cpu_rd against SPERR, tthresh, SZ3, MGARD, SZx and the
original idx2; GPU: gpu_summary, gpu_rd, gpu_speed against the cuSZ 0.19 pipelines) for master 1d3ca15 (after the
format cleanup), with both idx2 modes on both devices: progressive on (format 1.2) and progressive off (stream v6),
CPU and GPU. Timing without file I/O (master's idx2Bench does it), every codec timed the same way.

## Method
- CPU RD: `bench.py --set full` with a CPU-only idx2App of master, `--progressive 1` and `--progressive 0`; the other
  codecs' RD sweeps are reused (codecs unchanged: final_sperr / final_sz3 / final_mgard / full_tthresh / full_szx /
  full_base + ref_*). Sizes: every file written, the `.idx2` metadata without its statistics text (bench.py fixed:
  it skipped `.idx2`, which is the whole stream in progressive off).
- CPU speed: in memory, the same rules for every codec (bench/cbench: cb_common.h = idx2Bench's rules): input read
  before timing, a library compress into memory, a library decompress into memory, warm-up + best of 3, taskset,
  same environment; idx2 by idx2Bench (cpu12 / cpu6), the original idx2 by idx2BenchV10 (0ce4423 + master's FOpen
  in-memory file store), the others by one harness each linked to the library the tool used. One session, alone,
  interleaved per field.
- GPU: idx2Bench (gpu12, gpu6; device-resident input and output, best of 5 after a warm-up) and cusz_bench (same
  rules) in the same session on GPU 1 (RTX 6000 Ada), 4 fields.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] F1. Build master on marie (srcfig): CPU-only idx2App + idx2Bench (bin/*-figc), GPU build (bin/*-fig).
- [x] F2. bench.py size accounting for both modes (IDX2_BENCH_META=1); equal to idx2Bench's sizes.
- [x] F3. CPU RD sweeps, 31 fields x 2 modes (results/fig/rd_on.jsonl 310 rows, rd_off.jsonl 216 rows).
- [-] F4a. CPU speed as PR #1 (whole command incl. I/O): rejected, master times without file I/O; mixed rules
      would not compare codecs alike (PR #1's MGARD encode time even included a decompress + error statistics).
- [~] F4. CPU speed in memory, every codec alike (bench/cbench/speed.sh -> results/fig/cpu_mem.jsonl).
- [x] F5. GPU session: idx2Bench gpu12 + gpu6, cusz_bench, run-to-run pass, idx2GpuBench cross-check.
- [ ] F6. Figures (make_figures.py: cpu_bits, cpu_speed, cpu_rd, gpu_summary, gpu_rd, gpu_speed; light / dark),
      summary.json, figures branch.

## Log
- F3: progressive off fails at the tightest 2-4 tolerances of the k = 5..32 sweep on every field ("more than 32 bit
  planes in a unit (not supported yet)"): a stream v6 limit; its curves end earlier (216 vs 310 points).
- F5 (21:40): 64 + 64 idx2 rows (two passes), 144 cuSZ rows (27 errors = spl / hicr / hitp on float64 Miranda: f32
  only), 32 idx2GpuBench rows.
- F4: harnesses checked against the tools' RD records (bench/cbench/check.py): stream sizes and PSNR identical at
  2 fields x 2 points for SZ3, SZx, SPERR, MGARD, tthresh and the original idx2; the patched 0ce4423 tree writes the
  same files as bin/idx2App-base.

## Summary (kept up to date)
- RD and GPU data done; CPU in-memory timing session running (started 22:03).
