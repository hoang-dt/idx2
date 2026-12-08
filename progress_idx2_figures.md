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
- [x] F4. CPU speed in memory, every codec alike (bench/cbench/speed.sh -> results/fig/cpu_mem1t + cpu_mem16).
  - [x] F4.1 Session 1 (22:03-01:02): 1 + 16 threads, cores picked once, default OpenMP policy. 1-thread rows kept.
  - [-] F4.2 16-thread rows of session 1 + a passive-policy pass: rejected. idx2's run-to-run pass differed up to
        4x at 16 threads (1 thread: 3%); SZx ran fast mode 3 = serial (16t time = 1t time at every point).
  - [x] F4.3 Session 2 (01:16-04:59): 16 threads only, 3 rounds x both policies, cores picked per invocation, SZx
        mode 4 -> results/fig/cpu_mem16.jsonl; best over rounds, then each codec's faster policy.
- [x] F5. GPU session: idx2Bench gpu12 + gpu6, cusz_bench, run-to-run pass, idx2GpuBench cross-check.
  - [x] F5.1 GPU session again in 3 rounds with host cores picked per invocation, passive (results/fig/gpu_r_*).
- [x] F6. Figures (make_figures.py: cpu_bits, cpu_speed, cpu_rd, gpu_summary, gpu_rd, gpu_speed; light / dark),
      summary.json, titles.json, README with findings (working dir scratchpad/fig/new -> figures branch).
- [x] F7. From-scratch test of the branch (repro_test.sh: clone of a bundle, every repro.sh step, short sessions).
  - [x] F7.1 Run 1 (05:05): REPRO_FAIL codecs: cuSZ needs CUPTI's include dir / library named (see log).
  - [x] F7.2 Run 2 (05:15-05:42, 3cc3514): REPRO_TEST_DONE, every step passed (codecs 5.5 min, build 1.5,
        build-gpu 2.5, check 7 min incl. SZx's OpenMP mode).
- [x] F8. Pushed bench-comparison + bench-comparison-figures (29a06b6), opened PR #6.
- [x] F9. User question: is idx2 slower than in PR #2, or did removing the file I/O move the ratios? (2026-12-07)
  - [x] F9.1 Same codec, same field, equal PSNR, PR #2's data vs ours (bench/figures/session_change.py).
  - [x] F9.2 Code A/B: idx2App of 9a717e7 (PR #2's build) vs master 1d3ca15, whole commands as PR #2 timed them.
- [x] F10. User request: the library sets OMP_WAIT_POLICY=passive itself (branch omp-passive, 01cf17d; skill
      idx2-omp-wait-policy). Pushed, PR #7.
- [x] F11. Speed ratio table idx2 / other codec at equal PSNR, now and in PR #2's data (make_figures.py's rule
      applied to PR #2's speed.csv: bench/figures/speed_ratios.py); PR #6's table caption says which side of 1 is
      faster, and PR #6 has a "Compared with PR #2" section (both ratio tables + per-codec change).

## Log
- F3: progressive off fails at the tightest 2-4 tolerances of the k = 5..32 sweep on every field ("more than 32 bit
  planes in a unit (not supported yet)"): a stream v6 limit; its curves end earlier (216 vs 310 points).
- F5 (21:40): 64 + 64 idx2 rows (two passes), 144 cuSZ rows (27 errors = spl / hicr / hitp on float64 Miranda: f32
  only), 32 idx2GpuBench rows.
- F4: harnesses checked against the tools' RD records (bench/cbench/check.py): stream sizes and PSNR identical at
  2 fields x 2 points for SZ3, SZx, SPERR, MGARD, tthresh and the original idx2; the patched 0ce4423 tree writes the
  same files as bin/idx2App-base.

- F4.1 (01:02): 272 rows, no errors. idx2 1-thread pass 2 / pass 1: median 1.00-1.01, max 1.18 (one decode);
  16 threads: 0.30x .. 4.5x, bimodal within an invocation (e.g. Miranda off k12 decode 40 ms vs 170 ms in all
  runs of one invocation). SPERR 16t = 1t on Miranda (one 256^3 chunk: its tool's default), expected.
- F4.2: SZx's szx_defines.h: 3 = RANDOMACCESS (serial), 4 = OPENMP; the tool's help comment swaps them. Mode 4 on
  Nyx: encode 251 -> 149 ms, decode 130 -> 20 ms at 16 threads; same stream at 1 and 16 threads.

- F4.3 (04:59): 480 rows, no errors, same stream size in every round. For the policies shown, a second round
  reproduces a point's best within 2-9% (median; max 1.5x, SZx). Round 3 met another user's job (04:00-05:00):
  idx2's Nyx / SCALE calls up to 22x slower, the others up to 2x (seconds-long calls average it out); the best over
  rounds removes it. Under libgomp's default policy idx2's 16-thread times jump 1-4x from round to round (passive:
  stable); policies chosen: idx2 both modes + SPERR passive, SZx + tthresh default (within 2%).
- F5.1 (05:05): 192 idx2 + 432 cuSZ rows. idx2 GPU streams identical in all rounds; cuSZ hicr / hitp streams vary
  by a few bytes between runs (< 0.1%, same PSNR): make_figures.py takes the median size. gpu6 times agree with the
  earlier session within 1-5%; gpu12 (host work) within +-15%.
- F7.1: the codecs step built SZ3..tthresh, then cuSZ failed: `CUDA::cupti` target not found (FindCUDAToolkit finds
  libcupti only with $CUDA_HOME/bin on PATH) and `cupti_activity.h` not found (cuSZ adds no CUPTI include dir).
  get_codecs.sh now passes CUDA_cupti_LIBRARY and the CUPTI -I / -L flags (the original build had them by hand).
- F9.1: ours / PR #2's MB/s at equal PSNR (median): idx2 progressive on 1.07x / 1.40x (1t enc / dec), 1.68x / 3.14x
  (16t): faster everywhere. The others gained more: SZx 1.9x / 4.5x (1t), 4.6x / 46x (16t: PR #2 ran mode 3, which is
  serial), SZ3 1.23x / 2.8x, MGARD 2.2x / 1.2x (mgard-x -z also decompressed), SPERR 1.10x / 1.43x (16t 1.34x /
  2.2x), tthresh ~1.0x (16t 1.4x / 1.3x). So the ratios vs SZx / SZ3 dropped, vs SPERR / tthresh rose.
- F9.2 (srcab_pr2 / srcab_mst, bin/idx2App-abpr2 / -abmst, results/v12ab*.txt): 4 fields x k 8..20, 1 and 16
  threads, best of 5 alternating runs: identical files and decoded output at all 32 points; master / PR #2 time
  medians 0.985 / 0.970 (1t enc / dec), 0.972 / 0.984 (16t). Three 16t encodes looked 1.14-1.26x slower (cores
  picked once per point); rerun with cores picked before each of 10 runs: best 0.92-1.02, medians 0.95-1.01.
- F10: setenv in .preinit_array is lost under glibc (environ is set after it, to the kernel's array); the hook puts
  the variable into that array in the slot of "_" / SHLVL / OLDPWD and the first constructor restores it. idx2Bench
  16t (ompab.sh, 3 rounds): on 1552 MB/s with the hook / 1187 master / 1599 master + passive; off 1450 / 1476 / 1485.

- F11: idx2 progressive on / other, median at equal PSNR (1t enc, 1t dec, 16t enc, 16t dec), now vs PR #2's data:
  SZx 0.69 0.48 1.9 0.26 (PR #2: 1.2 1.5 4.7 4.0), SZ3 1.6 0.81 (1.8 1.8), SPERR 4.5 3.4 6.5 5.6 (4.8 3.5 5.3 4.8),
  v1.0 3.1 2.6 (3.0 2.9), MGARD 11 13 (23 10), tthresh 70 30 125 48 (64 22 100 20).

## Summary (kept up to date)
- RD data, CPU timing (1 thread: session 1; 16 threads: session 2 rounds), GPU rounds and all six figures done.
  Findings: CPU BD-rate vs SPERR +14% (on) / +8.5% (off), SZ3 +69%, tthresh +60%, MGARD +129%, v1.0 +167%, SZx
  +613%; CPU speed vs SPERR 4.5x / 3.4x (1t), 6.5x / 5.6x (16t, on); GPU: cuSZ needs 2.6-12x more bits,
  progressive off runs at cuSZ's speed. From-scratch test passed; PR #6 open (figures: bench-comparison-figures).
- vs PR #2: idx2 is not slower (same files, master 1.5-3% faster); its ratios moved because the other codecs lost
  their file I/O and process start (SZx, SZ3 decompress most) and SZx now runs its OpenMP mode at 16 threads.
- OMP_WAIT_POLICY=passive is now set by the library for executables: PR #7 (branch omp-passive). PR #6's
  limitation note points to it.
