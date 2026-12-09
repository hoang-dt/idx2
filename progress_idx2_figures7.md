# Progress: the PR figures for stream v7 (task `idx2_figures7`)

## Goal
User request (2026-12-08): "regenerate the PR figures for the v7 codec". Redo PR #6's comparison (bench/repro.sh:
CPU cpu_bits / cpu_rd / cpu_speed against SPERR, tthresh, SZ3, MGARD, SZx and the original idx2; GPU gpu_summary /
gpu_rd / gpu_speed against the cuSZ 0.19 pipelines) for master 0f9f8fa, where progressive off is stream v7 (CPU
and GPU) instead of v6. Same method and rules as PR #6 (bench/README.md); publish the figures, data and script on an
orphan figures branch and show them in the v7 PR's description, as PR #6 did.

## Method
- Tree srcfig7 on marie = `git archive` of master 0f9f8fa; `bench/repro.sh build build-gpu check` (default root
  /home/scratch.duongh_ent/idx2bench; PR #6's results/fig moved to results/fig6, its idx2 binaries kept as *-fig6).
- RD: bench.py sweeps of idx2 only (both modes, 31 fields; IDX2_BENCH_META=1); the other codecs' sweeps reused as
  in PR #6 (final_* / full_* / ref_*: same codec builds), the original idx2 likewise.
- GPU: `bench/repro.sh gpu` (idx2Bench gpu12 + gpu7 and cusz_bench, 3 rounds, one session).
- CPU: `bench/repro.sh cpu` (every codec, 1 thread, then 16 threads in 3 rounds x 2 OpenMP policies; ~5 h, alone).
- Figures: `bench/repro.sh figures` (+ titles.json from bench-comparison-figures, v6 -> v7).
- Order: RD (24 cores), GPU, CPU: never two of them at once.

## Steps
(status: [ ] todo, [~] in progress, [x] done)
- [x] P1. srcfig7 + builds + check (CHECK_OK).
- [x] P2. idx2 RD sweeps (results/fig/rd_on.jsonl, rd_off.jsonl).
- [x] P3. GPU session (results/fig/gpu_idx2.jsonl, gpu_cusz.jsonl).
- [x] P4. CPU session (results/fig/cpu_mem.jsonl).
- [x] P5. Figures + summary.json; compare with PR #6 (what moved: progressive off v6 -> v7).
- [x] P6. Figures branch v7-figures (orphan), PR #10 description.

## Log
- 2026-12-08 20:41: one/fig7.sh started on marie (detached; markers one/fig7.P1..P5, log one/fig7.log; status
  one/fig7st.sh). PR #6's results/fig -> results/fig6, its idx2 binaries -> bin/*-fig6.
- P1 (20:52): builds of master 0f9f8fa (idx2App-cpu, idx2Bench-cpu, harnesses, idx2Bench-gpu, cusz_bench), CHECK_OK.
- P2 (21:07): 62 jobs (31 fields x 2 modes). Progressive on: 310 rows, every size and PSNR identical to PR #6's
  (v1.2 unchanged since 1d3ca15). Progressive off (v7 vs PR #6's v6, one/rdcmp.py, rdout.py): the same 216 points
  (v7 fails at the same tightest tolerances: > 32 planes in a unit), bytes median +0.25% (fields: -0.2..+2%), but
  the lowest-rate point of a field +5..+20% (streams of 4-180 KB: v7's per-warp state words and directory; Nyx
  baryon_density 84 dB: 4.4 -> 13.4 KB), PSNR equal except points above 116 dB (-0.37..+0.14 dB: v7 chooses the
  transform precision by the std, v6 by the range). Lowest-rate point per field (all 31): +0.6..+17% (>= 5% on 16),
  baryon_density 3x.
- P3 (21:13): no errors. GPU v7 vs PR #6's GPU v6 (one/gpucmp.py): bytes +0.95% median (+0.2..+2.2%), PSNR equal,
  enc 1.022, dec 1.045 (medians); progressive on: same bytes. cuSZ (control) within 1% of PR #6's session.
- P4 (02:55): CPU session 21:13-02:55 (overnight, load 4-8). Control (scratchpad spdcmp.py, speed.csv old vs new):
  other codecs' 1-thread MB/s within +-1% (geomean) of PR #6's session; v1.2 1.04 / 1.01. v7 vs v6: 1t enc 1.66
  (1.03..2.07) dec 2.14 (1.51..3.31); 16t enc 1.67 (1.09..2.06) dec 3.24 (2.13..4.98); smallest: 2^-20 compress
  (Miranda 1.03). Both OpenMP policies within ~1% for idx2 this time (PR #6: default 1.3-1.7x slower).
- P5 (02:55): figures drawn on marie ("Segoe UI" missing there: redrawn on Windows with the same data, identical
  summary.json). Data-driven titles (titles.json): only TITLE_SPEED (progressive off now outpaces SZ3, SPERR, MGARD,
  tthresh and runs about as fast as SZx) and TITLE_GSPEED (46-279 GB/s) changed. scratchpad sumcmp.py: summary.json
  PR #6 vs new.
- P6: orphan branch v7-figures (README with findings + method, data/, fig/, make_figures.py, rdlib.py, titles.json,
  this file); Results section appended to PR #10's description (#10 landed v7 on master).

## Summary
PR #6's comparison redone on master 0f9f8fa (progressive off = stream v7 on CPU and GPU), same method and machine.
- Bits: progressive on unchanged; progressive off +0.25% median per point vs v6, BD vs progressive on +2.4% (was
  +1.3%), worse at the lowest rates (Nyx baryon_density 3x at 84 dB). Against the other codecs the BD-rates barely
  move (SPERR +7.3% vs +8.5%, SZ3 +67% vs +69%, ...).
- CPU speed: progressive off 1.6-1.7x faster to compress and 2.1x (1 thread) / 3.2x (16 threads) faster to
  decompress than v6; now 1.6-4.0x faster than progressive on. Faster than SZ3 (2.8x / 1.9x at 1 thread), SPERR,
  MGARD, tthresh at every point; vs SZx 1.2x / 1.1x (1 thread), 3.6x / 0.85x (16 threads).
- GPU: progressive off 48-279 GB/s compress, 46-242 decompress; +2% / +4.5% vs v6, 0.95% larger; still 2.6-12x fewer
  bits than cuSZ. GPU vs CPU v7 sizes within -0.6..+1.2% (different warp cuts), PSNR equal.
- Published: branch v7-figures; PR #10 description "Comparison figures (stream v7)".
