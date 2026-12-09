---
name: idx2-bench
description: Build idx2 on the remote Linux workstation (marie) and run the rate-distortion / speed benchmark against SPERR, SZ3, SZx, MGARD and tthresh on SDRBench data. Use when the user asks to "benchmark idx2", "compare with SPERR/SZ3/tthresh/SZx/MGARD", "measure compression ratio / PSNR / bits per value", "run the RD sweep", "BD-rate", "check encode/decode speed", or to test an idx2 change on real data.
---

# idx2 benchmark (marie workstation)

Everything heavy runs on `marie` (Threadripper PRO 3975WX, Ubuntu 24.04, gcc 13, cmake 3.28).
SSH via the `run-remote` skill conventions (`sshpass -p unused ssh -o PreferredAuthentications=publickey ...`,
csh login shell -> always pipe a `bash -s` heredoc, use `builtin cd`).

## Layout (shared scratch, NFS)
- `/home/scratch.duongh_ent/idx2bench/src` — working tree, synced from Windows with `bench/sync.sh` (tar over ssh;
  the `Z:` share hung on Windows, do not rely on it).
- `.../src/build-marie` — `cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release && cmake --build build-marie -j 32 --target idx2App`
- `.../data` — SDRBench: Miranda (f64 384x384x256), Hurricane 100x500x500 (f32), Nyx 512^3 (f32), SCALE_98x1200x1200 (f32), QMCPack.
  Download URLs come from https://sdrbench.github.io/datasets.html (globus host `g-d0cd3f.fd635.8443.data.globus.org/raw-data/...`); S3D is 46 GB, skipped.
- `.../ext/tthresh/build-marie/tthresh`, `.../ext/SZx/install-marie/bin/szx` (needs `LD_LIBRARY_PATH=.../SZx/install-marie/lib`).
- `.../results/*.jsonl` — one JSON line per (codec, field, parameter).
- `.../bin/idx2App-<tag>` — snapshot the binary before long runs so rebuilds don't change it mid-run.

## Commands
```bash
bash bench/sync.sh                                   # from the Windows repo root
python3 -I bench/bench.py --fields miranda/velocityx --codecs idx2 --idx2-extra "--threads 1" \
   --tag mytag --out /tmp/x.jsonl --kmin 8 --kmax 20 --kstep 6 --core 31     # tol = range * 2^-k
bash bench/run_variant.sh TAG "EXTRA ARGS" dev FIRST_CORE /path/idx2App      # whole set, 1 core per field, background
bash bench/run_baselines.sh dev "tthresh szx idx2"                          # references (tthresh is slow: ~20 s/run on Miranda)
python3 -I bench/analyze.py "results/*.jsonl" --ref idx2-base [--tags a,b] [--speed]   # BD-rate table
```
Field sets live in `bench.py` (`SETS`: tiny, dev, miranda, hurricane, nyx, scale, full).

Feature checks (region, downsampled, progressive-precision, multi-thread decodes; removed variants refused) after any
decoder or transform change: `bash bench/feature_tests.sh <idx2App> [<old idx2App>]` (region output must equal the
full-decode crop, maxdiff 0). Region cost vs the original: `python3 -I bench/roi_study.py <core>` (bytes read
via strace on the chunk files, region time, exactness; writes results/roi_study.json).
- Region reads are only I/O-selective if chunks are smaller than a level: the default `--bricks_per_chunk 4096`
  puts every brick of a level of these datasets in one chunk, so a 32^3 region reads ~95-99% of the files in
  both versions. With the global transform the decoder also decodes a 12-sample lifting margin per level
  (3x3x3 bricks at the finest level for a 32^3 region), the whole coarsest level, and whole columns along a
  separable axis: 32^3 region at 1 thread 0.07-0.19 s (original 0.02-0.03 s), still 8-27x below a full decode.

## Gotchas
- Do NOT stage data in `/dev/shm`: systemd RemoveIPC wipes the user's /dev/shm files when the last ssh session ends
  (even under nohup). bench.py stages into `/tmp/idx2bench` (local ext4, page-cached).
- Timings from runs done in parallel on many cores are indicative only; for speed numbers run alone, pinned (`--core`),
  with `--reps 3` (best of).
- idx2's decoder used to `msync(MS_SYNC)` the output mapping on unmap (~0.6 s for 300 MB); removed in Volume.cpp.
- `IDX2_PROF=1` prints encoder (`prof:`) and decoder (`dprof:`) stage timings.
- perf is not usable (perf_event_paranoid=4); use the built-in timers.
- Writing python patch scripts through a bash heredoc can mangle `\n` in C string literals; write the script with a file tool instead.
- Bit plane chunks are zstd-compressed (level 1) when that saves >= 2% (fixed in the format cleanup; the
  IDX2_CHUNK_ZSTD knobs are gone). xz/bzip2 gain only 0.1-0.3% more than zstd -1 on the raw chunks: byte-level
  redundancy is exhausted.
- Size accounting: `bench.py` counts only the data files; the `.idx2` metadata (~0.6 KB of S-expression; the encoder
  appends a statistics text that the decoder ignores) is added by `bench/export_csv.py` from
  `results/idx2_meta_bytes.json` (made by a `meta_size.py` run). Always include it when comparing with other codecs.
- Reference codecs (all built under `.../ext`): SZ3 `install-marie/bin/sz3`, SPERR `build-marie/bin/sperr3d`
  (built with USE_OMP=ON), MGARD `install-marie/bin/mgard-x` (deps in `ext/mgard-deps/install`; very slow).
- Long job pools: `bench/run_jobs.py --cores A-B --jobs jobs.txt` (one bench.py per line, skips finished (field, tag));
  check for idle with `ps -u duongh -o args= | grep run_jobs` filtered for the ssh's own `bash -c` line (`pgrep -f`
  matches the checking command itself); final timing: in memory (bench/cbench, below), run alone after everything
  else (old whole-command timing: `bench/run_speed.sh <idx2 binary>`). marie is shared (load ~10 from
  other users): pick cores first with `read C1 C16 < <(bash bench/pick_cores.sh)` (idlest physical cores whose SMT
  sibling N+32 is idle too) and pass `C1=$C1 C16=$C16`; `ONLY="idx2 sz3"` re-times a subset. To time a new idx2
  build against all codecs in one session: `IT=idx2-v12 X0=$S/bin/idx2App-base ONLY="idx2 base szx sz3 sperr mgard
  tthresh" B=$S/srccpu/bench run_speed.sh <bin> results/speed_<tag>.jsonl` (`IT` = tag prefix of the idx2 runs,
  `X0` = reference idx2 timed at 1 thread as `idx2base-1t`; ~65 min). A busy core inside the
  16-thread set stalls idx2's lifting barriers (Hurricane 16t was 2-4x slower than 8t on the same core set).
- `bench/export_csv.py <results dir> <out dir> [speed jsonl ...]` writes the `rd.csv`/`speed.csv` used by the
  report dashboard and the PR figures (speed files default to `fig/cpu_mem.jsonl` + `fig/cpu_mem_p.jsonl`, the
  in-memory session below; tag -> codec name in `SPEED_NAMES` / `MEM_NAMES`, RD sweeps in `RD_SOURCES`, metadata
  keys in `META_KEY`). With `IDX2_BENCH_META=1` bench.py counts every idx2 file incl. the `.idx2` metadata (without
  its statistics text; needed for `--progressive 0`, whose whole stream is the `.idx2` file): rows get
  `"incl_meta": true` and export_csv adds nothing.

## Timing without file I/O, every codec alike (bench/cbench; use this for speed comparisons)
Master's `idx2Bench` times idx2 in memory (input read first, v1.2 files into an in-memory store via `FOpen`,
decodes into an array; warm-up + best of N). The other codecs are timed under the same rules by one harness each
(`bench/cbench/cb_{sz3,szx,sperr,mgard,tthresh}.cpp` on `cb_common.h`, linked to the library the tool uses, the
tool's settings and compile flags), the original idx2 by `idx2BenchV10` (0ce4423 + `idx2v10_memfiles.patch`, tree
at `$S/srcv10`). Whole-command timing (bench.py / run_speed.sh) includes file I/O and process start and, for MGARD,
a decompress + error statistics inside "mgard-x -z": do not mix the two kinds in one comparison.
- Build: copy `bench/cbench` to `$S/cbench`, `bash $S/cbench/build.sh` (-> `$S/bin/cb_*`, `idx2BenchV10`); a
  CPU-only idx2Bench: `cmake --build <tree>/build-marie --target idx2Bench` (no CUDA init in CPU timings).
- Check (sizes and PSNR must equal the tools' RD records): `python3 -I $S/cbench/check.py` -> CHECK_OK.
- Session (alone, ~5 h): `bash bench/repro.sh cpu` = `bench/cbench/speed.sh results/fig/cpu_mem.jsonl`: 1 thread
  on one core, then 16 threads in `R16` (3) rounds x both OpenMP wait policies (`POLS16`), the 16 idlest physical
  cores picked right before each invocation, codec/policy order rotated per round. export_csv keeps per point the
  best over the rounds, then each codec's faster policy (speed_policy.json: scores + spread of the rounds). Rows:
  idx2Bench's keys + `run`, `omp`, `round`. GPU: `bench/gpu/session.sh` (3 rounds, best over rounds in
  make_figures.py). Dry run: `FIELDS=hurricane/TC REPS=1 R16=1 T1=0 ROUNDB=0`, `FIELDS=hurricane/TC R=1` (~4 min).
- 16-thread timing on shared marie (~140 users, load ~10): with the cores picked once per session, the same
  idx2 point differed up to 4x between two passes, the slow state lasting a whole invocation (a co-runner on one
  core holds up every parallel loop); 1-thread runs agreed within 3%. Always time 16 threads in spaced rounds on
  freshly picked cores, the same for every codec, and check run-to-run spread before trusting a ratio.
- SZx fast modes (szx_defines.h): 1 no block, 2 blocked serial, 3 RANDOMACCESS (serial), 4 OPENMP. The szx tool's
  help comment says "3: blocked+openmp, 4: randomaccess" - wrong: `-m 3` at 16 threads runs serially (same time as
  1 thread). Use mode 4 for multi-threaded SZx; its stream is the same at any thread count (~0.4% larger than mode 2).
- SPERR parallelizes over chunks (tool default 256^3): Miranda 384x384x256 is a single chunk, no 16-thread speedup.
- Sanity check of any multi-threaded timing: compare each codec's 16-thread and 1-thread times point by point; a
  ratio of exactly 1.0 means the threads were not used.
- Judge the rounds by second-best / best (does another round reproduce the minimum?), not slowest / best: one round
  that meets another user's job makes idx2's 40-400 ms 16-thread calls up to 22x slower, seconds-long calls of the
  other codecs only up to 2x. export_csv.py prints both per codec and policy.
- cuSZ hicr / hitp write streams that differ by a few bytes from run to run (< 0.1%, same PSNR); lrz, spl and idx2's
  GPU streams are identical. make_figures.py accepts that for cuSZ only (median size of the rounds).
- Building cuSZ from scratch (get_codecs.sh cusz): it includes <cupti_activity.h> without CUPTI's include dir, and
  FindCUDAToolkit finds libcupti (CUDA::cupti, the examples) only when $CUDA_HOME/bin is on PATH. Pass
  `-DCUDA_cupti_LIBRARY=...` and the CUPTI -I / -L flags (get_codecs.sh does); a login shell with CUDA on PATH hides it.
- From-scratch test of the whole pipeline: `repro_test.sh` on Z: (clone of a git bundle into /tmp/idx2repro, every
  repro.sh step, short sessions; prints REPRO_TEST_DONE or REPRO_FAIL <step>). Make the bundle with
  `git bundle create Z:/idx2bench/idx2.bundle bench-comparison master` after committing.
- Harness usage: `cb_<codec> <raw> nx ny nz f32|f64 --field n/f --param p --values a,b [--rel 1] [--threads T]
  [--reps R]`; prints `@@ {json}` per value (enc/dec best + median ms, sizes, PSNR).
- Remote launches: the ssh of `setsid nohup ... &` may hang until the job ends; wrap it in `timeout 60` (the job
  survives) and redirect inside the script (`exec > log 2>&1`): csh breaks redirects in the ssh string.
  `python bench/speedcmp.py speed.csv` compares throughput at equal PSNR (idx2's timed points vs each codec,
  log-linear interpolation, no extrapolation) and counts the points idx2 wins: use it, not medians, for speed claims.
- Do not sync a changed `bench/bench.py` while job pools are running: every new job re-reads it.
- The lifting's fast paths (X lines lifted on even/odd halves, X+Y per plane, separable axis lift + deinterleave
  in one sweep, Z lines in 32 KB chunks of contiguous X rows) are the only paths since the format cleanup (their
  IDX2_ROW_EO / FUSE_XY / FUSE_SEP / ZCHUNK knobs are gone). Memory: madvise huge pages on buffers >= 8 MB (THP is
  "madvise" on marie) and MAP_POPULATE on mapped files, always on (the IDX2_THP / IDX2_POPULATE knobs are gone).
  Power-of-two planes (Nyx 512^2 f32 = 1 MiB) + huge pages made narrow Z tiles slow (same DRAM bank per row).
- Stage profile: `IDX2_PROF=1` prints `prof: choose gather copy tform parent blocks meta flush sig` (encoder) and
  `dprof: exp locate tree scatter lift parent brick out` (decoder; brick includes tree+scatter). Profile 1-thread
  runs pinned to an idle core; at 1 thread the coder (blocks/tree) is the largest stage after E8.
- Bit-identity check of a speed change: run `bench.py --set full --codecs idx2 --kmin 10 --kmax 18 --kstep 8` with the
  old and new binary (different tags/outputs, any cores) and compare bytes/psnr/maxerr per (field, value).
- 16 threads: every executable that links idx2 runs with `OMP_WAIT_POLICY=passive` unless the variable is set (the
  library's hook, skill idx2-omp-wait-policy); idx2App re-execs itself as a fallback. The default spinning policy
  made 16-thread runs up to 1.7x slower on shared marie. When timing other OpenMP programs, try both policies before
  blaming the code.
- `prof:` also prints `choose` (separable layout trial, before the transform).
- Speed ratios that moved between two sessions: `bench/figures/session_change.py <old speed.csv> <new speed.csv>`
  gives each codec's own change at equal PSNR, so a ratio change can be blamed on idx2 or on the other codec. PR #2
  (cpu-v12-figures) timed whole commands and ran SZx at 16 threads in its serial mode 3: against it, the in-memory
  session made SZx / SZ3 decompression 4.5x / 2.8x faster (1t) but idx2 only 1.4x. To A/B idx2 code across commits,
  time both idx2App builds the same way (alternating runs, cores picked before each 16-thread run: picking once per
  point gave 1.2x false slowdowns). `bench/figures/speed_ratios.py <speed.csv> ["idx2 v1.2"]` prints the markdown
  table idx2 / each codec at equal PSNR (cpu_speed's rule) for any session's speed.csv, e.g. PR #2's.
