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
python3 -I bench/bench.py --fields miranda/velocityx --codecs idx2 --idx2-extra "--wavelet cdf97" \
   --tag mytag --out /tmp/x.jsonl --kmin 8 --kmax 20 --kstep 6 --core 31     # tol = range * 2^-k
bash bench/run_variant.sh TAG "EXTRA ARGS" dev FIRST_CORE /path/idx2App      # whole set, 1 core per field, background
bash bench/run_baselines.sh dev "tthresh szx idx2"                          # references (tthresh is slow: ~20 s/run on Miranda)
python3 -I bench/analyze.py "results/*.jsonl" --ref idx2-base [--tags a,b] [--speed]   # BD-rate table
```
Field sets live in `bench.py` (`SETS`: tiny, dev, miranda, hurricane, nyx, scale, full).

Feature checks (region, downsampled, progressive-precision, parallel and v1.0 decodes) after any decoder or
transform change: `bash bench/feature_tests.sh <idx2App> [<idx2App-master>]` (region output must equal the
full-decode crop, maxdiff 0). Region cost vs the original: `python3 -I bench/roi_study.py <core>` (bytes read
via strace on the chunk files, region time, exactness; writes results/roi_study.json).
- Region reads are only I/O-selective if chunks are smaller than a level: the default `--bricks_per_chunk 4096`
  puts every brick of a level of these datasets in one chunk, so a 32^3 region reads ~95-99% of the files in
  both versions. With the global transform the decoder also decodes a 12-sample lifting margin per level
  (3x3x3 bricks at the finest level for a 32^3 region), the whole coarsest level, and whole columns along a
  separable axis: 32^3 region at 1 thread 0.07-0.19 s (original 0.02-0.03 s), still 8-27x below a full decode.
- `--brick_map` output is not supported with the global transform (`--transform brick` still is).

## Gotchas
- Do NOT stage data in `/dev/shm`: systemd RemoveIPC wipes the user's /dev/shm files when the last ssh session ends
  (even under nohup). bench.py stages into `/tmp/idx2bench` (local ext4, page-cached).
- Timings from runs done in parallel on many cores are indicative only; for speed numbers run alone, pinned (`--core`),
  with `--reps 3` (best of).
- idx2's decoder used to `msync(MS_SYNC)` the output mapping on unmap (~0.6 s for 300 MB); removed in Volume.cpp.
- `IDX2_PROF=1` prints encoder (`prof:`) and decoder (`dprof:`) stage timings.
- Experiment knobs (env): `IDX2_EXT_P/IDX2_EXT_U` (lifting boundary extrapolation order, default 2),
  `IDX2_CUT_OFFSET` (shift the quantization step), `IDX2_REC_OFFSET` (reconstruction point in the last bin, default 0.5).
- perf is not usable (perf_event_paranoid=4); use the built-in timers.
- Writing python patch scripts through a bash heredoc can mangle `\n` in C string literals; write the script with a file tool instead.
- v1.1 chunks are zstd-compressed (level 1) when that saves >= 2%: `IDX2_CHUNK_ZSTD=0` turns it off (A/B the coder
  itself), `IDX2_CHUNK_ZSTD_MIN` sets the threshold in percent. Decoded data do not depend on it. xz/bzip2 gain
  only 0.1-0.3% more than zstd -1 on the raw chunks: byte-level redundancy is exhausted.
- Size accounting: `bench.py` counts only the data files; the `.idx2` metadata (~0.6 KB of S-expression; the encoder
  appends a statistics text that the decoder ignores) is added by `bench/export_csv.py` from
  `results/idx2_meta_bytes.json` (made by a `meta_size.py` run). Always include it when comparing with other codecs.
- Reference codecs (all built under `.../ext`): SZ3 `install-marie/bin/sz3`, SPERR `build-marie/bin/sperr3d`
  (built with USE_OMP=ON), MGARD `install-marie/bin/mgard-x` (deps in `ext/mgard-deps/install`; very slow).
- Long job pools: `bench/run_jobs.py --cores A-B --jobs jobs.txt` (one bench.py per line, skips finished (field, tag));
  final timing: `bench/run_speed.sh <idx2 binary>` run alone after everything else. marie is shared (load ~10 from
  other users): pick cores first with `read C1 C16 < <(bash bench/pick_cores.sh)` (idlest physical cores whose SMT
  sibling N+32 is idle too) and pass `C1=$C1 C16=$C16`; `ONLY="idx2 sz3"` re-times a subset. To time a new idx2
  build against all codecs in one session: `IT=idx2-v12 X0=$S/bin/idx2App-base ONLY="idx2 base szx sz3 sperr mgard
  tthresh" B=$S/srccpu/bench run_speed.sh <bin> results/speed_<tag>.jsonl` (`IT` = tag prefix of the idx2 runs,
  `X0` = reference idx2 timed at 1 thread as `idx2base-1t`; ~65 min). A busy core inside the
  16-thread set stalls idx2's lifting barriers (Hurricane 16t was 2-4x slower than 8t on the same core set).
- `bench/export_csv.py <results dir> <out dir> [speed jsonl ...]` writes the `rd.csv`/`speed.csv` used by the
  report dashboard and the PR figures (speed files default to `speed_final.jsonl`; tag -> codec name in
  `SPEED_NAMES`, RD sweeps in `RD_SOURCES`, metadata keys in `META_KEY`).
  `python bench/speedcmp.py speed.csv` compares throughput at equal PSNR (idx2's timed points vs each codec,
  log-linear interpolation, no extrapolation) and counts the points idx2 wins: use it, not medians, for speed claims.
- Do not sync a changed `bench/bench.py` while job pools are running: every new job re-reads it.
- Speed knobs (env, all default on, all bit-identical; set to 0 to A/B): `IDX2_ROW_EO` (X lines lifted on even/odd
  halves), `IDX2_FUSE_XY` (X+Y per plane), `IDX2_FUSE_SEP` (separable axis lift+deinterleave in one sweep),
  `IDX2_ZCHUNK` (bytes of contiguous X rows per Z-lifting chunk, default 32768; 0 = old 256-wide tiles),
  `IDX2_THP` (madvise huge pages on buffers >= 8 MB; THP is "madvise" on marie), `IDX2_POPULATE` (MAP_POPULATE).
  Power-of-two planes (Nyx 512^2 f32 = 1 MiB) + huge pages made narrow Z tiles slow (same DRAM bank per row).
- Stage profile: `IDX2_PROF=1` prints `prof: gather copy tform parent blocks meta flush` (encoder) and
  `dprof: exp locate tree scatter lift parent brick out` (decoder; brick includes tree+scatter). Profile 1-thread
  runs pinned to an idle core; at 1 thread the coder (blocks/tree) is the largest stage after E8.
- Bit-identity check of a speed change: run `bench.py --set full --codecs idx2 --kmin 10 --kmax 18 --kstep 8` with the
  old and new binary (different tags/outputs, any cores) and compare bytes/psnr/maxerr per (field, value).
- 16 threads: idx2App re-execs itself with `OMP_WAIT_POLICY=passive` when `--threads > 1` and no policy is set
  (`IDX2_NO_REEXEC=1` skips it). The default spinning policy made 16-thread runs 1.2-3x slower on shared marie.
  When timing other OpenMP programs, try both policies before blaming the code.
- `prof:` also prints `choose` (separable layout trial, before the transform).
