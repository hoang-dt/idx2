---
name: idx2-bench
description: Build idx2 on the remote Linux workstation and run the rate-distortion / speed benchmark against tthresh and SZx on SDRBench data. Use when the user asks to "benchmark idx2", "compare with tthresh/SZx", "measure compression ratio / PSNR / bits per value", "run the RD sweep", "check encode/decode speed", or to test an idx2 change on real data.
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
