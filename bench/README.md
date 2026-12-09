# Benchmark: idx2 against other lossy compressors

Rate-distortion and speed of idx2, both modes (progressive on = format 1.2, progressive off = stream v7) on the CPU
and on the GPU, against SPERR, tthresh, SZ3, MGARD, SZx, the original idx2 (v1.0) and the cuSZ 0.19 pipelines, on
SDRBench fields. `bash bench/repro.sh <step>` runs every step; paths and settings are in `bench/env.sh` (each can be
overridden in the environment).

## Requirements

Linux x86-64 (developed on Ubuntu 24.04, gcc 13, CMake 3.28, CUDA 13.1), git, curl, libzstd-dev, zlib1g-dev, OpenMP,
Python 3 with numpy (benchmark) and matplotlib (figures); a CUDA GPU for the GPU steps. ~25 GB of disk for the data
and the builds under `$IDX2BENCH`, plus ~15 GB of local disk under `$IDX2BENCH_TMP` for staged inputs.

## Steps

```bash
export IDX2BENCH=/path/to/benchroot IDX2BENCH_HOST=$(hostname -s)    # see bench/env.sh for the rest
bash bench/repro.sh codecs data build build-gpu check     # ~1 h; check must print CHECK_OK
bash bench/repro.sh rd                                    # RD sweeps, 31 fields x 8 codecs: a day (tthresh, MGARD)
bash bench/repro.sh cpu                                   # CPU timing, ~5 h, alone on the machine
bash bench/repro.sh gpu                                   # GPU timing, ~30 min, alone on the machine
bash bench/repro.sh figures                               # $IDX2BENCH/results/fig/out/{data,fig}
```

| Step | What it does |
|---|---|
| `codecs` | `bench/ext/get_codecs.sh`: fetches each codec at the commit below and builds it with the options below |
| `data` | `bench/data/get_sdrbench.sh`: downloads Miranda, Hurricane ISABEL, Nyx, SCALE-LETKF, QMCPack from SDRBench and checks every field of `bench.py` |
| `build` | idx2 CPU-only build (`idx2App-cpu`, `idx2Bench-cpu`), the timing harnesses and the original idx2 (`bench/cbench/build.sh`) |
| `build-gpu` | idx2 GPU build (`idx2Bench-gpu`) and `cusz_bench` (`bench/gpu/cusz_bench.cu`) |
| `check` | `bench/cbench/check.py`: each timing harness writes the same stream size and PSNR as its codec's tool |
| `rd` | `bench.py` RD sweeps through `run_jobs.py` (one job per field and codec on the idlest cores) |
| `cpu` | `bench/cbench/speed.sh`: 1 thread, then 16 threads in 3 rounds under both OpenMP wait policies |
| `gpu` | `bench/gpu/session.sh`: idx2 and cuSZ in one session, 3 rounds |
| `figures` | `bench/export_csv.py` (rd.csv, speed.csv), then `bench/figures/make_figures.py` |

## Codecs

| Codec | Repository | Commit | Build |
|---|---|---|---|
| SZ3 | szcompressor/SZ3 | `28387be` (3.4.1) | Release, shared, system zstd |
| SZx | szcompressor/SZx | `3a0f875` (1.1.1 + 5) | Release, shared, CLI |
| SPERR | NCAR/SPERR | `9a16ab0` (0.8.5 + 2) | Release, `USE_OMP=ON`, CLI utilities |
| MGARD | CODARcode/MGARD | `febe451` (1.6.0 + 259) | Release, OpenMP + serial, CLI; protobuf 3.21.12 |
| tthresh | rballester/tthresh | `2dbad4e` | Release (OpenMP) |
| cuSZ | szcompressor/cuSZ | `b63d8c6` (0.19 + 1) | Release, CUDA backend, sm_86 + sm_89 |
| idx2 v1.0 | this repository | `0ce4423` | Release, + `bench/cbench/idx2v10_memfiles.patch` |

## Method

- Fields: the 31 of `bench.py` (`SETS["full"]`); timing on Miranda velocityx (f64), Hurricane TC, Nyx temperature and
  SCALE T (f32).
- Sizes: every byte a decoder needs; idx2: every file written incl. the `.idx2` metadata file without the statistics
  text the encoder appends (`IDX2_BENCH_META=1`; progressive off writes its whole stream as the `.idx2` file).
- RD comparison: BD-rate of log2(bits/value) against PSNR over 40–140 dB where both curves overlap
  (`bench/figures/rdlib.py`).
- Speed comparison: the other codec's MB/s interpolated (log-linear in PSNR) at each idx2 point's PSNR, never
  extrapolated beyond its own settings.
- CPU timing (`bench/cbench`): no file I/O and the same rules for every codec (`cb_common.h`, the rules of
  `Source/Applications/idx2Bench.cpp`). The field is read into memory before anything is timed; a timed compress is
  the library's call from the in-memory input to a stream in memory, a timed decompress the library's call from
  that stream to the samples in memory (a caller array where the API takes one); a warm-up, then the best of 3; the
  same environment for every process. idx2: `idx2Bench` (`cpu12` = progressive on through an in-memory file store,
  `cpu7` = progressive off; sessions before stream v7 named it `cpu6` (stream v6)); the original idx2: `idx2BenchV10`; the other codecs: one harness each (`cb_*.cpp`),
  linked to the library its tool uses, with the tool's settings and compile flags. Settings timed: idx2, SZ3, MGARD
  at 2⁻⁸, 2⁻¹², 2⁻¹⁶, 2⁻²⁰ of the value range; SZx at 10⁻² … 10⁻⁵ of the range; SPERR, tthresh at target PSNR 60,
  80, 100, 120.
  - 1 thread: every codec on the idlest core (`pick_cores.sh`, picked at the start), per field in turn.
  - 16 threads: idx2, SZx (its OpenMP mode, fast mode 4: the szx tool's help text swaps modes 3 and 4; 3 is the
    serial random-access mode), SPERR (it parallelizes over its tool's default 256³ chunks: Miranda, 384×384×256,
    is one chunk), tthresh; SZ3, MGARD and the original idx2 are single-threaded. 3 rounds; in each round, per
    field, every codec under both OpenMP wait policies (libgomp's default spins; `idx2App` switches itself to
    passive), each invocation on the 16 idlest physical cores (idle SMT siblings) picked right before it, the codec
    and policy orders rotated from round to round. On a shared machine other users' jobs come and go and one busy
    core holds up a whole parallel loop: with the cores picked once per session, 16-thread times of the same point
    differed up to 4× between passes (1 thread: within 3%). A point keeps the best over the rounds, then each codec
    its faster policy (`export_csv.py`; `speed_policy.json` has the policy scores and the spread of the rounds).
- GPU timing: input and output on the device, a warm-up then the best of 5, 3 rounds (each invocation on the 16
  idlest cores picked right before it; best over the rounds); codec setup is not timed; idx2's progressive on
  writes its v1.2 files from the host (16 threads, `OMP_WAIT_POLICY=passive`) into an in-memory store, which is
  timed.
- Whole-command timing (`bench.py`'s `enc_s` / `dec_s`, `run_speed.sh`) includes reading and writing files and
  process start (and, for MGARD, a decompress + error statistics inside `mgard-x -z`): do not mix the two.
