# Figures for the unified-codec PR (progressive on / off, CPU and GPU)

This branch only holds the benchmark figures shown in the `unified` pull request, the data behind them and the
script that draws them. It is not meant to be merged.

| Figure | What it shows |
|---|---|
| `fig/cpu_on_vs_master-*.png` | CPU, progressive on (v1.2 files) on this branch ÷ master's v1.2: size, encode and decode speed, 1 and 16 threads |
| `fig/gpu_off_vs_v5-*.png` | GPU, progressive off (stream v6) ÷ master's GPU stream v5: size, encode and decode speed |
| `fig/onoff-*.png` | Progressive off ÷ progressive on: size, encode and decode speed on the CPU (1 and 16 threads) and the GPU |
| `fig/cpu16_vs_gpu-*.png` | GPU speed ÷ 16 CPU threads, encode and decode, progressive on and off |
| `fig/overview-*.png` | Encode and decode GB/s of all six configurations (progressive on / off × CPU 1 thread, 16 threads, GPU) |

Each figure has a `-light` and a `-dark` variant (the PR picks one from the reader's GitHub theme). Every point is
one field at one tolerance (2⁻⁴ … 2⁻²⁰ of the value range); both sides of a ratio use the same tolerance.

## Data

One line per (build, mode, field, threads, tolerance, round), from `idx2Bench` (`Source/Applications/idx2Bench.cpp`
on `unified`) run by `bench/uni/membench.sh` on marie:

Drawn:

- `fig/cpu_on_vs_master-*`: `data/membench_sweep.jsonl` (both builds, 1 and 16 threads, 2 rounds) and
  `data/membench_extra.jsonl` (3 more rounds of the 16-thread runs, `T1=0 ROUNDS=3`), progressive on (`cpu12`) only.
  The v1.2 code did not change after these runs.
- every other figure: `data/membench_d.jsonl` (`bench/uni/membenchd.sh`, measured at 034d0c5, after the progressive-off
  stream moved to symbol set D): per field 5 interleaved rounds of master's `gpu6` and this branch's `cpu12` + `cpu6` at
  16 threads, `gpu12` and `gpu6`; the first 2 rounds also `cpu12` + `cpu6` at 1 thread. Later commits of the PR change
  the GPU encoder's speed only (byte-identical streams, under 0.3% of the encode time).

Kept for reference, not drawn: the other rows of the first two files, `data/membench_gpu3.jsonl` (GPU modes at 7efef35,
stream v6 with the per-plane masks), `data/membench_gpu2.jsonl` and `data/membench_scalegpu.jsonl` (earlier GPU
measurements). In the first sweep the `unified` binary failed the GPU progressive-on encodes of SCALE: a second GPU codec
in one process did not create its own band stream (fixed in the PR, c583ffd; the bug is also on master).

Setup:

- builds: `unified` (this PR) and master b868a51 with the same benchmark added (`baseline.patch`: the in-memory file
  store, `idx2Bench`, and two CMake lines so the bench links the GPU codec; no codec change). Both built with
  `bench/uni/ugpu_build.sh` (Release, CUDA 13.1, sm_86 + sm_89).
- modes: `cpu12` / `gpu12` = progressive on (v1.2 files) on the CPU / GPU; `cpu6` = progressive off (stream v6) on
  the CPU; `gpu6` = the GPU codec's stream (v6 on `unified`, v5 on master).
- fields: SDRBench Miranda velocityx (f64), Hurricane TC, Nyx temperature, SCALE T (f32).
- machine: AMD Threadripper PRO 3975WX (32 cores, Zen 2), RTX 6000 Ada; 1-thread runs pinned to one core, 16-thread
  runs (and the GPU runs' host side) to 16 cores; OMP_WAIT_POLICY=passive. The machine is shared (load ~5).

## Method

- Nothing touches the file system inside a timer. The raw field is read into memory first (and copied to the GPU
  for the GPU modes). Progressive on writes its v1.2 files into an in-memory file store and decodes from it (the same
  encoder / decoder code as with files: `FOpen` in `Core/InputOutput.h` opens store files through `fopencookie`).
  Decoders write the samples to memory.
- What a time includes:
  - CPU progressive on: encode = file-set setup + `Encode`; decode = reading the metadata + `Decode` (the
    significance model is read again for every decode).
  - CPU progressive off: `idx2v6::Compress` into a vector; `Decompress` into an array.
  - GPU progressive off: `codec::Compress` (input on the device, the stream stays on the device) and
    `codec::Decompress` (device stream to device array). The codec is set up once per field (`Init`, not timed).
  - GPU progressive on: encode = file-set setup + the separable-axes trial (host) + `EncodeV12` (device input; the
    host writes the v1.2 files into the store); decode = metadata + `DecodeV12` (chunks gathered on the host into
    pinned memory, decoded into a device array). The host side may use 16 threads.
- Each (build, field, mode, threads) run does a warm-up run, then 3 timed runs (1 thread) or 6 (16 threads, GPU);
  rounds alternate master and `unified`. The figures use the best time of all timed runs: 6 runs per point at 1
  thread, 30 at 16 threads and on the GPU.
- Sizes are compared at equal PSNR: the same tolerance gives the same PSNR everywhere except progressive off vs on
  at 2⁻¹⁸ (v6 0.04–0.47 dB lower), where progressive on's size is interpolated (log-linear) at v6's PSNR.
- Sizes: the stored bytes (progressive on: every file, the metadata file without its statistics text). PSNR is
  measured on each decode.

Regenerate: `python -I make_figures.py .` (matplotlib).
