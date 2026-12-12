---
name: idx2-unified
description: Work on the unified idx2 codec as a whole - one format per mode (progressive on = v1.2 files, progressive off = stream v7), each written and read by both the CPU and the GPU; idx2App (--progressive 0/1, --gpu, decode dispatch), idx2Bench (in-memory benchmark, modes cpu12 / cpu7 / gpu12 / gpu7), CPU<->GPU cross decoding, byte-identity checks against a reference build. Use when the user mentions "progressive on/off", "unified codec", "one variant", "cross decode CPU GPU", "idx2App --gpu", "idx2Bench modes", or asks whether the CPU and GPU read each other's files.
---

# idx2 unified codec (progressive on / off, CPU + GPU)

One format per mode, no variant switches (progress_idx2_cleanup.md, progress_idx2_onecodec.md):
- progressive on = v1.2 files (skill idx2-v12; GPU: Source/Cuda/idx2GpuV12.{h,cpp,cuh}).
- progressive off = stream v7 (header Version 7, Flags 7; anything else is refused): CPU Source/Core/idx2V7Codec.cpp
  (skill idx2-v7), GPU Source/Cuda/idx2Gpu.cu Compress / Decompress + idx2GpuV7.cuh (skill idx2-gpu-v7). Shared
  format pieces: Source/Core/idx2V7Format.h, idx2Stream.h (header; Reserved6[1] = brick size along separable axes),
  idx2Plan.{h,cpp} (the plan / layout of both sides).
- Removed (git history before gpu-v7 0bf85f9 / cleanup-formats): stream v6 (idx2V6Codec, idx2V6Tool, idx2GpuV6*.cuh),
  v4 / v5 GPU streams, v1.0 / v1.1, the IDX2_GPU_NOFMAD build, env knobs that chose formats, flags, alternative code
  paths or tuning values. What stays env-controlled is diagnostics only (IDX2_PROF, IDX2V7_PROF, IDX2GPU_HOSTT,
  IDX2GPU_V7STAT / V7ESTAT / V7RSTAT, IDX2GPU_V12PROF / V12REPS, dumps), the OpenMP re-exec (OMP_WAIT_POLICY /
  IDX2_NO_REEXEC) and the default-model training (IDX2_SIG_DUMP / IDX2_SIG_TRAIN). Do not add new behaviour knobs:
  experiment in a branch and keep the winner as the only code.

## idx2App
- `idx2App --encode <raw> --tolerance <abs> --out_dir D [--progressive 0] [--gpu] [--threads N]`: v1.2 files in
  D/<name>/ (default) or the v7 stream D/<name>/<field>.idx2 (`--progressive 0`); `--gpu` encodes on the GPU.
- `idx2App --decode D/<name>/<field>.idx2 --out_dir O --out_file f.raw [--gpu] [--threads N]`: a file starting with
  "IDX2" is a stream (v7 checked by idx2v7::Peek: other versions are refused with "not a v7 stream", no crash),
  anything else v1.2 metadata. Progressive off ignores --tolerance / --first / --last / --downsampling.
- Progressive on with `--gpu` takes the CPU decoder's options: --tolerance (cut plane), --downsampling (only the levels
  from `DecodeOutputLevel` (idx2Decode.cpp, shared by Decode and V12DecodeJob) to the coarsest are read and decoded;
  DecodeFused stops there, runs the separable-axis inverse on that level and samples the grid: KSample) and
  --first / --last (cut from the decoded level: the whole level is still decoded). The output is Dims(GetGrid(Idx2,
  P.DecodeExtent)), as the CPU's. Check: `bench/gpures.sh <idx2App> [fields] [rel tols]` (CPU vs GPU decodes of each
  option, max |cpu - gpu| / range, times). Stage times: `IDX2GPU_V12PROF=1 IDX2GPU_V12REPS=3 idx2App --decode ... --gpu`.
- GPU v1.2 decode floor: KDecode12 is one warp per brick group; lane V decodes plane KeyHi - V and the tree items of
  the group's bricks stream through the lanes in order (a brick's plane-stream offsets are known only after the
  previous brick), so a task is (bricks per group x tree items) + 32 steps. When the tasks fit in one wave the kernel
  time is that latency (1e-4, groups of 8: ~7 ms Nyx, ~21 SCALE, ~20 Hurricane) whatever the task count, and
  downsampling does not shorten it. Smaller groups do: `idx2App --encode ... --brick_group 2` (the decoders read the
  group size from the metadata; same brick streams, byte-identical decodes) cuts Hurricane 1e-4 KDecode12 20 -> 6.7 ms
  (1: 5.0) for +0.1-1.4% bytes (most at 1e-2). `bench/brickgroup.sh <idx2App> [fields] [rel tols] [groups] [gpu]`
  (bytes + GPU / CPU decode times per group size, outputs checked identical to groups of 8), `bench/bgprof.sh
  <idx2App> [field] [tol] [groups] [decode options]` (host job phases, KDecode12, inverse per group size).
- V12DecodeJob (host) looks a chunk's exponents and plane-chunk ids up once per chunk, not per group: its time no
  longer grows with smaller groups (Nyx 1e-4 tasks phase 13.3 -> 5.3 ms at groups of 1). What is left of the host time
  (~5-11 ms) is the tasks phase's fixed part (exponent reads) and the chunk reads.
- Check matrix (marie, Z:/idx2bench/one): `one/appmat.sh [fields] [rel tols]` (env NEWAPP): v1.2 CPU and GPU files
  byte-identical to one/ref/idx2App, CPU / GPU decodes identical, cross decodes (PSNR + max |cpu - gpu|), v7 CPU and
  GPU streams each decoded on both, a v6 file refused. `python3 one/psnr.py <orig> <dec> f32|f64 [dec2]`.

## Byte identity against a reference build (any speed-only or cleanup change)
- Build the reference from the base commit in its own tree (e.g. `one/refbuild.sh`: srcg7 -> one/ref/{idx2App,
  idx2Bench, idx2GpuBench, idx2V7Tool}); never build in `src`.
- GPU v7: `one/gsame.sh [binA] [binB] [fields] [tols]` (streams via IDX2GPU_DUMP_STREAM, decodes via IDX2GPU_DUMP).
- CPU v7: compare `idx2V7Tool c <raw> nx ny nz f32|f64 <rel tol> <out.bin> <threads>` outputs (cmp) at 1 and 16
  threads, and `idx2V7Tool d` decodes (skill idx2-v7: fast/refid.sh, fast/decid.sh).
- v1.2: one/appmat.sh (files + decodes), or tmpcl/a12id.sh.

## In-memory benchmark (idx2Bench; the PR figures)
- `idx2Bench <raw named <name>-<field>-[x-y-z]-Float32.raw> --modes cpu12,cpu7,gpu12,gpu7 --ks 4,6,..,20 --threads
  1,16 --reps N --tag T` prints `@@ {json}` per (mode, threads, k): bytes, PSNR, best / median ms (warm-up dropped).
  Input read into memory first; v1.2 files go to an in-memory store (FOpen in Core/InputOutput.h, MemFiles.h).
  Builds before gpu-v7 named progressive off cpu6 / gpu6 (stream v6): master's bench/cbench/speed.sh and
  bench/export_csv.py use those names until they are updated.
- `bench/uni/membench.sh <idx2Bench master> <idx2Bench branch> <out.jsonl>` (interleaved rounds; master's modes
  cpu6 / gpu6, the branch's cpu7 / gpu7), `bench/uni/gpubench.sh` (GPU modes) + `python3 bench/uni/gpusum.py`.

## Pitfalls
- A file that is neither metadata nor a v7 stream must fail cleanly: the decoders take the dims from Peek; never
  size a buffer from an unchecked header.
- When removing a format, delete a header only after checking which of its symbols the kept code uses (KRecord7
  used VDHistAdd / VDKids of the v6 decoder header; a dead-code pass that only looks at the remaining files then
  removes their helpers too). Rebuild after every deletion round; byte-identity checks catch semantic slips.
- Dead-code scripts: a kernel's `__global__ void __launch_bounds__(N)` line and its comment sit above the name line;
  a span finder that stops at parentheses leaves them orphaned (nvcc: '"template" is not allowed').
- Python patch scripts through Git Bash heredocs turn "\\n" inside C strings into newlines: write them with the
  Write tool and raw strings.
- `env VAR= cmd` still sets VAR (getenv returns ""): use VAR=0 or omit it.
- glibc cookie streams (fopencookie, fmemopen) read through `_IO_default_xsgetn`: give them a stdio buffer (32 KB).
- `pkill -f <pattern>` / `pgrep -f <pattern>` inside `ssh ... "bash -c '...pattern...'"` matches its own shell: put
  them in a script file and write the pattern as `[m]embench.sh`.
- Floating-point reductions (center, std) must not depend on the thread count: fixed blocks, summed in order.
- Multi-thread timings on marie: do not pin 16-thread runs to a list of "idle" cores (another user's process on one
  of them stalls every OpenMP barrier); 1-thread runs pinned to the idlest core are fine. Interleave A/B runs.
