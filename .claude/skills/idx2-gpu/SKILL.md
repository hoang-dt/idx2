---
name: idx2-gpu
description: Build, verify and benchmark the idx2 GPU (CUDA) codec on marie and compare it with cuSZ. Use when the user asks to "build the GPU codec", "benchmark idx2 on the GPU", "compare with cuSZ", "profile the GPU kernels", "check GPU vs CPU bits", or changes Source/Cuda/*.
---

# idx2 GPU codec (Source/Cuda, branch gpu-codec)

Files: `idx2Gpu.cu` (kernels + codec), `idx2GpuPlan.cpp` (layout from the CPU's Finalize), `idx2Gpu.h` (stream header),
`idx2GpuBench.cu` (RD + timing), `idx2GpuCheck.cu` (CPU cross-check; only meaningful for the v0 layout).
Bench scripts live in `bench/gpu/` (copies) and `Z:\idx2bench\*.sh` (= /home/scratch.duongh_ent/idx2bench on marie).

## Build / run (marie, GPU 1 = RTX 6000 Ada)
- `bash bench/sync.sh` (tars Source + bench to marie), then
  `ssh marie "bash -c 'true; bash /home/scratch.duongh_ent/idx2bench/gpu_build.sh'"` -> build-gpu and build-gpu-nofmad
  (CUDA 13.1, arch 86;89, nvCOMP from ext/nvcomp via -DIDX2_NVCOMP_DIR).
- Bench: `idx2GpuBench <file> nx ny nz f32|f64 <reps >= 1> <sep -1|mask> <rel tol...>` prints JSON per tolerance
  (reps 0 crashes). Env: IDX2GPU_DUMP=<prefix> (decoded arrays), IDX2GPU_DUMP_STREAM, IDX2GPU_DUMP_SIZES.
- Sweeps: `gpu_sweep.sh gpu <name>` -> results/<name>.jsonl (cuSZ error bounds on 4 fields);
  `gpu_cputol.sh` (the CPU v1.1 tolerances); `python bench/gpu/bd_gpu.py <gpu jsonl> <cusz jsonl> <rd.csv>`.
- Profiling: `gpu_nsys.sh <nyx|hurricane|scale|miranda> <tol>` (kernel table; uses --force-export, a stale .sqlite
  otherwise gives old numbers); `gpu_ncu.sh <kernel regex> <launch-skip>`; `gpu_ncusass.sh` + `ncu_hot.py` for
  per-source-line stall samples.
- A/B: `gpu_ab.sh` (srcA = another commit's tree). Marie is shared: runs vary +-10%; interleave A/B.

## Knobs (env)
IDX2GPU_FUSED=0 (old per-axis path), IDX2GPU_EXACT_INV=1 (CPU axis order in the inverse), IDX2GPU_ANS=0,
IDX2GPU_ANS_CS/STATES/SUB, IDX2GPU_F32_SHIFT (float transform if tol >= std 2^-shift; default 15 / 12 for f64 input),
IDX2GPU_SEPBRICK (bricks along separable axes, default 16), IDX2GPU_SMALL (tile threshold for the per-axis path),
IDX2GPU_STATS=7 (previous internal decoder, debug).

## Pitfalls
- Polynomial extension reads N - 2, N - 4, N - 6: a tile at the far end must start at <= N - 12.
- Once a per-plane __syncthreads is removed, consecutive block scans must not share a buffer (nondeterministic decode).
- FP64 is 1/64 rate on Ada: keep per-element double math (and double->float conversions) out of the kernels.
- Streaming Z lifting: the lazy schedule (BuildZSched) needs the "stall near the end" rule; validate any change with
  scratchpad zsched_test.py-style whole-line comparisons for N = 2..699.
- 2D (XY-only) levels must be parallel over z-slices (grid.z), or small fields leave the GPU idle.
