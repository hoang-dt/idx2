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

## Stream v5 (default; Source/Cuda/idx2Gpu.cu "Version 5")
KEncode5 (per unit: node planes -> DV, raw tails, symbol counts) -> EncodeSymbols (KBfs<false> records warp steps,
KHist, host model, KRansEnc backwards, KRansGather). Decoder: ParseModel (host) -> KClearLP -> KBfs<true> (32 rANS
chains per warp, breadth-first frames) -> KRecon per level (dense unit-major output read by KLift3J/KLift2D via
CoefAt). Encode v4 streams with IDX2GPU_V4=1 (both versions decode). A/B per version: bench/gpu/v5test.sh.
Study tools: IDX2GPU_HIST=<file> + bench/gpu/gpu_hist.sh (context histograms, v4 encoder only for GHist).

## Knobs (env)
IDX2GPU_FUSED=0 (old per-axis path), IDX2GPU_EXACT_INV=1 (CPU axis order in the inverse), IDX2GPU_ANS=0,
IDX2GPU_ANS_CS/STATES/SUB, IDX2GPU_F32_SHIFT (float transform if tol >= std 2^-shift; default 15 / 12 for f64 input),
IDX2GPU_SEPBRICK (bricks along separable axes, default 16), IDX2GPU_SMALL (tile threshold for the per-axis path),
IDX2GPU_STATS=7 (previous internal decoder, debug).
v5: IDX2GPU_RANS_WARPSYMS (symbols per rANS warp, default 3600: ~22 B each), IDX2GPU_RANS_WARPFILL (warps wanted to
fill the GPU, 1200), IDX2GPU_RANS_WARPBITS (longest chain, 131072 bits), IDX2GPU_BFS_WPB (decoder warps per block),
IDX2GPU_DENSE=0 (level-array coefficients instead of unit-major), IDX2GPU_RECON_SPLIT=1 (empty units on a 2nd stream).

## Pitfalls
- Polynomial extension reads N - 2, N - 4, N - 6: a tile at the far end must start at <= N - 12.
- Once a per-plane __syncthreads is removed, consecutive block scans must not share a buffer (nondeterministic decode).
- FP64 is 1/64 rate on Ada: keep per-element double math (and double->float conversions) out of the kernels.
- Streaming Z lifting: the lazy schedule (BuildZSched) needs the "stall near the end" rule; validate any change with
  scratchpad zsched_test.py-style whole-line comparisons for N = 2..699.
- 2D (XY-only) levels must be parallel over z-slices (grid.z), or small fields leave the GPU idle.
- Never take the address of a kernel parameter struct (e.g. walker.Init(&A)): nvcc copies the whole param struct to
  the stack (1.2 KB) and every field read goes to local memory. Check `cuobjdump --dump-resource-usage` STACK.
- Arrays indexed with runtime indices (Lv[K] with K from a loop bound) live in local memory even if the hot loop is
  unrolled elsewhere; spell bit masks instead.
- Per-thread scattered gathers/scatters through LeafPos are transaction-bound: stage through shared memory and touch
  global memory in raster order (InvLeaf table: raster index -> leaf).
- rANS warps are latency-bound when few (low rates): one SM-wide block with many warps sharing the table copy beats
  4-warp blocks (53 KB smem allows one block per SM).
- ssh on marie: env vars cannot prefix commands inside the csh-quoted string; write a wrapper script (nsys_v4.sh).
