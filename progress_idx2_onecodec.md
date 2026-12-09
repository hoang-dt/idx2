# Progress: one codec per mode, no variant switches (task `idx2_onecodec`)

## Goal
User request (2026-12-08): "remove macros / environment variables like this IDX2V7_STATEWORDS=0 or IDX2GPU_V7=1, and
fix idx2app. i want just one codec variant for each of progressive on/off that both cpu and gpu can write and read".
- **progressive off** = stream v7 only (header Version 7, Flags 7 = 1 | full-first 2 | state words 4). The CPU and the
  GPU encode only that and decode only that; stream v6 is removed (CPU idx2V6Codec / idx2V6Tool / default model, GPU
  v6 encoder + decoder). The GPU encodes v7 by default (no IDX2GPU_V7).
- **progressive on** = v1.2 (unchanged format; already one variant since PR #5), CPU and GPU.
- **idx2App**: `--progressive 0` writes v7 (CPU or `--gpu`); `--decode` of a v7 stream on the CPU or the GPU
  (dispatch on the header; the GPU path no longer sizes its buffers from the v6 Peek).
- Remove every env variable / macro that selects a format, a format flag, an alternative implementation or a tuning
  value (the default becomes the code; constants for tuning values). Keep: pure diagnostics that only print / dump
  (profiling, statistics, dumps), the OpenMP re-exec (OMP_WAIT_POLICY / IDX2_NO_REEXEC), the default-model training
  workflow (IDX2_SIG_TRAIN / IDX2_SIG_DUMP).
- Constraints: v7 streams (CPU 1 / 16 threads, GPU) and v1.2 files **byte-identical** to the reference (gpu-v7
  0bf85f9) with default settings, identical decodes, CPU <-> GPU cross decodes in both modes, no speed regression.

## Reference
gpu-v7 0bf85f9 built on marie (tree srcg7, build-gpucheck): binaries copied to /home/scratch.duongh_ent/idx2bench/one/ref
(idx2App, idx2Bench, idx2GpuBench, idx2V7Tool). New code: tree srcone (build-one).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [~] O1. CPU v7 (idx2V7Codec.cpp, idx2V7Lift.cpp, idx2V7Tool.cpp): remove the knobs (keep defaults), Flags = 7
      always, the decoder refuses other flags and drops the non-full-first / no-state-words paths.
- [x] O2. CPU v6 removal: idx2V6Codec.{h,cpp}, idx2V6.h, idx2V6PriorD.cpp, idx2V6Tool.cpp, CMake; idx2Stream.h
      comments (version 7).
- [x] O3. GPU: Compress = v7 always; Decompress = v7 only (Flags 7); remove the v6 encoder / decoder (EncodeSymbols,
      RecordPre, ParseModel6, DecodeSymbols6, KTailModel, idx2GpuV6*.cuh as far as v7 / v1.2 do not use them), dset
      prior; knobs -> constants; IDX2_GPU_NOFMAD option.
- [x] O4. idx2App: progressive off = v7 (CPU, GPU), decode dispatch on the header; idx2Bench: drop the v6 modes;
      idx2GpuBench.
- [x] O5. Progressive-on knobs: IDX2_BRICK_GROUP, IDX2_SIG_SAMPLE(_CAP), IDX2_ZCHUNK, IDX2GPU_SEPBRICK (idx2Plan),
      IDX2_THP / IDX2_POPULATE.
- [~] O6. Verification on marie: byte-identical v7 streams (CPU 1/16 threads, GPU) and v1.2 files vs ref; decodes;
      cross decodes; idx2App matrix (progressive on/off x CPU/GPU encode x CPU/GPU decode); speed A/B vs ref.
- [~] O7. Skills, README, bench scripts that set removed knobs.

## Log
- 2026-12-08: O1 delegated to a parallel agent (worktree C:/Users/duongh/Desktop/idx2-onecpu, branch onecodec-cpu,
  tree srconecpu on marie); the rest here (gpu-v7, tree srcone).
- GPU (O3): Compress always Compress7, Decompress only Version 7 / Flags 7; KEncode5<Real, bool V7> (the v6 symbol
  counts and the v6 leaf-byte flags removed), KRecon / ReconUnit v7-only (no template flag), KBfs7 / K7Order without
  the FullFirst switch; removed EncodeSymbols, RecordPre, LaunchTables, LaunchRecordV, ScanGS, ChainCount,
  ParseModel6, DecodeSymbols6, DecodeT, BuildDefTabs6, the v6 members, idx2GpuV6.cuh / V6D.cuh / V6Frame.cuh (the
  kept helpers: Pad16 / nib_tabs / NibPext8 -> idx2GpuBits.cuh, dec7_tabs / Hist7Add / Kids7 -> idx2GpuV7.cuh), then a
  dead-code pass (scratchpad dce.py: 23 definitions, incl. the pre-existing dead K7Prep / zsteps). Knobs -> constants
  (V7CUTS / V7MAXW / V7WCOST / V7BIG / V7KEYREC / V6SM / BFS_WPB / NLX / NLY / EBANDMB / EBANDL2X / BANDMB / SMALL /
  SMALLD / UMAXGATE (dead for v7: LastFrac was only set by the v6 Compress)); V7CHECK, V6DBG removed (the table line
  printed under HOSTT); IDX2_GPU_NOFMAD build option removed. idx2Gpu.cu 8496 -> 6.6k lines.
- Pitfalls hit: the v6 decoder header held VDHistAdd / VDKids that KRecord7 uses (deleted with the header; then the
  dead-code pass removed LoadKids8 and bfs_args::LeafPos as unused) -> restored as Hist7Add / Kids7; the dead-code
  span finder left `__global__ void __launch_bounds__(N)` lines + comments of deleted kernels orphaned (nvcc
  '"template" is not allowed') -> lead() fixed (qualifier lines with parentheses are part of the definition).
- CPU (O2, O4, O5): idx2V6Codec / idx2V6.h / idx2V6PriorD / idx2V6Tool deleted; idx2App progressive off = v7 (CPU
  EncodeV7 / DecodeV7, GPU EncodeGpuV7 / DecodeGpuV7; IsStream by the magic, idx2v7::Peek checked: a v6 file is
  refused with rc 1); idx2Bench modes cpu12 / cpu7 / gpu12 / gpu7; IDX2GPU_SEPBRICK, IDX2_BRICK_GROUP,
  IDX2_SIG_SAMPLE(_CAP) (IDX2_SIG_DUMP now counts every brick), IDX2_ZCHUNK, IDX2_LIFTPROF (an alternative lifting
  path), IDX2_THP, IDX2_POPULATE -> constants.
- Verification (my part, CPU v7 still the reference's code): one/gsame.sh 20 / 20 GPU v7 streams + GPU decodes
  byte-identical to one/ref (4 fields x 1e-2..1e-6); one/appmat.sh 12 / 12: v1.2 CPU and GPU files + decodes
  identical to the reference, cross decodes at equal PSNR, v7 CPU / GPU streams decoded on both (equal PSNR, CPU vs
  GPU decode <= 1e-5 of the range), a v6 file refused (rc 1) on the CPU and the GPU. GPU speed (one/gab.sh 5 rounds,
  reps 5): geomean enc 1.003, dec 1.000 (bytes identical).
- Scripts: deleted bench/uni v6trainD, xtest, appcross, cpuspeed, gpubenchd, membenchd, bench/gpu gpu_sepb, gpu_cmp;
  membench / gpubench / gpusum.py on cpu7 / gpu7; no-FMA builds out of bench/gpu; sig_train.sh without
  IDX2_SIG_SAMPLE. Master's bench/cbench/speed.sh, bench/export_csv.py and bench/README.md (PR #6, not on this
  branch) still name the mode cpu6: update them to cpu7 when this branch meets master.

## Summary
