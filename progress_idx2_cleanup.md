# Progress: one format per mode, remove the rest (task `idx2_cleanup`)

## Goal
After PR #4 (unified codec, merged as 27e766e): keep exactly one format per mode and delete every other format, the
`#if` study / debug builds and the alternative code paths behind env knobs.
- **progressive on** = v1.2 with its defaults only: sig-coder 2 (joint masks, Huffman, default model), whole-level
  (global) transform, CDF 9/7. Encoders (CPU, GPU) write only that; decoders read only that (v1.0 / v1.1 files and
  v1.2 files with other sig-coders / brick-local transform / CDF 5/3 are refused).
- **progressive off** = stream v6 with symbol set D (header Flags = 3: joint refinement + set D, the default model
  hash). CPU and GPU encode only that and decode only that (v4 / v5 / v6 per-plane masks are refused).
- Remove: GPU stream v4 / v5 (and the nvCOMP ANS stage), the v6 per-plane masks (+ its default model
  idx2V6Prior.cpp), v1.0 (zfp blocks) / v1.1 / v1.2 variants, study builds (IDX2_UNI_STUDY, IDX2V6_STUDY,
  IDX2_CODER_STATS, IDX2GPU_VDSTAT), idx2GpuCheck (v0 layout), alternative implementations selected by env knobs.
- Keep: tuning parameters, debug dumps / profiling switches the test scripts use; the idx2_v2 / faster library
  (user decision: not part of this cleanup).
- Constraints: the kept formats stay **byte-identical** (same files / streams as master 27e766e on CPU and GPU, any
  thread count) and decode identically; no speed regression (in-memory benchmark, all four modes).

## Baseline
master 27e766e built on marie as bin/*-m27 (tree srcm27, build-gpu: idx2App, idx2Bench, idx2GpuBench, idx2V6Tool).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] C1. GPU (Source/Cuda): v6 set D + v1.2 only (4546c6b; idx2Gpu.cu 11.7k -> 7.5k lines).
  - [x] C1a. Encoder: drop v4 (KEncode bit-plane coder, BIC tables, unit moves, ANS), v5 symbol pipeline, v6 masks
        (KRecordV6 / KRansEncK6*), alternative transform paths (per-axis path, IDX2GPU_FUSED=0, ...).
  - [x] C1b. Decoder: drop v4 / v5 / masks decoders (KDecode, KBfs, KBfs6 masks), refuse other versions / flags.
  - [x] C1c. Knobs: keep tuning + dumps + timing; remove alternatives.
  - [x] C1d. idx2GpuCheck.cu (v0 layout check), nvCOMP CMake option.
- [x] C2. CPU v6 (idx2V6Codec, idx2V6.h, idx2V6Tool): drop the per-plane masks (IDX2V6_DSET), idx2V6Prior.cpp,
      idx2V6Study.inc (IDX2V6_STUDY), alternative knobs.
- [x] C3. CPU v1.2 (a parallel agent in a worktree: 1029dcf, 446c043; merged adec495) (idx2Encode / Decode /
      BrickCoder / Container12 / Common / Read / Write / ParallelDecode): drop v1.0 (zfp blocks), v1.1, sig-coder 0 / 1,
      brick-local transform, CDF 5/3, wavelet packets, IDX2_UNI_STUDY, IDX2_CODER_STATS, knobs; idx2App options
      --version / --wavelet / --transform / --brick_map / --parallel (--threads N decodes with N threads).
- [x] C4. Applications: idx2Bench (no __has_include gating), idx2App (C3), idx2V6Tool / idx2GpuBench (unchanged).
- [x] C5. Bench scripts / skills / README: delete scripts that only compare removed formats; update skills.
- [x] C6. Verification: byte-identical files / streams (CPU 1 + 16 threads, GPU) and decodes vs m27; cross decodes
      (xtest, appcross, gpu12dec); in-memory benchmark A/B (no regression).

## Log
- 2026-12-06: branch `cleanup-formats` off master 27e766e. C2 done (2426386: CPU v6 set D only; streams and decodes
  identical to master at 4 fields x k 6/12/16/20, 1 and 16 threads; speed equal or slightly faster).
- GPU baseline: master built WITHOUT nvCOMP fails every v6 encode ("output overflow"): DRaw (the payload buffer) was
  allocated only in the `#if IDX2_GPU_NVCOMP` block. bin/*-m27 are rebuilt with nvCOMP (tmpcl/buildnv.sh,
  build-gpunv). The cleanup allocates DRaw unconditionally (no nvCOMP dependency left).
- GPU cleanup method: python patches of the drivers (scratchpad gp1..gp6.py: Compress / Decompress / EncodeT / DecodeT /
  EncodeSymbols / RecordPre / ParseModel6 / KEncode5 / idx2GpuV6.cuh), then a reference-count dead-code pass (dce.py:
  column-0 functions / kernels / structs / constants with no reference outside their own span; dce2.py: codec_impl
  members). Pitfalls of the span finder: an opening brace line `{ // comment` and a trailing `// comment` after `;`
  both have to be handled, or a span swallows the code after it (seen: orphaned kernel bodies, a struct's head).
  Kernels referenced only in comments (KBfs, KRecordV, KRansEnc*, KBfs6, KRecordV6, ...) removed by name.
- First GPU build of the cleaned tree (cl2): v6 streams differed from master (model region 284 vs 1441 bytes):
  RecordPre used to set `DevTab = true`, which tells KTailModel to append the device-written tables; now
  unconditional. Then GPU v6: 36 / 36 points (4 fields x k 4..20 step 2) streams and GPU decodes byte-identical to
  m27 (tmpcl/gid.sh); GPU v1.2 (idx2App --gpu): 20 / 20 points files and GPU decodes (full, x16 coarser) identical
  (tmpcl/a12id.sh); CPU <-> GPU cross decodes 132-292 dB (xtest.sh, as before).
- Bench scripts removed (only exercised removed formats / knobs): bench/gpu gpu_ans*, gpu_dectest, gpu_fusedcmp,
  gpu_hist, gpu_stats*, nsys_v4, v5test, axt, bal, band, df, f32hi, gpu_axes, gpu_check, gpu_dump_sizes,
  gpu_f32test2, gpu_units*, nsysbal, nsysdf; bench/uni cpudab, cpusweep, dtest, study6, v6test, v6prior.py.

- Merge of C3 (adec495), build cl4: vs m27 GPU v6 36 / 36 streams + decodes identical; GPU v1.2 20 / 20 files +
  decodes identical; CPU v1.2 20 / 20 files (16-thread encode) + decodes (full, x16 coarser) identical; CPU v6 32 / 32
  (1 + 16 threads) identical; appcross (CPU / GPU encoded v6 decoded on both: 132-292 dB) and gpu12dec (GPU vs CPU
  v1.2 decodes 133-261 dB, CPU 16 threads == 1 thread) as before (tmpcl/final.sh).
- Speed (in-memory idx2Bench, B/A = cleaned / master, tmpcl/mb.sh + bench/uni/mbsum.py): gpu6 encode 0.977-1.012
  (median 0.994), decode 0.969-1.043 (median 1.003); gpu12 encode median 0.993 with outliers both ways (0.86-1.20:
  host-threaded phases on a shared machine; the warm stage profile of the worst point, hurricane k12, is equal: best
  31.1-31.3 ms vs 31.1-32.1 ms), decode 0.951-1.043 (median 0.989). C3's own A/B (CPU-only builds): cpu12 1 thread
  encode 0.957-1.006 (median 0.982), decode 0.954-1.012 (median 0.976); 16 threads medians 0.97 / 0.98-1.0; cpu6
  medians 0.973 / 1.003. Merged build cl4, 1 thread pinned (tmpcl/mbcpu.sh, 4 fields x k 6/12/20): cpu12 encode
  0.949-1.006 (median 0.982), decode 0.953-1.000 (median 0.979); cpu6 encode 0.954-1.025 (median 0.990), decode
  0.972-1.019 (median 0.991).
- Source/idx2.hpp (the quom single-header amalgamation, advertised in the README) was a stale snapshot of the v1.0
  library (Core/Core.cpp's include list had none of the v1.2 / v6 sources): removed (user decision) with its generator
  input idx2Gen.hpp and Core/Core.cpp (not part of the CMake build); the README points to the CMake library.

## Summary (kept up to date)
One format per mode, everything else removed; all kept formats byte-identical to master 27e766e.
- Progressive on = format 1.2 with its defaults (CDF 9/7 of whole levels, sig-coder 2 with the built-in default
  model, the compact container): CPU encoder / decoder (any thread count, coarse precision / resolution / region
  decodes) and the GPU encoder / decoder. v1.0 (zfp blocks), v1.1, the brick-local transform, CDF 5/3, sig-coders 0 /
  1 and wavelet packets are gone; their files are refused.
- Progressive off = stream v6 with symbol set D (Version 6, Flags 3) on CPU and GPU; the per-plane masks (and their
  default model), GPU streams v4 / v5, the nvCOMP ANS stage and idx2GpuCheck are gone; other streams are refused.
- Study builds (IDX2_UNI_STUDY, IDX2V6_STUDY, IDX2_CODER_STATS, IDX2GPU_VDSTAT) and ~100 env knobs that selected
  variants or alternative implementations are removed; tuning parameters, debug dumps, profiling and the default-model
  training paths stay. Source shrinks by ~10k lines (idx2Gpu.cu 11.7k -> 7.5k).
- The stale header-only library Source/idx2.hpp (v1.0 only) and its generator files are removed.
- Fixed on the way: GPU builds without nvCOMP failed every v6 encode (DRaw allocated only in the nvCOMP block).
- Checks: GPU v6 36 points, GPU / CPU v1.2 20 points each, CPU v6 32 points (1 + 16 threads) byte-identical streams /
  files and decodes; cross decodes as before; speed neutral (all four modes within noise of master).
