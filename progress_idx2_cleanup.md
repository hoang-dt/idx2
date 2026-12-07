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
- [ ] C1. GPU (Source/Cuda): v6 set D + v1.2 only.
  - [ ] C1a. Encoder: drop v4 (KEncode bit-plane coder, BIC tables, unit moves, ANS), v5 symbol pipeline, v6 masks
        (KRecordV6 / KRansEncK6*), alternative transform paths (per-axis path, IDX2GPU_FUSED=0, ...).
  - [ ] C1b. Decoder: drop v4 / v5 / masks decoders (KDecode, KBfs, KBfs6 masks), refuse other versions / flags.
  - [ ] C1c. Knobs: keep tuning + dumps + timing; remove alternatives.
  - [ ] C1d. idx2GpuCheck.cu (v0 layout check), nvCOMP CMake option.
- [ ] C2. CPU v6 (idx2V6Codec, idx2V6.h, idx2V6Tool): drop the per-plane masks (IDX2V6_DSET), idx2V6Prior.cpp,
      idx2V6Study.inc (IDX2V6_STUDY), alternative knobs.
- [ ] C3. CPU v1.2 (idx2Encode / Decode / BrickCoder / Container12 / Common / Read / Write / Parallel*): drop v1.0
      (zfp blocks), v1.1, sig-coder 0 / 1, brick-local transform, CDF 5/3, IDX2_UNI_STUDY, IDX2_CODER_STATS, knobs.
      App options --version / --wavelet / --transform.
- [ ] C4. Applications: idx2Bench (__has_include gating for the base branch), idx2App, idx2V6Tool, idx2GpuBench.
- [ ] C5. Bench scripts / skills / README: delete scripts that only compare removed formats; update skills.
- [ ] C6. Verification: byte-identical files / streams (CPU 1 + 16 threads, GPU) and decodes vs m27; cross decodes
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

## Summary (kept up to date)
(in progress)
