---
name: idx2-unified
description: Work on the unified idx2 codec (branch `unified`, progress_idx2_unified.md) - stream v6 (progressive off) on CPU (Source/Core/idx2V6Codec.cpp, idx2V6Tool) and GPU (Source/Cuda/idx2GpuV6*.cuh), CPU<->GPU cross decoding, CPU v6 speed vs v1.2. Use when the user mentions "v6", "progressive on/off", "unified codec", "idx2V6Tool", "cross decode CPU GPU", or changes idx2V6*.{h,cpp,cuh}.
---

# idx2 unified codec (stream v6 on CPU + GPU)

Format: Source/Core/idx2V6.h (symbols, contexts, compact keys, default model) + idx2Stream.h (header: Version 6,
Flags bit 0 = joint refinement, Reserved6[0] = default-model hash, Reserved6[1] = brick size along separable axes).
Plan/layout shared by both sides: Source/Core/idx2Plan.{h,cpp} (BuildPlan). CPU codec: Source/Core/idx2V6Codec.{h,cpp}
(idx2v6::Compress / Decompress / Peek, OpenMP). GPU codec: Source/Cuda/idx2Gpu.cu (V6 paths) + idx2GpuV6.cuh +
idx2GpuV6Frame.cuh (IDX2GPU_V6=0 encodes v5).

## Build / run (marie, tree `srcuni`; never build in `src`)
- `bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srcuni`
- CPU: `bench/uni/tbuild.sh srcuni idx2V6Tool` (-> bin/idx2V6Tool-srcuni; "Text file busy" when a run uses it: copy
  build-marie/Source/Applications/idx2V6Tool to another name). GPU: `bench/uni/ugpu_build.sh srcuni`.
- Tool: `idx2V6Tool c <raw> nx ny nz f32|f64 <rel tol> [out.bin|""] [threads] [reps]` (JSON), `e <raw> nx ny nz
  f32|f64 <abs tol> <out.bin> [threads]`, `d <bin> <out.raw> [threads]`, `cmp <a> <b> f32|f64`.
  GPU bench: `idx2GpuBench d <stream.bin> <out.raw> [reps]` decodes a stream file (CPU-written too);
  IDX2GPU_DUMP_STREAM=<prefix> writes the GPU's streams.

## Checks
- `bench/uni/xtest.sh <idx2GpuBench> <idx2V6Tool>`: GPU streams decoded on the CPU and CPU streams on the GPU
  (decodes agree to float rounding: 130-290 dB), bytes / PSNR of both encoders (within +-0.003%).
- `bench/uni/cpuab.sh <toolA> <toolB>` (env PROF=1, TH): identical streams + decodes, enc/dec times, stage profile
  (IDX2V6_PROF=1: stage ms + unit-encoder cycles gather/planes/frames/tails).
- `bench/uni/detcheck.sh <tool> [threads] [runs]`: stream at N threads == 1 thread.
- `bench/uni/cpuspeed.sh <idx2App v1.2> <idx2V6Tool>`: whole-process wall times (file I/O both), 1 and 16 threads.
- Debug dumps: IDX2V6_DUMPL=<prefix> (coefficients per level, enc + dec; bench/uni/lvcmp.py / lvcmp2.py: wrong units
  per subband), IDX2V6_DUMPU=<prefix> (per unit E, tail bits, leaf-plane / tail hashes; bench/uni/ucmp.py).

- GPU A/B: `bench/uni/v6test.sh <bin>` (v6 vs v5 of one binary; V6ENV="VAR=x" for the v6 run only),
  `bench/uni/v6master.sh <bin v6> bin/idx2GpuBench-m868` (vs master b868a51, the speed baseline; NOT
  bin/idx2GpuBench.master: a differently built, slower binary), `bench/uni/gpuident.sh <binA> <binB>` (streams
  identical), `bench/uni/etrace6.sh nyx:<eb>,...` (encoder kernel times), `bench/uni/envk6.sh <cases> <regex> VAR=a
  VAR=b`, `bench/uni/ncuk.sh` / `hot6.sh` (BYINST=1: by executed instructions), bench/gpu/gpu_trace.sh /
  gpu_dtrace.sh with B=<binary> (timelines).
- Progressive (v1.2) on the GPU: `idx2App --encode ... --gpu` (GPU encoder, CPU file format; bench/uni/gpu12test.sh)
  and `idx2App --decode <D/name/field.idx2> --in_dir D --out_dir O --out_file f.raw --gpu [--tolerance t]` (whole
  volume; also decodes v6 streams on the GPU). Check: `bench/uni/gpu12dec.sh <idx2App>` (GENC=1: GPU-encoded files
  too; GPU vs CPU decode in dB, CPU 16-thread == 1-thread). Timing: IDX2GPU_V12PROF=1 (v12job: host phases; v12dec:
  memset / KDecode12 / inverse) and IDX2GPU_V12REPS=N (repeat with the codec warm; the first decode pays ~75 ms
  of plan setup). Build: `bench/uni/ugpu_build.sh srcuni idx2App` (build-gpu/Source/Applications/idx2App).
- App cross / speed checks: `bench/uni/appcross.sh <idx2App>` (progressive off: CPU- and GPU-encoded v6 streams decoded
  on both), `bench/uni/prog12speed.sh <idx2App>` (progressive on: CPU 16 threads vs GPU encode / decode; GPU v1.2
  encode stages with IDX2GPU_V12PROF=1: "v12enc: ..."; a fresh process pays ~80 ms of plan setup).
- App: `idx2App --encode <raw> --tolerance <abs> --out_dir D --progressive 0 [--threads N]` writes D/<name>/<field>.idx2
  (the v6 stream); `--decode D/<name>/<field>.idx2 --out_dir O --out_file f.raw` detects v6 by its magic.
  `bench/uni/appspeed.sh <idx2App> [<idx2App for v1.2>]`: progressive on vs off, wall times.

## Symbol set D (the default v6 symbols since U8; header Flags bit 1)
- Format: Source/Core/idx2V6.h `dset` (per frame M = children at Ps, S = significant others (leaves: | refinement bits
  of M0 << |R|), d per other, at fixed steps M 0, S 1, d 2 + j; compact keys KeyM/KeyS/KeySF/KeyD; model region starts
  with gamma(MaxPs + 1)). Default model Source/Core/idx2V6PriorD.cpp. Env: IDX2V6_DSET=0 (CPU) / IDX2GPU_V6D=0 (GPU)
  select the per-plane masks (both decoders read either; Flags bit 1 says which).
- CPU: idx2V6Codec.cpp `symset` descriptor (model build / parse), EncodeUnit `DS` branch (Fr byte: bit 0 M, bit 1 S,
  bits 2..4 d count), decoder lanes `DS` loop. GPU: idx2GpuV6D.cuh (KRecordD: 9-byte records; KRansEncD: 16-byte
  entries DETabD; KBfsD), KEncode5<..., 2>, KNormFreq6 / KTabScan6 / KTabWrite6 with DSet, ParseModel6 (set D tables).
- Checks: `bench/uni/dtest.sh <idx2V6Tool> [ks] [fields] [threads]` (CPU: masks vs D, identical decodes, sizes);
  xtest.sh (CPU <-> GPU); `bench/uni/gpubenchd.sh <idx2Bench master> <idx2Bench> <out.jsonl>` (gpu6 only, ENVU env for
  the branch run) + `python3 bench/uni/gpusum.py <jsonl>` (ratios vs master, the reference speed numbers).
- Changing contexts / keys: update idx2V6.h dset, bench/uni/v6priord.py (same layout), retrain: `bench/uni/v6trainD.sh
  <idx2V6Tool> <out dir> [cores]` (26 training fields x k 6..24 step 3, IDX2V6_HIST dumps, ~10 min on 16 cores) then
  `python3 -I bench/uni/v6priord.py <dir> <.cpp>` -> Source/Core/idx2V6PriorD.cpp (put a zero placeholder first: the
  old model has the wrong layout). Symbol-scheme study before any of that: Source/Core/idx2V6Study.inc
  (-DIDX2V6_STUDY build: `bench/uni/study6.sh <out> [ks] [fields]`, static entropies of schemes vs the current v6).
- CPU set D speed (U9): decoder rounds in DecompressT `if (DS)` (steps M / S per lane, then the d steps from per-step
  lane masks; DecTablesD: one 32-bit entry per context into one arena, LUT reversed before the cum table, 2 padding
  entries; DByte: (leaf, plane, symbol) -> child byte | bad-d flag | next previous-d offset; IDX2V6_DLUT = LUT bits,
  default 9); encoder rANS rounds `if (DS)` (AVX2 lane masks from the frame bytes, a (lane, key) schedule, one tight
  branch-free loop); EncodeUnit AVX2 path for full leaf groups. A/B: `bench/uni/cpudab2.sh <toolA> <toolB> [ks] [fields]
  [threads] [rounds] [core]` (identical streams + decodes, best-of interleaved enc / dec; ENVA=IDX2V6_DSET=0 for the
  masks; CPUS=<list>), `bench/uni/cpustage.sh "tag:tool[:ENV=v]" ...` (best-of IDX2V6_PROF stage totals; KS, FIELDS, N,
  TH, CORE env). Whole-run times on marie swing +-20% (other users): judge by stage profiles or best-of-N.
  Multi-thread timings: do NOT pin to a list of "idle" cores (taskset -c <16 cores>): when another user's process
  lands on one of them, every OpenMP barrier waits for the descheduled thread and a whole process is slower by a
  constant (~0.13 s at Hurricane 2^-4, 0.024 -> 0.156 s, all reps), so even best-of-12 flips per point. Run 16-thread
  A/Bs unpinned (sweep NOPIN=1 / CPUS=0-63); 1-thread runs pinned to the idlest core are fine.
- CPU hot-loop lessons (Zen 2): check the disassembly of a hot loop (objdump, find a distinctive instruction like
  `shrd $0x2d`): GCC compiled `X = Rn ? X >> 16 : X` to a mispredicting branch (fix: `X >>= 16 * Rn`); iterating set
  bits from the top (`Ln = 31 - clz(Am); Am ^= 1 << Ln`) is a ~6-cycle serial bsr chain per element (iterate with
  ctz / `Am &= Am - 1` and fill the output from the end); a lambda called from 3 sites was not inlined (one loop over a
  schedule instead); batching independent loads did not help an instruction-bound loop. Time loop sections with
  rdtsc accumulators under a temporary -D macro (build dir per variant: cmake -B build-<tag> "-DCMAKE_CXX_FLAGS=-D...").
- GPU pitfalls: KBfsD's tables must stay in shared memory (99 KB; ~1000 contexts present at fine tolerances): the
  parse truncates each table after its last symbol with a frequency and picks LUT bits per context kind from tiers
  (leaf d contexts first) to fit; the offset word packs cum | LUT/8 << 16 | (LUT bits - 1) << 29. IDX2GPU_V6DBG=1
  prints table bytes and shared 0/1 (0 = global fallback: ~10% slower). The CDF search reads 3 boundaries at once,
  prefix-counted (no sentinels: they pushed SCALE 2^-20 out of shared memory). -DIDX2GPU_VDSTAT build: average
  search iterations (0.2-0.35). KRansEncD needs KRansEncR's 16-byte entries (8-byte v6 entries: +20% per step).
  Per-step cost, not step count, was the gap (warp steps equal v5's: IDX2GPU_WARPSTAT csv `frames` column = steps |
  rounds << 32 for the encoders). More rANS warps (IDX2GPU_RANS_WARPFILL 4544) help decode but cost encode and size.

## In-memory benchmark (idx2Bench; the PR figures)
- `idx2Bench <raw named <name>-<field>-[x-y-z]-Float32.raw> --modes cpu12,cpu6,gpu12,gpu6 --ks 4,6,..,20 --threads 1,16
  --reps N --tag T` prints `@@ {json}` per (mode, threads, k): bytes, PSNR, best / median ms (warm-up dropped). Input
  read into memory first; v1.2 files go to an in-memory store (FOpen in Core/InputOutput.h, MemFiles.h: fopencookie);
  gpu6 = the build's GPU stream (v5 on master). Build: `bench/uni/ugpu_build.sh <tree> idx2Bench` (after adding a
  target, re-run `cmake -S <tree> -B <tree>/build-gpu`: "No rule to make target").
- Baseline: branch `bench-base` = master b868a51 + the store + idx2Bench (+ CMake: Cuda before Applications,
  CUDA::cudart public), tree `srcmb` on marie, bin/idx2Bench-base1. Sweep: `bench/uni/membench.sh <base> <unified>
  <out.jsonl>` (2 interleaved rounds, 1 thread on core 33, 16 threads on 32-47, ~1 h). Figures: branch
  `unified-figures` (make_figures.py). Quick checks: mbtest.sh, mbstage.sh (IDX2_PROF stage profiles of two builds).

## GPU v6 vs v5 tools (U7)
- `bench/uni/prof6.sh <v6 bin> [cases] [enc|dec|both]`: encoder (etrace6) and decoder (dtrace2) kernel times, master
  v5 vs v6. `bench/uni/dab.sh <binA> <binB> <cases> [rounds]`: decoder kernels, interleaved, medians.
  `bench/uni/decident.sh <binA> <binB>`: streams + GPU decodes byte-identical (4 fields x 4 tols).
  `bench/uni/envident.sh <bin> VAR=a VAR=b` / `envab.sh <bin> VAR=a VAR=b [fields] [KS]`: same for env settings.
  `bench/uni/gpubench.sh`: the GPU modes of the in-memory benchmark (master vs unified, interleaved).
- Host model parse: IDX2GPU_HOSTT=1 prints "v6 model parse (host)". Decoder timeline: bench/gpu/gpu_dtrace.sh with
  B=<bin> (the gap before KBfs6 is the parse not hidden by the table decode).
- Knobs: IDX2GPU_K6DEEP=0 (KRansEncK6 instead of KRansEncK6D), IDX2GPU_RECFLAT (1 flat keys, 0 per-lane runs).

## Pitfalls
- A kernel table pointer that may point to global or shared memory (chosen at run time) makes every load a generic
  load (L1TEX path, long scoreboard): make the shared case a template parameter (KBfs6<Sh>).
- Host loops of data-dependent short lengths (0-3 iterations) cost a branch miss each (~15-20 cycles on Zen 2):
  ParseModel6's tables are built with fixed-length passes. Measure host parse steps with rdtsc splits before guessing
  (cold memory and pinned writes were not the cause).
- `env VAR= cmd` still sets VAR (getenv returns ""): use VAR=0 or omit it when A/B-ing an "is set" switch.
- glibc cookie streams (fopencookie, fmemopen) read through `_IO_default_xsgetn`: an unbuffered (_IONBF) stream calls
  the read hook once per byte (412 chunks: 252 ms instead of 1.5 ms). Give them a stdio buffer (32 KB).
- The significance study hook (`UniStudyUnit` in EncodeSubbandTree) slowed the v1.2 encoder's subband coding ~40% at
  low rates (whole encode -4%) even when off: it is compiled only with -DIDX2_UNI_STUDY now. Compare encoder stage
  profiles (mbstage.sh / IDX2_PROF `prof: ... blocks`) when a code path that should be unchanged gets slower.
- `pkill -f <pattern>` inside `ssh ... "bash -c '...pattern...'"` matches (and kills) its own shell: put kills in a
  script file and write the pattern as `[m]embench.sh`.
- rANS renormalization: the GPU stores `(F << 20) - 1`, which wraps to 0xFFFFFFFF for F = 4096 (never renormalize).
  A CPU `X >= (F << 20)` in 32 bits wraps to 0 (always): compare in 64 bits. Symptom: some warps desync (runs of
  units with wrong planes + wrong bits-back tails of early units).
- Floating-point reductions (center, std) must not depend on the thread count: fixed blocks, summed in order.
- `std::vector<T> X(size_t(N));` is a function declaration (most vexing parse): use static_cast<size_t>(N).
  Scratchpad vexfix.py-style regex sweep after patches.
- Zen 2 (marie): pext/pdep microcoded -> 64 KB compress/expand tables (sym_tabs); perf is not allowed
  (perf_event_paranoid 4): time stages with rdtsc counters.
- CPU encoder speed lessons: a per-key table > L2 (684 KB) slowed rANS; brick-major unit order was slower than
  chunk-major (keep LevelUnits order 0); computing leaf planes inside the gather loop doubled its time (separate pass);
  branchless tails were slower at high rates (most leaves significant: the branch predicts).
- GPU v6 encoder: KRecordV6 runs 1024 threads x 64 regs per SM (the whole register file): nothing overlaps it.
  KRecordV6 knobs: IDX2GPU_V6KEYS=0 (no recorded keys: KRansEncR6 derives them), IDX2GPU_RECFLAT (1: a lane per
  (frame, step)), IDX2GPU_RECAHEAD (unit grab one ahead: slower). IDX2GPU_HOSTT=1: host model parse time.
- machine noise on marie (load ~5, other users): interleave A/B runs, compare stage profiles, not single totals.
- GPU v1.2 decoder (KDecode12): the CPU decoder re-decides the transform precision for coarser decodes
  (UseF32Transform with the decode tolerance): mirror it or the decodes differ by ~0.03 dB. The chunk buffer must
  end with 8-aligned zero padding (the bit readers prefetch 32-bit words: "misaligned address" otherwise).
  ParallelReadChunk held its mutex during fopen/fread (reads serialized): it now reads outside the lock (Loading
  flag); a 95 MB k20 file's chunks: 46 -> 8 ms with 16 threads.
- GPU v6 encoder speed experiments that did not pay (all byte-identical, see progress U3): a warp per rANS warp writing
  keys in KRansEncK6's order (too few warps), depth-major keys staged by cp.async (per-round setup costs more on short
  rounds), rank-based flat keys (extra 64-bit shuffles). Kept: KEncode5 leaf-group pass per group size, 8-byte rANS
  entries. Always A/B end to end (v6master.sh with both binaries): kernel times from etrace6 can improve while the
  Compress gets slower (extra scans / launches).
- etrace6.sh / envk6.sh default to srcuni/build-gpu's binary: rebuild after a revert, or pass the binary.
