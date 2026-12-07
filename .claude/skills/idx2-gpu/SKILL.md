---
name: idx2-gpu
description: Build, verify and benchmark the idx2 GPU (CUDA) codec on marie and compare it with cuSZ. Use when the user asks to "build the GPU codec", "benchmark idx2 on the GPU", "compare with cuSZ", "profile the GPU kernels", "check GPU vs CPU bits", or changes Source/Cuda/*.
---

# idx2 GPU codec (Source/Cuda)

One format per mode (since the cleanup, branch `cleanup-formats`): progressive off = stream v6 with symbol set D
(header Version 6, Flags 3; Source/Core/idx2Stream.h, idx2V6.h), progressive on = the v1.2 files. Streams v4 / v5,
the v6 per-plane masks, the nvCOMP ANS stage and idx2GpuCheck (v0 layout) are gone; older notes below that name
them (KRecordV, KRansEncR, KBfs, v5test.sh, IDX2GPU_V4 / V6 / ANS ...) are history.
Files: `idx2Gpu.cu` (kernels + codec), `idx2GpuV6.cuh` (set D model kernels), `idx2GpuV6D.cuh` (KRecordD,
KRansEncD, KBfsD), `idx2GpuV12.cuh` / `idx2GpuV12.cpp` (v1.2 on the GPU), `idx2Gpu.h` (API), `idx2GpuBench.cu`
(RD + timing); the plan is Source/Core/idx2Plan.{h,cpp}.
Bench scripts live in `bench/gpu/` (copies) and `Z:\idx2bench\*.sh` (= /home/scratch.duongh_ent/idx2bench on marie).

## Build / run (marie, GPU 1 = RTX 6000 Ada)
- `bash bench/sync.sh` (tars Source + bench to marie), then
  `ssh marie "bash -c 'true; bash /home/scratch.duongh_ent/idx2bench/gpu_build.sh'"` -> build-gpu and build-gpu-nofmad
  (CUDA 13.1, arch 86;89; no nvCOMP any more). Master before the cleanup (27e766e) needs -DIDX2_NVCOMP_DIR: without it
  every v6 encode fails ("output overflow": the payload buffer DRaw was allocated only in the nvCOMP block).
- Bench: `idx2GpuBench <file> nx ny nz f32|f64 <reps >= 1> <sep -1|mask> <rel tol...>` prints JSON per tolerance
  (reps 0 crashes). Env: IDX2GPU_DUMP=<prefix> (decoded arrays), IDX2GPU_DUMP_STREAM=<prefix> (streams).
- Sweeps: `gpu_sweep.sh gpu <name>` -> results/<name>.jsonl (cuSZ error bounds on 4 fields);
  `gpu_cputol.sh` (the CPU v1.1 tolerances); `python bench/gpu/bd_gpu.py <gpu jsonl> <cusz jsonl> <rd.csv>`.
- PR figures: measure the tree the PR produces, idx2 and cuSZ in one session. `marie:src` may hold another session's
  uncommitted experiments, so never build a PR from it: `git merge-tree --write-tree origin/master <branch>` gives
  the merge's tree id; `git archive --format=tar <tree or commit> CMakeLists.txt Source bench | gzip | ssh ...
  "tar xz -C $S/<dir>"` per tree (the branch alone and the merge), cmake as gpu_build.sh into `<dir>/build-gpu`, then
  `bench/gpu/prsession.sh <dir A> <dir B> <tag>` (stream identity A vs B, idx2 / cuSZ / idx2 sweeps; ~2 min).
  `bench/gpu/cusz_sweep.sh <name>` re-times cuSZ without rebuilding it. The figure script and data live on an
  orphan `<branch>-figures` branch (see `pr1-figures`, `gpu-enc3-figures`).
- Profiling: `gpu_nsys.sh <nyx|hurricane|scale|miranda> <tol>` (kernel table; uses --force-export, a stale .sqlite
  otherwise gives old numbers); `gpu_ncu.sh <kernel regex> <launch-skip>`; `gpu_ncusass.sh` + `ncu_hot.py` for
  per-source-line stall samples.
- A/B: `gpu_ab.sh` (srcA = another commit's tree). Marie is shared: runs vary +-10%; interleave A/B.
- Encoder/decoder timeline: `gpu_trace.sh <field> <tol>` (every GPU op of the last Compress: start, duration, gap; host
  gaps show as large `gap`). Quick check after a change: streams + decodes identical to a baseline binary
  (`bench/uni/decident.sh <binA> <binB>`); a pure speed change must keep the bytes identical. `tm.sh <field> <tol> [build]` runs one case with IDX2GPU_TIMING.
- Kernel analysis: `ncux.sh <kernel> <skip> <field> <tol>` (occupancy, IPC, DRAM bytes, FP64/FMA/ALU pipe use: tells
  FP64-bound vs issue-bound vs memory-bound), `ncumem.sh`, `hotk.sh <kernel> <skip> <field> <tol>` (stall samples per
  source line) then `src/bench/gpu/byinst.sh` (same, sorted by executed instructions).
- rANS warp balance: `wstat.sh <field> <tol>` -> results/wstat_*.csv (per warp steps, symbols, units,
  frames, encoder and decoder cycles from clock64; fit a cost model with numpy lstsq).
- Encoder round tools (run from Windows: a wrapper doing `sshpass ... ssh duongh@marie "bash -c 'true; bash
  /home/scratch.duongh_ent/idx2bench/src/bench/gpu/<script> <args>'"`): `bld.sh [save]` (incremental build-gpu; save =
  keep the binary as bin/idx2GpuBench.base), `encab.sh [rounds] [fields]` (A/B baseline binary vs build-gpu: bytes,
  PSNR, median enc/dec GB/s, B/A; alternates the run order per round: the 2nd run of a pair is often ~1-3% slower;
  env EB, REPS), `etrace.sh nyx:1e-2,scale:1e-4` (encoder GPU time per kernel + span), `dtrace2.sh <cases>`
  (decoder kernel times, baseline vs current), `envk.sh <cases> <kernels,comma> VAR=a VAR=b` (etrace per env setting),
  `envrun.sh VAR=v,VAR2=w <script> <args>`, `stall.sh <kernel> <skip> <field> <tol>` (ncu: duration, IPC, waves,
  block limits, stall reasons, DRAM bytes), `f2f.sh <names,comma>` (FP64-pipe SASS instructions per kernel),
  `sass.sh <mangled part> <OPS,comma>` (SASS op counts), `umaxstat.sh` (coded-unit fraction per field/tol).
  Arguments go through csh: no `|` or quotes in them (use commas).

## Stream v6 on the GPU (Source/Cuda/idx2Gpu.cu, idx2GpuV6*.cuh)
Encoder per level: Lift3F (KLift3F 3D / KLift2D(W) XY, the detail coefficients unit-major + a compact low pass, both
record per-unit max |coefficient| into DUMax) -> KListEnc (units that may be non-empty) -> KEncode5<V6> on the list
(second stream, overlapping the next level). SCALE-size separable-z volumes: EncodeBands (z forward of a band of rows
into an L2-sized buffer, then KLift2D from it; level 0 coded per band on SEnc).
Then: KSegCount -> KTailTop -> KUnitOffsets (unit tables, scalars straight to pinned memory), RecordPre (KRecordD:
9-byte frame records + histogram by compact key; KNormFreq6: frequencies + KRansEncD's 16-byte entries; KTabScan6 /
KTabWrite6 serialize the model on SEnc), KUnitEnds + KMoveUnits2 (stored tails in place, part 2 on SMove),
EncodeSymbols (KChains cuts warps on the step-cost prefix, KRansEncD backwards), KTailModel (model region + sizes in
the header on the device), KRansGather. Decoder: CopyModel6 -> unit tables (KTopTableDec, KSegTablesDec) while the
host parses the model (ParseModel6: packed cumulative tables + LUTs, shared memory when they fit) -> KClearLP -> KBfsD
-> KRecon per level (dense unit-major output read by KLift3J / KLift2D). The v1.2 GPU encoder reuses the unit pipeline
with KEncode5<false> (node planes + tails, no symbols; V12Units sets UnitsOnly).

## Knobs (env)
Tuning: IDX2GPU_RANS_WARPSYMS (1800) / WARPFILL (2272) / WARPBITS (131072) (rANS warps; the CPU encoder reads them too),
IDX2GPU_BFS_WPB (decoder warps per block), IDX2GPU_V6SM (decoder table shared-memory budget), IDX2GPU_SEPBRICK (bricks
along separable axes, 16; idx2Plan.cpp), IDX2GPU_SMALL / SMALLD (tile thresholds for the per-axis path, 100 / 256),
IDX2GPU_UMAXGATE (0.9), IDX2GPU_EBANDMB (40) / EBANDL2X (3) / BANDMB (40) (band buffers), IDX2GPU_MOVEBLK (4),
IDX2GPU_NLY / NLX (per-axis lifting block shape). Debug: IDX2GPU_TIMING (rANS steps / activity), IDX2GPU_WARPSTAT=<csv>,
IDX2GPU_HOSTT (host phases), IDX2GPU_V6DBG (decoder tables), IDX2GPU_UMAXSTAT, IDX2GPU_PLANDUMP / PLAN_PRINT,
IDX2GPU_V12PROF, IDX2GPU_V12REPS (idx2App), IDX2GPU_DUMP_LEVELS (v1.2 decode). The float transform is chosen when tol >=
std 2^-17 (2^-14 for f64 input); df64 vs double by the device's FP32:FP64 ratio (> 4: df64; never in the nofmad build).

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
- Double-float (df64) arithmetic: build the error-free transforms from __fadd_rn/__fsub_rn/__fmul_rn. With plain
  operators the default --fmad=true contracts hi*hi + e into an FMA after inlining and silently loses ~1 dB. Any
  df64<->double conversion per element is FP64 work again: quantize/dequantize natively (FloorU32, split integers).
- A kernel whose blocks use > 50 KB of shared memory runs one block per SM: size the blocks so the grid is one wave
  (ceil(warps / SMs) warps per block); a second partial wave doubled the decoder's rANS time.
- The rANS kernels take as long as their slowest warp: balance warps on cost (steps), not symbols. Sparse units have
  few symbols per step (a round takes 1 + the largest d count of its 32 frames).
- Decoder: `gpu_dtrace.sh <field> <tol>` is the decode-side timeline (gpu_trace.sh covers the encoder).
- A kernel that grows past 64 registers drops to one 512-thread block per SM: check `res2.sh <mangled name part>`
  (cuobjdump -res-usage) after adding per-thread state, and cap with __launch_bounds__(threads, 2).
- rANS decode cost is dominated by the slot -> symbol search: the lookup tables are decoder-only (no format change);
  more buckets are cheap. Blocks of KBfs hold up to 32 warps (launch_bounds 1024): keep the grid one wave.
- IDX2GPU_BANDMB: the separable-z band buffer (40 MB; 0 = whole level).
- Check launch geometry against the kernel: KMinMax was launched dim3(NB, 16) but never read blockIdx.y (16x work).
- 64-bit div/mod per element (line index -> address) made KSepAll ALU-bound: precompute per-line bases.
- Patching this file from Git Bash: python heredocs turn a backslash-n inside C strings into real newlines. Write patch
  scripts with the Write tool and use raw strings (r'''...''') for code containing escapes.
- `float(double kernel param)` next to a per-element use: nvcc rematerializes the F2F.F32.F64 from the constant bank
  at every use under register pressure (FP64 pipe). Pass the float value as its own param (lift3_args::OffF, AddOffF).
- Register-prefetch loops: the arithmetic placed right after a load forces the wait there, but moving it to the use
  lets nvcc sink the loads (64-register cap) and the prefetch disappears (KLift3F 2.0 -> 2.4 ms). Measure both.
- Optional per-element work in a hot kernel (KLift3F's per-unit maxima): even disabled at runtime it changed the
  codegen (+14% instructions); make it a template instance and inline it in the steady Z pattern (not in Emit).
- Grids with large static shared memory per warp: check waves (ncu "Waves Per SM", stall.sh). KRansEnc's 32 KB per
  4-warp block ran 2272 warps in 1.33 waves (16-step staging: one wave). KHist is DRAM-bound: more warps don't help.
- Stream region order is free: the decoder only uses the header offsets (ModelOffset, SymOffset, PayloadOffset).
  The encoder writes the stored tails in place after the tables.
- Symbol stage history (gpu-enc3 -> U8): KRecordV / KRansEncR (v5) became KRecordD / KRansEncD (set D); the device
  tail (KTailModel), records enqueued before the scalars sync and the device-serialized tables are the only paths now.
- Byte identity is the check for pure speed changes: `bench/gpu/streq.sh "<envA>" "<envB>" [fields]` (20 streams,
  EB colon-separated); same binary A/B with env toggles: `bench/gpu/envab.sh "<envA>" "<envB>" [rounds]`; vs master:
  `encab.sh` with A=bin/idx2GpuBench.master (built from a `git archive master` tree by Z:\idx2bench\buildbase.sh).
- RD of two configurations at equal PSNR: `bench/gpu/rdpair.sh <out> "<envA>" "<envB>"` + a log-bytes vs PSNR
  interpolation (float transform at 1e-6: SCALE +4.6%, Hurricane +7.9% and cannot reach df64's 135 dB).
- Host costs matter at small fields: cudaLaunchKernel ~3.5-4 us of host time each, pageable cudaMemcpyAsync blocks
  ~5-30 us, every host sync leaves the GPU idle until the host re-launches. Find them with `gpu_trace.sh` (GPU gaps)
  and `bench/gpu/apitrace2.sh <field> <tol>` (host API calls of the last Compress with kernel names). Use Pin()/PinUp()
  pinned staging; enqueue independent work before a wait and wait on an event, not the stream.
- Instruction count per element is the usual hidden cost of tile kernels (KLift2D ~134, KSepAll ~215 per output):
  `hotk.sh` then `byinst.sh` lists instructions per source line. Fewer instructions only help if occupancy holds:
  KSepAll per-line variants (shared or registers) lost to the barrier-heavy original at 8 warps/SM.
- G12 tools (bench/gpu, also in Z:\idx2bench): `trenv.sh <field> <tol> [VAR=v,..]` (gpu_trace + per-kernel sums with
  env; csh cannot prefix env, pass it here), `binab.sh "<envA>" "<envB>" [rounds] [fields]` (interleaved A/B of
  BINA=idx2GpuBench.base vs the build), `streqb.sh "<fields>" [EB]` / `streqe.sh "<fields>" <envB> [EB]` (byte identity
  base vs build), `ncuocc.sh <kernel> <skip> <field> <tol>` (ncux + waves, block limits, L2 hit), `resb.sh <binary>
  <mangled part>` (registers/stack), `memsets.sh` (large memsets/copies with sizes), `sweepb.sh` (sweep with BIN=),
  `gpuidle.sh` (waits until GPU 1 has no other compute process). Keep idx2GpuBench.base = the last commit's build
  (cp after each commit). ONE.sh env strings can carry REPS=5.
- marie is shared: before trusting an A/B check `nvidia-smi --query-compute-apps=pid,process_name --format=csv`; other
  users' jobs on GPU 1 made both binaries 3-10x slower (numbers looked like noise, ratios 0.3-3.6).
- Waves: long-lived blocks (KLift3F streams a whole z line) ran 1.8 waves on Nyx with SMs idle 26% of the kernel; z
  chunks (8-sample warm-up inside the steady Z pattern; IDX2GPU_ZCHUNK) gave 2.15 -> 1.68 ms, Miranda 1.18 -> 0.78.
  Check `Waves Per SM` and active-vs-elapsed pipe percentages in ncu for any grid of few long blocks.
- Strided gathers: a 3D level read through the level array (x stride 2) cost KEncode5 ~2x in its gather; 3D levels
  are written unit-major by KLift3F's DN instance (IDX2GPU_EDENSE3=0: old). KEncode5 is not DRAM-bound otherwise
  (an L2-resident input made it only 4% faster).
- Kernels can write small results straight into cudaMallocHost memory (UVA: device-accessible): the container scalars
  (KTailTop) and the final sizes (KTailModel) need no D2H copy (each copy left the GPU idle 3-8 us). Not for many
  blocks: 1024 blocks writing partials over PCIe delayed KMinMax's completion (slower than one copy).
- Static __shared__ arrays count against the 99 KB per block together with the dynamic size the launch requests
  (SepAll asks for 96 KB): cudaFuncSetAttribute fails with "invalid argument" when they add up past it.
- The z ring must stay 16 slots: bench/gpu/zsched_test.py with RING = 8 fails for every N >= 9.
- Tail order: KSegCount -> KTailTop (1 block) -> KUnitOffsets (were ~14 launches); KReset before KMinMax.
- Shared working tree: another session may hold the main checkout on a CPU branch (cpu-v12). Work on GPU branches in a
  worktree (`git worktree add ../idx2-gpu gpu-enc3`); `bench/sync.sh` run from the worktree syncs that tree to
  idx2bench/src (the CPU work uses idx2bench/srccpu). Check `git branch --show-current` before editing.
- More tools (bench/gpu, also Z:\idx2bench): `bld3.sh [res pattern]` (build + errors + resource usage of matching
  kernels), `ncuv.sh "<env1>" "<env2>" ..` (KLift3F memory/stall metrics per env setting), `ncul.sh <kernel> <count>
  <field> <tol>` (each launch's duration and grid: find which launch is the level you want before `ncux.sh`).
  `apitrace2.sh <field> <tol>` lists host API calls of the last Compress (host-vs-GPU enqueue timing).
- IDX2GPU_PLANDUMP=1 prints levels, bricks, chunks and trees. (The timing-only hacks L3SKIP / E5STOP / LIFTAXES are
  removed; re-add them locally when a floor measurement needs them.)
- Floors (Nyx, g12e): KLift3F 1.65 ms runs at 79% of DRAM peak (1.07 GB); ~1.41 ms (ncu clocks) is the floor. KEncode5
  level 0: gather ~0.74 ms of ~0.9 at 75% DRAM. KRecordV at 1e-6: 74% DRAM, IPC 2.65. Overlapping transform and coder
  fails: KLift3F's 2 blocks/SM take the whole register file (no co-residence), KRecordV's 1024-thread block too; a side
  stream only helps beside kernels that leave room (KRansEncR), and only in a small persistent grid (a big grid's
  blocks are dispatched first and starve the main stream).
- Launch bounds: KLift3F float instances need (TX*TY, 2) to stay at 64 regs (min 1 gave 80-96 regs, 1 block/SM);
  8-byte Real instances need 1 (capping them spilled: Miranda 1e-6 -7.6%). KEncode5 stays at (256, 4): 3 or 5
  blocks/SM were 2-7% slower.
