---
name: idx2-gpu-v7
description: Work on stream v7 in the GPU codec (Source/Cuda/idx2GpuV7.cuh, Compress7 / Decompress7 in idx2Gpu.cu; the only GPU progressive-off stream) - build, cross-decode CPU <-> GPU, A/B against a reference build or master's GPU v6, profile KBfs7 / KRansEnc7. Use when the user mentions "GPU v7", "v7 on the GPU", "KBfs7", "KRansEnc7", "K7Warps", "KRecord7", or compares GPU v7 with GPU v6 / CPU v7.
---

# GPU stream v7 (branch gpu-v7; progress_idx2_gpu7.md has the history)

Format = the CPU codec's (Source/Core/idx2V7Codec.cpp; shared pieces in idx2V7Format.h). The GPU codec encodes only
v7 and decodes only Version 7 / Flags 7 (since progress_idx2_onecodec.md; before it IDX2GPU_V7=1 chose v7 over v6: the
g7 scripts still set it, which only matters for older binaries). No tuning knobs: the values are constants in
Compress7 / SetupEnc7 / Decompress7 (MinCost 7200, MaxW7 16 x SMs, BigF7 2, KeyRecMax 4M, SmMax 99 KB).

## Build / check / measure (marie, GPU 1; tree srcg7, scripts in bench/g7 = Z:/idx2bench/g7)
- Sync: `bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srcg7`; build: `bash g7/build.sh [tree] [targets]`
  (build-gpucheck, arch 89; idx2GpuBench + idx2V7Tool). Never build in `src`.
- Correctness: `g7/enc.sh [fields] [tols]` (GPU streams: GPU decode + CPU idx2V7Tool decode, PSNR, max |cpu-gpu|);
  `g7/xdec.sh` (CPU streams decoded on the GPU). Field lists are space-separated there; ab7.sh takes commas.
- Speed: `g7/ab7.sh [rounds] [fields,comma] [tols:colon]` (master's GPU v6 vs v7, interleaved, medians, bytes,
  PSNR); v7 vs v7: `g7/ab77.sh <old bin> ...` or `one/gab.sh [rounds] [fields] [tols] [reps]` (one/ref vs srcone).
  Marie is noisy: identical kernels vary up to 8% between runs; use >= 3 rounds, 5 for final numbers.
- Profiles: `g7/gk7.sh <f> <tol> [V7] [bin]` (kernel sums; the decode part holds 2 decodes), `g7/tl7.sh <f> <tol>
  enc|dec` (timeline with gaps), `g7/tl6.sh` (same for v6 master), `g7/hotbn.sh <kernel> <f> <tol>` (ncu stall samples
  per source line, no cache flush / clock lock: use this one; hotb.sh flushes L2 and locks clocks, which inflates
  long_sb), `python3 g7/sassx.py /tmp/idx2bench/ncu7/src.csv` after it (executed instructions per SASS opcode),
  `g7/ncub.sh <kernel> <f> <tol>` (occupancy, stalls), `g7/wstatg.sh <f> <tol> [VAR=V]` (per-warp KBfs7 steps / clocks
  of a GPU stream), `g7/estat.sh <f> <tol>` (per-warp KRansEnc7 rounds / steps / clocks + per-round phase split,
  IDX2GPU_V7ESTAT), `g7/res.sh <kernel>` (registers / stack), `g7/fn.sh` + `g7/sass.sh <mangled> [out]`.
- Speed-only encoder change: `g7/same.sh <old bin> <new bin>` (12 streams byte-identical) or `one/gsame.sh <old>
  <new>` (20 streams + GPU decodes). Save the old binary first:
  `cp srcg7/build-gpucheck/Source/Cuda/idx2GpuBench g7/bin/idx2GpuBench.<tag>`.
- csh on marie: no env prefixes or redirects inside the ssh string: use the wrapper scripts (one6.sh, tl7e.sh...).

## Pipeline
Encoder (Compress7): KEncode5<Real, true> (leaves in raster order per thread) -> one CUB scan of (tail bits, lane
steps) pairs in v7 order -> K7Cand (a warp per candidate, 32-ary search; zeroes histogram / carry words) + K7Warps
(warps start at any unit; at least 7200 lane steps per warp; at most 16 x SMs) -> side stream: KMove7 part 1 (carry words, EvCarry7), table sizes, K7Lay1, zeroing, K7Ends,
table codes, KMove7 part 2 | S: K7Order + GS7 scan -> KRecord7 (16-byte key records up to 4M frames, else 8-byte
symbol records; histogram) -> K7Model1-3 (model on the device) -> KRansEnc7 -> K7Tail -> KGather7.
Stream: header | payload (224) | exponent table | model (directory + model bits) | symbols.
Decoder (Decompress7): KTopTableDec + KSegTablesDec7 (+ non-empty flags) -> scan + KNEList7 -> host: directory +
model codes (fast bit reader) -> K7DTabs (frequencies / cumulative / LUTs) -> KClearLP -> KBfs7 -> KRecon<Real>.

Parts (`codec::DecompressPart`, a region / resolution: skill idx2-v7 "Parts" for the shared PlanPart / PartWarps):
the host lists the warps to decode (`bfs7_args::WList`, KBfs7 over NWd CUDA warps), KZeroWarps7 empties the units of
the others (exponent 0: KRecon writes zeros), then by the output level's lifting-box share of its level: < 0.4 ->
DecodeWindows (per level KRecon over a list of the window's units into the level array, KWinGather into a compact
box with the coarser box's low pass, the per-axis LiftLevel, SepAll for the separable axes, KSample), else
DecodeFused with an out_grid (PR #14's path: levels from the output level up lifted whole, sampled). Parts on the
fused path equal the GPU's whole part's samples bit for bit; the box path rounds differently (per-axis KLift vs fused
kernels: ~1e-6 of the range; the check compares it with the CPU's part by PSNR >= 110 dB).
- DecodeWindows' KRecon gets each level's lifting box (KRecon / ReconUnit BLo..BHi; BHi.x < 0 = every value, what the
  whole decode passes): the write-out skips the values outside it (KWinGather reads only the box). Parts -0.1..-9%,
  whole decodes unchanged. A GPU part's kernel time is mostly KBfs7 (the slowest touched warp, 55-69%) and the table
  decodes (KTopTableDec ~55 us, KSegTablesDec7 ~25 us); KRecon was 7-13% (progress_v7_parts2.md).
- Box path vs whole levels (RTX 6000 Ada, IDX2GPU_V7WIN-style forced A/B, best of 20): -25..-81% at 0.005-0.1 of the
  level, -3..-42% at 0.13-0.36, -15..+65% at 0.51-0.53 (the per-axis kernels pass over the box once per axis and
  pass). SeparableLift (a kernel per pass) on SCALE's boxes cost +8% at 0.27: use SepAll.
- KBfs7's time is the slowest decoded warp's: a full-resolution region that keeps a long warp saves little there
  (1e-2 streams have 23-76 warps in all; SCALE 1e-2's eighth is ~5% slower than its whole decoding); the box path
  removes the whole-volume lifting (Nyx 1e-6 64^3 box 5.6 -> 0.68 ms, SCALE 1e-6 11.0 -> 1.4 ms).
- To re-tune the 0.4 switch, add a temporary env override of `Win` in Decompress7 in a scratch tree (never commit a
  behaviour knob) and run forced A/Bs over boxes of 64..256, eighths, halves, with and without downsampling.

## Pitfalls
- KBfs7 / KRansEnc7 are latency-bound per warp: balance warps on lane steps, and allow cuts inside bricks (a dense
  coarse brick holds ~1000 steps).
- A warp's units may be mostly empty at low rates: walk only the non-empty ones (KNEList7), never all units.
- KBfs7 blocks hold the tables in shared memory (one block per SM): size blocks so every warp runs in one wave
  (2273 warps in blocks of 16 left one block for a second wave: 2x).
- Prefetch the encoder's table entries two rounds ahead (one round was not enough: long-scoreboard stalls).
- Contexts of a (child height, Ps class) are consecutive with equal alphabets: key = KeyBase7(Hc, Psc) + state x
  alphabet + symbol (KeyBase7 checked against idx2v7::Keys at setup).
- Per-step `S2R SR_TID.X` rematerialization and generic stores show up in SASS: read %lanemask_lt once, index from a
  global pointer with a 32-bit offset.
- Python patch scripts through Git Bash heredocs turn "\\n" in C strings into newlines: write them with the Write
  tool and raw strings.
- At 1e-2 there are ~100-160 warps for 568 schedulers: one warp per scheduler, no latency hiding; KRansEnc7 /
  KBfs7 time = the slowest warp's instructions x ~4 clk. Count SASS per round/step and remove instructions; the
  per-warp clocks (estat.sh / wstatg.sh) exclude the kernel's block prologue, compare with the timeline.
- Blocks with few warps that copy tables to shared memory: issue 16-byte cp.async for everything, then one wait
  (CpBlock16); a plain copy loop is one dependent global load per iteration (KBfs7 lost ~17 us at Miranda 1e-2).
- Encoder entries (Re7Entry / K7FTab): x = Robison magic M, y = cum | s << 12 | round-down << 17 | (4096 - f) << 20;
  the zero entry (keys >= NKeys7, key 0x7FFF = absent child) is the identity. A store whose address needs
  POPC(ballot) placed before the state update stalls the state chain (in-order issue): defer stores to round end.
- Smaller warps (MinCost < 7200 in Compress7) speed 1e-2 up but cost +2..6% size vs v6: keep 7200.
- KRecord7: at 1e-2 the slowest unit is the time (rstat.sh); big units of sparse data go as 64-node chunks
  (BigF7 in Compress7); keep the other units in plan order (a list order cost 10-30% at 1e-4). Debug statistics only as a
  template instance (a runtime `if (Dbg)` cost 2-5% via registers).
- Small changes (< 1%): compare v7 builds directly (`g7/ab77.sh <old bin> rounds fields tols`), kernel durations
  (`g7/krec.sh` / `krecv.sh` encode, `g7/krecd.sh <kernel> <bin|cur|v6>` decode sums), coding-phase spans
  (`g7/cphase.sh <f> <tol> [runs] [6|7]`) or GPU spans (`g7/span.sh`); the bench takes the wall-clock minimum of 3
  reps (`g7/ab7r.sh 5 ...` for 5). Check `uptime` on marie first: at load average 30+ the A/B swings 1-2%.
- Decoder host side: `g7/hostd.sh <f> <tol> [6|7]` (IDX2GPU_HOSTT parse timings), `g7/apid.sh` (API timeline of the
  last Decompress). The model-code parse (~35 us) overlaps the exponent-table kernels; host stalls show up there.
- FP64 on Ada is 1/64 rate: a per-symbol double log2 made K7Model1 7 us; float with a double fallback near rounding
  boundaries gives identical codes in 3.5 us. Single-block kernels (K7Model2, K7Tail): move bulk zeroing / copies to
  a wide kernel (K7Cand, KGather7).
- Long remote jobs (enc.sh + xdec.sh ~15 min under load): run in the background; `| grep` buffers their output until
  they end.
- A csh `sed -i s/\\r//g` through ssh strips every `r` from the file: write scripts with LF from Windows instead.
