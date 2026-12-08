---
name: idx2-gpu-v7
description: Work on stream v7 in the GPU codec (Source/Cuda/idx2GpuV7.cuh, Compress7 / Decompress7 in idx2Gpu.cu) - build, cross-decode CPU <-> GPU, A/B GPU v7 vs GPU v6 speed, profile KBfs7 / KRansEnc7. Use when the user mentions "GPU v7", "v7 on the GPU", "IDX2GPU_V7", "KBfs7", "KRansEnc7", "K7Warps", or compares GPU v7 with GPU v6 / CPU v7.
---

# GPU stream v7 (branch gpu-v7; progress_idx2_gpu7.md has the history)

Format = the CPU codec's (Source/Core/idx2V7Codec.cpp; shared pieces in idx2V7Format.h). GPU encoder on with
`IDX2GPU_V7=1` (else v6); the GPU decoder reads any v7 stream with flag 4 (state words in the directory).

## Build / check / measure (marie, GPU 1; tree srcg7, scripts in bench/g7 = Z:/idx2bench/g7)
- Sync: `bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srcg7`; build: `bash g7/build.sh [tree] [targets]`
  (build-gpucheck, arch 89; idx2GpuBench + idx2V7Tool). Never build in `src`.
- Correctness: `g7/enc.sh [fields] [tols]` (GPU streams: GPU decode + CPU idx2V7Tool decode, PSNR, max |cpu-gpu|);
  `g7/xdec.sh` (CPU streams decoded on the GPU). Field lists are space-separated there; ab7.sh takes commas.
- Speed: `g7/ab7.sh [rounds] [fields,comma] [tols:colon]` (v6 master vs v7, interleaved, medians, bytes, PSNR);
  `g7/abenv.sh VAR=V,... rounds fields tols` (extra env for v7). Marie is noisy: identical kernels vary up to 8%
  between runs; use >= 3 rounds, 5 for final numbers.
- Profiles: `g7/gk7.sh <f> <tol> [V7] [bin]` (kernel sums; the decode part holds 2 decodes), `g7/tl7.sh <f> <tol>
  enc|dec` (timeline with gaps), `g7/tl6.sh` (same for v6 master), `g7/hotb.sh <kernel> <f> <tol>` (ncu stall samples
  per source line), `g7/ncub.sh <kernel> <f> <tol>` (occupancy, stalls), `g7/wstatg.sh <f> <tol> [VAR=V]` (per-warp
  KBfs7 steps / clocks of a GPU stream), `g7/res.sh <kernel>` (registers / stack), `g7/fn.sh` + `g7/sass.sh`.
- csh on marie: no env prefixes or redirects inside the ssh string: use the wrapper scripts (one6.sh, tl7e.sh...).

## Pipeline
Encoder (Compress7): KEncode5<Real, 2> (leaves in raster order per thread) -> K7Prep + scans -> K7Cand (a warp per
candidate, 32-ary search) + K7Warps (warps at any unit by default, IDX2GPU_V7CUTS=1 bricks / 2 columns; 7200 lane
steps per warp, IDX2GPU_V7WCOST; at most 16 x SMs, IDX2GPU_V7MAXW) -> side stream: table sizes, K7Lay1, zeroing,
K7Ends, table codes, KMove7 part 2 | S: K7Order + GS7 scan -> KRecord7 (64-bit frame records, histogram) -> KMove7
part 1 (carry words) -> K7Model1-3 (model on the device) -> KRansEnc7 -> K7Tail -> KGather7.
Stream: header | payload (224) | exponent table | model (directory + model bits) | symbols.
Decoder (Decompress7): KTopTableDec + KSegTablesDec7 (+ non-empty flags) -> scan + KNEList7 -> host: directory +
model codes (fast bit reader) -> K7DTabs (frequencies / cumulative / LUTs) -> KClearLP -> KBfs7 -> KRecon<Real, true>.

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
