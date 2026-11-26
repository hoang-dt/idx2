# Progress: idx2 on the GPU (task `idx2_gpu`)

## Goal
A CUDA implementation of idx2 v1.1 that **beats cuSZ** (szcompressor/cuSZ, pSZ 0.19) in both speed and
rate-distortion on SDRBench data, **without losing rate-distortion relative to the CPU idx2 v1.1**
(branch `rd-brick-coder`). Bench GPU: marie GPU 1, RTX 6000 Ada (sm_89, 48 GB, 960 GB/s, 96 MB L2);
data resident on the GPU, timings without host<->device copies (same for cuSZ).
Branch: `gpu-codec` (off `rd-brick-coder`).

## Baseline: cuSZ 0.19 (bench/gpu/cusz_bench.cu, results/gpu_cusz.jsonl on marie)
Built with CUDA 13.1 (`-DCMAKE_DISABLE_FIND_PACKAGE_PORTABLE=ON`, submodules, CUPTI include path).
Timed: compress = process + archive on a reused context (abs error bound, range reduction not timed),
decompress = process; best of 5 after a warm-up.
| field | pipeline | compress GB/s | decompress GB/s | RD (example) |
|---|---|---|---|---|
| Nyx T (512 MB) | lrz (default) | 180-243 | 155-231 | 84.8 dB @ 1.78 bpv |
| Nyx T | spl | 97-153 | 104-147 | 90.4 dB @ 1.40 bpv |
| Nyx T | hicr (best ratio) | 64-78 | 83-94 | 90.4 dB @ 0.69 bpv |
| Nyx T | hitp | 155-170 | 111-122 | 90.4 dB @ 1.66 bpv |
| Hurricane TC (100 MB) | lrz | 113-244 | 149-200 | 84.8 dB @ 3.67 bpv |
| Hurricane TC | hicr | 52-65 | 49-78 | 85.4 dB @ 3.32 bpv |
| SCALE T (565 MB) | lrz | 118-232 | 154-204 | |
| Miranda vx (f64, 302 MB) | lrz | 262-350 | 207-234 | spl/hicr/hitp refuse f64 |

## Constraints learned
- CPU v1.1 stores each (brick, subband, bit plane) stream byte-padded with a varint size; zstd on the chunks
  saves 3-13% of its raw files, but part of that is its own (compressible) container overhead.
- nvCOMP 6 (pip `nvidia-libnvcomp-cu13`, installed in ext/nvcomp on marie) has batched GPU ANS/zstd. Source with
  nvcompdx (device API) in C:\Users\duongh\Desktop\nvcomp.
- The GPU format reorders the bits of each plane (refinement, significance depth by depth, signs) so a block
  decodes a unit with prefix sums; the raw bit count is identical to the CPU's.
- Coarsest level: its subbands share axis positions with different depths, so the per-axis weight tables
  must be per subband (chunk), not per level (that bug cost 1.3 dB on Nyx at k=8).
- A unit's plane boundaries are implied by the decoder state, so only a per-unit total size is needed.
- nvCOMP ANS defaults (64 KB chunks, 2 states/lane, 8 sub-chunks) lose ~3 points vs the byte entropy;
  1 MB chunks, 1 state, 4 sub-chunks are within ~0.5%.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] G1. Reference harness: cuSZ timing/RD, idx2-gpu harness with the same timing rules (idx2GpuBench).
- [x] G2. GPU codec v0 (same math as CPU v1.1), bit-exact with the CPU coder (idx2GpuCheck, nofmad build):
  plan from the CPU layout, lifting kernels, unit encoder/decoder, container. PSNR identical to the CPU.
- [x] G2e'. Container v2: BIC (new-codec's Teuhola/Moffat form) of exponents + bits per unit, 64-unit
  segments, top-level BIC tree of segment lengths; unit-major payload. Tables 2% of the stream at low rate
  (was 35-110%).
  - [ ] group-sequential decode (one size per group of G units): tables -1% at low rate; costs parallelism.
- [x] G3. Lossless stage: nvCOMP ANS (byte symbols) on the payload, 1 MB chunks, 1 state/lane, 4 sub-chunks.
  Beats zstd -1/-3/-9 on the same bytes. Result: smaller than CPU v1.1 (zstd) at every matched tolerance.
  - [-] split streams by class/plane depth: order-0 bit entropy models (class, plane depth below top) gain
    only +1-2 points over byte-ANS; not worth extra tables now.
  - [ ] context modeling inside the coder (would be the next RD step; costs speed).
- [ ] G4. Speed (now 6-45 GB/s vs cuSZ hicr 52-94, lrz 113-350):
  - [ ] G4a. profile (nsys/ncu): transform vs coder vs container vs ANS; host syncs.
  - [ ] G4b. f32 transform + coder everywhere possible; fewer block syncs in the coder; warp-level units.
  - [ ] G4c. fused XY tiles / Z streaming lifting; coding fused with the transform; L2 reuse.
  - [ ] G4d. remove host syncs (device-side layout), CUDA graph.
- [ ] G5. Separable-axis trial on the GPU (CPU trial takes 0.05 s).
- [ ] G6. Full RD + speed comparison vs cuSZ (all pipelines) and CPU v1.1; dashboard update.
- [ ] G7. P > 31 planes per unit (SCALE T at 1e-6 fails).

## Log
- v0 (5eda576): bit-exact; Nyx k=8 75.60 dB = CPU. Sizes table 290 KB vs payload 518 KB at low rate.
- v1 (b38d83e): BIC tables + ANS (64 KB defaults): BD vs cuSZ hicr -54..-72%, vs CPU +4-5% (BD interpolation).
- v2: ANS tuned. Matched-tolerance sizes vs CPU v1.1: Hurricane -6.4..0.0%, Nyx -21..-0.2%, SCALE -2.1..-0.3%,
  Miranda -12..-2.1%. BD vs cuSZ: lrz -83..-94%, spl -83..-89%, hicr -55..-72%, hitp -75..-85%.

## Summary (kept up to date)
GPU idx2 v1.1 codes the same bits as the CPU (verified bit-exact) and stores them in a GPU container
(BIC-coded tables + nvCOMP ANS payload) that is smaller than the CPU's zstd files at every matched tolerance.
Rate-distortion: 55-94% fewer bits than every cuSZ pipeline. Speed is the open item: 6-45 GB/s vs cuSZ
52-350 GB/s.
