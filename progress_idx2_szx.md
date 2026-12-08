# Progress: beat SZx's speed (task `idx2_szx`, branch `fast-cpu`)

## Goal
idx2 (progressive off, the speed mode) faster than SZx at the same PSNR, for compression and decompression, at 1 and
16 threads, on the four timed fields (Hurricane TC, Miranda velocityx, Nyx temperature, SCALE T) at the comparison
points of PR #6 (idx2 at 2^-8, 2^-12, 2^-16 of the range; SZx at 1e-2..1e-5 interpolated to idx2's PSNR). Allowed:
files up to 2% larger than today's progressive-off streams, another threading model than OpenMP, a new
SIMD-friendly format.

Starting point (PR #6 data, idx2 progressive off / SZx, median): 1 thread compress 0.64x, decompress 0.55x;
16 threads compress 2.1x, decompress 0.29x.

## Method
- `Z:/idx2bench/fast/vs.sh <out.jsonl> "<tag>:<idx2Bench>[:modes]" ...`: SZx (cb_szx, mode 2 at 1 thread, OpenMP
  mode 4 at 16 threads) and idx2 builds in one session, in memory, cores picked per invocation, rounds rotated;
  `vssum.py <out.jsonl> --points`: idx2 MB/s / SZx MB/s at idx2's PSNR, per point, medians and minima.
- Stage profiles: `Z:/idx2bench/fast/prof.sh <idx2V6Tool> <threads> [ks] [fields]` (IDX2V6_PROF=1).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [~] S0. Baseline: v6 vs SZx today (marie has 8 GB free: fresh allocations fault slowly) + stage profiles.
- [ ] S1. Cost floors: memory bandwidth 1 / 16 threads; in-cache SIMD 9/7 lifting per value; SIMD rANS decode per
      symbol.
- [ ] S2. Coding-efficiency study of SIMD-friendly symbol sets (dump of the quantized coefficients per unit): must stay
      within ~1% of v6's bytes (leaving room for the 2% budget).
- [ ] S3. New stream (v7, CPU first): same transform, weights and quantization as v6 (same PSNR), new entropy coding.
- [ ] S4. Transform: no per-call large allocations (decode in place in the output), fused / cache-blocked passes,
      quantize / dequantize fused into the passes, AVX2.
- [ ] S5. Threading: persistent pool or OpenMP with few barriers; balanced tasks.

## Log
- S0 (stage profile, 1 thread, Hurricane 2^-16, 431 ms decode): symbols 189 ms, recon (tails + dequantize + scatter
  in double) 167 ms, lifting 34 ms, separable + output 38 ms. SZx decodes that point in ~115 ms. Encoder 500 ms:
  center+sep 42, lifts 40, units ~310 (gather 14 cycles / coefficient, frames, tails 12 cycles / coefficient),
  rANS 84. Nyx / SCALE: each level allocates a new array and memsets it (single thread): under today's memory
  pressure the finest level's recon takes 1-2 s (page faults), at 16 threads too.

## Summary (kept up to date)
- (in progress)
