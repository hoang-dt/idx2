# Progress: one idx2 codec for CPU and GPU, progressive on / off (task `idx2_unified`)

## Goal
A single idx2 codec with a progressive switch, implemented on both CPU (multi-core) and GPU:
- **progressive on** = the CPU format (v1.2: bit-plane chunks, precision / resolution / region decoding);
- **progressive off** = the GPU format (in-memory stream, no plane chunks; fastest).
Both CPU and GPU must encode and decode both. Unify everything else (layout, transform, quantizer, symbols,
contexts, default model, header, API) as far as possible **without losing rate-distortion or speed**: no more than
5% regression in RD or encode / decode speed for CPU (vs v1.2, master 9bfa4bc) or GPU (vs v5, gpu-enc3 / master
b868a51). Also close the GPU format's RD gap to CPU v1.2 (PR #3: "4.6-6.3% behind").
Branch: `unified` (off master b868a51). Bench: marie (Threadripper PRO 3975WX, GPU 1 = RTX 6000 Ada).
Work tree on marie: `/home/scratch.duongh_ent/idx2bench/srcuni` (never `src`: another session's GPU experiments).

## Measurements (start)
- Same tolerance (tol = range 2^-k), CPU v1.2 (bin/idx2App-v12h) vs GPU v5 (bin/idx2GpuBench.master),
  results/uni/{cpu_v12_k.txt, gpu_master_k.jsonl}: PSNR identical (<= 0.004 dB); GPU bytes vs v1.2:
  | field | k6 | k9 | k12 | k16 | k20 |
  |---|---|---|---|---|---|
  | Hurricane TC | +1.98% | +3.62% | +2.88% | +2.21% | +1.67% |
  | Miranda vx | +1.97% | +2.86% | +6.35% | +6.28% | +5.69% |
  | Nyx T | +1.33% | +2.70% | +1.96% | +1.62% | +1.17% |
  | SCALE T | +3.80% | +3.83% | +2.27% | +2.11% | +1.63% |
  (Miranda: v1.2 codes the signs.) v5 stream shares: exponent + unit-size tables 0.07-2.9%, stored model 0.01-3.4%
  (largest at k6), ~22 bytes per warp.
- Significance-coding study (Source/Core/idx2UniStudy.inc, IDX2_UNI_STUDY; bench/uni/study.sh + study_table.py;
  results/uni/s1): on the CPU's coefficients, static per-file models (empirical entropy = rANS cost), totals with
  the raw sign + refinement bits, exponents and containers excluded:
  - A = v1.2 symbols (per node and plane, the joint mask of the candidates; context (children height, Ps - B,
    candidates, bucket(Ps)); joint first refinement at Ps - 1 for leaf groups) vs B = v5 symbols (split mask +
    d = Ps - Pc per significant child): **B costs +1.45..+3.36% more than A** (every field and k).
  - A without the joint first refinement: +0.3..+0.8% (that is its gain).
  - Huffman instead of rANS for A (v1.2's coder): +0.23..+0.65%.
  - GPU work proxy (frames breadth-first per depth, rounds of 32 frames, cost = the largest frame's steps):
    **A needs 0.44-0.88x the rounds of B** (0.48-0.62x the steps): per-plane masks are cheaper to decode.
  - B with the previous d as context: -0.1..-0.6% (not enough).

## Design (decided)
- progressive on = v1.2 as it is (bits, files, model.bin). progressive off = **stream v6**: v5's architecture (units,
  warps of 32 interleaved rANS chains, breadth-first frames, raw tails) with **v1.2's symbols and contexts**
  (per-plane joint masks, joint first refinement, optional sign symbols), a **default model shared with v1.2**
  (same training counts: Huffman lengths for v1.2, frequencies for v6), per-context choice default / stored, and a
  header that carries the whole layout (brick dims, levels, separable axes) so either platform can decode it.
- Shared: plan / layout (Finalize), transform (CDF 9/7 global levels, separable axes), weights, quantizer
  (Rounding 21/64, RecOffset), centering and f32-transform flag (recorded), significance symbols and contexts,
  training pipeline. Different by mode: symbol order (v1.2 depth-first per brick per plane chunk vs v6 breadth-first
  per warp), entropy coder (Huffman vs rANS), raw bits (per plane vs per-leaf tails), container (files vs stream).

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] U0. Diagnosis: where v5 loses vs v1.2 (above).
- [ ] U1. Stream v6 spec (header with the layout, exponents, warp directory, model, symbols, tails).
- [ ] U2. CPU reference v6 encoder + decoder (single thread, then multi-threaded); exact sizes vs v1.2 and v5.
  - [ ] exponents: v5 BIC tables vs rANS symbols vs range coding; tail sizes implied by the decoded planes.
  - [ ] model: default model frequencies from the v1.2 training counts; per-context stored / default; precision.
  - [ ] sign symbols (Miranda), warp size / directory cost.
- [~] U3. GPU v6 encoder + decoder (Source/Cuda/idx2GpuV6.cuh, IDX2GPU_V6=0: v5). Every test point decodes to
      exactly v5's array (bench/uni/v6test.sh: 4 fields x k = 6..20). Sizes vs v5: -1.0..-2.7% at k >= 9 (the stored
      model costs +0.3..+5.6% at k6: no default model yet). vs CPU v1.2 (bytes, same PSNR): k20 -0.07..-0.31%,
      k12 +0.1..+0.9%, Miranda +3.8% (signs).
  - [x] kernels: KEncode5 V6 (counts, JR flags in the leaf planes, tails without the JR bits), KRecordV6 (records +
        histogram by compact key, 16-bit counters x2 per word in shared memory with exact carries), KNormFreq6,
        KTabScan6 + KTabWrite6, KRansEncR6, KBfs6 (tables packed in shared memory, ~85 KB), ReconUnit V6.
  - [~] speed (bench/uni/wstat6.sh: per-warp cycles and warp-steps; bench/uni/ncuk.sh, hot6.sh): v6 needs 0.75x
        v5's warp-steps (Nyx k20: 1679 vs 2253 per warp) but each costs more. KRansEncR6 1135 -> 825 cycles per
        warp-step (v5 351): incremental candidates, children masks popped from a per-round queue in plane order,
        branch-free keys, entries two steps / records two rounds ahead, a byte record format, and no lambdas
        capturing the frame by reference (nvcc had put it on the stack: STACK 48). Rejected: a 64 KB global pext
        table (latency on the key chain: 2.4x slower).
        Encode vs v5: 0.82 (Nyx k20) .. 0.99; decode 0.78 (Hurricane) .. 0.96 (+ ~0.3 ms host model parse).
- [ ] U4. GPU encoder + decoder of the v1.2 (progressive) format.
- [ ] U5. One API / app: idx2App `--progressive 0|1` (CPU), GPU bench / library with the same switch; cross-decode
      tests (CPU <-> GPU, both modes).
- [ ] U6. RD + speed sweeps (CPU 1 / 16 threads, GPU) vs v1.2 and v5; figures; PR.

## Log
- 2026-12-05: branch `unified` off master b868a51; study hook + scripts (bench/uni).

## Summary (kept up to date)
(in progress) Diagnosis: v5's RD gap to v1.2 at equal tolerance is 1.2-3.8% (Miranda up to 6.4%), mostly its
symbols (split mask + d: +1.5-3.4% vs v1.2's per-plane masks), stored models and tables at low rates, and signs
(Miranda). v1.2's symbols in v5's breadth-first rANS layout also need ~half the GPU decode steps. Plan: v6 = v5's
layout + v1.2's symbols / contexts / default model.
