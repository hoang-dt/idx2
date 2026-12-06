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
- [x] U1. Stream v6 spec: Source/Core/idx2V6.h (contexts, compact keys, frame steps, default model) +
      Source/Core/idx2Stream.h (header: Version 6, Flags bit 0 = joint refinement, Reserved6[0] = default-model hash,
      Reserved6[1] = brick size along separable axes). Plan builder in the core (Source/Core/idx2Plan.{h,cpp}).
- [x] U2. CPU v6 encoder + decoder (Source/Core/idx2V6Codec.{h,cpp}, OpenMP; tool idx2V6Tool c/d/cmp).
      Cross decoding (bench/uni/xtest.sh, 4 fields x k 6/12/20): GPU streams decode on the CPU and CPU streams on
      the GPU, decodes agree to float rounding (130-290 dB); CPU-encoded bytes within +-0.003% of the GPU's, same PSNR.
      Bug found on the way: rANS renormalization threshold `F << 20` overflows for F = 4096 (the GPU stores
      `(F << 20) - 1` = 0xFFFFFFFF: never renormalize); the CPU encoder must compare in 64 bits.
      Debug tools: IDX2V6_DUMPL=<prefix> (coefficients per level, enc/dec; bench/uni/lvcmp*.py),
      IDX2V6_DUMPU=<prefix> (per-unit exponent / tail bits / leaf-plane and tail hashes; bench/uni/ucmp.py).
  - [x] exponents: v5 BIC tables (kept). model: default model from the v1.2 training counts (bench/uni/v6prior.py ->
        Source/Core/idx2V6Prior.cpp), per-context absent / default (+ patched symbols) / stored by exact cost.
  - [~] CPU speed vs v1.2 (idx2App --progressive 0 vs 1, same binary and mmap I/O, bench/uni/appspeed.sh,
        results/uni/appspeed1.txt): 1 thread enc 0.84-1.04x, dec 0.97-1.16x; 16 threads enc 0.91-1.44x, dec 0.88-1.24x.
        Weak: k12 1-thread encodes (Nyx 0.84, SCALE 0.86: the unit gather), SCALE 16-thread decode (0.88-0.93).
        Done: one symbol pass per unit (keys replayed by the rANS pass), byte tables, SSE2 leaf frames, empty-unit
        pre-pass, reciprocal rANS division, word-shifted payload copy, decoder lane bitmasks / 64-bit child-plane
        updates / reciprocal weights; deterministic statistics. Rejected: brick-major unit order (slower), branchless
        tails (slower at high rates), leaf planes inside the gather loop (2x slower gather).
  - [ ] sign symbols (Miranda).
- [~] U3. GPU v6 encoder + decoder (Source/Cuda/idx2GpuV6.cuh + idx2GpuV6Frame.cuh, IDX2GPU_V6=0: v5). Every test
      point decodes to exactly v5's array (bench/uni/v6test.sh: 4 fields x k = 6..20). With the default model: sizes
      vs v5 -1.3..-3.8% everywhere; vs CPU v1.2 about equal except Miranda +2.8..3.2% (v1.2 codes the signs).
  - [x] kernels: KEncode5 V6 (counts, JR flags in the leaf planes, tails without the JR bits), KRecordV6 (records +
        histogram by compact key, 16-bit counters x2 per word in shared memory with exact carries), KNormFreq6,
        KTabScan6 + KTabWrite6, KRansEncR6, KBfs6 (tables packed in shared memory, ~85 KB), ReconUnit V6.
  - [~] speed (bench/uni/wstat6.sh: per-warp cycles and warp-steps; bench/uni/ncuk.sh, hot6.sh): v6 needs 0.75x
        v5's warp-steps (Nyx k20: 1679 vs 2253 per warp) but each costs more. KRansEncR6 1135 -> 825 cycles per
        warp-step (v5 351): incremental candidates, children masks popped from a per-round queue in plane order,
        branch-free keys, entries two steps / records two rounds ahead, a byte record format, and no lambdas
        capturing the frame by reference (nvcc had put it on the stack: STACK 48). Rejected: a 64 KB global pext
        table (latency on the key chain: 2.4x slower).
        Baseline: bin/idx2GpuBench-m868 = master b868a51 built with ugpu_build.sh (bin/idx2GpuBench.master is a
        differently built, slower binary: do not use). bench/uni/v6master.sh (v6 vs master v5, interleaved).
        Recorded keys (KRecordV6 writes every symbol's compact key from the unit's symbol base B.Base[U], records =
        key offset | last step | S0; KRansEncK6 streams them, keys / entries pipelined across rounds): rANS kernel
        1323 -> 730 us (Nyx k20; v5 638), KRecordV6 645 -> 880 us. Decoder: the model bytes copied async and parsed
        while the unit tables decode (host parse 125-270 us). vs master v5 (m868): encode 0.84 (Nyx k20) .. 0.99,
        decode ~0.92 .. 1.09. Rejected: deeper in-round prefetch, unit-grab lookahead (slower), flat (frame, step)
        key pass (same time), more warps (WARPFILL 3408/4544: mixed, +0.2% bytes). KRecordV6 is instruction bound
        (647M warp instr vs v5 328M); KEncode5 L0 saturates the GPU (no overlap with the next level's lifting).
        KEncode5 / KRecon: v6 is a template parameter (the v5 instance is master's code again: 788M vs master 783M
        instructions; it was 859M with the runtime v6 branches). Official (results/uni/v6master_u4.txt, vs m868):
        encode 0.84-0.99 (< 0.95 at k16-20 on Hurricane / Nyx / SCALE, Hurricane k12 0.91), decode 0.91-1.07
        (< 0.95: Hurricane k16, Nyx k16-20). KRecordV6 split (Nyx k20, ncu): records only 374 us / 186M instr,
        + histogram walk 741 / 626M, + flat keys 811 / 647M, all 904 / 741M: the per-step key work (~180 thread
        instructions per key: frame setup ~77, steps + histogram ~100) is the irreducible part with this design;
        moving it into KEncode5 saves little. Rejected: interleaved (stride-32) key layout (KRecordV6 1146 us).
        OPEN: GPU v6 encode at k16-20 is 5-16% behind v5 (1.5-2.3% smaller output).
        2026-12-05 (after the compaction): KEncode5 leaf groups in one compile-time pass per group size (the group's
        max / min plane packed in bytes: no shared-memory reloads for the JR mask / MinP; KEncode5 L0 Nyx k20 1445 ->
        1292 us), rANS table entries 16 -> 8 bytes (RansStepE6: the bound from F; KRansEncK6 -3..-6%). Streams
        byte-identical (gpuident). vs m868 (results/uni/v6master_u8.txt): encode h 0.96/0.92/0.89/0.90, m 0.98/0.97/
        0.96/0.97, n 0.99/0.96/0.91/0.87, s 0.98/0.99/0.92/0.93 (k6/12/16/20); decode 0.93-1.07 (noise +-4%).
        Analysis (Nyx k20): v6 codes 77.6M symbols vs v5's 157M, with fewer warp-steps (1678 vs 2253 per warp), but
        each costs 2x the cycles: KRansEncK6 is latency bound on its key loads (155 MB of keys come back from DRAM,
        long-scoreboard 2.9 per issue vs 0.8 for KRansEncR, which derives its symbols; 16 warps per SM: one wave),
        and KRecordV6's per-key work is ~4x KRecordV's per symbol (key derivation ~27%, owner search ~15%, frame
        setup ~15%). Rejected: the round layout (a warp per rANS warp writes keys step-major in KRansEncK6's order:
        KRecordV6R 1269 vs 912 us, 3.4 ms on SCALE, too few warps; KRansEncK6R only -9%), per-lane KRecordV6
        (IDX2GPU_RECFLAT=0: faster only at Nyx k20), keys depth-major across units (KEncode5 counts per (depth, unit),
        GSK scan; a round's keys one segment staged in shared memory 3 rounds ahead by cp.async, 1-byte records:
        KRecordV6 -3..-6%, KRansEncK6 -8% at Nyx k20 but +20-40% on short rounds (per-round setup); end to end
        0.97-0.99 of before: reverted), flat keys from per-frame event queues and their prefix ORs (rank of the plane
        instead of 4 emulated byte compares: +2..5% KRecordV6, the extra 64-bit shuffles cost more: reverted).
- [x] U4. GPU encoder + decoder of the v1.2 (progressive) format.
  - [x] encoder (Source/Cuda/idx2GpuV12.{cuh,cpp,h}; idx2App --gpu): the v5 unit pipeline with the CPU layout
        (KEncode5 v5: node planes, tails), KCode12 (a block per unit: mode 0 counts the model sample's masks, mode 1
        the bits of every plane stream, mode 2 the records in EncodeSubbandV11's recorder format; plane by plane,
        nodes in preorder, masks compacted over the existing children like EncNodeJ), the host builds the model
        (BuildSigModel on the GPU's counts, the CPU's sample and halves) and writes the files with the CPU code
        (EncodeV12Records: replay, flush, metadata). Bricks along separable axes: 16 (the GPU units are <= 16^3;
        the metadata records it). bench/uni/gpu12test.sh: 4 fields x k 6/12/20 decoded by the CPU at the CPU's PSNR
        (full and 16x coarser decode), sizes -0.001..-0.48% vs the CPU encoder with the same bricks.
  - [x] decoder (KDecode12 in idx2GpuV12.cuh, codec::V12Decode, idx2gpu::DecodeV12; `idx2App --decode ... --gpu`).
        Host: V12DecodeJob (idx2Decode.cpp) lists the tasks = brick groups of one (level, subband, chunk) (their
        bricks continue each other's plane streams) with, per plane key, the chunk and the group's first bit; reads
        the chunks in parallel (ParallelReadChunk, which now reads the file outside its lock: the CPU parallel
        decoder gains too) into a pinned buffer the codec reuses. GPU: a warp per task, a lane per plane stream
        (key; 2 keys per lane for spans of 33-64 planes); items = internal nodes in preorder concatenated over the
        task's bricks; lane v decodes plane KeyHi - v of item i at step i + v (the node's state after the plane above
        comes from lane v - 1 by a shuffle; children's significance planes in a ring by item; child K of item n is
        item n + 1 + K x subtree size). Leaf groups: per-lane plane bytes in a ring, ballots give the magnitudes once
        the last lane is past, lanes 0..7 dequantize (v1.2 bias / scale, reciprocal weights) into the level arrays;
        then the existing inverse lifting (DecodeFused, dense off). Coarser decodes re-decide the transform precision
        like the CPU (f32 at tol >= range 2^-16). bench/uni/gpu12dec.sh: 4 fields x k 6/12/20, CPU- and GPU-encoded
        files, full and 16x coarser: GPU decode = CPU decode to 128-292 dB (same PSNR to 0.001 dB); CPU 16-thread
        decode still identical to 1 thread. Speed (steady state, IDX2GPU_V12PROF=1 IDX2GPU_V12REPS=3): Nyx k6/12/20
        host 8/10/20 ms + GPU 10/14/35 ms; SCALE 7/9/15 + 20/27/51; Miranda 6/7/10 + 6/8/13. CPU v1.2 decoder, 16
        threads, whole process: 270-880 ms. KDecode12 is issue bound (Nyx k20: 875 warp instructions per step, 10.6
        active lanes per instruction); done: 4 KB pdep table in shared memory, one 8-byte descriptor per tree item,
        current brick in registers, ballots without per-lane shifts (-10..-28%).
- [x] U5. One API / app: idx2App `--progressive 0|1` (0 writes the v6 stream as <field>.idx2, --decode sniffs the magic
      "IDX2" vs v1 metadata text) and `--gpu` (encode / decode on the GPU, either mode). Cross tests through the app:
      bench/uni/appcross.sh (progressive off: CPU- and GPU-encoded streams each decoded on CPU and GPU, 4 fields x
      k 6/12/20: same PSNR, decodes agree to 132-292 dB, CPU vs GPU stream sizes within 0.003%), bench/uni/gpu12test.sh
      + gpu12dec.sh (progressive on: GPU-encoded files on the CPU, CPU- and GPU-encoded files on the GPU, full and 16x
      coarser precision). Progressive-on speed: bench/uni/prog12speed.sh (results/uni/prog12speed_u11.txt).
- [x] U6. RD + speed sweeps (CPU 1 / 16 threads, GPU) vs v1.2 and v5: results/uni/v6master_u8.txt (GPU v6 vs v5),
      appspeed_u11.txt (CPU progressive on vs off), prog12speed_u11.txt (progressive on, CPU vs GPU).
  - [x] In-memory timing (user: no file reads / writes in the times): `FOpen` (Core/InputOutput.h) routes the v1.2
        files to an in-memory store (MemFiles.h, fopencookie, 32 KB stdio buffer: unbuffered cookie streams read a
        byte per callback, 252 ms instead of 1.5 ms for 412 chunks); `idx2Bench` (cpu12 / cpu6 / gpu12 / gpu6);
        baseline = master b868a51 + the store + idx2Bench (branch bench-base, tree srcmb, bin/idx2Bench-base1).
  - [x] Found by the sweep: the study hook in EncodeSubbandTree made the v1.2 encoder 4% slower than master (subband
        coding +40% at low rates; worst -6.6%): now only with -DIDX2_UNI_STUDY (bd9fdbd). A second GPU codec in a
        process failed on banded fields (SCALE): the band stream / events were created once per process (also on
        master; c583ffd).
  - [x] Sweep (results/uni/membench_m2.jsonl + membench_m3.jsonl (3 more 16-thread / GPU rounds) +
        membench_m2_scalegpu.jsonl), figures on branch unified-figures (make_figures.py):
        CPU progressive on vs master v1.2: identical bytes, 1 thread 0.97-1.03 (enc and dec), 16 threads 0.94-1.10
        (runs of one config spread +-15% on the shared machine). GPU v6 vs v5: 1.3-9.1% smaller, encode 0.865-0.999
        (15 / 36 points below 0.95: k14-20 Hurricane / Nyx / SCALE, Hurricane k4-12), decode 0.895-1.078 (4 below
        0.95, k16-20). Progressive off vs on: sizes -10.7% (Nyx k4) .. +3.4% (Miranda, signs), CPU 1 thread encode
        0.77-1.19 (median 0.92), decode 0.92-1.51; 16 threads encode 0.90-1.80, decode 0.66 (SCALE k4) - 1.78; GPU off
        4.4-38x faster to encode, 4.9-18x to decode. GPU vs 16 threads: off 23-61x encode, 21-73x decode; on
        1.9-13x encode, 2.4-10x decode (the host writes / gathers the v1.2 chunks).
- [~] U7. GPU v6 vs v5 at high rates (user: "fix these": encode up to 13% slower, decode up to 8-10% slower). Profiles
      (bench/uni/prof6.sh: etrace6 + dtrace2, master v5 vs v6): encoder +159 us of +193 (Hurricane 2^-18) and +583 of
      +632 (Nyx 2^-20) in KRecordV6 + KRansEncK6; decoder: KBfs6 +88..+210 us, the host model parse (~180 us) only
      partly overlapped.
  - [x] Decoder (78b8b4c, streams / decodes byte-identical): KBfs6<Sh> (the table pointer could point to global or
        shared memory: every table load was generic, long scoreboard; -5..-7%), Cc[S] / Cc[S + 1] carried through the
        CDF search (-1..-3%), NCand from popc(symbol) (neutral); ParseModel6 180 -> 105-120 us (fast_bit_reader: a
        64-bit buffer refilled below 25 bits; stored tables with fixed-length loops: cumulative pass + LUT by bucket
        counts and prefix sum (the data-dependent short loops cost a branch miss per symbol); possible contexts
        cached). Not it: pinned-memory writes, cold model bytes (a parse twice in a row costs the same).
        Decode vs m868 (v6master.sh, best of 10): 0.93-1.10, below 0.95 only SCALE 2^-18 (0.934), Nyx 2^-20 (0.947).
  - [x] Encoder: KRansEncK6D (records 5, keys 2, first entries 1 round ahead; rounds average ~4 steps): -3..-6% of the
        rANS kernel (same words). Under ncu's base clocks KRansEncK6D ~= KRansEncR (625 vs 617 us at Nyx): the gap at
        boost clocks is DRAM (310 vs 154 MB read: the keys).
  - [x] Rejected (all byte-identical): per-lane incremental keys in KRecordV6 (RECFLAT=2: same instructions, lower
        thread efficiency: same time); KRecordV6 of the level-0 units early on a low-priority stream (IDX2GPU_RECEARLY
        experiment, identical streams: 142 blocks 0.96-0.99, 80: 1.0, 24-48: up to 0.68; the GPU is not idle enough
        during the coarse levels; upper bound with level 0 skipped: Nyx 4.3 ms vs v5 4.55); 2x rANS warps
        (WARPFILL 4544: decode +2..6%, size +0.05..+0.36%); 256-bucket decoder LUTs for 8-bit contexts (the packed
        offsets have 16 bits for the LUT and the tables would leave shared memory). Stats (CPU, IDX2V6_STATS hook, not
        kept): ~4 symbols per frame (Hurricane 4.3, Nyx 4.05), only 2-3% of symbols repeat the previous key of their
        frame (no run-length gain); the SIMD video intrinsics are only ~4-5 SASS instructions.
  - [x] KRecordV6 flat mode with a histogram count per key (RECFLAT=3, default, 7efef35): -6..-8% (the run detection
        cost more than the 2-3% extra atomics).
  - Final (in-memory benchmark, results/uni/membench_gpu3.jsonl, 5 rounds, PR figures on unified-figures ce003ed): GPU
        v6 vs v5 decode 0.943-1.123 (median 1.03; < 0.95 only SCALE 2^-16), encode 0.875-0.995 (12 / 36 < 0.95:
        Hurricane 2^-12 .. 2^-20, Nyx and SCALE 2^-14 / 2^-16 .. 2^-20).
  - [ ] Encode stays 0.88-0.99 of v5 at 2^-12 .. 2^-20 (KRecordV6: ~2x v5's instructions per frame, integer-ALU bound,
        IPC 2.8): closing it needs a cheaper symbol derivation (a format change) or a different symbol pipeline.
  - [ ] Miranda sign symbols (v6 +2.8% vs v1.2 there; would add GPU work).
- [x] U8. Close the GPU encode gap with a format change (user, 2026-12-05: "close the encoder gap without making the
      file size larger more than 2%"). Target: GPU progressive-off encode >= 0.95x of master v5 at all 36 points, size
      <= +2% vs the current v6 (same PSNR), decode still >= 0.95x of v5; CPU and GPU both encode / decode the stream.
      Kernel gap (nsys, v6 7efef35 - m868 v5, us): Hurricane 2^-16 +152 (KRecordV6 +91, rANS +27, KEncode5 +20),
      2^-20 +231 (+126, +48), Nyx 2^-20 +572 (+419, +67, KEncode5 +89), SCALE 2^-18 +748 (+368, +196, +195).
      The v6 per-plane masks need a per-step key derivation (~4x v5's per-symbol work in KRecordV6, keys read back
      from DRAM by the rANS kernel); v5's per-child d symbols are derived once per frame into a 64-bit record.
  - [x] Study (Source/Core/idx2V6Study.inc, -DIDX2V6_STUDY, bench/uni/study6.sh; static per-file models on the CPU
        v6 units, + stored-table bits): symbol schemes vs A = v6. Nyx 2^-12: B0 (v5 symbols) +1.06% of the stream;
        B3 (v5 + d context (Z: a d = 0 earlier, the previous d) + every leaf's first refinement bit joint with its d,
        alphabet 64) +0.05% (symbols only +0.37%); H1r (joint mask of the children at Ps, split mask of the rest, d,
        refinement mask) -0.07%.
        Full sweep (results/uni/study6c.txt, symbols only, % of the v6 stream; max over 36 points): B0 6.5 (SCALE
        2^-4), B4 4.6, B7 (+ split mask context by existing children) 1.9, B9 (+ the number of significant children)
        1.7 (Miranda 2^-12..2^-20: 1.1-1.7, others <= 0.6), B10 (B9 + leaf signs joint with d, previous sign context)
        0.6, H1r 1.35 (Nyx 2^-4; Miranda <= 0.74). Compact contexts (study6d: GPU budget ~30K histogram keys, 64-bit
        records): Ps classes (exact to 15, then 4 wide) cost nothing (C4 = C2), Ps buckets +0.4..0.5 (C5); six
        Z / previous-d combinations instead of ten +0.1; a partial-node flag instead of the existing-children count
        +0.1. C6 (compact) max 1.93 (Miranda), C7 (C6 + signs) max 1.13 (Nyx 2^-4), Miranda <= 0.78.
  - [x] Scheme: H1 family (study6e/6f): H1d (+ |M0| in the d context) max 1.19 (Nyx 2^-4); joint S|F for leaves (one
        8-bit symbol: the significant others and the refinement bits of M0) is smaller still: H1j max 0.64 (it captures
        their correlation); H1l (H1j, |M0| in 2 buckets) max 0.67 fits the GPU histogram (43152 keys). Without the
        previous d for internal nodes (H1k) +0.1..0.3: kept.
  - [x] Symbol set D (idx2V6.h dset, header Flags bit 1; IDX2V6_DSET=1 CPU, IDX2GPU_V6D=1 GPU, defaults off for now):
        per frame M (children at Ps, over Ex), S (the significant others over R; leaves | refinement bits of M0 <<
        |R|), d (Ps >= 2, per significant other: Ps - 1 - Pc, leaves 2 d + r) at fixed steps of the round (M 0, S 1,
        d 2 + j). Default model: bench/uni/v6trainD.sh (CPU encoder, IDX2V6_HIST dumps, 26 training fields x k 6..24
        step 3) + bench/uni/v6priord.py -> Source/Core/idx2V6PriorD.cpp. Model region: gamma(MaxPs + 1), only contexts
        with smallest Ps <= MaxPs. CPU: EncodeUnit / decoder lanes / model over a symbol-set descriptor (symset).
        GPU: KEncode5<2>, KRecordD (9-byte records: Hc, Ps, NEx, M, S, 6 d + a byte), KRansEncD (keys from the record,
        entries one round ahead), KNormFreq6 / KTabScan6 / KTabWrite6 over the set (MaxPs header), ParseModel6 (set D:
        tables truncated after the last symbol with a frequency, LUT bits per context), KBfsD.
        Checks: bench/uni/dtest.sh (CPU, both sets: identical decodes, sizes), xtest.sh with IDX2GPU_V6D=1
        IDX2V6_DSET=1 (CPU <-> GPU: 132-292 dB).
        Sizes vs v6 (CPU streams, 36 points): -0.0..+1.03% (Miranda 2^-14 the largest).
        Steps on the way: first version (contiguous per-lane sequence, 16-byte records, F apart): GPU 2x v5 per kernel
        (KRansEncD 714M instructions vs 275M; decoder tables not in shared memory); fixed steps (static entry slots):
        KRansEncD 1292 -> 748 us, KBfsD 2219 -> 1471 (Nyx 2^-20); joint S|F + 9-byte records: KRecordD 671 -> 500,
        KBfsD -> 1374. Rejected: KBfsD with the 5 previous-d tables loaded per frame (select chains: slower).
        GPU vs m868 (v6master.sh, 20 points): encode 0.939 (Nyx 2^-20) .. 1.004, decode 0.906 (SCALE 2^-16) .. 1.153;
        sizes vs v5 -1.27..-8.89%.
  - [x] Encoder per-step cost (warp steps equal v5's: Nyx 2^-20 5.38M vs 5.41M, IDX2GPU_WARPSTAT `frames` column;
        cycles per step were +21% encode, +18% decode): KRansEncD on KRansEncR's 16-byte entries (precomputed emit
        threshold and shifts; DETabD 690 KB): -10..-22%; key bases from a shared (Hc, Ps) table: -2..-5%.
        Rejected: 12-byte records with the keys precomputed in KRecordD (KRansEncD -2..-10% but KRecordD +16..26%),
        2x rANS warps (IDX2GPU_RANS_WARPFILL 3408 / 4544: decode +3..+10% but encode -1..-2% and up to +0.67% size).
  - [x] Decoder: tables sized to shared memory (99 KB; ~1000 contexts present at fine tolerances; the first version fell
        back to global memory at SCALE 2^-16: decode 0.906): tables end at their last symbol with a frequency, LUT bits
        in the offset word (cum | LUT / 8 << 16 | (bits - 1) << 29), LUT tiers by context kind (leaf d contexts first)
        chosen to fit; the CDF search reads the guess and 3 boundaries at once (prefix-counted: two 4096 sentinels per
        table instead pushed SCALE 2^-20 to global memory); search 0.23-0.34 iterations per symbol (-DIDX2GPU_VDSTAT).
        Neutral, reverted: the 5 previous-d tables loaded per frame, the S / first-d tables loaded during M's
        renormalization, shift-based byte writes.
  - [x] Set D is the default (034d0c5; IDX2V6_DSET=0 / IDX2GPU_V6D=0: the per-plane masks; Flags bit 1 tells the
        decoders). All app checks pass (xtest, appcross, gpu12test, gpu12dec).
        Reference (in-memory benchmark, gpubenchd.sh: master v5 vs set D, gpu6 only, 5 interleaved rounds, best of 30
        runs; results/uni/gpud1.jsonl, gpud2.jsonl): encode 0.954-1.007 / 0.948-1.008 (two runs: the worst point,
        Hurricane 2^-18, at 0.958 / 0.948), decode 0.944-1.116 / 0.963-1.113; sizes vs v5 -1.27..-8.89%.
        CPU (cpudab.sh, set D vs masks, same tool): 1 thread equal at 2^-6, +0..7% at 2^-12, encode +8..17% and decode
        +10..19% at 2^-20 (1.75x the symbols: rANS 818 -> 1215 ms at Nyx 2^-20); 16 threads +7..11% at 2^-20.
        PR sweep (membenchd.sh, 034d0c5, results/uni/membench_d.jsonl; figures unified-figures 4e1a576): GPU off vs v5
        encode 0.949-0.998, decode 0.958-1.100, sizes -1.27..-8.89%. Then (2a97b5b, byte-identical): KRecordD key
        bases from the shared table (-2..-4%).
  - [ ] Possible next: KEncode5's set-D leaf flags (+5..8% of KEncode5 vs its v5 instance), KRecordD's 16-bit
        histogram carries; CPU set D (rANS / histogram per symbol); sign symbols (Miranda).
- [x] U9. CPU set D speed (user, 2026-12-06: "fix ... The CPU side got slower ... 1.75x as many symbols"). Target: the
      CPU set-D encode and decode no slower than the CPU masks (bin/idx2V6Tool-c0 = e569909 with IDX2V6_DSET=0) at every
      point, 1 and 16 threads; no format change (the GPU numbers stay valid), streams byte-identical to c0's set D.
      Baseline profile (Nyx 2^-20, 1 thread, IDX2V6_PROF=1; masks -> D): encode units 1632 -> 1837 ms (unit Mcycles:
      frames 1968 -> 3075, tails 2245 -> 1824), rans 808 -> 1243 ms; decode symbols 1755 -> 2516 ms (135M symbols:
      ~65 cycles per symbol; the masks ~78).
  - Idea tree:
    - [x] A. Decoder set-D rounds (largest gap). Section timers (-DIDX2V6_DPROF, rdtsc per round part; Nyx 2^-20:
          19.2M frames, 97.3M d symbols): the d steps cost ~43 TSC cycles per symbol, M ~57, S ~63, i.e. ~100
          instructions per d symbol: instruction-bound, not latency-bound.
      - [x] A1 d steps from per-step lane masks (the d counts are known after S), no per-symbol phase branches, CDF
            search counting 3 boundaries at once (2 padding entries per table): symbols 2345 -> 1887 ms (masks 1746).
      - [x] Rejected: batched lookups (all lanes' LUT loads of a step first, then the searches): neutral (not latency).
      - [x] A2 lean d step: one 32-bit entry per context (cum offset in one arena << 5 | dummy flag | LUT shift; the
            LUT stored reversed before the cum table), a (leaf, plane, symbol) table giving the child's byte, the
            bad-d flag and the next previous-d offset, bytes stored straight to the node planes (no 8-byte word),
            one clamp on the word read: d 43 -> 29 cycles, symbols 1887 -> 1587 ms.
      - [x] A3 LUT bits (IDX2V6_DLUT): 9 bits -10% on M, S unchanged (kept 7 for now; re-check after A4).
      - [x] A4 branch-free state update (the select of the renormalized state compiled to a mispredicting branch):
            symbols 1553 -> 1367 ms (masks 1760).
    - [x] B. Encoder rANS (-DIDX2V6_EPROF timers: list building, schedule, coding, copy).
      - [x] B1 per-round lane masks (AVX2 compares of the frame bytes), per-lane d key pointers, a (lane, key)
            schedule filled from each step's end with lanes in increasing order: the old lane loop's bit-scan-reverse
            chain (Am ^= 1 << (31 - clz(Am)): ~6 cycles per symbol, serial) made the schedule 17 cycles / symbol;
            now 5. rans 1209 -> ~960 ms.
      - [x] Rejected: a lambda per step (not inlined: 1596 ms); key prefetch one round ahead (-5% of the schedule:
            not misses; kept, harmless); one 64-bit entry per key with a per-frequency shift (no dependent Rcp
            load: slower, variable shrd); words at fixed slots + a compaction pass (slower than the inline store).
      - [x] B2 branch-free renormalization (Xs >>= 16 Rn; the select compiled to a branch): rans 877 -> 740 ms
            (masks 809).
    - [x] C. Encoder frames: AVX2 path for full leaf groups (M0 / significant leaves by byte compares, the
          refinement bits of M0 by a uniform shift of the 8 magnitudes, the d symbols' bits by a per-lane variable
          shift (vpsrlvd)): units 2053 -> ~1740 ms (masks 1880).
      - [x] A5 LUT bits 9 for the 7- and 8-bit alphabets (M, S): symbols -5% (IDX2V6_DLUT, default 9).
    - [x] E. Clean-up: the DPROF / EPROF timers and the variant switches removed; the decoder's arena is a uint16_t
          vector (the LUT bytes read through uint8_t pointers: no aliasing of uint8_t storage as uint16_t).
    - Result, 1 thread (bench/uni/cpusweep.sh <c0> <new> 1 2: cpudab2.sh, masks = c0 with IDX2V6_DSET=0 vs set D, best of 6
      interleaved runs of the whole in-memory encode / decode, 36 points; results/uni/u9_sweep_c8_t1.txt, summary by
      bench/uni/dabsum.py): set D / masks encode 0.854-0.990 (median 0.918), decode 0.829-1.010 (median 0.918; the
      1.010: Nyx 2^-4, symbols a few ms of 450). Before U9: encode up to 1.17, decode up to 1.19 at 2^-20. All set-D
      streams byte-identical to c0's, decodes identical (c0 vs new decoder on the same stream).
    - [x] D. 16 threads, unpinned (results/uni/u9_sweep_c9_t16np.txt): set D / masks encode 0.921-1.043 (median
          0.974), decode 0.903-1.026 (median 0.985); 2^-16..2^-20 0.90-0.98; the points > 1 are Nyx 2^-4..2^-10, a
          re-run with 8 rounds gives 0.96-1.03 there (noise: symbol work ~1% of those runs). Pitfall found on the way:
          pinning 16 threads to a list of idle cores (pick_cores.sh) made whole processes slower by a constant (Hurricane
          2^-4 encode 0.024 -> 0.156 s, every rep) whenever another user's process landed on one of them (OpenMP
          barriers wait for the descheduled thread); two pinned sweeps gave ratios 0.15-5.1. The PR figures' 16-thread
          CPU runs were pinned to 32-47 (may carry this noise).
    - Checks: set-D streams byte-identical to e569909's (36 points), decodes identical; masks path (IDX2V6_DSET=0)
      streams + decodes identical; xtest.sh (GPU u23 <-> new CPU tool: 132-292 dB) and appcross.sh pass.

## Log
- 2026-12-05: branch `unified` off master b868a51; study hook + scripts (bench/uni). GPU v6 (430e835, 97fcd40,
  9884e1f), plan + header to the core (7f1d2b8), CPU v6 codec + cross decoding.

## Summary (kept up to date)
One codec, two bitstreams, both on both platforms:
- `--progressive 1` (default): the CPU format v1.2 (bit-plane chunk files, model.bin). CPU encoder / decoder as
  before (the parallel decoder's chunk reads no longer hold the file-cache lock). New: GPU encoder (idx2App --gpu:
  the v5 unit pipeline with the CPU layout + KCode12 plane streams; files written with the CPU code; sizes within
  -0.5..+0.1% of the CPU encoder's, same PSNR) and GPU decoder (KDecode12: a warp per brick group, a lane per plane
  stream, decoded as a wavefront; decodes match the CPU's to 128-292 dB, full and coarser precision; warm GPU
  decode 12-66 ms vs 128-863 ms for the CPU decoder with 16 threads, whole process).
- `--progressive 0`: stream v6 = v5's GPU layout (units, warps of 32 rANS chains, breadth-first frames, raw tails)
  with symbol set D (U8, the default): per significant node the mask of the children at its plane, the significant
  others (leaves: with the first refinement bits of the first mask's leaves), the plane offset of each other
  significant child (leaves: with its first refinement bit), at fixed steps of the rANS round; its own trained default
  model. (The per-plane masks of v1.2, the earlier v6 symbols, are still encoded with IDX2V6_DSET=0 / IDX2GPU_V6D=0;
  every decoder reads both.) GPU encoder / decoder (v5's pipeline: KEncode5, KRecordD, KRansEncD, KBfsD) and a CPU
  encoder / decoder (idx2V6Codec, OpenMP); any stream decodes on either platform (cross tests through the app pass).
  RD: 1.3-8.9% smaller than v5 at the same PSNR; at most +1.03% vs the per-plane masks (CPU streams, 36 points).
Speed vs the baselines (in-memory benchmark, results/uni/membench_d.jsonl and gpud1 / gpud2): GPU progressive off vs
master v5 encode 0.949-0.998 (median 0.976; the worst point moves between runs: 0.948-0.954 in three runs), decode
0.958-1.100 (median 1.001). Before U8 (per-plane masks): encode 0.875-0.995 (12 of 36 points < 0.95). CPU progressive
off with set D (U9: leaner set-D decoder rounds and rANS rounds, branch-free state updates, AVX2 leaf groups; same
streams) vs the per-plane masks: 1 thread encode 0.854-0.990 (median 0.918), decode 0.829-1.010 (median 0.918); 16
threads encode 0.921-1.043, decode 0.903-1.026 (> 1 only at coarse Nyx points, within noise). (U8 alone had made it
+8..17% / +10..19% slower at 2^-20.) Off vs on (v1.2), measured before U9: 1 thread encode 0.66-1.07 (median 0.84),
decode 0.79-1.36; 16 threads encode 0.86-1.79, decode 0.67-1.83. v1.2 itself is unchanged (identical files).
Figures: branch unified-figures (4e1a576). Absolute: GPU off 47-284 GB/s encode, 44-234 decode; GPU on 2-53 / 4-40;
CPU 16 threads ~1-8.5 GB/s either mode.
