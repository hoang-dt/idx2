# Progress: idx2 CPU v1.2 from the GPU codec's ideas (task `idx2_cpu12`)

## Goal
Port the GPU codec's ideas that apply to the CPU idx2 v1.1 codec, **keeping precision-progressive decoding by
bit planes** (one chunk per (level, subband, plane group), decoding can stop at any group), region and resolution
decoding, multi-threaded encode/decode with byte-identical output, and decoding of v1.0/v1.1 files.
Targets: fewer bits at equal PSNR (mostly at low rates) and no encode/decode speed regression at 1 thread
(f32 transform reach: faster). Measured on marie (Threadripper PRO 3975WX), SDRBench dev fields, bench.py.
Branch: `cpu-v12` (off main fda1940, which has CPU v1.1 + the GPU codec).

## Setup
- Sources synced to `marie:/home/scratch.duongh_ent/idx2bench/srccpu` (`bash bench/sync.sh marie <dir>`), built by
  `cbuild.sh <tag>` there into `build-marie`, snapshot `bin/idx2App-<tag>`. Baseline: `bin/idx2App-m0` (main).
- Container study: `bench/container_study.py run|analyze` (encoder dump `IDX2_DUMP_STREAMS=<file>`: per brick
  subband the exponent and the exact bits of every plane group; 1 thread only).

## v1.1 container (what is stored per chunk = (level, subband, plane key, 4096 bricks))
varbyte #bricks, varbyte first brick + unary brick deltas, varbyte byte size of every brick's stream, the streams
(each padded to a byte); whole chunk zstd -1 when that saves >= 2%. Exponents: 16 bits per brick subband in
an exponent chunk per (level, subband, 4096 bricks), zstd. Per file: varbyte chunk sizes, zstd chunk addresses.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] M1. Container overhead breakdown (results/cs_m0 on marie; model of the raw chunks matches the files exactly).
      % of the v1.1 file (zstd on), lowest rate k=6 / k=9 / k=12 (tol = range 2^-k):
      | field | bpv k6 | pad | deltas | sizes | exps | file meta | zstd gain |
      |---|---|---|---|---|---|---|---|
      | Miranda vx | 0.044 | 1.65/0.94/0.51 | 1.64/1.08/0.62 | 3.50/2.25/1.41 | 1.08/0.52/0.24 | 0.88/0.37/0.15 | 4.9/5.3/4.3 |
      | Hurricane TC | 0.113 | 0.70/0.30/0.17 | 0.56/0.19/0.09 | 1.76/0.87/0.55 | 0.55/0.14/0.05 | 0.49/0.12/0.04 | 13.6/10.0/6.4 |
      | Nyx T | 0.008 | 1.79/1.02/0.59 | 7.58/2.47/0.70 | 3.57/2.30/1.52 | 3.11/1.09/0.35 | 1.45/0.27/0.06 | 11.9/10.9/9.0 |
      | SCALE T | 0.018 | 0.63/0.44/0.22 | 0.87/0.49/0.22 | 1.59/1.14/0.67 | 0.73/0.25/0.07 | 0.61/0.12/0.03 | 8.7/10.2/9.2 |
      Above ~1 bpv the container is < 1%. Size codes (k6): per-brick sizes stay expensive whatever the code (BIC,
      optimal Rice, adaptive exp-Golomb, conditioned on the same brick one plane up: Miranda 2.2-3.1%, Nyx 3.1-3.8%);
      one offset per group of 4 / 8 / 16 bricks: 0.4-0.95 / 0.2-0.5 / 0.1-0.3%. Exponents: adaptive order-0 symbol
      coding per chunk 0.33-1.31% (zstd'd 16-bit: 0.55-3.11%); contexts (previous brick, previous subband) no better.
      => C1 implied brick lists, C2 bit packing, C3 group offsets (G = 8, decoder decodes a group's bricks in order),
      C4 adaptive exponent coding: ~4-14% at the lowest rates, 1-5% at k9, < 1% above ~1 bpv.
- [x] M2. Significance study (results/sig_m1, bench/sig_study.py; static per-file models incl. table cost):
      significance decisions are 25-79% of the raw bits; binary contexts (height, planes since the parent,
      sibling state, parent plane) bring them to 78-91% of raw; joint child masks per (node, plane) with static
      Huffman codes per (height, planes since parent <= 7, candidates, parent-plane bucket): 73-89%
      (prefix codes: no coder termination, fine for tiny streams). Signs ~100% (Miranda 81-89% with the previous
      sign as context), refinement bits 90-99% (first refinement bit). Estimated total vs the v1.1 plane chunks
      (zstd, incl. their metadata): ~-3..-11%.
- [x] C. Container v1.2 (format version 1.2, default; `--version 1 1` still writes v1.1, byte-identical to main;
      Source/Core/idx2Container12.{h,cpp}). Same files, chunks and plane groups; decoded data identical to v1.1.
  - [x] C1. brick lists implied by the exponents (a brick subband with exponent V writes to every plane group from
        its top plane to the cut): no deltas, no brick count
  - [x] C2. bit-packed streams (no byte padding); a raw chunk starts with a marker byte 1 (zstd: 0)
  - [x] C3. one bit offset per group of 8 bricks (`(brick-group 8)` in the metadata; Rice code, best k per chunk).
        Decoder: per-thread cursors per (level, subband, chunk, group); a brick further in its group first decodes
        the earlier bricks of the group (region decoding), tasks of the parallel decoder do not split groups.
        Brick-local transform: groups of 1.
  - [x] C4. exponents: adaptive binary range coder (LZMA style), "V == 0" bit with the previous brick as context,
        6-bit tree for V - 1 (escape for V >= 64).
  - Result (data bytes vs v1.1, bench/ab12.sh, k = 6 / 12 / 20): Hurricane TC -2.20/-0.60/-0.36%, Miranda vx
    -5.69/-1.73/-0.97%, Nyx T -7.13/-1.77/-0.53%, SCALE T -2.38/-0.73/-0.35%. Checks: v1.2 decodes == v1.1 decodes
    (full, 2^3 and 2^(k-1) coarser tolerances, 8 threads, region serial/parallel), 8-thread encode == 1-thread,
    feature_tests.sh all pass, brick-local transform OK, unit test bench/test_container12.cpp.
  - Speed (1 thread, bench/abtime.sh, best of 3, Miranda vx / Nyx T, k = 8 / 14 / 20): encode -0.4..+0.9% (noise),
    decode -2.6..+2% (Nyx k14/k20 -1.7/-2.6%). Needed: exponents fetched only when a bit plane chunk is loaded
    (not on every chunk lookup), cursor positions direct-mapped by plane key, bit packing one 64-bit store per word.
  - Bugs found: (1) the bit reader did not advance its pointer when padding zeros past the end of the buffer, so
    the position where a brick's stream ended was wrong near the end of an exactly-sized (zstd) chunk;
    (2) pre-existing: Dealloc(file_cache) iterated an uninitialized hash table when only a file's exponents had
    been read -> SIGSEGV in coarse-tolerance decodes (main crashed at tol = range/2).
- [ ] M2. Entropy study of the significance decisions in plane order (contexts: node height, planes since the
      parent became significant, sibling state; static per-file model; joint child masks), signs, first refinement.
- [~] E. Entropy-coded significance (`(sig-coder N)` in the metadata: 0 = v1.1 bit order, 1 = joint masks raw,
      2 = joint masks with static Huffman codes; v1.2 default 2, brick-local transform 1).
  - [x] E1. joint-mask coding order (idx2BrickCoder.cpp "Joint significance coding"): per significant node all its
        masks (one per plane, candidates = children not significant above the plane), then the children; leaf
        groups per plane: mask, signs of the new leaves, refinement bits. Progressive: the decoder stopping at a
        plane reads exactly the bits of the planes above. Same coded bits as v1.1 (sizes +-0.4% through zstd).
        First version 4x slower (3 loops over 8 leaves per plane); rewritten with leaf groups bit-sliced into one
        byte per plane (8x8 transposes) and 64 KB compress/expand tables (pext/pdep are microcoded on Zen 2):
        now faster than v1.1 (Nyx T k20: coder 1.43 vs 1.54 s, decoder tree 1.32 vs 1.62 s).
  - [x] E2. static Huffman codes per context (children height, Ps - B, candidates, bucket of Ps; escape for masks
        unseen when the model was built; contexts that do not pay for a table stay raw), code length <= 12,
        LSB-first canonical codes, decoding tables per context. Model in <field>/model.bin (range-coded code
        lengths, ~3-6 KB). Encoder: all levels transformed first (memory ~ the finest level as before), the masks
        of 1/8 of the bricks counted (IDX2_SIG_SAMPLE), model built, levels coded. IDX2_SIG_FULL=<masks>: count all
        bricks when the sample projects to fewer masks (default off: ~+30% encode time at low rates).
        Bug: length limiting by flattening all weights (sqrt) cost 2-5% of the mask bits; a floor on the rare
        symbols' weights instead.
        Sizes vs v1.2 with the v1.1 bit order (k = 6 / 12 / 20): sample 1/8: Hurricane -6.5/-4.1/-2.3%, Miranda
        -3.1/-3.6/-3.2%, Nyx -5.6/-4.3/-2.1%, SCALE -5.7/-5.6/-3.0%; all bricks counted: -8.2/-4.4/-2.3, -6.1/-4.4/-3.3,
        -9.1/-4.6/-2.1, -7.6/-5.8/-3.0. The sample loses 1.7-3.5% at the lowest rates only (small sample, table cost).
        Speed vs v1.1 (1 thread): encode +5..8% (counting pass + Huffman), decode -4..+2%.
  - [x] E3. fixed default model (Source/Core/idx2SigPrior.cpp, 8.6 KB, 552 contexts) trained on 26 fields (all of
        Miranda, Hurricane, Nyx, SCALE except the 4 evaluation fields) x k = 6..24 step 3, all bricks counted
        (bench/sig_train.sh -> IDX2_SIG_DUMP count dumps -> IDX2_SIG_TRAIN=<dir>:<file> idx2App -> bench/sig_prior.py).
        model.bin v2: per context 0 raw / 1 default model / 2 stored lengths, + the default model's hash (a file
        only decodes with the same default model).
        First try: no gain (stored tables judged on the sample they were made from look better than they are).
        Fixed by cross validation: the sample counted in two halves (brick hash), stored tables judged by the codes
        of one half on the other half; escape weight = number of masks seen once (Good-Turing).
        Held-out sizes vs v1.2 with the v1.1 bit order (k = 6 / 12 / 20): Hurricane -7.1/-4.2/-2.3%, Miranda
        -6.9/-4.2/-3.2%, Nyx -10.0/-4.4/-2.1%, SCALE -7.2/-5.7/-3.0%; counting all bricks would add only
        0.1-1.4% at k6 (Hurricane), 0.1-0.3% at k12.
  - [ ] E4. sign context (Miranda signs 81-89% of raw with the previous sign), first refinement bit.
- [x] F. f32 transform reach (v1.2): the data minus a sample mean (f32 value, `(center-bits N)` in the metadata;
      subtracted in the input copy, added in the output copy), f32 working arrays for float32 data down to
      tol = range 2^-16 (was 2^-15) and for float64 data down to range 2^-12 (was never); the encoder's choice is
      recorded (`(f32-transform 0|1)`) and followed by the decoder at the encoded precision (the metadata parser
      keeps floats in f32: deciding again right at the threshold could differ).
      PSNR loss of f32 vs f64 (bench/psnr_ab.sh, centered, k = 14/16/18/20): Hurricane TC .002/.034/.47/4.4 dB,
      SCALE T .001/.014/.18/2.1 (uncentered: .07/.73/5.4/15.8), Miranda vx (f64) .001/.006/.09/.84, Nyx T 0;
      Hurricane U, QCLOUD, Nyx vx, baryon density, SCALE U <= .011 dB at k16; Miranda density (f64) .11 dB at k14,
      1.6 dB at k16 (its coarse coefficients stay large) -> 2^-12 for float64 data (.009 dB at k12).
      A std-relative rule (GPU) does not fit the CPU losses (Miranda needs std 2^-12.6, Hurricane/SCALE 2^-14.5).
      Speed at the new f32 points: k16 float32 fields encode -11..-16%, decode -12..-17%; Miranda (f64) k <= 12
      encode -23%, decode -20%. v1.1 files decode identically (bench/v11compat.sh).
- [ ] V. Verification: feature_tests.sh (region, downsampled, progressive, parallel, v1.0/v1.1 decodes), RD sweep
      vs v1.1 (BD-rate), 1-thread speed.

## Log

## Summary (kept up to date)
(in progress)
