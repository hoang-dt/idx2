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
- [x] E. Entropy-coded significance (`(sig-coder N)` in the metadata: 0 = v1.1 bit order, 1 = joint masks raw,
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
  - [x] E4. sign contexts: the signs of the leaves that become significant together at a plane form one symbol,
        Huffman-coded per (number of new leaves 1..8) x (previous sign: none / + / -) = 24 more contexts (stored
        codes only: the default model has none; model.bin v3). Signs are all-or-nothing: once any sign context has
        codes every sign goes through the model (~10% slower coder), so they are coded only if the estimated saving
        is >= 2% of the sign bits, and a context only if it saves >= 3% of its own bits.
        Sizes vs E3 (k = 12 / 20): Miranda vx -2.7/-2.7%, density -2.5/-1.1%, pressure -1.7/-1.2%; Hurricane, Nyx,
        SCALE: signs stay raw (speed unchanged). IDX2_SIG_SIGNS=0 turns it off.
  - [~] E5. first refinement bit. Statistics (results/sig_m1, bench refstat): first refinement bits are 5-12% of
        the raw bits; p(1) depends on q = Ps - the leaf's plane: q = 0 (the leaf became significant at its group's
        top plane) p(1) 0.25-0.30 (25-60% of these bits), q >= 1 0.40-0.49. Entropy saving with q: 4-15% of these
        bits = 0.3-0.9% of the raw bits. A Huffman code cannot save on 1-bit symbols (at low rates most groups
        have one new leaf), so: at the plane Ps - 1 of a leaf group, the candidates' mask and the first refinement
        bits of the leaves significant at Ps (exactly the q = 0 ones) form one symbol (<= 8 bits; context: number
        of candidates, bucket of Ps; 54 contexts after the sign contexts; model file version 4 = JointRef).
        First try (f4a, default model without these contexts): -0.3..-0.9% at k9-k20, but +0.1..+0.7% at k6 (the
        plane Ps - 1 masks lost their default-model codes; stored tables from a small sample cost more).
        [x] Default model retrained with the joint contexts (count dumps include them; model version 4, 563
        contexts, 11.3 KB; its hash changed: v1.2 files of earlier cpu-v12 builds are refused with an explicit
        error). Sizes vs the committed coder (k = 6/9/12/16/20): Hurricane TC -0.58/-0.72/-0.64/-0.50/-0.37%,
        Miranda vx -0.76/-0.70/-0.98/-0.71/-0.70%, Nyx T -0.73/-0.80/-0.81/-0.93/-0.62%, SCALE T
        -0.58/-0.82/-0.91/-0.66/-0.42% (held out of training); Miranda density, Hurricane QVAPOR -0.43..-1.11%.
        Decoded data identical to the committed coder (full / coarse / coarser / 8 threads / region).
        Speed: the first version decoded 5-7% slower even with joint refinement off (same files): the extra
        per-plane tests in the decoder's leaf loop. Fixed by peeling the first plane (Ps: implied last candidate)
        and the joint plane (Ps - 1) off the loop as template instantiations (DecPlaneJ<Leaves, AtPs, Joint>):
        the other planes test neither. Two-level decoding tables (9-bit first level): no change (reverted);
        code lengths capped at 10-11 bits: faster decode but +0.1..+1.2% size (rejected).
        Final (f4k) vs committed (f3t), 1 thread, 4 fields x k = 8/12/16/20: encode -2.7..+1.2%, decode
        -3.0..+2.8% (mostly +1..2% at k16-20), size -0.37..-0.98%. IDX2_SIG_JREF=0 turns it off.
  - [x] S5. cap on the brick sample. Large-data study (the 6 Nyx fields stacked: 512 x 512 x 3072 f32, 805M
        values, 24576 + 3511 coarser bricks): size vs the sample (relative to 1/16 = ~1540 bricks; k = 6/12/20):
        1/4 -0.37/-0.03/-0.007%, 1/8 -0.07/-0.01/-0.002%, 1/32 +0.005/+0.06/+0.007%, 1/64 +0.06/+0.13/+0.02%,
        1/128 +0.96/+0.26/+0.05%, 1/256 +0.98/+0.44/+0.09%: flat above ~1500 bricks except at the lowest rates.
        The count itself costs less than thought: 1.2-2% of a 1-thread encode at 1/16 (0.09 s of 4.6 s at k6,
        0.37 s of ~35 s at k20); the "count" timer also held one-time setup (the boundary norms, S6) that a v1.1
        encode pays in its coding pass. Default cap: 4096 sampled bricks (shift raised until NBricks >> shift <=
        4096, so >= 2048 bricks; binds above ~65K bricks = ~2G values; IDX2_SIG_SAMPLE_CAP, 0 = none). Saves up to
        ~1-2% of the encode on very large data for an estimated <= 0.05%.
        Not done: counting more bricks at low rates (1/4 vs 1/16 at k6: -0.25..-0.69%, ~+4-6% encode time there).
  - [x] S6. boundary-aware subband weights (GetLineNorms, v1.1 and v1.2, encoder and decoder): the norm of every
        position's synthesis basis function was computed by inverse-transforming an impulse over the whole line:
        O(N^2) per (level length, passes), serial under a mutex: ~0.19 s for N = 3072 (8% of a 16-thread encode of
        the stacked volume). Away from the ends the basis functions are translates (period 2^D) and the same
        floating-point operations on the same nonzero values give the same norms bit for bit: exact norms within
        64 * 2^D of each end and for one period, copies inside, checked against exact norms at 4 positions (any
        difference: all exact; IDX2_NORMS_EXACT=1 forces it). Identical files and decodes (ident12 / dident12).
        Stacked volume k6: 1-thread count phase 0.28 -> 0.14 s, decoder scatter 0.335 -> 0.19 s; 16-thread encode
        1.04-1.11 -> 0.92-1.00 s.
- [x] S. Speed (offset the +5..8% encode of the significance coder):
  - [x] S1. decoder: subbands scattered straight into the level window (no copy in / out per brick), bit-identical.
        Encoder: gathering straight from the level array was slower (rows of a brick far apart in a big level
        array: TLB / locality), so the per-brick copy stays.
  - [x] S2. decoder scatter (v1.2): reciprocal weights instead of a division per value (division was most of the
        scatter time: ~0.17 of 0.24 s on Nyx T k20); last-bit differences, v1.2 only.
  - [x] S3. 16-thread encode (the model step ran serial: +0.03..0.05 s on 0.2..0.6 s): count tables calloc'ed (only
        the touched pages cost), sums only over the 2^candidates symbols of each context and in parallel,
        BuildSigModel parallel over contexts (OpenMP), the sample counted as one batch across levels with dynamic
        hand-out, and a used flag per context so the totals / sums never read the untouched pages of the 2 x 16
        tables (that serial read of ~115 MB of zero pages, ~30k page faults, was most of the remaining cost).
        Per-thread timing showed the remaining first-brick cost (~20 ms at 16 threads) is the one-time per-thread
        warm-up (workspaces, mmap) that main pays in its coding pass: a second count pass takes 5 ms.
        v1.2 model step at 16 threads now ~11 ms (count 5, sums 1, model 5).
  - [-] packed encoder table (code | length in one u32 per symbol, 3.6 MB): slower (cache); out-of-line sign
        helpers: slower.
  - [x] S4. subband gather / scatter in raster order (v1.1 and v1.2, bit-identical): the 1-thread profile showed
        the encoder's "gather" (brick copy + per-subband gather in tree order) at 0.30 s of Nyx T's 0.84 s encode
        at k8 (as much as the transform; main too). The source is now read row by row and written to tree order
        through an inverse table (subband_tree::RasterLeaf; Vals fits in L1): gather 0.314 -> 0.225 s (Nyx),
        0.080 -> 0.052 s (Miranda). Decoder: the window written row by row, read from tree order the same way:
        scatter Miranda k20 0.058 -> 0.039 s, Nyx unchanged. Knobs IDX2_GATHER_RASTER=0 / IDX2_SCATTER_RASTER=0.
        Checked: bench/ident12.sh (every encoded file identical, v1.2 + v1.1, 1 + 8 threads, 4 fields x k6/12/20)
        and bench/dident12.sh (decodes identical: full, coarse, coarser, 8 threads, region).
        Rejected: gathering straight from the level array in raster order (no brick copy): gather 0.49 s (2x);
        row weights precomputed then one product per value: slower (0.259 vs 0.234 s).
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
- [x] V. Verification (build f3p unless noted):
  - absig.sh (sig-coder 0 vs 2: same decoded data, full / coarse / coarser / parallel / region, 8-thread encode ==
    1-thread), v11compat.sh (v1.1 files written by main decode identically), feature_tests.sh (region,
    downsampled, progressive, 2D, v1.0 files): all pass. ab12.sh: v1.1 files of the new binary == main's,
    8-thread encode == 1-thread; v1.2 vs v1.1 decodes identical with IDX2_CENTER=0 where both use the f32
    transform (k6 / k12), last-bit differences at f64 points (S2) and with centering (different values).
  - RD sweep vs v1.1 (results/rd12, 31 fields, build before E4/S3, k sweep, BD-rate on PSNR 40-140 dB):
    | field | BD | field | BD | field | BD |
    |---|---|---|---|---|---|
    | hurricane/CLOUD | -7.3% | miranda/density | -6.6% | nyx/baryon_density | -20.2% |
    | hurricane/P | -7.2% | miranda/diffusivity | -7.6% | nyx/dark_matter_density | -7.7% |
    | hurricane/PRECIP | -8.9% | miranda/pressure | -7.2% | nyx/temperature* | -6.5% |
    | hurricane/QCLOUD | -7.9% | miranda/velocityx* | -6.7% | nyx/velocity_x | -4.2% |
    | hurricane/QGRAUP | -12.4% | miranda/velocityy | -6.7% | nyx/velocity_y | -4.2% |
    | hurricane/QICE | -8.5% | miranda/velocityz | -6.8% | nyx/velocity_z | -4.1% |
    | hurricane/QRAIN | -10.9% | miranda/viscocity | -7.6% | qmcpack/einspline* | -2.6% |
    | hurricane/QSNOW | -8.7% | scale/PRES | -8.2% | scale/U | -4.9% |
    | hurricane/QVAPOR | -5.0% | scale/QV | -5.8% | scale/T* | -5.1% |
    | hurricane/TC* | -4.8% | hurricane/U | -4.2% | hurricane/V / W | -4.2 / -4.6% |
    Mean -7.0%, every field better. (* not in the default model's training set: -2.6..-6.7%, close to the rest.)
    Per point: lowest rates -8..-48%, highest -1..-9%; PSNR at equal tolerance within 0.007 dB of v1.1.
  - 1-thread speed vs main (bench/abtime.sh, best of 3, interleaved, build f3t = with S4; change in enc / dec /
    size, k = 8/12/16/20):
    | field | encode | decode | size |
    |---|---|---|---|
    | Miranda vx (f64) | -29/-24/+2/+3% | -27/-24/-6/-4% | -9.6/-8.2/-7.6/-6.7% |
    | Hurricane TC | -4/0/-11/+2% | -8/-8/-17/-2% | -7.0/-4.7/-3.5/-2.6% |
    | Nyx T | -5/-2/-14/+2% | -20/-11/-21/-4% | -10.2/-6.0/-4.7/-2.6% |
    | SCALE T | -12/-4/-18/-1% | -9/-10/-23/-4% | -7.9/-6.3/-4.4/-3.3% |
    Before S4 (build f3h): encode +8..+12% at k8/k12 (float32) and k16/k20 (Miranda): the sample count + model
    (~5%) and the Huffman emission; S4's cheaper gather pays for them.
  - 16 threads vs main (build f3t, best of 3, enc / dec seconds, k = 8/14/20): Nyx T enc 0.202/0.268/0.505 vs
    0.200/0.268/0.498, dec 0.489/0.580/0.843 vs 0.444/0.600/0.912; SCALE T enc 0.255/0.314/0.557 vs
    0.238/0.342/0.569, dec 0.534/0.616/0.852 vs 0.517/0.666/0.902 (machine shared: +-5-10%; Nyx k8 decode
    re-timed with 2 runs each: 0.49-0.51 s both).
  - Final RD sweep (build 9a717e7 = bin/idx2App-v12h, results/v12h, 31 fields x 10 tolerances, sizes with the
    .idx2 file and model.bin), BD-rate vs v1.1 on PSNR 40-140 dB:
    | field | BD | field | BD | field | BD |
    |---|---|---|---|---|---|
    | hurricane/CLOUD | -7.6% | miranda/density | -8.6% | nyx/baryon_density | -20.0% |
    | hurricane/P | -7.5% | miranda/diffusivity | -8.7% | nyx/dark_matter_density | -8.2% |
    | hurricane/PRECIP | -9.7% | miranda/pressure | -8.8% | nyx/temperature* | -7.2% |
    | hurricane/QCLOUD | -8.1% | miranda/velocityx* | -9.4% | nyx/velocity_x | -4.9% |
    | hurricane/QGRAUP | -12.8% | miranda/velocityy | -9.3% | nyx/velocity_y | -4.9% |
    | hurricane/QICE | -8.9% | miranda/velocityz | -9.4% | nyx/velocity_z | -4.8% |
    | hurricane/QRAIN | -11.5% | miranda/viscocity | -8.7% | qmcpack/einspline* | -3.0% |
    | hurricane/QSNOW | -9.1% | scale/PRES | -9.2% | scale/U | -5.6% |
    | hurricane/QVAPOR | -6.1% | scale/QV | -6.4% | scale/T* | -5.7% |
    | hurricane/TC* | -5.4% | hurricane/U | -4.8% | hurricane/V / W | -4.8 / -5.2% |
    Mean -7.9% (median -8.1%), every field better (* held out of the default model: -3.0..-9.4%).
    Against the other codecs (bits for the same PSNR relative to v1.2, median over fields / fields where v1.2 is
    smaller): SPERR 1.14x 31/31, tthresh 1.60x 25/31, SZ3 1.69x 26/31, MGARD 2.29x 31/31, idx2 v1.0 2.67x 31/31,
    SZx 7.13x 29/29 (v1.1: 1.09x 31/31).
  - Cross-codec timing (bench/run_speed.sh, IT=idx2-v12 X0=bin/idx2App-base, results/speed_v12.jsonl, all codecs
    in one session on idle cores; 4 fields x 4 tolerances). v1.2 throughput / other codec's at the same PSNR,
    median (points where v1.2 is faster), encode / decode:
    1 thread: SZx 1.21x (6/11) / 1.51x (9/11), SZ3 1.82x (11/12) / 1.78x (11/12), SPERR 4.76x / 3.48x,
    idx2 v1.0 2.96x / 2.86x, MGARD 22.6x / 10.5x, tthresh 64x / 22x (all points);
    16 threads: SZx 4.65x / 4.00x, SPERR 5.27x / 4.77x, tthresh 99.7x / 20.0x (all points).
    v1.2 itself: 1 thread 139-1286 MB/s encode, 131-893 MB/s decode; 16 threads 564-2907 / 475-1288 MB/s.
    Figures and data: branch cpu-v12-figures.
  - Checks of 9a717e7 (bin/idx2App-v12h; logs results/v12h/checks*.log, ab12c0.log): feature_tests.sh (vs
    idx2App-base) all pass; v11compat.sh (vs m0) ALL OK (m0's own coarse decodes crash: master's bug);
    absig.sh SIGS="0 2" ALL OK; ab12.sh: v1.1 files == m0's, 8-thread encode == 1-thread, v1.2 par / region /
    region-par == serial everywhere; v1.2 vs v1.1 decodes differ with centering (default), and with
    IDX2_CENTER=0 are identical at every f32 point (float32 k6/k12: full, coarse, coarser), last-bit
    differences only at f64 points (k20, Miranda). v1.2 vs v1.1 sizes: -9.8..-16.8% at k6, -3.0..-7.4% at k20.

## Log
- fbc6509, 26fc4f5: v1.2 container (C1-C4) + speed fixes; coarse-decode crash fix.
- 34cd957: joint Huffman-coded significance masks (E1, E2).
- 677e0df: default significance model + cross-validated per-context choice (E3).
- 6fd18dd: centering + f32 transform reach (F); brick sample 1/16.
- 8c80ff9: decoder direct scatter, reciprocal weights (S1, S2); sign contexts (E4); 16-thread model step (S3);
  verification (V); skill .claude/skills/idx2-v12.
- 6e62676, 06a9dcc: subband gather / scatter in raster order (S4), bench/ident12.sh + dident12.sh, final timing.
- 9a717e7: joint first refinement (E5) + retrained default model, peeled decoder planes, sample cap (S5),
  boundary norms in O(N) (S6).
- (next commit) final RD sweep + cross-codec timing of 9a717e7 (run_speed.sh IT / X0 / B, export_csv.py
  speed files argument); figures on branch cpu-v12-figures.

## Summary (kept up to date)
CPU idx2 v1.2 (branch cpu-v12): the GPU codec's ideas that keep bit-plane progressive decoding.
- Container: brick lists implied by the exponents, bit-packed streams, one offset per group of 8 bricks
  (sequential decoding inside a group, region decodes decode the earlier bricks of the group), range-coded
  exponents. -2..-7% at the lowest rates, -0.4..-1% at high rates; speed equal to v1.1.
- Significance: joint child masks per node and plane (the GPU's split masks, in plane order), static Huffman codes
  per context; built-in default model (trained on 26 SDRBench fields) + per-file stored codes, chosen per context
  by cross validation on a 1/16 brick sample. Together with the container, vs v1.1 (held-out fields, k = 6/12/20):
  Hurricane TC -9.1/-4.7/-2.6%, Miranda vx -12.2/-5.8/-4.1%, Nyx T -16.4/-6.1/-2.6%, SCALE T -9.4/-6.3/-3.3%.
- Signs: Huffman-coded per (new leaves, previous sign) when that saves >= 2% of the sign bits (Miranda: -1..-2.7%
  of the file; elsewhere raw, no speed cost).
- First refinement: at the plane below a leaf group's top plane, the candidates' mask and the first refinement
  bits of the leaves significant at the top form one symbol (those bits are ~75% zeros): -0.4..-1.1% on every
  field and rate, decode +0..2% (default model retrained with these contexts).
- Sample cap: at most 4096 sampled bricks (only binds above ~2G values); the boundary weights' norms in O(N)
  (also speeds up v1.1 coding of large volumes).
- Transform: data centered on a sample mean; f32 for float32 data down to range 2^-16 (was 2^-15) and for float64
  data down to range 2^-12 (was never): -11..-23% time at those points for <= 0.034 dB.
- Kept: precision-progressive decoding, region / resolution decoding, multi-threaded encode (byte-identical) and
  decode, v1.0/v1.1 files decode identically (v1.1 output of the new binary is byte-identical to main's).
- RD sweep, 31 SDRBench fields (9a717e7): BD-rate -7.9% mean vs v1.1 (-3.0% QMCPack .. -20.0% Nyx baryon
  density, every field better; held-out fields -3.0..-9.4%). Bits for the same PSNR relative to v1.2 (median):
  SPERR 1.14x, tthresh 1.60x, SZ3 1.69x, MGARD 2.29x, idx2 v1.0 2.67x, SZx 7.13x.
- Cross-codec speed at the same PSNR (1 thread, median): v1.2 encodes / decodes 1.2x / 1.5x faster than SZx,
  1.8x than SZ3, 4.8x / 3.5x than SPERR, 3.0x / 2.9x than idx2 v1.0; at 16 threads 4.7x / 4.0x than SZx.
- Speed vs main, 1 thread (4 fields x k = 8/12/16/20): decode faster everywhere (-2..-27%), encode -29..+3.4%
  (the f32 reach, and subband gather / scatter in raster order, which also speeds up v1.1 coding by the same
  bits). 16 threads: encode -8..+7%, decode -8..+3% (Nyx k8 decode equal when re-timed).
- Open: counting more bricks at low rates (-0.3..-0.7% at k6 for ~+5% encode time there); q >= 1 first
  refinement bits (p(1) ~0.40-0.47: <= ~0.1%).
